"""The Pi's side of the Thor stereo layer: verify the result, age it, answer "how far".

The Thor is the third perception layer (``docs/three-tier-perception-hardware-plan.md``): it
computes metric depth from the stereo pair and posts one compact result per frame. This service
is the only place that trusts those bytes, and it trusts them exactly as far as the controller
link does -- HMAC-SHA256 over the exact body with the shared key, from the Alta's address only,
with a monotonic-clock age and a per-session sequence -- because a forged "clear path" would
otherwise be a way to raise the mower's speed.

What it does with an accepted result:

* keeps the newest one and its grid (``point_at``), which the Hailo uplink uses to place its
  boxes (``services/hailo_detections.py``): a box's range then comes from measured depth
  instead of from an assumed flat ground. A box of the raw picture is found in the grid, which
  describes the rectified one, with the Pi's copy of the calibration the Thor used; without
  that copy no depth is claimed;
* reports the obstacles and detections in ``status()`` for ``GET /api/v2/ai/detectors`` and the
  ``telemetry.detections`` topic;
* goes offline 2 s after the last accepted frame (``max_age_ms``), which is the fail-open the
  navigation-level guard needs: a Thor that is switched off must not freeze the mower.

The grid itself never leaves this service: 768 numbers at 5 Hz is not something a dashboard or a
WebSocket needs, and the obstacles already summarise it.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import logging
import math
import os
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from yard_perception.rectify import locate

from ..core.site import site
from ..models.thor_stereo import MAX_BODY_BYTES, ThorStereoResult
from .controller_peer import sequence_newer
from .peer_detector_service import monotonic_ms

logger = logging.getLogger(__name__)

#: The frames the grid describes: one eye of the composed ``both`` stream.
FRAME_W, FRAME_H = 640, 480
#: A result older than this is not "now" for the guard or for the uplink.
DEFAULT_MAX_AGE_MS = 2000
#: ``fresh()``: the depth may be used to range a box only while it is this new. The wiring
#: overrides it with the guard's own ``max_age_s`` so one knob ages both verdicts.
FRESH_AGE_MS = 500
#: Superseded Thor boot ids remembered, so a late frame from an old run cannot reopen it.
MAX_RETIRED_BOOT_IDS = 64
#: The stereo calibration ``scripts/stereo_calibrate.py`` wrote, in the config directory: the
#: same file the Thor was installed with (every result names it by ``calibration_id``).
CALIBRATION_FILE = "stereo_calibration.yaml"


@dataclass(frozen=True)
class _Rectification:
    """The left lens, and the turn and projection the Thor's rectification applies to it."""

    k: Any
    d: Any
    r1: Any
    p1: Any

    @classmethod
    def read(cls, raw: bytes) -> _Rectification:
        """From the calibration file, as ``thor/stereo_sense/depth.py`` (``StereoDepth``) does."""
        import cv2
        import numpy as np

        data = yaml.safe_load(raw)
        if data["image_size"] != [FRAME_W, FRAME_H]:
            raise ValueError(f"it is of {data['image_size']} pictures, not {FRAME_W}x{FRAME_H}")

        def matrix(key: str, rows: int, columns: int) -> Any:
            values = np.asarray(data[key], dtype=np.float64).reshape(rows, columns)
            if not np.isfinite(values).all():
                raise ValueError(f"{key} has a non-finite value")
            return values

        k, d = matrix("K_left", 3, 3), matrix("D_left", 1, 5)
        r1, _r2, p1, *_ = cv2.stereoRectify(
            k,
            d,
            matrix("K_right", 3, 3),
            matrix("D_right", 1, 5),
            (FRAME_W, FRAME_H),
            matrix("R", 3, 3),
            matrix("T", 3, 1),
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
        )
        return cls(k=k, d=d, r1=r1, p1=p1)

    def locate(self, u: float, v: float) -> tuple[float, float, float, float, float]:
        """``yard_perception.rectify.locate`` of a raw pixel (the Thor maps with it too)."""
        return locate(self.k, self.d, self.r1, self.p1, u, v)


class ThorStereoService:
    """Verifies, ages and answers for the Thor's stereo results (one instance per process)."""

    def __init__(
        self,
        key: bytes | None,
        peer: str,
        *,
        max_age_ms: int = DEFAULT_MAX_AGE_MS,
        max_body_bytes: int = MAX_BODY_BYTES,
        clock: Callable[[], int] = monotonic_ms,
        fresh_age_ms: int = FRESH_AGE_MS,
        calibration_path: str | Path | None = None,
    ) -> None:
        self._calibration_path = Path(
            calibration_path
            or Path(os.getenv("LAWNBERRY_CONFIG_DIR") or "config") / CALIBRATION_FILE
        )
        # (calibration id of the results, the file's mtime) and what that file gave for them.
        self._rectification_key: tuple[str, int | None] | None = None
        self._rectification: _Rectification | None = None
        self._key = key
        self.peer = peer
        self.max_age_ms = int(max_age_ms)
        #: How old the newest grid may be before it stops ranging boxes. The guard that reads
        #: it has its own ``max_age_s``; the wiring passes that value here so the depth cannot
        #: be "fresh" for one reader and stale for the other.
        self.fresh_age_ms = int(fresh_age_ms)
        self.max_body_bytes = int(max_body_bytes)
        self._clock = clock
        self._latest: ThorStereoResult | None = None
        self._last_seq: int | None = None
        self._boot_id: int | None = None
        # A Thor restart picks a new id; the old one is retired so a late frame from the
        # previous run cannot flip the session back and replay it.
        self._retired: list[int] = []
        self.accepted = 0
        self.rejected = 0
        self.last_rejection: str | None = None
        self.error: str | None = None
        if key is None:
            self.error = "no link key: results cannot be verified, so none are accepted"

    # --------------------------------------------------------------------- ingest

    def _reject(self, status: int, detail: str) -> tuple[int, dict[str, Any]]:
        self.rejected += 1
        self.last_rejection = detail
        return status, {"ok": False, "error": detail}

    def _same_host(self, source: str) -> bool:
        try:
            return ipaddress.ip_address(source.strip()) == ipaddress.ip_address(self.peer)
        except ValueError:
            return False

    def ingest(self, body: bytes, signature: str, source: str) -> tuple[int, dict[str, Any]]:
        """(status, answer) for one posted result: 202 accepted, 4xx/503 refused with a reason."""
        if self._key is None:
            return self._reject(503, "no link key is configured: results cannot be verified")
        if not self._same_host(source):
            return self._reject(401, f"results come from {self.peer} only, not {source!r}")
        if len(body) > self.max_body_bytes:
            return self._reject(
                413, f"{len(body)} bytes is over the {self.max_body_bytes}-byte limit"
            )
        expected = hmac.new(self._key, body, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, (signature or "").strip().lower()):
            return self._reject(401, "the signature does not match the body")
        try:
            result = ThorStereoResult.model_validate_json(body)
        except ValidationError as exc:
            first = exc.errors()[0] if exc.errors() else {}
            where = ".".join(str(part) for part in first.get("loc", ())) or "body"
            return self._reject(422, f"{where}: {first.get('msg', 'invalid')}")
        return self._accept(result)

    def _accept(self, result: ThorStereoResult) -> tuple[int, dict[str, Any]]:
        now = self._clock()
        if result.boot_id == 0:
            gpu = site().gpu_host_name
            return self._reject(409, f"boot id 0: the {gpu} must pick a nonzero id per run")
        if result.frame_mono_ms > now:
            # The stamp is this host's own capture time, echoed back: none is ahead of its
            # clock but one from before this host restarted.
            return self._reject(
                409,
                f"frame stamped {result.frame_mono_ms - now} ms in the future "
                "(not a picture taken since this host started)",
            )
        age = now - result.frame_mono_ms
        if age > self.max_age_ms:
            return self._reject(409, f"the frame is {age} ms old (over {self.max_age_ms} ms)")
        if self._boot_id is None or result.boot_id != self._boot_id:
            if result.boot_id in self._retired:
                return self._reject(
                    409,
                    f"boot id {result.boot_id} was already superseded by {self._boot_id} "
                    "(a late frame from an old run)",
                )
            if self._boot_id is not None:
                self._retired.append(self._boot_id)
                del self._retired[:-MAX_RETIRED_BOOT_IDS]
            self._boot_id = result.boot_id
            self._last_seq = None
        elif self._last_seq is not None and not sequence_newer(result.seq, self._last_seq):
            return self._reject(
                409, f"seq {result.seq} does not follow {self._last_seq} (replayed or reordered)"
            )
        self._last_seq = result.seq
        self._latest = result
        self.accepted += 1
        return 202, {"ok": True}

    # --------------------------------------------------------------------- status

    def _age_ms(self) -> int | None:
        latest = self._latest
        if latest is None:
            return None
        return max(0, self._clock() - latest.frame_mono_ms)

    def online(self) -> bool:
        age = self._age_ms()
        return age is not None and age <= self.max_age_ms

    def fresh(self) -> bool:
        """May the newest grid range a detection: recent enough, and usable depth."""
        latest = self._latest
        age = self._age_ms()
        return (
            latest is not None
            and age is not None
            and age <= self.fresh_age_ms
            and latest.depth_valid
        )

    def status(self) -> dict[str, Any]:
        """The ``thor_stereo`` block of ``GET /api/v2/ai/detectors`` (the grid is left out)."""
        latest = self._latest
        age = self._age_ms()
        online = self.online()
        # What the newest result saw: nothing of it once it is old.
        seen = latest.summary() if online and latest else None
        return {
            "id": "thor_stereo",
            "online": online,
            "delegate": "thor",
            "age_ms": age,
            "frame_id": None if latest is None else latest.frame_id,
            "boot_id": None if latest is None else latest.boot_id,
            "seq": None if latest is None else latest.seq,
            "model": None if latest is None else latest.model,
            "calibration_id": None if latest is None else latest.calibration_id,
            "depth_valid": bool(latest is not None and latest.depth_valid),
            "obstacles": seen["obstacles"] if seen else [],
            "detections": seen["detections"] if seen else [],
            # What the detector did; None offline or from a Thor that does not say.
            "detector": seen["detector"] if seen else None,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "last_rejection": self.last_rejection,
            "error": self.error,
        }

    # ---------------------------------------------------------------------- depth

    def point_at(self, bbox: Any, width: Any, height: Any) -> tuple[float, float, float] | None:
        """The point under a detection's foot in the left camera's frame (m: right, down, along
        the lens axis), or None when the depth has none to give.

        ``bbox`` is the Hailo detector's box in pixels of the raw left picture (``width`` x
        ``height``); the foot is its bottom centre. It is mapped into the rectified picture the
        grid describes. The cell there and its eight neighbours are searched (a foot lands on a
        boundary often enough that one cell alone would miss), and the median of their valid
        depth is taken along the foot's own ray. None without a fresh grid with usable depth,
        without this host's copy of the calibration it was computed with, for a picture of
        another shape, or for a foot outside the rectified one.
        """
        latest = self._latest
        if latest is None or not latest.depth_valid or not self.fresh():
            return None
        if not isinstance(bbox, list | tuple) or len(bbox) != 4:
            return None
        try:
            x1, _y1, x2, y2 = (float(value) for value in bbox)
            frame_w, frame_h = float(width), float(height)
        except (TypeError, ValueError):
            return None
        if not (frame_w > 0 and frame_h > 0) or not math.isclose(
            frame_w / frame_h, FRAME_W / FRAME_H, rel_tol=0.01
        ):
            return None  # not the picture the grid is of
        rectification = self._rectification_for(latest.calibration_id)
        if rectification is None:
            return None
        u, v, a, b, along = rectification.locate(
            (x1 + x2) / 2.0 * FRAME_W / frame_w, y2 * FRAME_H / frame_h
        )
        grid = latest.depth_grid
        gx = math.floor(u * grid.w / FRAME_W) if math.isfinite(u) else -2
        gy = math.floor(v * grid.h / FRAME_H) if math.isfinite(v) else -2
        # A foot on the raw picture's border may land a cell outside the rectified one.
        if not (-1 <= gx <= grid.w and -1 <= gy <= grid.h and along > 0):
            return None
        gx, gy = min(grid.w - 1, max(0, gx)), min(grid.h - 1, max(0, gy))
        # Indexed straight into ``mm``: this runs per Hailo box per uplink, so it allocates
        # nothing and copies nothing.
        values = [
            grid.mm[row * grid.w + column]
            for row in range(max(0, gy - 1), min(grid.h, gy + 2))
            for column in range(max(0, gx - 1), min(grid.w, gx + 2))
            if grid.mm[row * grid.w + column] > 0
        ]
        if not values:
            return None
        depth = statistics.median(values) / 1000.0 / along
        return a * depth, b * depth, depth

    def _rectification_for(self, calibration_id: str) -> _Rectification | None:
        """The rectification of the calibration the newest result was computed with; None, said
        once in the log, when this host's file is not that calibration or cannot be used."""
        try:
            stamp = self._calibration_path.stat().st_mtime_ns
        except OSError:
            stamp = None
        if (calibration_id, stamp) != self._rectification_key:
            self._rectification_key = (calibration_id, stamp)
            self._rectification = self._read_rectification(calibration_id)
        return self._rectification

    def _read_rectification(self, calibration_id: str) -> _Rectification | None:
        path = self._calibration_path
        try:
            raw = path.read_bytes()
        except OSError as exc:
            problem = f"{path} cannot be read: {exc.strerror or exc}"
        else:
            # The Thor's id of a calibration: the first 12 hex digits of the file's SHA-256.
            if hashlib.sha256(raw).hexdigest()[:12] != calibration_id:
                gpu = site().gpu_host_name
                problem = f"{path} is not the calibration the {gpu} used ({calibration_id!r})"
            else:
                try:
                    return _Rectification.read(raw)
                except Exception as exc:  # not YAML, a matrix missing, no OpenCV
                    problem = f"{path} is not usable: {exc}"
        logger.warning("%s depth does not range the Pi's boxes: %s", site().gpu_host_name, problem)
        return None

    def latest(self) -> ThorStereoResult | None:
        """The newest accepted result (the grid lives here; the API never returns it)."""
        return self._latest


# ------------------------------------------------------------------- process-wide

_service: ThorStereoService | None = None


def set_thor_stereo_service(service: ThorStereoService | None) -> None:
    """Install the process-wide service (the lifespan does this once)."""
    global _service
    _service = service


def get_thor_stereo_service() -> ThorStereoService:
    """The process-wide service; a disabled one (no key) until the lifespan installs it."""
    global _service
    if _service is None:
        _service = ThorStereoService(None, "0.0.0.0")
    return _service


__all__ = [
    "CALIBRATION_FILE",
    "DEFAULT_MAX_AGE_MS",
    "MAX_RETIRED_BOOT_IDS",
    "FRAME_H",
    "FRAME_W",
    "FRESH_AGE_MS",
    "ThorStereoService",
    "get_thor_stereo_service",
    "set_thor_stereo_service",
]
