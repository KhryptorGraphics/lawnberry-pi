"""The Alta's cut-line segmentation, received over the controller link, and the line it shows.

ADVISORY ONLY. The estimate is shown to the operator (``GET /api/v2/ai/cutline`` and the
``alta_cutline`` entry of the ``telemetry.detections`` topic) and used for nothing else: no
navigation, planner, gate or safety code reads this module. Steering on the line of the last
pass is an owner decision, to be taken after the estimate has been checked on this mower
(``docs/alta-cutline.md``).

The Alta segments the frame it already fetches for its detector (``GET
/api/v2/camera/npu-frame``) into cells of three classes: cut grass, uncut grass, not grass. It
sends one UDP datagram per frame from ``LAWNBERRY_DETECT_PEER`` (default 10.73.56.2) to
``LAWNBERRY_DETECT_LISTEN``:``LAWNBERRY_CUTLINE_PORT`` (default 10.73.56.1:47803), signed with
``LAWNBERRY_CONTROLLER_LINK_KEY``.

Wire format LBCL v1, network byte order (sender: ``alta_npu/cutline_stream.py``)::

    header, 32 bytes
      4s  magic          b"LBCL"
      B   version        1
      B   flags          bit0 inferred on the NPU, bit1 the model is trained; other bits 0
      B   rows, B cols   the grid, 1-64 each, rows x cols at most 2048
      I   boot_id        random per Alta process start, never 0
      I   seq            per-stream send count mod 2^32, the first datagram 1
      Q   frame_mono_ms  the X-Frame-Mono-Ms of the segmented frame
      H   infer_ms       the segmenter's inference time
      H   reserved       0
      I   model_id       the first four bytes of the model file's SHA-256
    ceil(rows x cols / 2) bytes: one nibble per cell, row-major, high nibble first;
      level << 2 | code, code 0 cut, 1 uncut, 2 not grass (3 refused), level 0-3 confidence
    32s   HMAC-SHA256 of every byte before it

Acceptance follows the detector stream (``peer_detector_service``): from the configured peer,
exactly as long as its grid says, magic and version, a valid MAC, a non-zero boot id, no
reserved bit and no code 3, a frame time not ahead of this host's clock; a new boot id retires
the old session and the sequence must be newer by RFC 1982 within one. A frame older than
``STALE_AFTER_MS`` on this host's clock is offline.

The line (``estimate``): in every grid row, the places where a run of cut cells meets a run of
uncut cells (confident cells only, across at most ``max_gap`` other cells) are candidates; the
side the uncut grass is on that carries more support wins, each row keeps its strongest
candidate, and a Theil-Sen fit refined by least squares on the inliers gives the line. It is
reported in fractions of the camera frame (``/npu-frame`` stretches the frame, so a fraction of
the grid is the same fraction of the frame), and on the ground in metres once the camera is
calibrated and its mount measured (``config/cutline.yaml``). An untrained model's cells are
shown but no line is fitted to them.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import math
import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..core.simulation import is_simulation_mode
from ..nav.camera_ground import CameraConfig, ground_point
from .controller_peer import sequence_newer
from .peer_detector_service import (
    DEFAULT_LISTEN,
    DEFAULT_PEER,
    KEY_ENV,
    LISTEN_ENV,
    PEER_ENV,
    monotonic_ms,
    parse_ip,
)

logger = logging.getLogger(__name__)

MAGIC = b"LBCL"
VERSION = 1
FLAG_NPU = 0x01
FLAG_TRAINED = 0x02
MAX_SIDE = 64
MAX_CELLS = 2048
CUT, UNCUT, NOT_GRASS = 0, 1, 2
CLASS_NAMES = ("cut", "uncut", "not_grass")
# magic, version, flags, rows, cols, boot_id, seq, frame_mono_ms, infer_ms, reserved, model_id
HEADER = struct.Struct("!4sBBBBIIQHHI")
MAC_LEN = hashlib.sha256().digest_size
STALE_AFTER_MS = 2000

# How far along the ground the fitted segment is followed from its near end: the line matters
# beside the mower, and a ray near the horizon turns a pixel into metres of error.
MAX_GROUND_SPAN_M = 5.0
PORT_ENV = "LAWNBERRY_CUTLINE_PORT"
DEFAULT_PORT = 47803
CONFIG_FILE = "cutline.yaml"
CONFIG_DIR_ENV = "LAWNBERRY_CONFIG_DIR"

_BIND_RETRY_MAX_S = 10.0
_MAX_RETIRED = 1024


def datagram_length(rows: int, cols: int) -> int:
    """Bytes of a v1 datagram that carries a ``rows`` x ``cols`` grid."""
    return HEADER.size + (rows * cols + 1) // 2 + MAC_LEN


class DatagramRejected(ValueError):
    """Not an authentic, well-formed v1 cut-line frame; the message says why."""


@dataclass(frozen=True, slots=True)
class CutlineFrame:
    npu: bool
    trained: bool
    boot_id: int
    seq: int
    frame_mono_ms: int
    infer_ms: int
    model_id: int
    rows: int
    cols: int
    cells: bytes  # one value per cell, row-major: level << 2 | code

    def hex_cells(self) -> str:
        """One hexadecimal digit per cell, row-major: what the dashboard draws."""
        # Every value is below 16, so each byte's hex pair is "0" and the digit wanted.
        return self.cells.hex()[1::2]


def decode(data: bytes, key: bytes) -> CutlineFrame:
    """Parse and authenticate one v1 datagram. Raises ``DatagramRejected`` saying why not."""
    if len(data) < HEADER.size + MAC_LEN:
        raise DatagramRejected(f"{len(data)} bytes, shorter than a header and a MAC")
    magic, version, flags, rows, cols, boot_id, seq, frame_mono_ms, infer_ms, reserved, model = (
        HEADER.unpack_from(data)
    )
    if magic != MAGIC:
        raise DatagramRejected(f"magic {magic!r}, not {MAGIC!r}")
    if version != VERSION:
        raise DatagramRejected(f"version {version}, not {VERSION}")
    if not (1 <= rows <= MAX_SIDE and 1 <= cols <= MAX_SIDE and rows * cols <= MAX_CELLS):
        raise DatagramRejected(f"a {rows} x {cols} grid is outside the format")
    expected = datagram_length(rows, cols)
    if len(data) != expected:
        raise DatagramRejected(f"{len(data)} bytes for {rows} x {cols} cells, not {expected}")
    body, mac = data[:-MAC_LEN], data[-MAC_LEN:]
    if not hmac.compare_digest(mac, hmac.new(key, body, hashlib.sha256).digest()):
        raise DatagramRejected("MAC does not match (a different key, or altered in transit)")
    if boot_id == 0:
        raise DatagramRejected("boot id 0")
    if flags & ~(FLAG_NPU | FLAG_TRAINED) or reserved:
        raise DatagramRejected("reserved bits are set")
    count = rows * cols
    cells = bytearray()
    for byte in body[HEADER.size :]:
        cells.append(byte >> 4)
        cells.append(byte & 0x0F)
    del cells[count:]
    if any(value & 0x3 == 3 for value in cells):
        raise DatagramRejected("a cell has class code 3")
    return CutlineFrame(
        npu=bool(flags & FLAG_NPU),
        trained=bool(flags & FLAG_TRAINED),
        boot_id=boot_id,
        seq=seq,
        frame_mono_ms=frame_mono_ms,
        infer_ms=infer_ms,
        model_id=model,
        rows=rows,
        cols=cols,
        cells=bytes(cells),
    )


# -- configuration ------------------------------------------------------------------------------


class EstimatorConfig(BaseModel):
    """How the line is fitted (``estimator`` in ``config/cutline.yaml``)."""

    model_config = ConfigDict(extra="forbid")

    min_level: int = Field(1, ge=0, le=3, description="Cells below this confidence are not used")
    min_rows: int = Field(6, ge=2, le=MAX_SIDE, description="Rows on the line for a line at all")
    inlier_cells: float = Field(1.5, gt=0, le=10, description="A row within this supports the line")
    max_gap: int = Field(1, ge=0, le=4, description="Other cells allowed between cut and uncut")


class CutlineConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    estimator: EstimatorConfig = Field(default_factory=EstimatorConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)


def cutline_config_path() -> Path:
    """``$LAWNBERRY_CONFIG_DIR/cutline.yaml``, else ``./config/cutline.yaml``."""
    directory = os.getenv(CONFIG_DIR_ENV) or os.path.join(os.getcwd(), "config")
    return Path(directory) / CONFIG_FILE


def load_cutline_config(path: str | Path | None = None) -> CutlineConfig:
    """The file's settings; the defaults (no ground geometry) when it is absent or unusable."""
    file = Path(path) if path is not None else cutline_config_path()
    try:
        raw = file.read_text(encoding="utf-8")
    except OSError:
        logger.info("Cut line: %s is absent; using the defaults", file)
        return CutlineConfig()
    try:
        data = yaml.safe_load(raw) or {}
        if not isinstance(data, dict):
            raise ValueError("the file must hold a mapping")
        return CutlineConfig.model_validate(data)
    except (yaml.YAMLError, ValueError, ValidationError) as exc:
        logger.error("Cut line: %s is not usable (%s); using the defaults", file, exc)
        return CutlineConfig()


# -- the line ------------------------------------------------------------------------------------


def _row_candidates(
    row: list[int], usable: list[bool], max_gap: int
) -> list[tuple[float, int, int]]:
    """``(x, direction, support)`` of every cut/uncut meeting in one row.

    ``x`` is in cells from the left edge, between the two runs (the middle of the gap when other
    cells lie between them); ``direction`` is +1 when the uncut run is on the right; ``support``
    the shorter run's length.
    """
    runs: list[tuple[int, int, int]] = []  # (code, start, length) of usable cut/uncut runs
    for index, (code, ok) in enumerate(zip(row, usable, strict=True)):
        if not ok or code not in (CUT, UNCUT):
            continue
        if runs and runs[-1][0] == code and runs[-1][1] + runs[-1][2] == index:
            runs[-1] = (code, runs[-1][1], runs[-1][2] + 1)
        else:
            runs.append((code, index, 1))
    candidates = []
    for (a_code, a_start, a_len), (b_code, b_start, b_len) in zip(runs, runs[1:], strict=False):
        gap = b_start - (a_start + a_len)
        if a_code == b_code or gap > max_gap:
            continue
        x = (a_start + a_len + b_start) / 2.0
        candidates.append((x, 1 if b_code == UNCUT else -1, min(a_len, b_len)))
    return candidates


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0


def _fit(points: list[tuple[float, float]], tolerance: float) -> tuple[float, float, list[int]]:
    """``x = slope * y + intercept`` through ``(y, x)`` points: Theil-Sen, then least squares
    on the inliers. Returns the slope, the intercept and the inliers' indices."""
    slopes = [
        (x2 - x1) / (y2 - y1)
        for i, (y1, x1) in enumerate(points)
        for y2, x2 in points[i + 1 :]
        if y2 != y1
    ]
    slope = _median(slopes) if slopes else 0.0
    intercept = _median([x - slope * y for y, x in points])
    for _ in range(2):
        inliers = [
            i for i, (y, x) in enumerate(points) if abs(x - (slope * y + intercept)) <= tolerance
        ]
        if len(inliers) < 2:
            break
        ys = [points[i][0] for i in inliers]
        xs = [points[i][1] for i in inliers]
        mean_y, mean_x = sum(ys) / len(ys), sum(xs) / len(xs)
        var = sum((y - mean_y) ** 2 for y in ys)
        if var <= 0:
            break
        slope = sum((y - mean_y) * (x - mean_x) for y, x in zip(ys, xs, strict=True)) / var
        intercept = mean_x - slope * mean_y
    inliers = [
        i for i, (y, x) in enumerate(points) if abs(x - (slope * y + intercept)) <= tolerance
    ]
    return slope, intercept, inliers


def shares(frame: CutlineFrame) -> dict[str, float]:
    total = frame.rows * frame.cols
    counts = [0, 0, 0]
    for value in frame.cells:
        counts[value & 0x3] += 1
    return {name: round(counts[code] / total, 3) for code, name in enumerate(CLASS_NAMES)}


def estimate(frame: CutlineFrame, cfg: EstimatorConfig) -> tuple[dict[str, Any] | None, str]:
    """The boundary between cut and uncut grass in the frame, or None and the reason."""
    if not frame.trained:
        return None, "The model on the Alta is untrained (its sidecar says so): no line is fitted."
    rows, cols = frame.rows, frame.cols
    codes = [value & 0x3 for value in frame.cells]
    usable = [value >> 2 >= cfg.min_level for value in frame.cells]
    per_row: list[list[tuple[float, int, int]]] = []
    support = {1: 0, -1: 0}
    for r in range(rows):
        found = _row_candidates(
            codes[r * cols : (r + 1) * cols], usable[r * cols : (r + 1) * cols], cfg.max_gap
        )
        per_row.append(found)
        for _x, direction, weight in found:
            support[direction] += weight
    if not support[1] and not support[-1]:
        return None, "No row shows confident cut grass beside confident uncut grass."
    direction = 1 if support[1] >= support[-1] else -1
    points: list[tuple[float, float]] = []
    for r, found in enumerate(per_row):
        best = max((c for c in found if c[1] == direction), key=lambda c: c[2], default=None)
        if best is not None:
            points.append((r + 0.5, best[0]))
    if len(points) < cfg.min_rows:
        return None, f"Only {len(points)} rows carry the boundary; {cfg.min_rows} are needed."
    slope, intercept, inliers = _fit(points, cfg.inlier_cells)
    if len(inliers) < cfg.min_rows:
        return None, (
            f"Only {len(inliers)} of {len(points)} boundary rows lie on one line; "
            f"{cfg.min_rows} are needed."
        )
    used = [points[i] for i in inliers]
    residual = math.sqrt(sum((x - (slope * y + intercept)) ** 2 for y, x in used) / len(used))
    y_top = min(y for y, _ in used) - 0.5
    y_bottom = max(y for y, _ in used) + 0.5
    # How well the classes on each side agree with the line, over the rows it spans.
    agree = total = 0
    for r in range(int(y_top), int(y_bottom)):
        line_x = slope * (r + 0.5) + intercept
        for c in range(cols):
            k = r * cols + c
            if not usable[k] or codes[k] not in (CUT, UNCUT):
                continue
            right = c + 0.5 > line_x
            expected = (UNCUT if right else CUT) if direction == 1 else (CUT if right else UNCUT)
            agree += codes[k] == expected
            total += 1

    def at(y: float) -> list[float]:
        return [round((slope * y + intercept) / cols, 4), round(y / rows, 4)]

    return {
        "uncut_side": "right" if direction == 1 else "left",
        # Fractions of the frame, [x, y] from its top-left corner.
        "top": at(y_top),
        "bottom": at(y_bottom),
        "x_at_frame_bottom": round((slope * rows + intercept) / cols, 4),
        "slope": round(slope * rows / cols, 4),  # change of x per unit of y, both as fractions
        "rows_used": len(used),
        "rows_with_candidates": len(points),
        "residual_cells": round(residual, 3),
        "side_agreement": None if total == 0 else round(agree / total, 3),
    }, f"Line through {len(used)} rows."


def ground_line(boundary: dict[str, Any], camera: CameraConfig) -> tuple[dict | None, str]:
    """The boundary on the ground near the mower, or None and the reason."""
    if camera.intrinsics is None:
        return None, "The camera is not calibrated (camera.intrinsics in config/cutline.yaml)."
    if camera.mount is None:
        return None, "The camera mount is not measured (camera.mount in config/cutline.yaml)."
    (u0, v0), (u1, v1) = boundary["bottom"], boundary["top"]
    near = ground_point(u0, v0, camera)
    if near is None:
        return None, "The near end of the line is above the horizon; it has no ground position."
    # The far end: the highest point of the segment still on the ground within the span.
    far = None
    for step in range(1, 21):
        t = step / 20
        point = ground_point(u0 + (u1 - u0) * t, v0 + (v1 - v0) * t, camera)
        if point is None or math.hypot(point[0] - near[0], point[1] - near[1]) > MAX_GROUND_SPAN_M:
            break
        far = point
    if far is None:
        return None, "The line has no length on the ground below the horizon."
    dx, dy = far[0] - near[0], far[1] - near[1]
    if abs(dx) < 1e-6:
        return None, "The line runs across the mower's heading; no lateral offset."
    look = camera.look_ahead_m
    return {
        "look_ahead_m": look,
        "lateral_m": round(near[1] + (look - near[0]) * dy / dx, 3),  # positive: to the left
        "heading_deg": round(math.degrees(math.atan2(dy, dx)), 2),  # positive: turning left
        "near": [round(near[0], 3), round(near[1], 3)],
        "far": [round(far[0], 3), round(far[1], 3)],
    }, "On the ground from the configured camera geometry (unvalidated until checked on the lawn)."


# -- the receiver ----------------------------------------------------------------------------


class CutlineService:
    """Receiver of the Alta's cut-line datagrams (advisory; see the module docstring)."""

    def __init__(
        self,
        environ: Mapping[str, str] | None = None,
        *,
        sim: bool | None = None,
        config: CutlineConfig | None = None,
    ):
        env = os.environ if environ is None else environ
        self.simulated = is_simulation_mode() if sim is None else sim
        self.config = config if config is not None else load_cutline_config()
        self.missing: list[str] = []
        self.listen_address = self._address(env, LISTEN_ENV, DEFAULT_LISTEN, "this host's address")
        self.peer_address = self._address(env, PEER_ENV, DEFAULT_PEER, "the Alta's address")
        raw_port = str(env.get(PORT_ENV, DEFAULT_PORT)).strip()
        self.port: int | None = int(raw_port) if raw_port.isdigit() else None
        if self.port is None or not 1 <= self.port <= 65535:
            self.port = None
            self.missing.append(f"{PORT_ENV} (a port number, 1-65535)")
        self._key = b""
        try:
            self._key = bytes.fromhex(str(env.get(KEY_ENV, "")).strip())
        except ValueError:
            pass
        if len(self._key) != 32:
            self._key = b""
            self.missing.append(f"{KEY_ENV} (64 hex characters)")
        self._peer = parse_ip(self.peer_address)

        self.accepted = 0
        self.rejected = 0
        self.last_rejection: str | None = None
        self._internal_errors = 0
        self._boot_id: int | None = None
        self._last_seq = 0
        self._retired: dict[int, None] = {}
        self._latest: CutlineFrame | None = None
        self._estimate: tuple[dict[str, Any] | None, str] = (None, "No frame yet.")
        self._ground: tuple[dict[str, Any] | None, str] = (None, "No line yet.")
        self._udp: asyncio.DatagramTransport | None = None
        self._task: asyncio.Task | None = None
        self._error: str | None = None
        self.bind_retry_s = 1.0

    def _address(self, env: Mapping[str, str], name: str, default: str, what: str) -> str | None:
        address = parse_ip(str(env.get(name, default)))
        if address is None:
            self.missing.append(f"{name} ({what}, an IP address)")
            return None
        return str(address)

    @property
    def configured(self) -> bool:
        """True when the receiver may open its socket (never under SIM)."""
        return not self.simulated and not self.missing

    async def start(self) -> None:
        """Listen for cut-line datagrams. Does nothing unless configured; a failed bind is
        retried in the background (1 s, doubling to 10 s)."""
        if not self.configured or self._task is not None or self._udp is not None:
            return
        if not await self._bind():
            self._task = asyncio.create_task(self._rebind())

    async def _rebind(self) -> None:
        delay = self.bind_retry_s
        while True:
            await asyncio.sleep(delay)
            if await self._bind():
                return
            delay = min(delay * 2, _BIND_RETRY_MAX_S)

    async def _bind(self) -> bool:
        service = self

        class _Receiver(asyncio.DatagramProtocol):
            def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
                service.handle_datagram(data, addr[0])

        try:
            self._udp, _ = await asyncio.get_running_loop().create_datagram_endpoint(
                _Receiver, local_addr=(self.listen_address, self.port)
            )
        except OSError as exc:
            error = f"Cannot listen on {self.listen_address}:{self.port}: {exc} (retrying)."
            if error != self._error:
                logger.warning("Alta cut line: %s", error)
            self._error = error
            return False
        self._error = None
        logger.info(
            "Alta cut line: listening on %s:%s for %s",
            self.listen_address,
            self.port,
            self.peer_address,
        )
        return True

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        if self._udp is not None:
            self._udp.close()
            self._udp = None

    def handle_datagram(self, data: bytes, source_ip: str) -> bool:
        """Account one received datagram. True if it became the latest frame. Never raises."""
        try:
            if self._peer is None or parse_ip(source_ip) != self._peer:
                raise DatagramRejected(f"from {source_ip}, not the peer {self.peer_address}")
            frame = decode(data, self._key)
            if frame.boot_id in self._retired:
                raise DatagramRejected(f"boot id {frame.boot_id:#010x} is an ended session")
            if frame.boot_id == self._boot_id and not sequence_newer(frame.seq, self._last_seq):
                raise DatagramRejected(
                    f"sequence {frame.seq} is not newer than {self._last_seq} "
                    "(repeated, replayed or out of order)"
                )
            now = monotonic_ms()
            if frame.frame_mono_ms > now:
                raise DatagramRejected(
                    f"frame time {frame.frame_mono_ms} ms is ahead of this host's clock "
                    f"({now} ms): not a frame this host served since it booted"
                )
            line = estimate(frame, self.config.estimator)
            ground = (
                ground_line(line[0], self.config.camera)
                if line[0] is not None
                else (None, "No line to place on the ground.")
            )
        except DatagramRejected as exc:
            self.rejected += 1
            self.last_rejection = str(exc)
            return False
        except Exception as exc:
            self.rejected += 1
            self._internal_errors += 1
            self.last_rejection = f"internal error: {exc!r}"
            if self._internal_errors == 1 or self._internal_errors % 100 == 0:
                logger.exception("Alta cut line: datagram handling failed")
            return False
        if frame.boot_id != self._boot_id:
            if self._boot_id is not None:
                self._retired[self._boot_id] = None
                if len(self._retired) > _MAX_RETIRED:
                    del self._retired[next(iter(self._retired))]
            self._boot_id = frame.boot_id
        self._last_seq = frame.seq
        self._latest = frame
        self._estimate = line
        self._ground = ground
        self.accepted += 1
        return True

    def status(self) -> dict[str, Any]:
        """The ``alta_cutline`` body of ``GET /api/v2/ai/cutline`` and ``telemetry.detections``."""
        latest = self._latest
        age = None if latest is None else monotonic_ms() - latest.frame_mono_ms
        online = age is not None and age <= STALE_AFTER_MS
        live = latest if online else None
        boundary, boundary_detail = self._estimate if live else (None, "No fresh frame.")
        ground, ground_detail = self._ground if live else (None, "No fresh frame.")
        return {
            "id": "alta_cutline",
            "online": online,
            "advisory": True,
            "delegate": None if latest is None else ("npu" if latest.npu else "cpu"),
            "age_ms": age,
            "trained": None if latest is None else latest.trained,
            "model_id": None if latest is None else f"{latest.model_id:08x}",
            "infer_ms": None if latest is None else latest.infer_ms,
            "grid": None if live is None else [live.rows, live.cols],
            "cells": "" if live is None else live.hex_cells(),
            "shares": None if live is None else shares(live),
            "boundary": boundary,
            "boundary_detail": boundary_detail,
            "ground": ground,
            "ground_detail": ground_detail,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "boot_id": None if latest is None else latest.boot_id,
            "last_rejection": self.last_rejection,
            "detail": self._detail(latest, age, online),
        }

    def _detail(self, latest: CutlineFrame | None, age: int | None, online: bool) -> str:
        if self.simulated:
            return "SIM_MODE: the link to the Alta is not opened in simulation."
        if self.missing:
            return "Not configured: " + "; ".join(self.missing) + "."
        if self._error is not None:
            return self._error
        if self._udp is None:
            return "Not listening: the receiver is not started."
        if latest is None or age is None:
            return (
                f"Listening on {self.listen_address}:{self.port}; "
                f"no cut-line frame from {self.peer_address} yet."
            )
        delegate = "NPU" if latest.npu else "CPU"
        if not online:
            return (
                f"The last frame ({delegate}) is {age} ms old: offline after {STALE_AFTER_MS} ms."
            )
        model = "trained model" if latest.trained else "UNTRAINED model"
        return (
            f"{latest.rows} x {latest.cols} cells on the {delegate} ({model}), frame {age} ms old."
        )


_cutline_service: CutlineService | None = None


def get_cutline_service() -> CutlineService:
    """The process-wide cut-line receiver."""
    global _cutline_service
    if _cutline_service is None:
        _cutline_service = CutlineService()
    return _cutline_service


__all__ = [
    "CLASS_NAMES",
    "CUT",
    "DEFAULT_PORT",
    "HEADER",
    "MAC_LEN",
    "MAGIC",
    "NOT_GRASS",
    "PORT_ENV",
    "STALE_AFTER_MS",
    "UNCUT",
    "VERSION",
    "CutlineConfig",
    "CutlineFrame",
    "CutlineService",
    "DatagramRejected",
    "EstimatorConfig",
    "cutline_config_path",
    "datagram_length",
    "decode",
    "estimate",
    "get_cutline_service",
    "ground_line",
    "load_cutline_config",
    "shares",
]
