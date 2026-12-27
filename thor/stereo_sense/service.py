"""The sensing loop on the GPU machine: pull a pair, compute depth, post the result, keep going.

One JSON result per pair, at the stream's rate (5 Hz). The result is deliberately small: a
32x24 grid of millimetre depths (768 values), the obstacles found in it, the semantic
detections with the range each got from the grid of its own picture, what the detector did,
and the mount numbers all of that was computed with. The detector runs on its own thread, so a
slow model, or one that moves to or from the card, skips pictures and never delays the depth.
Nothing here decides anything -- the Pi's navigation-level guard reads it and may slow or hold an
autonomous run, and the ToF safety chain stays independent.

Failure is never fatal: a part that does not decode is skipped, a stream that ends is reopened
after ``retry_s``, and a POST that fails is counted and logged. The Pi's own freshness rule
(2 s) turns a silent Thor into "offline", which is the fail-open the guard expects.
"""

from __future__ import annotations

import atexit
import json
import logging
import random
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

from gpu_host.card import CardError

from .config import EYE_SIZE, ServiceConfig, calibration_id
from .depth import StereoDepth, load_calibration, obstacles
from .detector import Detection, ToRectified, open_detector, ranged
from .relay import StreamError, iter_frames, monotonic_ms

logger = logging.getLogger("stereo_sense")

PROTOCOL_VERSION = 1
#: A result counts as having usable depth when at least this share of the grid is valid.
MIN_VALID_CELL_FRACTION = 0.05
#: A frame later than this is not worth a result: the Pi refuses anything older than
#: ``result.max_age_ms`` (2 s), and the POST back takes a few hundred milliseconds of it.
MAX_FRAME_LATENESS_MS = 1500
#: Consecutive late frames after which the clock offset is re-learned. The offset is a running
#: minimum, so a link that gets permanently slower after a fast start would otherwise read every
#: frame as late for ever - a silent layer instead of a degraded one.
MAX_LATE_STREAK = 25
#: The Pi takes a detector reason up to this long (``models/thor_stereo.py``).
MAX_REASON_CHARS = 200


class SenseError(RuntimeError):
    """One part could not be turned into a result (skipped; the loop carries on)."""


@dataclass(eq=False)
class Picture:
    """A left picture offered to the detector, and what became of it."""

    image: Any
    taken: float
    #: Set by the loop once the depth of the same frame is computed.
    grid_mm: Any = None
    found: list[Detection] | None = None
    #: Why the picture was not detected on the card when it should be.
    note: str | None = None


class DetectorFeed:
    """The detector on its own thread: a slow model skips pictures and never delays the depth.

    The loop offers every left picture; the thread takes the newest one whenever it is free, at
    most ``rate_hz`` times a second. Its boxes are ranged with the grid of their own picture
    and count only while that picture is at most ``max_age_s`` old. Without a picture for
    ``idle_release_s`` the detector gives its card memory back.
    """

    def __init__(
        self, detector: Any, *, rate_hz: float, max_age_s: float, idle_release_s: float = 10.0
    ) -> None:
        self.detector = detector
        self.max_age_s = max_age_s
        self.idle_release_s = idle_release_s
        self._period = 1.0 / rate_hz
        self._wake = threading.Condition()
        self._offered = 0.0
        self._next: Picture | None = None
        self._done: Picture | None = None
        self._failed: str | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="detector", daemon=True)
        self._thread.start()
        # A thread still inside a runtime's C++ when the interpreter exits aborts the process.
        atexit.register(self.close)

    def offer(self, image: Any) -> Picture:
        picture = Picture(image, time.monotonic())
        with self._wake:
            self._next = picture  # an older one still waiting is skipped
            self._offered = picture.taken
            self._wake.notify()
        return picture

    def close(self) -> None:
        """Stop the thread once the picture it is on is done."""
        with self._wake:
            self._closed = True
            self._wake.notify()
        self._thread.join(timeout=30.0)

    def _take(self, not_before: float, rest_at: float | None) -> Picture | None:
        """The newest picture, not before ``not_before``; None once closed, or at ``rest_at``
        when none has come by then."""
        with self._wake:
            while not self._closed:
                now = time.monotonic()
                if self._next is not None:
                    if now >= not_before:
                        picture, self._next = self._next, None
                        return picture
                    self._wake.wait(not_before - now)
                elif rest_at is None:
                    self._wake.wait()
                elif now < rest_at:
                    self._wake.wait(rest_at - now)
                else:
                    return None
        return None

    def _run(self) -> None:
        not_before = 0.0
        while not self._closed:
            rest_at = self._offered + self.idle_release_s if self.detector.on_card else None
            picture = self._take(not_before, rest_at)
            if picture is None:
                if not self._closed:
                    logger.info(
                        "No picture for %g s: the card's memory is given back", self.idle_release_s
                    )
                    self.detector.release()
                continue
            not_before = time.monotonic() + self._period
            try:
                picture.found = self.detector.boxes(picture.image)
            except CardError as exc:  # semantic.device "gpu" without the card
                failed = str(exc)
            except Exception as exc:  # a runtime has its own error types; the depth goes on
                failed = f"the detector failed: {exc}"
            else:
                picture.image = None
                picture.note = self.detector.note
                self._done = picture
                self._failed = None
                continue
            if failed != self._failed:
                logger.warning("%s", failed)
            self._failed = failed

    def newest(self, to_rectified: ToRectified | None) -> tuple[list[dict], str, str | None]:
        """``(detections, state, reason)`` for the result being built; no detections unless
        ``live``. A live detector's reason says why it is not on the card when it should be."""
        failed, done = self._failed, self._done
        if failed is not None:
            return [], "down", failed
        if done is None:
            return [], "down", "no picture detected yet"
        age = time.monotonic() - done.taken
        if age > self.max_age_s:
            why = f"the newest detections are {age:.1f} s old (limit {self.max_age_s:g} s)"
            return [], "stale", why
        found = ranged(done.found, self.detector.label, done.grid_mm, to_rectified)
        return found, "live", done.note


class StereoSense:
    """The whole pipeline, built once from the configuration."""

    def __init__(self, config: ServiceConfig) -> None:
        self.config = config
        self.calibration = load_calibration(config.calibration_file)
        self.calibration_id = calibration_id(config.calibration_file)
        self.depth = StereoDepth(self.calibration, config.depth, config.mount)
        self.feed: DetectorFeed | None = None
        #: Why there is no detector; None when there is one.
        self.semantic_error: str | None = "disabled in the config (semantic.enabled: false)"
        if config.semantic.enabled:
            semantic = config.semantic
            try:
                detector = open_detector(semantic)
            except Exception as exc:  # whatever is wrong with the model, the depth goes on
                self.semantic_error = str(exc)
                logger.warning(
                    "Semantic detections are off (the geometric obstacles still run): %s", exc
                )
            else:
                self.semantic_error = None
                self.feed = DetectorFeed(
                    detector,
                    rate_hz=semantic.rate_hz,
                    max_age_s=semantic.max_age_s,
                    idle_release_s=semantic.idle_release_s,
                )
        self.boot_id = random.randint(1, 2**32 - 1)
        self.seq = 0
        self.sent = 0
        self.failed = 0
        #: Frames dropped for arriving too late to be worth a result (see ``stream_once``).
        self.skipped_late = 0
        #: Parts dropped for carrying no capture stamp of the Pi: no result of theirs can be aged.
        self.skipped_unstamped = 0
        self._unstamped_log_at = 0.0
        #: Consecutive late frames; at MAX_LATE_STREAK the offset is re-learned.
        self._late_streak = 0
        self.last_status: str | None = None
        #: The smallest difference seen between this host's clock and the Pi's frame stamp
        #: since the stream was opened: the two monotonic clocks are different epochs, so only
        #: the *change* in the difference is an age. Reset per stream (a Pi reboot resets its
        #: epoch, and the reconnect is how this host learns of it).
        self._clock_offset_ms: int | None = None
        self._late_log_at = 0.0

    # ------------------------------------------------------------------ one frame

    def process(self, frame_id: str, frame_mono_ms: int, jpeg: bytes) -> dict[str, Any]:
        """The result for one part; ``SenseError`` when it cannot be used."""
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise SenseError("the part is not a JPEG this host can decode")
        height, width = image.shape[:2]
        if width != 2 * EYE_SIZE[0] or height != EYE_SIZE[1]:
            raise SenseError(f"the part is {width}x{height}, not {2 * EYE_SIZE[0]}x{EYE_SIZE[1]}")
        left = image[:, : EYE_SIZE[0]]
        right = image[:, EYE_SIZE[0] :]

        # Offered before the depth work, so a fast model's boxes are ready for this result; a
        # slow one never holds it up.
        picture = None if self.feed is None else self.feed.offer(left)
        started = time.monotonic()
        frame = self.depth.compute(left, right)
        if picture is not None:
            picture.grid_mm = frame.grid_mm
        found = obstacles(
            frame.grid_mm, self.depth.intrinsics, self.config.mount, self.config.obstacles
        )
        if self.feed is None:
            detections, state, reason = [], "off", self.semantic_error
        else:
            detections, state, reason = self.feed.newest(self.depth.to_rectified)
        infer_ms = round((time.monotonic() - started) * 1000.0, 1)

        self.seq = (self.seq + 1) % (2**32)
        valid_cells = int(np.count_nonzero(frame.grid_mm))
        return {
            "v": PROTOCOL_VERSION,
            "boot_id": self.boot_id,
            "seq": self.seq,
            "frame_id": frame_id,
            "frame_mono_ms": int(frame_mono_ms),
            "infer_ms": infer_ms,
            "model": Path(self.config.semantic.model_path).name[:64]
            if self.feed is not None
            else None,
            "calibration_id": self.calibration_id,
            "mount": asdict(self.config.mount),
            # Two cells is the floor: one cell cannot form an obstacle (obstacles.min_cells: 2),
            # so a grid too small for the fraction to reach two cells still needs two valid ones
            # to count as depth. At 32x24 the 5 % share (38 cells) is the binding term.
            "depth_valid": valid_cells >= max(2, int(frame.grid_mm.size * MIN_VALID_CELL_FRACTION)),
            "depth_grid": {
                "w": int(frame.grid_mm.shape[1]),
                "h": int(frame.grid_mm.shape[0]),
                "mm": frame.grid_mm.reshape(-1).tolist(),
            },
            "obstacles": found,
            "detections": detections,
            # Without "live" an empty list says nothing about what is there.
            "detector": {"state": state, "reason": reason and reason[:MAX_REASON_CHARS]},
        }

    def post(self, payload: dict[str, Any]) -> int:
        """Send one result to the relay; the relay signs it and forwards it to the Pi."""
        body = json.dumps(payload, separators=(",", ":")).encode()
        response = requests.post(
            self.config.relay.result_url,
            data=body,
            headers={"Content-Type": "application/json"},
            timeout=self.config.relay.result_timeout_s,
        )
        return response.status_code

    # --------------------------------------------------------------------- loop

    def run(self) -> None:
        """Read the stream for ever, reconnecting after a failure."""
        config = self.config
        logger.info(
            "Stereo sensing %s -> %s (calibration %s, semantic %s)",
            config.relay.stream_url,
            config.relay.result_url,
            self.calibration_id,
            f"on ({config.semantic.device})"
            if self.feed is not None
            else f"off ({self.semantic_error})",
        )
        if config.mount.front_edge_m is None:
            logger.warning(
                "The mower's front edge is not measured (mount.front_edge_m): the mower is not "
                "masked, and the Pi's guard gives no verdict (scripts/stereo_geometry.py)"
            )
        while True:
            try:
                self.stream_once()
            except (StreamError, requests.RequestException, OSError) as exc:
                logger.warning(
                    "The stream stopped (%s); retrying in %.1f s", exc, config.relay.retry_s
                )
            time.sleep(config.relay.retry_s)

    def stream_once(self) -> None:
        """Process the stream until it ends; raises what ended it.

        A frame that is already too late is dropped rather than processed: posting a result the
        Pi will refuse spends the link and this host's time on a rejection and adds nothing. So
        is a part without the Pi's capture stamp.
        """
        config = self.config
        next_log = time.monotonic() + config.relay.log_every_s
        self._clock_offset_ms = None
        for frame_id, frame_mono_ms, jpeg in iter_frames(
            config.relay.stream_url, timeout=config.relay.timeout_s
        ):
            if frame_mono_ms is None:
                self.skipped_unstamped += 1
                if time.monotonic() >= self._unstamped_log_at:
                    self._unstamped_log_at = time.monotonic() + config.relay.log_every_s
                    logger.warning(
                        "Skipped %d parts without the Pi's capture stamp (X-Frame-Mono-Ms)",
                        self.skipped_unstamped,
                    )
                continue
            # `frame_mono_ms` is the *Pi's* monotonic clock, carried through the relay; this
            # host's is a different epoch, so the raw difference is a clock offset, not an age.
            # Transit and processing can only ever add to that difference, so its minimum
            # since the stream opened is the offset, and the excess over it is how late this
            # frame is - which is exactly the extra latency the Pi will add to its own age.
            now_ms = monotonic_ms()
            offset = now_ms - frame_mono_ms
            if self._clock_offset_ms is None or offset < self._clock_offset_ms:
                self._clock_offset_ms = offset
            late_ms = offset - self._clock_offset_ms
            if late_ms > MAX_FRAME_LATENESS_MS:
                self.skipped_late += 1
                self._late_streak += 1
                if self._late_streak >= MAX_LATE_STREAK:
                    logger.warning(
                        "Re-learning the frame clock offset after %d late frames",
                        self._late_streak,
                    )
                    self._clock_offset_ms = None
                    self._late_streak = 0
                if time.monotonic() >= self._late_log_at:
                    self._late_log_at = time.monotonic() + config.relay.log_every_s
                    logger.warning("Skipped %d late frames (age %d ms)", self.skipped_late, late_ms)
                continue
            self._late_streak = 0
            try:
                payload = self.process(frame_id, frame_mono_ms, jpeg)
            except SenseError as exc:
                self.failed += 1
                self.last_status = str(exc)
                logger.info("Skipped a part: %s", exc)
                continue
            try:
                status = self.post(payload)
            except requests.RequestException as exc:
                self.failed += 1
                self.last_status = f"the relay could not be reached: {exc}"
            else:
                if status == 200:
                    self.sent += 1
                    self.last_status = None
                else:
                    self.failed += 1
                    self.last_status = f"the relay answered {status}"
            now = time.monotonic()
            if now >= next_log:
                next_log = now + config.relay.log_every_s
                nearest = payload["obstacles"][0]["distance_m"] if payload["obstacles"] else None
                logger.info(
                    "Sent %d, failed %d, %s; nearest obstacle %s",
                    self.sent,
                    self.failed,
                    self.last_status or "accepted",
                    "none" if nearest is None else f"{nearest:.2f} m",
                )


__all__ = [
    "DetectorFeed",
    "MAX_FRAME_LATENESS_MS",
    "MAX_LATE_STREAK",
    "MAX_REASON_CHARS",
    "MIN_VALID_CELL_FRACTION",
    "PROTOCOL_VERSION",
    "SenseError",
    "StereoSense",
]
