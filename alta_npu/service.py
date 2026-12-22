"""The loop: one frame, one inference, one datagram, at the configured rate; and its status file.

The status file (/run/lawnberry-npu/status.json, rewritten every second) is what a person or the
Alta's panel reads: delegate, measured rate and inference times, counters, the last error, the
SoC temperature and the newest detections with their labels.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Iterable, Sequence
from typing import Any

from . import feed, stream
from .config import Config
from .detector import Detection, Detector
from .notify import notify

STATUS_INTERVAL_S = 1.0
FPS_WINDOW_S = 10.0
# Consecutive interpreter failures after which the process exits, so systemd restarts it and the
# delegate is loaded again: one bad invoke is counted, a wedged NPU is not waited out.
MAX_INFER_FAILURES = 10
# While the Pi does not answer with a frame, ask less often, doubling up to this interval: a
# missing route or a stopped backend is not hammered five times a second.
FEED_BACKOFF_MAX_S = 5.0
TEMP_PATH = "/sys/class/thermal/thermal_zone0/temp"


def percentile(values: Iterable[float], q: float) -> float | None:
    """Nearest-rank percentile of the values; None when there are none."""
    ordered = sorted(values)
    if not ordered:
        return None
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def backoff_s(period: float, failures: int) -> float:
    """The wait before the next frame request: one period, doubling per failure in a row, capped."""
    if failures <= 0:
        return period
    return min(FEED_BACKOFF_MAX_S, period * 2 ** min(failures, 8))


def soc_temp_c(path: str = TEMP_PATH) -> float | None:
    try:
        with open(path, encoding="ascii") as handle:
            return round(int(handle.read().strip()) / 1000.0, 1)
    except (OSError, ValueError):
        return None


def describe(found: Sequence[Detection], labels: Sequence[str]) -> list[dict[str, Any]]:
    return [
        {
            "class_id": det.class_id,
            "label": labels[det.class_id] if det.class_id < len(labels) else str(det.class_id),
            "score": round(det.score, 3),
            "box": [round(side, 4) for side in det.box],
        }
        for det in found
    ]


def write_json(path: str, data: dict[str, Any]) -> None:
    """Replace the file in one rename, so a reader never sees half of it."""
    partial = f"{path}.partial"
    try:
        with open(partial, "w", encoding="utf-8") as handle:
            json.dump(data, handle, allow_nan=False, sort_keys=True)
            handle.write("\n")
        os.replace(partial, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(partial)
        raise


def _utc(seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


class Service:
    def __init__(
        self,
        cfg: Config,
        detector: Detector,
        labels: Sequence[str],
        *,
        key: bytes | None,
        key_problem: str | None,
        model_sha256: str,
    ) -> None:
        self.cfg = cfg
        self.detector = detector
        self.labels = list(labels)
        self.key = key
        self.key_problem = key_problem
        self.model_sha256 = model_sha256
        self.boot_id = stream.new_boot_id()
        self.sender = stream.Sender(cfg.local, cfg.peer, cfg.port) if key is not None else None
        self.seq = 0
        self.frames = 0
        self.sent = 0
        self.errors = {"feed": 0, "frame": 0, "infer": 0, "send": 0}
        self.last_error: str | None = None
        self.infer_failures = 0
        self.feed_failures = 0
        self.last_found: list[Detection] = []
        self.last_frame_mono_ms: int | None = None
        self.started = time.time()
        self._infer_ms: deque[float] = deque(maxlen=100)
        self._done_at: deque[float] = deque()
        self._status_warned = False

    def _error(self, kind: str, exc: BaseException) -> None:
        self.errors[kind] += 1
        self.last_error = f"{kind}: {exc}"

    def step(self) -> None:
        try:
            frame = feed.fetch(self.cfg.feed_url, self.cfg.feed_timeout_s)
        except feed.FeedError as exc:
            self._error("feed", exc)
            self.feed_failures += 1
            return
        self.feed_failures = 0
        try:
            found, infer_ms = self.detector.infer(frame.jpeg, min_score=self.cfg.min_score)
        except (OSError, ValueError) as exc:  # the JPEG did not decode
            self._error("frame", exc)
            return
        except RuntimeError as exc:  # the interpreter failed
            self._error("infer", exc)
            self.infer_failures += 1
            return
        self.infer_failures = 0
        now = time.monotonic()
        self.frames += 1
        self._infer_ms.append(infer_ms)
        self._done_at.append(now)
        while now - self._done_at[0] > FPS_WINDOW_S:
            self._done_at.popleft()
        self.last_found = found
        self.last_frame_mono_ms = frame.mono_ms
        if self.sender is None or self.key is None:
            return
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        datagram = stream.pack(
            self.key,
            boot_id=self.boot_id,
            seq=self.seq,
            frame_mono_ms=frame.mono_ms,
            infer_ms=min(0xFFFF, round(infer_ms)),
            npu=self.detector.npu,
            detections=[det.wire() for det in found],
        )
        try:
            self.sender.send(datagram)
        except OSError as exc:
            self._error("send", exc)
            return
        self.sent += 1

    def feed_backoff_s(self) -> float:
        return backoff_s(1.0 / self.cfg.fps, self.feed_failures)

    def fps(self) -> float:
        if len(self._done_at) < 2:
            return 0.0
        span = self._done_at[-1] - self._done_at[0]
        return round((len(self._done_at) - 1) / span, 2) if span > 0 else 0.0

    def status(self, state: str = "running") -> dict[str, Any]:
        p50 = percentile(self._infer_ms, 50)
        p95 = percentile(self._infer_ms, 95)
        return {
            "service": "lawnberry-npu",
            "state": state,
            "started": _utc(self.started),
            "updated": _utc(time.time()),
            "delegate": self.cfg.delegate,
            "npu": self.detector.npu,
            "model": os.path.basename(self.cfg.model),
            "model_sha256": self.model_sha256,
            "input": [self.detector.height, self.detector.width],
            "load_s": round(self.detector.load_s, 1),
            "feed_url": self.cfg.feed_url,
            "stream": {
                "peer": f"{self.cfg.peer}:{self.cfg.port}",
                "sending": self.sender is not None,
                "why_not": self.key_problem,
                "boot_id": f"{self.boot_id:08x}",
                "seq": self.seq,
                "sent": self.sent,
            },
            "frames": self.frames,
            "fps": self.fps(),
            "infer_ms_p50": None if p50 is None else round(p50, 1),
            "infer_ms_p95": None if p95 is None else round(p95, 1),
            "errors": dict(self.errors),
            "feed_failures_in_a_row": self.feed_failures,
            "last_error": self.last_error,
            "last_frame_mono_ms": self.last_frame_mono_ms,
            "detections": describe(self.last_found, self.labels),
            "soc_temp_c": soc_temp_c(),
        }

    def write_status(self, state: str = "running") -> None:
        try:
            write_json(self.cfg.status_path, self.status(state))
        except OSError as exc:
            if not self._status_warned:
                print(f"alta_npu: cannot write {self.cfg.status_path}: {exc}", file=sys.stderr)
                self._status_warned = True

    def run(self, stop: threading.Event) -> int:
        """Until stop is set: 0. After MAX_INFER_FAILURES failed inferences in a row: 1."""
        period = 1.0 / self.cfg.fps
        next_at = time.monotonic()
        last_status = -math.inf
        while not stop.is_set():
            self.step()
            if self.infer_failures >= MAX_INFER_FAILURES:
                print(
                    f"alta_npu: {self.infer_failures} inferences failed in a row; exiting so the"
                    f" service restarts ({self.last_error})",
                    file=sys.stderr,
                )
                return 1
            notify("WATCHDOG=1")
            now = time.monotonic()
            if now - last_status >= STATUS_INTERVAL_S:
                self.write_status()
                last_status = now
            if self.feed_failures:
                next_at = now + self.feed_backoff_s()
            else:
                next_at += period
                if next_at < now:  # behind: start the next frame now, no catch-up burst
                    next_at = now
            stop.wait(next_at - now)
        return 0

    def close(self) -> None:
        if self.sender is not None:
            self.sender.close()
