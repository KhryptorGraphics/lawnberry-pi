"""The loop: one frame, decoded once, through each model, one datagram each, at the configured rate.

The models are the object detector (LBDT v1 datagrams, ``stream.py``) and the cut-line segmenter
(LBCL v1, ``cutline_stream.py``); either may be absent, never both. The status file
(/run/lawnberry-npu/status.json, rewritten every second) is what a person or the Alta's panel
reads: delegate, measured rate and inference times, counters, the last error, the SoC
temperature, the detector's model id and name list, the newest detections with their labels, and
the cut-line model's state and the class shares of its newest frame.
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

from . import cutline_stream, feed, frames, stream
from .config import Config
from .cutline import CutlineModel, Segmentation, model_id
from .detector import Detection, Detector, class_list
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
# How the datagram says which list the class ids index; any other list is stream.LIST_OTHER.
LIST_CODES = {"yard": stream.LIST_YARD, "coco": stream.LIST_COCO}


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
    """The detector and the cut-line segmenter on each frame; either may be absent, not both."""

    def __init__(
        self,
        cfg: Config,
        detector: Detector | None,
        labels: Sequence[str],
        *,
        key: bytes | None,
        key_problem: str | None,
        model_sha256: str | None,
        detector_problem: str | None = None,
        cutline: CutlineModel | None = None,
        cutline_sha256: str | None = None,
        cutline_problem: str | None = None,
    ) -> None:
        if detector is None and cutline is None:
            raise ValueError("neither a detector nor a cut-line segmenter to run")
        self.cfg = cfg
        self.detector = detector
        self.detector_problem = detector_problem
        self.labels = list(labels)
        self.key = key
        self.key_problem = key_problem
        self.model_sha256 = model_sha256
        # What the datagram says about the detector: which names its class ids index, and which
        # model made them.
        self.class_list = class_list(self.labels)
        self.model_id = int(model_sha256[:4], 16) if model_sha256 else 0
        self.cutline = cutline
        self.cutline_sha256 = cutline_sha256
        self.cutline_problem = cutline_problem
        self.boot_id = stream.new_boot_id()
        sending = key is not None
        self.sender = (
            stream.Sender(cfg.local, cfg.peer, cfg.port)
            if sending and detector is not None
            else None
        )
        self.cut_sender = (
            stream.Sender(cfg.local, cfg.peer, cfg.cutline_port)
            if sending and cutline is not None
            else None
        )
        self.seq = 0
        self.cut_seq = 0
        self.frames = 0
        self.sent = 0
        self.cut_sent = 0
        self.errors = {
            "feed": 0,
            "frame": 0,
            "infer": 0,
            "send": 0,
            "cutline_infer": 0,
            "cutline_send": 0,
        }
        self.last_error: str | None = None
        self.infer_failures = 0
        self.cutline_failures = 0
        self.feed_failures = 0
        self.last_found: list[Detection] = []
        self.last_segmentation: Segmentation | None = None
        self.last_frame_mono_ms: int | None = None
        self.started = time.time()
        self._infer_ms: deque[float] = deque(maxlen=100)
        self._cut_ms: deque[float] = deque(maxlen=100)
        self._done_at: deque[float] = deque()
        self._status_warned = False

    @property
    def npu(self) -> bool:
        """Whether the models run on the NPU (both use the one configured delegate)."""
        model = self.detector if self.detector is not None else self.cutline
        return bool(model is not None and model.npu)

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
            image = frames.decode(frame.jpeg)
        except (OSError, ValueError) as exc:  # the JPEG did not decode
            self._error("frame", exc)
            return
        detected = self.detector is not None and self._detect(image, frame.mono_ms)
        segmented = self.cutline is not None and self._segment(image, frame.mono_ms)
        if not (detected or segmented):
            return
        now = time.monotonic()
        self.frames += 1
        self._done_at.append(now)
        while now - self._done_at[0] > FPS_WINDOW_S:
            self._done_at.popleft()
        self.last_frame_mono_ms = frame.mono_ms

    def _detect(self, image: Any, frame_mono_ms: int) -> bool:
        """One detector inference and its LBDT datagram; True when the inference succeeded."""
        assert self.detector is not None
        try:
            found, infer_ms = self.detector.infer_image(image, min_score=self.cfg.min_score)
        except (RuntimeError, ValueError) as exc:  # the interpreter failed
            self._error("infer", exc)
            self.infer_failures += 1
            return False
        self.infer_failures = 0
        self._infer_ms.append(infer_ms)
        self.last_found = found
        if self.sender is None or self.key is None:
            return True
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        datagram = stream.pack(
            self.key,
            boot_id=self.boot_id,
            seq=self.seq,
            frame_mono_ms=frame_mono_ms,
            infer_ms=min(0xFFFF, round(infer_ms)),
            npu=self.detector.npu,
            detections=[det.wire() for det in found],
            name_list=LIST_CODES.get(self.class_list, stream.LIST_OTHER),
            model_id=self.model_id,
        )
        try:
            self.sender.send(datagram)
        except OSError as exc:
            self._error("send", exc)
            return True
        self.sent += 1
        return True

    def _segment(self, image: Any, frame_mono_ms: int) -> bool:
        """One cut-line inference and its LBCL datagram; True when the inference succeeded."""
        assert self.cutline is not None
        try:
            segmentation, infer_ms = self.cutline.infer(image)
        except (RuntimeError, ValueError) as exc:  # the interpreter failed
            self._error("cutline_infer", exc)
            self.cutline_failures += 1
            return False
        self.cutline_failures = 0
        self._cut_ms.append(infer_ms)
        self.last_segmentation = segmentation
        if self.cut_sender is None or self.key is None:
            return True
        self.cut_seq = (self.cut_seq + 1) & 0xFFFFFFFF
        datagram = cutline_stream.pack(
            self.key,
            boot_id=self.boot_id,
            seq=self.cut_seq,
            frame_mono_ms=frame_mono_ms,
            infer_ms=min(0xFFFF, round(infer_ms)),
            npu=self.cutline.npu,
            trained=self.cutline.meta.trained,
            model_id=model_id(self.cutline_sha256) if self.cutline_sha256 else 0,
            rows=segmentation.rows,
            cols=segmentation.cols,
            codes=segmentation.codes.ravel().tolist(),
            levels=segmentation.levels.ravel().tolist(),
        )
        try:
            self.cut_sender.send(datagram)
        except OSError as exc:
            self._error("cutline_send", exc)
            return True
        self.cut_sent += 1
        return True

    def feed_backoff_s(self) -> float:
        return backoff_s(1.0 / self.cfg.fps, self.feed_failures)

    def fps(self) -> float:
        if len(self._done_at) < 2:
            return 0.0
        span = self._done_at[-1] - self._done_at[0]
        return round((len(self._done_at) - 1) / span, 2) if span > 0 else 0.0

    def _cutline_status(self) -> dict[str, Any]:
        model = self.cutline
        segmentation = self.last_segmentation
        p50 = percentile(self._cut_ms, 50)
        p95 = percentile(self._cut_ms, 95)
        loaded_id = (
            model_id(self.cutline_sha256) if model is not None and self.cutline_sha256 else None
        )
        return {
            "model": os.path.basename(self.cfg.cutline_model) or None,
            "loaded": model is not None,
            "problem": self.cutline_problem,
            "tag": None if model is None else model.meta.tag,
            "trained": None if model is None else model.meta.trained,
            "model_id": None if loaded_id is None else f"{loaded_id:08x}",
            "input": None if model is None else [model.height, model.width],
            "grid": None if model is None else [model.rows, model.cols],
            "load_s": None if model is None else round(model.load_s, 1),
            "stream": {
                "peer": f"{self.cfg.peer}:{self.cfg.cutline_port}",
                "sending": self.cut_sender is not None,
                "seq": self.cut_seq,
                "sent": self.cut_sent,
            },
            "infer_ms_p50": None if p50 is None else round(p50, 1),
            "infer_ms_p95": None if p95 is None else round(p95, 1),
            "shares": None if segmentation is None else segmentation.shares(),
        }

    def status(self, state: str = "running") -> dict[str, Any]:
        p50 = percentile(self._infer_ms, 50)
        p95 = percentile(self._infer_ms, 95)
        detector = self.detector
        return {
            "service": "lawnberry-npu",
            "state": state,
            "started": _utc(self.started),
            "updated": _utc(time.time()),
            "delegate": self.cfg.delegate,
            "npu": self.npu,
            "model": None if detector is None else os.path.basename(self.cfg.model),
            "model_sha256": None if detector is None else self.model_sha256,
            "detector_problem": self.detector_problem,
            "model_id": None if detector is None else f"{self.model_id:04x}",
            "class_list": None if detector is None else self.class_list,
            "names_problem": None if detector is None else detector.names_problem,
            "input": None if detector is None else [detector.height, detector.width],
            "load_s": None if detector is None else round(detector.load_s, 1),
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
            "cutline": self._cutline_status(),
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
            failures = max(self.infer_failures, self.cutline_failures)
            if failures >= MAX_INFER_FAILURES:
                print(
                    f"alta_npu: {failures} inferences failed in a row; exiting so the"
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
        for sender in (self.sender, self.cut_sender):
            if sender is not None:
                sender.close()
