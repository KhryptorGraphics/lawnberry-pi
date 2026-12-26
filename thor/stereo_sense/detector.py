"""The GPU machine's own semantic detector: a yard YOLO26 model, ranged by the same frame's depth.

Why a second detector at all: the Pi's Hailo sees the same left eye, but only its boxes cross
the Thor link. Here the box and the metric depth come from the SAME frame, so a detection gets
a range from the depth grid instead of from an assumed flat ground - which is the whole point
of the third layer.

The model is the ONNX export every training run writes (``weights/best.onnx``) on ONNX Runtime.
Its sidecar (``<model>.json``, ``yard_perception.sidecar``) gives the names, the confidence limits
and the ``logit_offset``; the boxes come back through the letterbox.

It runs on the card of the GPU machine, a Thor or the V100 server, when ``semantic.device`` lets
it and the card has room, else on the processors. The card is shared: on the V100 server a
language model may fill it at any moment. So every error of the card sends the picture to the
processors, and without pictures the card's memory is given back. On a card with memory of its
own (the V100) it is also left as soon as somebody else takes memory there, and taken only when
nobody is loading.

A missing runtime or a broken model is a ModelError: the service says why and keeps the
geometric obstacles, which are the core of this layer.
"""

from __future__ import annotations

import logging
import math
import multiprocessing
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from gpu_host.card import Card, CardBusy, CardError, own_memory_free, read_card
from yard_perception.classes import NAMES
from yard_perception.names import onnx_names
from yard_perception.sidecar import load_sidecar
from yard_perception.yolo26 import Detection, ModelError, decode_end2end

from .config import EYE_SIZE, SemanticSettings

logger = logging.getLogger(__name__)

#: A result carries at most this many semantic detections (the Pi's schema has no limit of its
#: own, but a 5 Hz JSON body must stay small: the relay refuses anything over 64 KiB).
MAX_DETECTIONS = 16
#: The ONNX opset of the repository's export (``workshop/export_detector.py``).
ONNX_OPSET = 17
#: The grey a letterbox is padded with, in training and on the Pi.
LETTERBOX_FILL = 114
#: Off the card, it is looked at again after this long.
LOOK_AGAIN_S = 60.0
#: On a card with memory of its own, free memory that differs by no more counts as unchanged.
SAME_MIB = 200
#: The longest wait for the card's process: to load its session, and for one picture.
LOAD_TIMEOUT_S = 120.0
PICTURE_TIMEOUT_S = 10.0

#: A point of the raw picture (fractions of it) in the rectified one the depth grid is of.
ToRectified = Callable[[float, float], tuple[float, float]]


def load_onnxruntime() -> Any:
    try:
        import onnxruntime  # noqa: PLC0415
    except ImportError as exc:
        raise ModelError(f"no ONNX runtime: {exc}") from exc
    return onnxruntime


def range_for_box(
    box: tuple[float, float, float, float],
    grid_mm: Any,
    to_rectified: ToRectified | None = None,
) -> float | None:
    """The median valid depth (m) in the box's lower-centre third; None when it has none.

    ``box`` is ``(ymin, xmin, ymax, xmax)`` as fractions of the raw picture, and
    ``to_rectified`` maps it into the rectified one the grid describes (None: they are the
    same). The foot of an object is where it meets the ground, so the lower third is what its
    range is read from: the upper part is often sky, a wall behind it, or the object's own top
    surface.
    """
    ymin, xmin, ymax, xmax = box
    x_lo = xmin + (xmax - xmin) / 3.0
    x_hi = xmax - (xmax - xmin) / 3.0
    y_lo = ymin + (ymax - ymin) * 2.0 / 3.0
    if to_rectified is not None:
        corners = [to_rectified(x, y) for x in (x_lo, x_hi) for y in (y_lo, ymax)]
        x_lo, x_hi = min(c[0] for c in corners), max(c[0] for c in corners)
        y_lo, ymax = min(c[1] for c in corners), max(c[1] for c in corners)
        if x_hi < 0.0 or x_lo > 1.0 or ymax < 0.0 or y_lo > 1.0:
            return None  # outside the picture the grid is of
    grid_h, grid_w = grid_mm.shape
    gx0 = max(0, min(grid_w - 1, int(x_lo * grid_w)))
    gx1 = max(gx0 + 1, min(grid_w, int(math.ceil(x_hi * grid_w))))
    gy0 = max(0, min(grid_h - 1, int(y_lo * grid_h)))
    gy1 = max(gy0 + 1, min(grid_h, int(math.ceil(ymax * grid_h))))
    cells = grid_mm[gy0:gy1, gx0:gx1]
    values = cells[cells > 0]
    if values.size == 0:
        return None
    return round(float(np.median(values)) / 1000.0, 2)


def ranged(
    found: Sequence[Detection],
    label: Callable[[int], str],
    grid_mm: Any | None,
    to_rectified: ToRectified | None = None,
) -> list[dict[str, Any]]:
    """The result's detections: each box with its name and its range in ``grid_mm``."""
    out: list[dict[str, Any]] = []
    for detection in found:
        x1, y1, x2, y2 = detection.box
        out.append(
            {
                "kind": "detection",
                "label": label(detection.class_id),
                "score": round(detection.score, 3),
                "bbox": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
                "distance_m": None
                if grid_mm is None
                else range_for_box((y1, x1, y2, x2), grid_mm, to_rectified),
            }
        )
    return out


def _label(labels: Sequence[str], class_id: int) -> str:
    if 0 <= class_id < len(labels):
        name = labels[class_id]
        if name and name != "???":
            return name
    return f"class {class_id}"


def _letterbox(image_bgr: Any, size: int) -> Any:
    """``image_bgr`` as a ``(1, 3, size, size)`` RGB tensor in 0..1, padded as in training."""
    import cv2  # noqa: PLC0415

    height, width = image_bgr.shape[:2]
    scale = min(size / width, size / height)
    new_w, new_h = round(width * scale), round(height * scale)
    if (new_w, new_h) != (width, height):
        image_bgr = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    # The odd pixel goes below and to the right, as the training's letterbox puts it.
    top, left = round((size - new_h) / 2 - 0.1), round((size - new_w) / 2 - 0.1)
    canvas = np.full((size, size, 3), LETTERBOX_FILL, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = image_bgr
    tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255.0
    return tensor


def _mismatch(names: Sequence[str], other: Sequence[str], here: str, there: str) -> str:
    """The first class two name lists disagree on, or their lengths."""
    for class_id, (ours, theirs) in enumerate(zip(names, other, strict=False)):
        if ours != theirs:
            return f"class {class_id} is {ours!r} in {here} and {theirs!r} in {there}"
    return f"{len(names)} classes in {here}, {len(other)} in {there}"


def _options(ort: Any, threads: int) -> Any:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    # Idle threads that spin would take the depth's cores between pictures.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


def _open_on_card(ort: Any, model: str | bytes, gpu_mib: int, threads: int, only_card: bool) -> Any:
    """A session on the card, warmed up; CardError when ONNX Runtime did not take the card."""
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()  # the CUDA libraries of the nvidia-* packages
    options = _options(ort, threads)
    if only_card:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    limits = {
        "device_id": 0,
        "gpu_mem_limit": gpu_mib * 1024 * 1024,
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_use_max_workspace": "0",
    }
    session = ort.InferenceSession(
        model,
        sess_options=options,
        providers=[("CUDAExecutionProvider", limits)],
        enable_fallback=False,  # an error of the card stays an error, not a quiet processor run
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise CardError("ONNX Runtime did not take the card; its log says why")
    # The first picture takes up to a second: the session is ready only after one.
    (given,) = session.get_inputs()
    session.run(None, {given.name: np.zeros(given.shape, np.float32)})
    return session


class CardSession:
    """A session on the card in a process of its own, with ``run`` and ``close``.

    ONNX Runtime keeps Python's lock while it loads a session, which takes seconds on a card: in
    the service's own process that would stop the depth. And only a process that ends gives all
    of its memory on the card back, its CUDA context too.
    """

    def __init__(
        self,
        model: str | bytes,
        *,
        gpu_mib: int,
        threads: int,
        only_card: bool = False,
        runtime: Callable[[], Any] = load_onnxruntime,
    ) -> None:
        context = multiprocessing.get_context("spawn")  # CUDA does not survive a fork
        self._pipe, far = context.Pipe()
        self._process = context.Process(
            target=_serve_card,
            args=(far, runtime, model, gpu_mib, threads, only_card),
            name="card",
            daemon=True,
        )
        self._process.start()
        far.close()
        try:
            self._answer(LOAD_TIMEOUT_S)
        except CardError:
            self.close()
            raise

    def run(self, feed: dict[str, Any]) -> list[Any]:
        """The session's outputs for ``feed``; CardError when the card or its process fails."""
        try:
            self._pipe.send(feed)
            return self._answer(PICTURE_TIMEOUT_S)
        except OSError as exc:
            raise CardError(f"the card's process is gone: {exc}") from exc

    def close(self) -> None:
        self._pipe.close()  # the process ends when it sees this
        self._process.join(5.0)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()

    def _answer(self, timeout_s: float) -> Any:
        if not self._pipe.poll(timeout_s):
            raise CardError(f"the card did not answer within {timeout_s:.0f} s")
        try:
            done, value = self._pipe.recv()
        except (EOFError, OSError):
            self._process.join(5.0)
            raise CardError(f"the card's process ended ({self._process.exitcode})") from None
        if not done:
            raise CardError(value)
        return value


def _serve_card(
    pipe: Any,
    runtime: Callable[[], Any],
    model: str | bytes,
    gpu_mib: int,
    threads: int,
    only_card: bool,
) -> None:
    """The card's process: load, then answer one picture at a time until the pipe closes."""
    try:
        session = _open_on_card(runtime(), model, gpu_mib, threads, only_card)
        pipe.send((True, None))
        while True:
            pipe.send((True, session.run(None, pipe.recv())))
    except EOFError:  # the service closed the pipe
        pass
    except Exception as exc:  # out of memory above all; this process ends with it
        pipe.send((False, str(exc) or type(exc).__name__))


def _short(why: str) -> str:
    """A card's error for people: the result's reason holds 200 characters, and ONNX Runtime
    puts its error code and often a source file's path before what went wrong."""
    text = re.sub(r"^\[ONNXRuntimeError\] : \d+ : \w+ : ", "", " ".join(why.split()))
    if re.search("out of memory|out_of_memory|failed to allocate", text, re.IGNORECASE):
        return "the card is out of memory"
    return text if len(text) <= 160 else f"...{text[-157:]}"


class OnnxDetector:
    """A yard ONNX export and its sidecar; ``boxes`` finds what a frame holds, on the card or on
    the processors as ``device`` says. One thread calls it."""

    def __init__(
        self,
        model_path: str | Path,
        sidecar_path: str | Path | None = None,
        *,
        device: str = "auto",
        gpu_mib: int = 1500,
        threads: int = 4,
        card: Callable[[], Card] | None = None,
        card_session: Callable[..., Any] | None = None,
        own_free: Callable[[], int | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        model_path = Path(model_path)
        if model_path.suffix.lower() != ".onnx":
            raise ModelError(f"{model_path.name} is not an .onnx model")
        if not model_path.is_file():
            raise ModelError(f"{model_path} does not exist")
        try:
            self.spec = load_sidecar(sidecar_path or model_path.with_suffix(".json"), model_path)
        except (OSError, ValueError) as exc:
            raise ModelError(str(exc)) from exc
        ort = load_onnxruntime()
        try:
            processor = ort.InferenceSession(
                str(model_path),
                sess_options=_options(ort, threads),
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:  # ONNX Runtime has its own types for a file it cannot run
            raise ModelError(f"{model_path.name} cannot be loaded: {exc}") from exc
        size = self.spec.input_size
        inputs, outputs = processor.get_inputs(), processor.get_outputs()
        if [(i.type, list(i.shape)) for i in inputs] != [("tensor(float)", [1, 3, size, size])]:
            raise ModelError(
                f"{model_path.name}: its input is not one [1, 3, {size}, {size}] float"
            )
        if len(outputs) != 1 or list(outputs[0].shape)[2:] != [6]:
            raise ModelError(f"{model_path.name}: not an end-to-end export with one (1, N, 6) out")
        self._input = inputs[0].name
        self.labels = list(self.spec.class_names)
        own = onnx_names(processor.get_modelmeta().custom_metadata_map)
        if own is not None and own != self.labels:
            raise ModelError(_mismatch(own, self.labels, model_path.name, "its sidecar"))
        self._limits = np.array(
            [self.spec.class_limits.get(n, self.spec.conf_threshold) for n in self.labels],
            dtype=np.float32,
        )
        self.model_path = model_path
        self.device = device
        self.gpu_mib = gpu_mib
        self.threads = threads
        # A broken model is found above whatever the device; "gpu" never runs on the processors.
        self._processor = None if device == "gpu" else processor
        self._read_card = card or read_card
        self._open_card = card_session or CardSession
        self._own_free = own_free or own_memory_free
        self._clock = clock
        self._card: Any = None
        self._look_at = 0.0
        #: Whether the card shares the system's memory (the Thor, nothing to watch); None until
        #: the card has said.
        self._shared: bool | None = None
        # On a card with its own memory: what was free on it while we are on it, and at the
        # last look off it that found room, with that look's time.
        self._room: int | None = None
        self._seen: tuple[int, float] | None = None
        #: The last picture: "card" or "processor", and how long it took there (s).
        self.last: tuple[str, float] = ("processor", 0.0)
        #: Why the pictures are not on the card when they should be; None otherwise.
        self.note: str | None = None
        # For the log: why the pictures moved, the card's last error, and what was last said.
        self._why = "semantic.device: cpu"
        self._failure: str | None = None
        self._said: tuple[str, str | None] | None = None

    @property
    def on_card(self) -> bool:
        return self._card is not None

    def label(self, class_id: int) -> str:
        return _label(self.labels, class_id)

    def boxes(self, image_bgr: Any) -> list[Detection]:
        """What the frame holds, best first, as fractions of the frame: every box passed the
        limit of its class after the sidecar's ``logit_offset``. CardError when ``device`` is
        "gpu" and the card cannot be used."""
        if self.device != "cpu" and self._card is None and self._clock() >= self._look_at:
            self._look()
        if self._card is None and self._processor is None:
            raise CardError(self.note)
        size = self.spec.input_size
        started = time.monotonic()
        rows = self._rows({self._input: _letterbox(image_bgr, size)})
        self.last = ("card" if self._card is not None else "processor", time.monotonic() - started)
        self._say_move()
        self._watch()
        # One value that is not finite would have the Pi refuse the whole result, depth too.
        rows = rows[np.isfinite(rows).all(axis=1)]
        classes = rows[:, 5].astype(np.int64)
        known = (classes >= 0) & (classes < len(self.labels))
        rows, classes = rows[known], classes[known]
        if self.spec.logit_offset:
            scores = np.clip(rows[:, 4], 1e-7, 1.0 - 1e-7)
            logits = np.log(scores / (1.0 - scores)) + self.spec.logit_offset
            rows[:, 4] = 1.0 / (1.0 + np.exp(-logits))
        rows = rows[rows[:, 4] >= self._limits[classes]]
        height, width = image_bgr.shape[:2]
        found = decode_end2end(
            rows,
            conf=0.0,
            max_det=self.spec.max_det,
            input_size=size,
            frame_size=(width, height),
        )
        # A box wholly in the padding is empty once clipped to the frame.
        return [d for d in found if d.box[2] > d.box[0] and d.box[3] > d.box[1]][:MAX_DETECTIONS]

    def detect(
        self, image_bgr: Any, grid_mm: Any, to_rectified: ToRectified | None = None
    ) -> list[dict[str, Any]]:
        """Semantic detections with a depth-grid range each, best first."""
        return ranged(self.boxes(image_bgr), self.label, grid_mm, to_rectified)

    def take_card(self, free: int | None = None) -> None:
        """Load the model on the card when it has room (``free`` MiB, else looked up). The
        service does this when ``_look`` lets it, the installer's trial at once."""
        self._look_at, self._seen = self._clock() + LOOK_AGAIN_S, None  # the looks are used up
        try:
            if free is None:
                free = self._read_card().free_mib
            if free < self.gpu_mib:
                raise CardBusy(f"{free} MiB of the card are free, {self.gpu_mib} needed")
            self._card = self._open_card(
                str(self.model_path), gpu_mib=self.gpu_mib, threads=self.threads
            )
        except CardBusy as exc:
            self._without_card(str(exc), failed=False)
        except Exception as exc:  # no card, no CUDA, no code for this card in its libraries
            self._without_card(str(exc), failed=True)
        else:
            self.note = self._failure = None
            self._why = f"{free} MiB of the card were free"
            self._room = None
            self._watch()  # the room with our session loaded and warmed up

    def release(self) -> None:
        """Give the card's memory back; the next picture looks for it again."""
        if self._card is not None:
            self._drop_card()
            self._look_at = 0.0

    def _rows(self, feed: dict[str, Any]) -> Any:
        if self._card is not None:
            try:
                return self._card.run(feed)[0][0]
            except Exception as exc:  # out of memory above all: a model may fill the card any time
                why = str(exc)
            self._drop_card()
            self._without_card(why, failed=True)
            if self._processor is None:
                raise CardError(self.note)
        return self._processor.run(None, feed)[0][0]

    def _look(self) -> None:
        """Take the card if it may be taken now. A card with memory of its own only when two
        looks in a row, a minute apart, found room and the same free memory there: then nobody
        is loading on it."""
        now = self._clock()
        self._look_at = now + LOOK_AGAIN_S
        try:
            free = self._free_own()
        except CardError as exc:
            self._seen = None
            self._without_card(str(exc), failed=True)
            return
        if free is not None:
            seen, self._seen = self._seen, (free, now) if free >= self.gpu_mib else None
            steady = (
                seen is not None
                and abs(free - seen[0]) <= SAME_MIB
                and now - seen[1] <= 2 * LOOK_AGAIN_S  # further apart, they are not in a row
            )
            if free >= self.gpu_mib and not steady:
                self._without_card("waiting until nobody is loading on the card", failed=False)
                return
        self.take_card(free)

    def _watch(self) -> None:
        """On a card with memory of its own, leave it as soon as somebody else takes some."""
        if self._card is None:
            return
        try:
            free = self._free_own()
        except CardError as exc:
            self._leave(str(exc))
            return
        if free is None:
            return
        room = free if self._room is None else self._room
        if free < room - SAME_MIB:
            self._leave("somebody else needs the card")
        else:
            self._room = max(room, free)

    def _leave(self, why: str) -> None:
        """Give the card up for whoever needs it; no error of ours."""
        self._drop_card()
        self._without_card(why, failed=False)

    def _free_own(self) -> int | None:
        """MiB free on a card with memory of its own; None for the Thor's, asked only once."""
        if self._shared:
            return None
        free = self._own_free()
        if free is None and self._shared is False:
            raise CardError("nvidia-smi does not say how much of the card is free")
        self._shared = free is None
        return free

    def _drop_card(self) -> None:
        card, self._card, self._said = self._card, None, None
        card.close()

    def _without_card(self, why: str, *, failed: bool) -> None:
        self._look_at = self._clock() + LOOK_AGAIN_S
        self._why = " ".join(why.split())
        if failed:
            self._failure = self._why
        where = "no card" if self.device == "gpu" else "on the processor"
        self.note = f"{where}: {_short(why)}"

    def _say_move(self) -> None:
        """One line each time the pictures move, or the card fails anew."""
        where, took_s = self.last
        if (where, self._failure) != self._said:
            self._said = (where, self._failure)
            logger.log(
                logging.WARNING if self._failure else logging.INFO,
                "The detector runs on the %s (%s): %.0f ms a picture",
                where,
                self._why,
                took_s * 1000.0,
            )


def open_detector(semantic: SemanticSettings, **hooks: Any) -> OnnxDetector:
    """The detector of the service's settings."""
    return OnnxDetector(
        semantic.model_path,
        semantic.spec_path,
        device=semantic.device,
        gpu_mib=semantic.gpu_mib,
        threads=semantic.threads,
        **hooks,
    )


def check_model(model_path: str | Path, sidecar_path: str | Path) -> str:
    """What the installer asks of an ONNX model before it copies it: the sidecar is this
    file's, the classes are the repository's yard list (an older, shorter one too), the opset
    is the repository's export's, and one picture goes through on the processors. ModelError
    names what does not match; a passing model is described."""
    detector = OnnxDetector(model_path, sidecar_path, device="cpu", threads=1)
    names = detector.labels
    if tuple(names) != NAMES[: len(names)]:
        raise ModelError(_mismatch(names, NAMES, "the model", "the repository's yard list"))
    try:
        import onnx  # noqa: PLC0415

        model = onnx.load(str(model_path), load_external_data=False)
    except Exception as exc:
        raise ModelError(f"the opset cannot be read: {exc}") from exc
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    if opset != ONNX_OPSET:
        raise ModelError(f"opset {opset}, not the {ONNX_OPSET} of the repository's export")
    width, height = EYE_SIZE
    try:
        detector.boxes(np.zeros((height, width, 3), np.uint8))
    except Exception as exc:
        raise ModelError(f"the model does not run a picture: {exc}") from exc
    spec = detector.spec
    return (
        f"{len(names)} yard classes, opset {opset}, conf {spec.conf_threshold}, "
        f"logit_offset {spec.logit_offset}, {len(spec.class_limits)} class limits, tag {spec.tag}"
    )


def _convolution() -> bytes:
    """A model of one 3x3 convolution of ones over ones: every value it gives is 9."""
    from onnx import TensorProto, helper, numpy_helper  # noqa: PLC0415 - the proof only

    image = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 8, 8])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 6, 6])
    ones = numpy_helper.from_array(np.ones((1, 1, 3, 3), np.float32), "w")
    node = helper.make_node("Conv", ["x", "w"], ["y"])
    graph = helper.make_graph([node], "proof", [image], [out], [ones])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", ONNX_OPSET)])
    model.ir_version = 8  # a newer onnx writes a version that an older runtime refuses
    return model.SerializeToString()


def prove_card(card_session: Callable[..., Any], *, gpu_mib: int) -> None:
    """One convolution on the card with no way back to the processor; CardError when it fails
    or comes out wrong. A session that opens proves nothing about the card's libraries."""
    session = card_session(_convolution(), gpu_mib=gpu_mib, threads=1, only_card=True)
    try:
        (out,) = session.run({"x": np.ones((1, 1, 8, 8), np.float32)})
    finally:
        session.close()
    if not np.allclose(out, 9.0):
        raise CardError(f"the card computes a convolution wrongly: {np.ravel(out)[:4]}")


def _proof(card: Callable[[], Card], card_session: Callable[..., Any], gpu_mib: int) -> str:
    """What the trial says about the card itself; nothing on a machine without one."""
    try:
        # Not on a full card: a process needs room on it just to start there.
        if card().free_mib < gpu_mib:
            return "; the card had no room to prove it"
    except CardError:
        return ""  # the detector's own reason says so
    try:
        prove_card(card_session, gpu_mib=gpu_mib)
    except Exception as exc:  # no code in the card's libraries for this card, above all
        return f"; the card is not proven: {_short(str(exc))}"
    return "; a convolution on the card came out right"


def trial_run(
    semantic: SemanticSettings,
    *,
    card: Callable[[], Card] | None = None,
    card_session: Callable[..., Any] | None = None,
    own_free: Callable[[], int | None] | None = None,
) -> str:
    """For the installer: a convolution on the card, then the model where it will run, on the
    card at once when it has room; says where that is and how long a picture takes. CardError
    when ``device`` is "gpu" without one."""
    card, card_session = card or read_card, card_session or CardSession
    proof = "" if semantic.device == "cpu" else _proof(card, card_session, semantic.gpu_mib)
    detector = open_detector(semantic, card=card, card_session=card_session, own_free=own_free)
    frame = np.zeros((EYE_SIZE[1], EYE_SIZE[0], 3), np.uint8)
    try:
        if semantic.device != "cpu":
            detector.take_card()  # a person waits: not the minute the service waits
        detector.boxes(frame)  # a first picture, so that the timed one is like any other
        detector.boxes(frame)
        where, took_s = detector.last
        where = "on the card" if where == "card" else detector.note or "on the processor"
    finally:
        detector.release()
    return f"The detector takes {took_s * 1000.0:.0f} ms a picture, {where}{proof}"


__all__ = [
    "LOOK_AGAIN_S",
    "MAX_DETECTIONS",
    "ONNX_OPSET",
    "SAME_MIB",
    "CardSession",
    "Detection",
    "ModelError",
    "OnnxDetector",
    "check_model",
    "load_onnxruntime",
    "open_detector",
    "prove_card",
    "range_for_box",
    "ranged",
    "trial_run",
]
