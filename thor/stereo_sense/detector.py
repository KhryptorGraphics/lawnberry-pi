"""The Thor's own semantic detector: a yard YOLO26 model, ranged by the same frame's depth.

Why a second detector at all: the Pi's Hailo sees the same left eye, but only its boxes cross
the Thor link. Here the box and the metric depth come from the SAME frame, so a detection gets
a range from the depth grid instead of from an assumed flat ground - which is the whole point
of the third layer.

The model file's suffix says how it runs:

* ``.onnx``: the export every training run writes (``weights/best.onnx``), on ONNX Runtime and
  the CPU. Its sidecar (``<model>.json``, ``yard_perception.sidecar``) gives the names, the
  confidence limits and the ``logit_offset``; the boxes come back through the letterbox.
* ``.tflite``: the six head tensors of a TFLite export, decoded by ``yard_perception.yolo26``
  as on the Alta, on the first of ``ai_edge_litert``, ``tflite_runtime`` or
  ``tensorflow.lite`` that imports.

A missing runtime or a broken model is a ModelError: the service says why and keeps the
geometric obstacles, which are the core of this layer.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from yard_perception.classes import NAMES
from yard_perception.names import embedded_names, fitting_names, onnx_names
from yard_perception.sidecar import load_sidecar
from yard_perception.yolo26 import Detection, ModelError, decode, decode_end2end, group_outputs

from .config import EYE_SIZE

logger = logging.getLogger(__name__)

#: A result carries at most this many semantic detections (the Pi's schema has no limit of its
#: own, but a 5 Hz JSON body must stay small: the relay refuses anything over 64 KiB).
MAX_DETECTIONS = 16
#: The ONNX opset of the repository's export (``workshop/export_detector.py``).
ONNX_OPSET = 17
#: The grey a letterbox is padded with, in training and on the Pi.
LETTERBOX_FILL = 114

#: A point of the raw picture (fractions of it) in the rectified one the depth grid is of.
ToRectified = Callable[[float, float], tuple[float, float]]


def load_interpreter_class() -> type:
    """The first TFLite interpreter that imports; ModelError naming every one that did not."""
    errors: list[str] = []
    try:
        from ai_edge_litert.interpreter import Interpreter  # noqa: PLC0415

        return Interpreter
    except ImportError as exc:
        errors.append(f"ai_edge_litert: {exc}")
    try:
        from tflite_runtime.interpreter import Interpreter  # noqa: PLC0415

        return Interpreter
    except ImportError as exc:
        errors.append(f"tflite_runtime: {exc}")
    try:
        from tensorflow.lite import Interpreter  # noqa: PLC0415

        return Interpreter
    except ImportError as exc:
        errors.append(f"tensorflow.lite: {exc}")
    raise ModelError("no TFLite runtime: " + "; ".join(errors))


def load_onnxruntime() -> Any:
    try:
        import onnxruntime  # noqa: PLC0415
    except ImportError as exc:
        raise ModelError(f"no ONNX runtime: {exc}") from exc
    return onnxruntime


def read_labels(path: str | Path) -> list[str]:
    """One label per line; the line number is the class id."""
    with Path(path).open(encoding="utf-8") as handle:
        return [line.strip() for line in handle]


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
    import numpy as np  # noqa: PLC0415 - numpy is imported by depth.py anyway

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


class Detector:
    """A TFLite model loaded once; ``boxes`` finds what a frame holds."""

    def __init__(
        self,
        model_path: str | Path,
        labels_path: str | Path,
        *,
        min_score: float,
        threads: int | None = None,
    ) -> None:
        self.min_score = float(min_score)
        names = embedded_names(model_path)
        if names is None:
            names = read_labels(labels_path)
        interpreter_class = load_interpreter_class()
        started = time.monotonic()
        self._interpreter = interpreter_class(model_path=str(model_path), num_threads=threads)
        self._interpreter.allocate_tensors()
        self.load_s = time.monotonic() - started
        inputs = self._interpreter.get_input_details()
        if len(inputs) != 1:
            raise ModelError(f"the model has {len(inputs)} inputs, not one image")
        shape = [int(n) for n in inputs[0]["shape"]]
        if len(shape) != 4 or shape[0] != 1 or shape[3] != 3:
            raise ModelError(f"the input is {shape}, not [1, H, W, 3]")
        self.height, self.width = shape[1], shape[2]
        if self.height != self.width:
            # The head's strides are read from the square network input; a rectangular one
            # would place every box at the wrong scale.
            raise ModelError(f"the input is {self.height}x{self.width}, not square")
        self._input_dtype = str(getattr(inputs[0]["dtype"], "__name__", str(inputs[0]["dtype"])))
        if self._input_dtype not in ("float32", "uint8"):
            raise ModelError(f"the input is {self._input_dtype}, not float32 or uint8")
        self._input = int(inputs[0]["index"])
        details = self._interpreter.get_output_details()
        self._roles = group_outputs(details, input_size=self.width)
        classes = next(int(d["shape"][-1]) for d in details if d["index"] == self._roles["cls8"])
        # Only names that are this model's; an id without one is reported as "class <id>".
        self.labels, self.names_problem = fitting_names(names, classes)
        if self.names_problem:
            logger.warning("Thor detections carry class ids only: %s", self.names_problem)

    def label(self, class_id: int) -> str:
        return _label(self.labels, class_id)

    def boxes(self, image_bgr: Any) -> list[Detection]:
        """What the frame holds, best first, as fractions of the frame."""
        import numpy as np  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415

        rgb = Image.fromarray(image_bgr[:, :, ::-1]).resize(
            (self.width, self.height), Image.BILINEAR
        )
        image = np.asarray(rgb, dtype=np.uint8)
        tensor = (
            image.astype(np.float32)[np.newaxis] / 255.0
            if self._input_dtype == "float32"
            else image[np.newaxis]
        )
        self._interpreter.set_tensor(self._input, tensor)
        self._interpreter.invoke()

        outputs = {role: self._interpreter.get_tensor(index) for role, index in self._roles.items()}
        # The frame is squashed into the square input, so a fraction of the input is the same
        # fraction of the frame: no letterbox to undo.
        return decode(outputs, conf=self.min_score, input_size=self.width, max_det=MAX_DETECTIONS)

    def detect(
        self, image_bgr: Any, grid_mm: Any, to_rectified: ToRectified | None = None
    ) -> list[dict[str, Any]]:
        """Semantic detections with a depth-grid range each, best first."""
        return ranged(self.boxes(image_bgr), self.label, grid_mm, to_rectified)


def _letterbox(image_bgr: Any, size: int) -> Any:
    """``image_bgr`` as a ``(1, 3, size, size)`` RGB tensor in 0..1, padded as in training."""
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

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


class OnnxDetector:
    """A yard ONNX export and its sidecar, loaded once; ``boxes`` finds what a frame holds."""

    def __init__(
        self,
        model_path: str | Path,
        sidecar_path: str | Path | None = None,
        *,
        threads: int = 4,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise ModelError(f"{model_path} does not exist")
        try:
            self.spec = load_sidecar(sidecar_path or model_path.with_suffix(".json"), model_path)
        except (OSError, ValueError) as exc:
            raise ModelError(str(exc)) from exc
        ort = load_onnxruntime()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        # Idle threads that spin would take the depth's cores between pictures.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        started = time.monotonic()
        try:
            self._session = ort.InferenceSession(
                str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # ONNX Runtime has its own types for a file it cannot run
            raise ModelError(f"{model_path.name} cannot be loaded: {exc}") from exc
        self.load_s = time.monotonic() - started
        size = self.spec.input_size
        inputs, outputs = self._session.get_inputs(), self._session.get_outputs()
        if [(i.type, list(i.shape)) for i in inputs] != [("tensor(float)", [1, 3, size, size])]:
            raise ModelError(
                f"{model_path.name}: its input is not one [1, 3, {size}, {size}] float"
            )
        if len(outputs) != 1 or list(outputs[0].shape)[2:] != [6]:
            raise ModelError(f"{model_path.name}: not an end-to-end export with one (1, N, 6) out")
        self._input = inputs[0].name
        self.labels = list(self.spec.class_names)
        own = onnx_names(self._session.get_modelmeta().custom_metadata_map)
        if own is not None and own != self.labels:
            raise ModelError(_mismatch(own, self.labels, model_path.name, "its sidecar"))
        import numpy as np  # noqa: PLC0415

        self._limits = np.array(
            [self.spec.class_limits.get(n, self.spec.conf_threshold) for n in self.labels],
            dtype=np.float32,
        )

    def label(self, class_id: int) -> str:
        return _label(self.labels, class_id)

    def boxes(self, image_bgr: Any) -> list[Detection]:
        """What the frame holds, best first, as fractions of the frame: every box passed the
        limit of its class after the sidecar's ``logit_offset``."""
        import numpy as np  # noqa: PLC0415

        size = self.spec.input_size
        rows = self._session.run(None, {self._input: _letterbox(image_bgr, size)})[0][0]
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


def open_detector(
    model_path: str | Path,
    *,
    labels_path: str | Path,
    sidecar_path: str | Path | None,
    min_score: float,
    threads: int,
) -> Detector | OnnxDetector:
    """The detector of ``model_path``, by its suffix."""
    suffix = Path(model_path).suffix.lower()
    if suffix == ".onnx":
        return OnnxDetector(model_path, sidecar_path, threads=threads)
    if suffix == ".tflite":
        return Detector(model_path, labels_path, min_score=min_score, threads=threads)
    raise ModelError(f"{Path(model_path).name} is neither an .onnx nor a .tflite model")


def check_model(model_path: str | Path, sidecar_path: str | Path) -> str:
    """What the installer asks of an ONNX model before it copies it: the sidecar is this
    file's, the classes are the repository's yard list (an older, shorter one too), the opset
    is the repository's export's, and one picture goes through. ModelError names what does
    not match; a passing model is described."""
    detector = OnnxDetector(model_path, sidecar_path, threads=1)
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
    import numpy as np  # noqa: PLC0415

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


__all__ = [
    "MAX_DETECTIONS",
    "ONNX_OPSET",
    "Detection",
    "Detector",
    "ModelError",
    "OnnxDetector",
    "check_model",
    "load_interpreter_class",
    "load_onnxruntime",
    "open_detector",
    "range_for_box",
    "ranged",
    "read_labels",
]
