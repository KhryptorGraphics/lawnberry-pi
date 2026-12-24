"""The interpreter: either the yard YOLO26 model or the COCO SSDLite one.

Two heads are understood, and the model's own outputs decide which:

* the yard model exports the six raw YOLO26 ``one2one`` head tensors, which
  ``yard_perception.yolo26`` decodes (the same decoder the Thor uses);
* the COCO SSDLite model ends at ``TFLite_Detection_PostProcess``, whose four outputs are read
  directly.

A file cannot claim to be what its tensors are not, so there is no setting to get wrong: if the
six head tensors are there the yard path runs, otherwise the postprocess path does.

The class names are the model's own where the file carries them, else the labels file's; either
way they are used only if they can be this model's (``yard_perception.names``).

``tflite_runtime``, ``numpy`` and ``PIL`` exist only in the NPU root on the Alta, so they are
imported when a Detector is built, never at module import: the selection rules below are plain
Python and are tested anywhere.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from . import frames
from .stream import BOX_SCALE, MAX_DETECTIONS, WireDetection

POSTPROCESS = "TFLite_Detection_PostProcess"
# Its four outputs, by tensor name: boxes [1, N, 4], classes [1, N], scores [1, N], count [1].
OUTPUT_ROLES = {
    POSTPROCESS: "boxes",
    POSTPROCESS + ":1": "classes",
    POSTPROCESS + ":2": "scores",
    POSTPROCESS + ":3": "count",
}


class ModelError(RuntimeError):
    """The model file is not the kind of detector this service runs."""


@dataclass(frozen=True)
class Detection:
    class_id: int
    score: float
    box: tuple[float, float, float, float]  # ymin, xmin, ymax, xmax; fractions of the frame

    def wire(self) -> WireDetection:
        ymin, xmin, ymax, xmax = (round(side * BOX_SCALE) for side in self.box)
        return WireDetection(
            class_id=self.class_id,
            score_pct=max(0, min(100, round(self.score * 100))),
            box=(ymin, xmin, ymax, xmax),
        )


def output_roles(details: Sequence[dict[str, Any]]) -> dict[str, int]:
    """{role: tensor index} for the four postprocess outputs; ModelError when one is wrong."""
    roles: dict[str, int] = {}
    shapes: dict[str, list[int]] = {}
    for detail in details:
        role = OUTPUT_ROLES.get(detail["name"])
        if role is not None:
            roles[role] = int(detail["index"])
            shapes[role] = [int(n) for n in detail["shape"]]
    missing = [role for role in OUTPUT_ROLES.values() if role not in roles]
    if missing:
        raise ModelError(f"the model has no {', '.join(missing)} output from {POSTPROCESS}")
    boxes = shapes["boxes"]
    if len(boxes) != 3 or boxes[0] != 1 or boxes[2] != 4:
        raise ModelError(f"the boxes output is {boxes}, not [1, N, 4]")
    for role in ("classes", "scores"):
        if shapes[role] != boxes[:2]:
            raise ModelError(f"the {role} output is {shapes[role]}, not {boxes[:2]}")
    if shapes["count"] != [1]:
        raise ModelError(f"the count output is {shapes['count']}, not [1]")
    return roles


def _check_input_dtype(dtype: str, *, yard: bool) -> None:
    """Refuse an input dtype this head cannot be fed with."""
    allowed = ("float32", "uint8") if yard else ("uint8",)
    if dtype not in allowed:
        raise ModelError(f"the input is {dtype}, not {' or '.join(allowed)} for this head")


def _yard_roles(details: Sequence[dict[str, Any]], input_size: int) -> dict[str, int] | None:
    """The six YOLO26 head roles, or ``None`` when this model is not the yard model.

    ``None`` also covers a host without ``yard_perception`` on its path (an older rootfs): the
    COCO model still runs there, and only the yard model needs the new package.
    """
    try:
        from yard_perception.yolo26 import ModelError as YardModelError  # noqa: PLC0415
        from yard_perception.yolo26 import group_outputs  # noqa: PLC0415
    except ImportError:
        return None
    try:
        return group_outputs(details, input_size=input_size)
    except YardModelError:
        return None


def _name_rules():
    """``yard_perception.names``, or None on a host without it (an older rootfs)."""
    try:
        from yard_perception import names  # noqa: PLC0415
    except ImportError:
        return None
    return names


def class_list(labels: Sequence[str]) -> str | None:
    """``"yard"`` or ``"coco"``: the known list the class ids index; None for another or none."""
    rules = _name_rules()
    return None if rules is None else rules.which_list(labels)


def select(
    boxes: Sequence[Sequence[float]],
    classes: Sequence[float],
    scores: Sequence[float],
    count: float,
    *,
    min_score: float,
    limit: int = MAX_DETECTIONS,
) -> list[Detection]:
    """The detections worth sending: score at least min_score, best first, at most limit.

    Boxes are clamped to the frame. A row with a non-finite value, a class outside 0..255 or a
    box of no area is dropped rather than sent.
    """
    try:
        valid = int(count)
    except (TypeError, ValueError, OverflowError):
        valid = 0
    valid = max(0, min(valid, len(boxes), len(classes), len(scores)))
    found: list[Detection] = []
    for i in range(valid):
        score = float(scores[i])
        label = float(classes[i])
        if not (math.isfinite(score) and score >= min_score):
            continue
        if not (math.isfinite(label) and label.is_integer() and 0 <= label <= 255):
            continue
        sides = [float(side) for side in boxes[i]]
        if len(sides) != 4 or not all(math.isfinite(side) for side in sides):
            continue
        ymin, xmin, ymax, xmax = (min(1.0, max(0.0, side)) for side in sides)
        if ymax <= ymin or xmax <= xmin:
            continue
        found.append(Detection(int(label), score, (ymin, xmin, ymax, xmax)))
    found.sort(key=lambda det: det.score, reverse=True)
    return found[:limit]


def read_labels(path: str) -> list[str]:
    """One label per line; the line number is the class id (unused ids read "n/a")."""
    with open(path, encoding="utf-8") as handle:
        return [line.strip() for line in handle]


class Detector:
    """The model loaded once, on the NPU through Teflon or on the CPU.

    Building it with the Teflon delegate compiles the graph for the NPU: about a minute on the
    Alta (63.9 s measured on 2026-12-07), so the service reports ready only afterwards.
    """

    def __init__(
        self, model: str, *, labels: str, delegate: str, teflon_library: str, cpu_threads: int
    ):
        import tflite_runtime.interpreter as tflite  # noqa: PLC0415 - only in the NPU root

        # Read before the compile: without names in the model, a missing labels file is fatal.
        rules = _name_rules()
        names = None if rules is None else rules.embedded_names(model)
        if names is None:
            names = read_labels(labels)
        delegates = [tflite.load_delegate(teflon_library)] if delegate == "teflon" else None
        started = time.monotonic()
        interpreter = tflite.Interpreter(
            model_path=model, experimental_delegates=delegates, num_threads=cpu_threads
        )
        interpreter.allocate_tensors()
        self.load_s = time.monotonic() - started
        inputs = interpreter.get_input_details()
        if len(inputs) != 1:
            raise ModelError(f"the model has {len(inputs)} inputs, not one image")
        shape = [int(n) for n in inputs[0]["shape"]]
        if len(shape) != 4 or shape[0] != 1 or shape[3] != 3:
            raise ModelError(f"the input is {shape}, not [1, H, W, 3]")
        self.delegate = delegate
        self.npu = delegate == "teflon"
        self.height, self.width = shape[1], shape[2]
        self._input = int(inputs[0]["index"])
        details = interpreter.get_output_details()
        self._yard_roles = _yard_roles(details, self.width)
        # The COCO SSDLite model is uint8-quantised and the yard YOLO26 export is float32
        # (`int8=False`), so the accepted input dtype follows the head. Checked here rather
        # than at the top because the head is what decides.
        self._input_dtype = str(getattr(inputs[0]["dtype"], "__name__", str(inputs[0]["dtype"])))
        _check_input_dtype(self._input_dtype, yard=self._yard_roles is not None)
        if self._yard_roles is not None and self.height != self.width:
            # The head's strides are read from the square network input; a rectangular one
            # would place every box at the wrong scale, so it is refused rather than served.
            raise ModelError(f"the yard model's input is {self.height}x{self.width}, not square")
        self._roles = {} if self._yard_roles is not None else output_roles(details)
        # The class count a YOLO26 head says in its shape; the SSD postprocess says none.
        classes = None
        if self._yard_roles is not None:
            classes = next(
                int(d["shape"][-1]) for d in details if d["index"] == self._yard_roles["cls8"]
            )
        self.names, self.names_problem = (
            (names, None) if rules is None else rules.fitting_names(names, classes)
        )
        self._interpreter = interpreter

    def infer(self, jpeg: bytes, *, min_score: float) -> tuple[list[Detection], float]:
        """Detections in one JPEG frame and the inference time in milliseconds.

        An undecodable frame raises OSError or ValueError (PIL's own errors).
        """
        return self.infer_image(frames.decode(jpeg), min_score=min_score)

    def infer_image(self, rgb: Any, *, min_score: float) -> tuple[list[Detection], float]:
        """Detections in one decoded RGB frame (``alta_npu.frames.decode``) and the time."""
        import numpy as np  # noqa: PLC0415 - only in the NPU root

        image = frames.pixels(rgb, self.width, self.height)
        tensor = (
            image.astype(np.float32)[np.newaxis] / 255.0
            if self._input_dtype == "float32"
            else image[np.newaxis]
        )
        self._interpreter.set_tensor(self._input, tensor)
        started = time.monotonic()
        self._interpreter.invoke()
        infer_ms = (time.monotonic() - started) * 1000.0

        if self._yard_roles is not None:
            return self._yard(min_score), infer_ms

        def tensor(role: str):
            return self._interpreter.get_tensor(self._roles[role])

        found = select(
            tensor("boxes")[0].tolist(),
            tensor("classes")[0].tolist(),
            tensor("scores")[0].tolist(),
            float(tensor("count")[0]),
            min_score=min_score,
        )
        return found, infer_ms

    def _yard(self, min_score: float) -> list[Detection]:
        """The yard model's detections, decoded by the shared ``yard_perception`` decoder.

        The frame is squashed into the square input, so a fraction of the input is the same
        fraction of the frame and there is no letterbox to undo. The decoder's box is
        ``x1, y1, x2, y2``; this service's is ``ymin, xmin, ymax, xmax``.
        """
        from yard_perception.yolo26 import decode  # noqa: PLC0415

        outputs = {
            role: self._interpreter.get_tensor(index) for role, index in self._yard_roles.items()
        }
        detections = decode(outputs, conf=min_score, input_size=self.width, max_det=MAX_DETECTIONS)
        return [
            Detection(
                class_id=det.class_id,
                score=det.score,
                box=(det.box[1], det.box[0], det.box[3], det.box[2]),
            )
            for det in detections
        ]
