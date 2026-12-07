"""The interpreter: an SSD detector whose last op is TFLite_Detection_PostProcess.

``tflite_runtime``, ``numpy`` and ``PIL`` exist only in the NPU root on the Alta, so they are
imported when a Detector is built, never at module import: the selection rules below are plain
Python and are tested anywhere.
"""

from __future__ import annotations

import io
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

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

    def __init__(self, model: str, *, delegate: str, teflon_library: str, cpu_threads: int):
        import tflite_runtime.interpreter as tflite  # noqa: PLC0415 - only in the NPU root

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
        if getattr(inputs[0]["dtype"], "__name__", str(inputs[0]["dtype"])) != "uint8":
            raise ModelError(f"the input is {inputs[0]['dtype']}, not uint8 (a quantised model)")
        self.delegate = delegate
        self.npu = delegate == "teflon"
        self.height, self.width = shape[1], shape[2]
        self._input = int(inputs[0]["index"])
        self._roles = output_roles(interpreter.get_output_details())
        self._interpreter = interpreter

    def infer(self, jpeg: bytes, *, min_score: float) -> tuple[list[Detection], float]:
        """Detections in one JPEG frame and the inference time in milliseconds.

        An undecodable frame raises OSError or ValueError (PIL's own errors).
        """
        import numpy as np  # noqa: PLC0415 - only in the NPU root
        from PIL import Image  # noqa: PLC0415

        with Image.open(io.BytesIO(jpeg)) as image:
            rgb = image.convert("RGB")
        if rgb.size != (self.width, self.height):
            rgb = rgb.resize((self.width, self.height), Image.BILINEAR)
        self._interpreter.set_tensor(self._input, np.asarray(rgb, dtype=np.uint8)[np.newaxis])
        started = time.monotonic()
        self._interpreter.invoke()
        infer_ms = (time.monotonic() - started) * 1000.0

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
