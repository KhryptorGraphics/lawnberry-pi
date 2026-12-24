"""The cut-line segmenter on the Alta's NPU: the frame in, a class and a confidence per cell out.

The model is the uint8 TFLite graph ``workshop/export_cutline.py`` writes, with its sidecar beside
it (the same name with ``.json``, schema ``lawnberry-cutline/1``) naming the output channels.
Only the three classes the wire carries are accepted, in any channel order: ``cut``, ``uncut``
and ``not_grass`` (``alta_npu/cutline_stream.py``). A model whose tensors or sidecar do not fit is
refused when it loads, with the reason, and the detector keeps running without it.

Per cell the class is the most probable channel and the confidence level counts how many of
``CONFIDENCE_EDGES`` its probability reaches, 0 to 3. The output is quantized per tensor (Mesa
25.0.7 runs nothing else), so the probabilities come from logits that share one scale. A signed
(int8) graph is refused: that Mesa runs it on the NPU and returns wrong classes with no error.

``tflite_runtime`` and ``numpy`` exist only in the NPU root on the Alta, so they are imported in
the functions: the checks and the arithmetic here are tested anywhere numpy is.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from . import frames
from .cutline_stream import CUT, MAX_CELLS, MAX_SIDE, NOT_GRASS, UNCUT

SIDECAR_SCHEMA = "lawnberry-cutline/1"
CODES = {"cut": CUT, "uncut": UNCUT, "not_grass": NOT_GRASS}
# A cell's top class probability at or above each edge raises its confidence level by one.
CONFIDENCE_EDGES = (0.6, 0.75, 0.9)


class CutlineError(RuntimeError):
    """The model or its sidecar is not a cut-line segmenter this service runs."""


@dataclass(frozen=True)
class Sidecar:
    tag: str
    trained: bool
    class_names: tuple[str, ...]
    codes: tuple[int, ...]  # the wire code of each output channel, in channel order


def sidecar_path(model: str) -> str:
    return os.path.splitext(model)[0] + ".json"


def parse_sidecar(data: Any, where: str = "the sidecar") -> Sidecar:
    if not isinstance(data, dict):
        raise CutlineError(f"{where} is not a JSON object")
    if data.get("schema") != SIDECAR_SCHEMA:
        raise CutlineError(f"{where}: schema {data.get('schema')!r}, not {SIDECAR_SCHEMA!r}")
    names = data.get("class_names")
    if not isinstance(names, list) or sorted(map(str, names)) != sorted(CODES):
        raise CutlineError(
            f"{where}: class_names {names!r} must name cut, uncut and not_grass once each"
        )
    trained = data.get("trained")
    if not isinstance(trained, bool):
        raise CutlineError(f"{where}: trained must be true or false")
    tag = data.get("tag")
    return Sidecar(
        tag=tag if isinstance(tag, str) and tag else "untagged",
        trained=trained,
        class_names=tuple(names),
        codes=tuple(CODES[name] for name in names),
    )


def read_sidecar(path: str) -> Sidecar:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        raise CutlineError(f"{path} does not exist") from None
    except (OSError, ValueError) as exc:
        raise CutlineError(f"{path} cannot be read: {exc}") from None
    return parse_sidecar(data, path)


def model_id(sha256_hex: str) -> int:
    """The first four bytes of the model file's SHA-256: what the datagram names it by."""
    return int(sha256_hex[:8], 16)


def _dtype_name(dtype: Any) -> str:
    return str(getattr(dtype, "__name__", dtype))


def quantize(pixels, scale: float, zero_point: int):
    """The interpreter's input for uint8 pixels: ``round(pixel / 255 / scale) + zero_point``.

    The exporter calibrates the input to scale 1/255 and zero point 0, where this is the pixels
    themselves; other calibrations take the arithmetic path.
    """
    import numpy as np  # noqa: PLC0415 - only in the NPU root

    if zero_point == 0 and abs(scale * 255.0 - 1.0) < 1e-6:
        return pixels
    q = np.round(pixels.astype(np.float32) / (255.0 * scale)) + zero_point
    return np.clip(q, 0, 255).astype(np.uint8)


def classify(raw, scale: float, zero_point: int, codes: Sequence[int]):
    """Per cell of an ``h x w x C`` output: ``(wire code, confidence level)``, ``h x w`` uint8."""
    import numpy as np  # noqa: PLC0415 - only in the NPU root

    logits = (raw.astype(np.float32) - zero_point) * scale
    logits -= logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)
    code = np.asarray(codes, dtype=np.uint8)[probs.argmax(axis=-1)]
    edges = np.asarray(CONFIDENCE_EDGES, dtype=np.float32)
    level = np.searchsorted(edges, probs.max(axis=-1), side="right").astype(np.uint8)
    return code, level


@dataclass(frozen=True)
class Segmentation:
    codes: Any  # rows x cols uint8 wire codes
    levels: Any  # rows x cols uint8 confidence levels

    @property
    def rows(self) -> int:
        return int(self.codes.shape[0])

    @property
    def cols(self) -> int:
        return int(self.codes.shape[1])

    def shares(self) -> dict[str, float]:
        """The share of the grid's cells in each class."""
        total = int(self.codes.size)
        return {
            name: round(int((self.codes == code).sum()) / total, 3) for name, code in CODES.items()
        }

    def text_rows(self) -> list[str]:
        """One character per cell, for a person reading ``--once``: c cut, u uncut, n not grass."""
        letters = {CUT: "c", UNCUT: "u", NOT_GRASS: "n"}
        return ["".join(letters[int(code)] for code in row) for row in self.codes]


class CutlineModel:
    """The segmenter loaded once, on the NPU through Teflon or on the CPU."""

    def __init__(
        self,
        model: str,
        *,
        delegate: str,
        teflon_library: str,
        cpu_threads: int,
        sidecar: str | None = None,
    ):
        import tflite_runtime.interpreter as tflite  # noqa: PLC0415 - only in the NPU root

        meta = read_sidecar(sidecar or sidecar_path(model))
        delegates = [tflite.load_delegate(teflon_library)] if delegate == "teflon" else None
        started = time.monotonic()
        interpreter = tflite.Interpreter(
            model_path=model, experimental_delegates=delegates, num_threads=cpu_threads
        )
        interpreter.allocate_tensors()
        self._setup(interpreter, meta, npu=delegate == "teflon", load_s=time.monotonic() - started)

    @classmethod
    def from_interpreter(
        cls, interpreter: Any, meta: Sidecar, *, npu: bool = False, load_s: float = 0.0
    ) -> CutlineModel:
        """A segmenter around an interpreter that is already allocated (the tests' fakes)."""
        model = cls.__new__(cls)
        model._setup(interpreter, meta, npu=npu, load_s=load_s)
        return model

    def _setup(self, interpreter: Any, meta: Sidecar, *, npu: bool, load_s: float) -> None:
        inputs = interpreter.get_input_details()
        outputs = interpreter.get_output_details()
        if len(inputs) != 1:
            raise CutlineError(f"the model has {len(inputs)} inputs, not one image")
        if len(outputs) != 1:
            raise CutlineError(f"the model has {len(outputs)} outputs, not one class grid")
        shape = [int(n) for n in inputs[0]["shape"]]
        if len(shape) != 4 or shape[0] != 1 or shape[3] != 3:
            raise CutlineError(f"the input is {shape}, not [1, H, W, 3]")
        grid = [int(n) for n in outputs[0]["shape"]]
        classes = len(meta.class_names)
        if len(grid) != 4 or grid[0] != 1 or grid[3] != classes:
            raise CutlineError(f"the output is {grid}, not [1, rows, cols, {classes}]")
        rows, cols = grid[1], grid[2]
        if not (1 <= rows <= MAX_SIDE and 1 <= cols <= MAX_SIDE and rows * cols <= MAX_CELLS):
            raise CutlineError(f"a {rows} x {cols} grid does not fit one LBCL datagram")
        for what, detail in (("input", inputs[0]), ("output", outputs[0])):
            dtype = _dtype_name(detail["dtype"])
            if dtype == "int8":
                raise CutlineError(
                    f"the {what} is int8: the NPU computes signed graphs wrongly; export it again"
                )
            if dtype != "uint8":
                raise CutlineError(f"the {what} is {dtype}, not uint8")
        in_scale, in_zero = inputs[0]["quantization"]
        out_scale, out_zero = outputs[0]["quantization"]
        if not in_scale or not out_scale:
            raise CutlineError("the input or the output carries no quantization")
        self.meta = meta
        self.npu = npu
        self.load_s = load_s
        self.height, self.width = shape[1], shape[2]
        self.rows, self.cols = rows, cols
        self._input = int(inputs[0]["index"])
        self._output = int(outputs[0]["index"])
        self._in_quant = (float(in_scale), int(in_zero))
        self._out_quant = (float(out_scale), int(out_zero))
        self._interpreter = interpreter

    def infer(self, image: Any) -> tuple[Segmentation, float]:
        """The segmentation of one decoded frame and the inference time in milliseconds."""
        import numpy as np  # noqa: PLC0415 - only in the NPU root

        x = quantize(frames.pixels(image, self.width, self.height), *self._in_quant)
        self._interpreter.set_tensor(self._input, x[np.newaxis])
        started = time.monotonic()
        self._interpreter.invoke()
        infer_ms = (time.monotonic() - started) * 1000.0
        raw = self._interpreter.get_tensor(self._output)[0]
        codes, levels = classify(raw, *self._out_quant, self.meta.codes)
        return Segmentation(codes, levels), infer_ms


__all__ = [
    "CODES",
    "CONFIDENCE_EDGES",
    "SIDECAR_SCHEMA",
    "CutlineError",
    "CutlineModel",
    "Segmentation",
    "Sidecar",
    "classify",
    "model_id",
    "parse_sidecar",
    "quantize",
    "read_sidecar",
    "sidecar_path",
]
