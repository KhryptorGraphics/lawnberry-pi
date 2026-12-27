"""YOLO26 detector support for Hailo HEFs compiled with model zoo v2.19.1.

A YOLO26 HEF (``hailomz compile yolo26s``) ends at the six ``one2one`` head
convolutions, so the device returns raw per-level tensors:

* three box tensors ``(H, W, 4)``: distances ``l, t, r, b`` from the cell centre,
  in grid units;
* three class tensors ``(H, W, nc)``: class logits.

There is no on-chip NMS; YOLO26's one-to-one head is NMS-free, so decoding is a
sigmoid, a top-k and a threshold (zoo ``_yolo6_decode`` + ``yolo26_filter``).

Each HEF ships with a JSON sidecar (``<hef stem>.json`` next to the resolved HEF)
holding class names and confidence limits: one for every class (``conf_threshold``) and, if
wanted, its own for single classes (``class_conf_thresholds``). A box that is returned has
passed the limit of its class; see :func:`load_detector_spec`.

The mower's eye is twice as sharp as the model's input. With ``middle_look`` in the sidecar the
model looks at every picture a second time, at the middle without shrinking it (:func:`looks`),
and both are joined (:func:`decode_looks`).

numpy only; ``cv2`` is imported lazily inside :func:`letterbox`, for a picture to shrink.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

SPEC_SCHEMA = "lawnberry-detector/1"
# A sidecar with a ``logit_offset``. The decoders from before that key ignore it and know only /1:
# they refuse this file instead of running the model without its correction.
SPEC_SCHEMA_OFFSET = "lawnberry-detector/2"
# A sidecar with ``class_conf_thresholds``; it may have a ``logit_offset`` too. A decoder that
# does not know them reads /1 and /2 only and refuses it, instead of running every class at the
# single limit.
SPEC_SCHEMA_CLASS_CONF = "lawnberry-detector/3"
# A sidecar with ``middle_look``; it may have the other two as well. A decoder that does not know it
# would run the model on the shrunk picture only, and see less than was tested.
SPEC_SCHEMA_MIDDLE_LOOK = "lawnberry-detector/4"
_SCHEMAS = (SPEC_SCHEMA, SPEC_SCHEMA_OFFSET, SPEC_SCHEMA_CLASS_CONF, SPEC_SCHEMA_MIDDLE_LOOK)
LETTERBOX_FILL = 114
MAX_LOGIT_OFFSET = 3.0
# Two boxes of both looks are one thing when they overlap by this much inside the middle: 97 of 100
# pairs of boxes of one thing do, and 2 of 1,000 pairs of different things of one class.
SAME_THING = 0.5
# A box that ends this near a side of the middle (a share of its width) is cut off by it.
AT_THE_SIDE = 0.03


@dataclass(frozen=True)
class DetectorSpec:
    arch: str
    input_size: int
    class_names: tuple[str, ...]
    conf_threshold: float
    max_det: int
    tag: str
    # Added to every class logit before the sigmoid. Quantization lowers a HEF's confidences as a
    # whole while it still ranks the boxes almost like the float model; measured against that model
    # (``eval_detector.py --baseline``) and put back here, ``conf_threshold`` and every threshold
    # downstream (uplink, planner) keep their meaning.
    logit_offset: float = 0.0
    # Confidence limits of single classes, by name; every other class has ``conf_threshold``.
    class_conf_thresholds: Mapping[str, float] = field(default_factory=dict)
    # Look a second time, at the middle of the picture without shrinking it. Costs a second run of
    # the model for every picture.
    middle_look: bool = False

    @functools.cached_property
    def conf_limits(self) -> np.ndarray:
        """The limit of every class, by class id (float32, as the scores it is compared with)."""
        return np.array(
            [self.class_conf_thresholds.get(n, self.conf_threshold) for n in self.class_names],
            dtype=np.float32,
        )


@dataclass(frozen=True)
class Letterbox:
    """How a picture, or a part of one that begins at ``left`` and ``top``, lies in the input."""

    scale: float
    pad_x: float
    pad_y: float
    src_w: int
    src_h: int
    left: int = 0
    top: int = 0


def spec_path_for(hef_path: str | Path) -> Path:
    """Sidecar path: next to the symlink *target*, so swapping the link swaps the spec."""
    return Path(hef_path).resolve().with_suffix(".json")


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def check_class_conf(limits: Any, class_names: Sequence[str]) -> dict[str, float]:
    """``class_conf_thresholds`` as it may stand in a sidecar of ``class_names``; ``ValueError``
    for anything else, a class the model does not have above all."""
    if not isinstance(limits, Mapping):
        raise ValueError("class_conf_thresholds must be an object of class name to limit")
    unknown = sorted(set(limits) - set(class_names))
    if unknown:
        raise ValueError(
            f"class_conf_thresholds names classes the model does not have: {', '.join(unknown)}"
        )
    for name, value in limits.items():
        if isinstance(value, bool) or not isinstance(value, int | float) or not 0.0 < value < 1.0:
            raise ValueError(f"class_conf_thresholds[{name!r}] must be in (0, 1)")
    return {name: float(value) for name, value in limits.items()}


def load_detector_spec(hef_path: str | Path) -> DetectorSpec:
    """Load the sidecar spec of ``hef_path``; ``tag`` defaults to the HEF stem."""
    return load_spec_file(spec_path_for(hef_path))


def load_spec_file(spec_path: str | Path) -> DetectorSpec:
    path = Path(spec_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"detector spec not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: spec must be a JSON object")
    schema = raw.get("schema")
    if schema not in _SCHEMAS:
        raise ValueError(f"{path}: schema {schema!r} is none of {', '.join(_SCHEMAS)}")
    if raw.get("arch") != "yolo26":
        raise ValueError(f"{path}: unsupported arch {raw.get('arch')!r}")
    input_size = raw.get("input_size")
    if not _positive_int(input_size):
        raise ValueError(f"{path}: input_size must be a positive int")
    names = raw.get("class_names")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise ValueError(f"{path}: class_names must be a non-empty list of str")
    conf = raw.get("conf_threshold", 0.25)
    if isinstance(conf, bool) or not isinstance(conf, int | float) or not 0.0 < conf < 1.0:
        raise ValueError(f"{path}: conf_threshold must be in (0, 1)")
    max_det = raw.get("max_det", 100)
    if not _positive_int(max_det):
        raise ValueError(f"{path}: max_det must be a positive int")
    offset = raw.get("logit_offset", None if schema == SPEC_SCHEMA_OFFSET else 0.0)
    if (
        isinstance(offset, bool)
        or not isinstance(offset, int | float)
        or not -MAX_LOGIT_OFFSET <= offset <= MAX_LOGIT_OFFSET
    ):
        raise ValueError(f"{path}: logit_offset must be within +-{MAX_LOGIT_OFFSET}")
    if offset and schema == SPEC_SCHEMA:
        raise ValueError(
            f"{path}: a logit_offset needs schema {SPEC_SCHEMA_OFFSET!r}: under {schema!r} an "
            "older decoder would leave it out without a word"
        )
    limits = raw.get("class_conf_thresholds", {})
    if "class_conf_thresholds" in raw and schema in (SPEC_SCHEMA, SPEC_SCHEMA_OFFSET):
        raise ValueError(
            f"{path}: class_conf_thresholds needs schema {SPEC_SCHEMA_CLASS_CONF!r}: under "
            f"{schema!r} an older decoder would leave them out without a word"
        )
    try:
        limits = check_class_conf(limits, names)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None
    middle_look = raw.get("middle_look", False)
    if not isinstance(middle_look, bool):
        raise ValueError(f"{path}: middle_look must be true or false")
    if "middle_look" in raw and schema != SPEC_SCHEMA_MIDDLE_LOOK:
        raise ValueError(
            f"{path}: middle_look needs schema {SPEC_SCHEMA_MIDDLE_LOOK!r}: under {schema!r} an "
            "older decoder would leave the second look out without a word"
        )
    tag = raw.get("tag") or path.stem
    return DetectorSpec(
        arch="yolo26",
        input_size=input_size,
        class_names=tuple(names),
        conf_threshold=float(conf),
        max_det=max_det,
        tag=str(tag),
        logit_offset=float(offset),
        class_conf_thresholds=limits,
        middle_look=middle_look,
    )


def letterbox_params(src_w: int, src_h: int, size: int) -> Letterbox:
    scale = min(size / src_w, size / src_h)
    new_w = round(src_w * scale)
    new_h = round(src_h * scale)
    return Letterbox(
        scale=scale,
        pad_x=(size - new_w) / 2,
        pad_y=(size - new_h) / 2,
        src_w=src_w,
        src_h=src_h,
    )


def letterbox(image_rgb: np.ndarray, size: int) -> tuple[np.ndarray, Letterbox]:
    """Resize ``image_rgb`` (uint8 HxWx3) into a gray-padded ``(1, size, size, 3)`` tensor."""
    h, w = image_rgb.shape[:2]
    lb = letterbox_params(w, h, size)
    new_w = round(w * lb.scale)
    new_h = round(h * lb.scale)
    canvas = np.full((size, size, 3), LETTERBOX_FILL, dtype=np.uint8)
    resized = image_rgb
    if (new_w, new_h) != (w, h):
        import cv2

        resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    # Ultralytics LetterBox convention: round(pad - 0.1) puts the odd pixel bottom/right.
    top = int(round(lb.pad_y - 0.1))
    left = int(round(lb.pad_x - 0.1))
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas[np.newaxis], lb


def looks(image_rgb: np.ndarray, spec: DetectorSpec) -> tuple[np.ndarray, list[Letterbox]]:
    """One picture as the model gets it, ``(n, size, size, 3)``, and where each of the n lies in it.

    First the whole picture, shrunk. With ``spec.middle_look`` also as many pixels of its middle as
    the input has: the lane ahead, where everything is twice as large in there as in the first look
    at a 1280 pixels wide picture. A picture no larger than the input holds nothing sharper.
    """
    size = spec.input_size
    whole, lb = letterbox(image_rgb, size)
    height, width = image_rgb.shape[:2]
    if not spec.middle_look or max(width, height) <= size:
        return whole, [lb]
    left, top = max(0, (width - size) // 2), max(0, (height - size) // 2)
    middle, part = letterbox(image_rgb[top : top + size, left : left + size], size)
    return np.concatenate((whole, middle)), [lb, replace(part, left=left, top=top)]


def _pair_levels(
    outputs: Mapping[str, np.ndarray], num_classes: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    if num_classes == 4:
        raise ValueError("4-class detectors are ambiguous with box tensors; unsupported")
    tensors = []
    for name, arr in outputs.items():
        a = np.asarray(arr)
        while a.ndim > 3 and a.shape[0] == 1:
            a = a[0]
        if a.ndim != 3:
            raise ValueError(f"output {name!r} has shape {np.shape(arr)}, expected (H,W,C)")
        tensors.append(a)
    if len(tensors) != 6:
        raise ValueError(f"expected 6 output tensors, got {len(tensors)}")
    boxes = {t.shape[:2]: t for t in tensors if t.shape[2] == 4}
    scores = {t.shape[:2]: t for t in tensors if t.shape[2] == num_classes}
    if len(boxes) != 3 or len(scores) != 3 or set(boxes) != set(scores):
        shapes = sorted(t.shape for t in tensors)
        raise ValueError(f"cannot pair box/class tensors for {num_classes} classes: {shapes}")
    # Fine-to-coarse order keeps anchor indexing deterministic regardless of dict order.
    return [(boxes[hw], scores[hw]) for hw in sorted(boxes, key=lambda s: (-s[0], -s[1]))]


@functools.lru_cache(maxsize=16)
def _grid_centers(h: int, w: int) -> np.ndarray:
    """Cell centres ``(h*w, 2)`` as ``(x, y)`` in grid units, row-major."""
    gy, gx = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
    centers = np.stack((gx.ravel(), gy.ravel()), axis=1).astype(np.float32)
    centers.flags.writeable = False
    return centers


def decode_yolo26(
    outputs: Mapping[str, np.ndarray], spec: DetectorSpec, lb: Letterbox
) -> list[dict[str, Any]]:
    """Decode raw YOLO26 head tensors into detections in source-image pixels.

    Sigmoid is monotonic, so the top-k anchors are chosen on raw max logits and
    only those ``k x nc`` scores and the finally selected boxes are computed.
    Every box returned has passed the limit of its class; one whose class has its
    own limit carries it as ``conf_limit``.
    """
    nc = len(spec.class_names)
    levels = _pair_levels(outputs, nc)
    logits = np.concatenate([c.reshape(-1, nc) for _, c in levels]).astype(np.float32, copy=False)
    dists = np.concatenate([b.reshape(-1, 4) for b, _ in levels])
    centers = np.concatenate([_grid_centers(*b.shape[:2]) for b, _ in levels])
    strides = np.concatenate(
        [np.full(b.shape[0] * b.shape[1], spec.input_size / b.shape[0]) for b, _ in levels]
    )

    n = logits.shape[0]
    k = min(spec.max_det, n)
    # Top-k anchors by best class score, then top-k (anchor, class) pairs among them.
    best = logits.max(axis=1)
    anchor_idx = np.argpartition(-best, k - 1)[:k] if k < n else np.arange(n)
    anchor_idx = anchor_idx[np.argsort(-best[anchor_idx], kind="stable")]
    cand = (1.0 / (1.0 + np.exp(-(logits[anchor_idx] + spec.logit_offset)))).reshape(-1)
    pair_idx = np.argsort(-cand, kind="stable")[:k]
    pair_scores = cand[pair_idx]
    keep = pair_scores >= spec.conf_limits[pair_idx % nc]
    pair_idx = pair_idx[keep]
    pair_scores = pair_scores[keep]
    sel_anchor = anchor_idx[pair_idx // nc]
    sel_class = pair_idx % nc

    c = centers[sel_anchor]
    d = dists[sel_anchor].astype(np.float32)
    s = strides[sel_anchor, None]
    out = np.concatenate((c - d[:, :2], c + d[:, 2:]), axis=1) * s
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - lb.pad_x) / lb.scale, 0, lb.src_w) + lb.left
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - lb.pad_y) / lb.scale, 0, lb.src_h) + lb.top

    detections = []
    for box, cls, score in zip(out, sel_class, pair_scores, strict=True):
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        name = spec.class_names[int(cls)]
        detection = {
            "class": name,
            "class_id": int(cls),
            "confidence": float(score),
            "bbox": [float(v) for v in box],
        }
        limit = spec.class_conf_thresholds.get(name)
        if limit is not None:
            detection["conf_limit"] = limit
        detections.append(detection)
    detections.sort(key=lambda det: det["confidence"], reverse=True)
    return detections


def _common(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float, float]:
    """The part that two boxes share; it has no area (:func:`_area`) when they share none."""
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def _area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def join_looks(
    found: Sequence[list[dict[str, Any]]], lbs: Sequence[Letterbox], max_det: int
) -> list[dict[str, Any]]:
    """The boxes of all looks at one picture, every thing once.

    What both looks saw gets a box around both of its boxes, and the higher confidence. So nothing
    the first look saw is lost, and nothing lies farther away than it said: the middle does not see
    how far down somebody goes on whom its lower edge cuts off.

    A box that ends at a side of the middle, and not because the first look saw its thing end
    there, has that side in ``cut_off`` ("left", "right"): the thing goes on, as at the side of
    the picture.
    """
    if len(found) == 1:
        return found[0]
    whole, middle = found
    part = lbs[1]
    edges = part.left, part.top, part.left + part.src_w, part.top + part.src_h
    near = AT_THE_SIDE * part.src_w
    joined = list(whole)
    for box in middle:
        best, at = 0.0, 0
        for i, other in enumerate(whole):
            if other["class_id"] == box["class_id"]:
                inside = _common(other["bbox"], edges)
                both = _area(_common(box["bbox"], inside))
                share = both / (_area(box["bbox"]) + _area(inside) - both)
                if share > best:
                    best, at = share, i
        same = best >= SAME_THING
        if same:
            one = joined[at]
            (x0, y0, x1, y1), (left, top, right, bottom) = one["bbox"], box["bbox"]
            box = one | {
                "bbox": [min(x0, left), min(y0, top), max(x1, right), max(y1, bottom)],
                "confidence": max(one["confidence"], box["confidence"]),
            }
        cut_off = [
            side
            for side, i in (("left", 0), ("right", 2))
            if abs(box["bbox"][i] - edges[i]) <= near
            and not (same and abs(whole[at]["bbox"][i] - edges[i]) <= near)
        ]
        if cut_off:
            box = box | {"cut_off": cut_off}
        if same:
            joined[at] = box
        else:
            joined.append(box)
    joined.sort(key=lambda det: det["confidence"], reverse=True)
    return joined[:max_det]


def decode_looks(
    outputs: Mapping[str, np.ndarray], spec: DetectorSpec, lbs: Sequence[Letterbox]
) -> list[dict[str, Any]]:
    """The detections in one picture, from the model's outputs for all :func:`looks` at it."""
    if len(lbs) == 1:
        return decode_yolo26(outputs, spec, lbs[0])
    found = [
        decode_yolo26({name: out[i : i + 1] for name, out in outputs.items()}, spec, lb)
        for i, lb in enumerate(lbs)
    ]
    return join_looks(found, lbs, spec.max_det)


__all__ = [
    "SPEC_SCHEMA",
    "SPEC_SCHEMA_CLASS_CONF",
    "SPEC_SCHEMA_MIDDLE_LOOK",
    "SPEC_SCHEMA_OFFSET",
    "DetectorSpec",
    "Letterbox",
    "check_class_conf",
    "decode_looks",
    "decode_yolo26",
    "join_looks",
    "letterbox",
    "letterbox_params",
    "load_detector_spec",
    "load_spec_file",
    "looks",
    "spec_path_for",
]
