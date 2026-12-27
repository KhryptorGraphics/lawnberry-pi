"""Decode the YOLO26 one-to-one head, for the hosts beside the Pi.

The Pi's Hailo HEF is decoded by ``backend/src/drivers/ai/yolo26.py``. The GPU machine runs the
ONNX export, which returns finished boxes (``decode_end2end``). The Alta's NPU runs a TFLite model
whose outputs are the six raw head tensors: three ``(H, W, 4)`` box tensors (distances
``l, t, r, b`` from the cell centre, in grid units) and three ``(H, W, nc)`` class-logit tensors.
This module is the port of the Pi's decoder for it, so all hosts agree on what a box is.

**No NMS.** YOLO26's one-to-one head is NMS-free by construction: one anchor survives per
object, which is why the zoo export ends at those six convolutions. The reference decoder does
not run NMS either, and adding it here would make the same tensors decode differently on two
hosts - the one thing a *shared* decoder must not do.

Boxes are fractions of the frame, so a host that resized the frame to the network input (or
letterboxed it) does not have to hand the decoder a pixel convention.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

#: The strides a YOLO26 export produces, finest first.
STRIDES: tuple[int, ...] = (8, 16, 32)

#: Roles the six tensors fill: ``box8``, ``cls8``, ``box16``, ... A missing one is a model
#: this decoder cannot read, not a frame with no detections.
ROLES: tuple[str, ...] = tuple(f"{kind}{stride}" for stride in STRIDES for kind in ("box", "cls"))

_NAME_STRIDE = re.compile(r"(?:stride|_s|/)(8|16|32)(?!\d)", re.IGNORECASE)


class ModelError(RuntimeError):
    """The outputs are not the six YOLO26 head tensors this decoder understands."""


@dataclass(frozen=True, slots=True)
class Detection:
    """One box: the model's class index, its score, and the box as frame fractions."""

    class_id: int
    score: float
    #: ``x1, y1, x2, y2`` as fractions of the frame (0..1, clipped to the frame).
    box: tuple[float, float, float, float]


def _spatial_and_channels(shape: Any) -> tuple[int, int, int]:
    """``(h, w, c)`` from a 3-D or batched 4-D tensor shape."""
    dims = [int(dim) for dim in shape]
    if len(dims) == 4 and dims[0] == 1:
        dims = dims[1:]
    if len(dims) != 3:
        raise ModelError(f"a head tensor must be (H, W, C) or (1, H, W, C), not {tuple(shape)}")
    return dims[0], dims[1], dims[2]


def _head_tensor(array: Any, kind: str) -> np.ndarray:
    """A head tensor as ``(H, W, C)``, accepting the batched form an interpreter reports."""
    tensor = np.asarray(array, dtype=np.float32)
    if tensor.ndim == 4 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 3:
        raise ModelError(f"the {kind} tensor must be (H, W, C) or (1, H, W, C), not {tensor.shape}")
    return tensor


def group_outputs(details: list[dict], *, input_size: int = 640) -> dict[str, int]:
    """Map the six head tensors to their roles, by shape, and refuse anything else.

    The stride comes from the grid the tensor describes (``input_size / H``) rather than from
    the output's name, because the names differ between exporters (``one2one_cv2_1``,
    ``StatefulPartitionedCall:0``, ``serving_default_...``) while the geometry does not. A name
    is used only when the shape cannot be read. Every output that was seen is named in the
    error, so a model with a different head can be identified from the message alone.

    ``details`` may be an interpreter's ``get_output_details()`` as it is. The value per role is
    then the tensor's ``index``, which is what ``get_tensor`` takes; it is not the output's
    place in the list. Details without an ``index`` give the place.
    """
    roles: dict[str, int] = {}
    seen: list[str] = []
    for place, detail in enumerate(details):
        name = str(detail.get("name") or f"output_{place}")
        dims = detail.get("shape")
        shape = () if dims is None else tuple(int(dim) for dim in dims)
        seen.append(f"{name} {shape or '?'}")
        try:
            height, _width, channels = _spatial_and_channels(shape)
        except ModelError:
            continue
        if channels == 4:
            kind = "box"
        elif channels > 4:
            kind = "cls"
        else:
            continue
        stride = _stride_of(name, height, input_size)
        if stride is None:
            continue
        roles[f"{kind}{stride}"] = int(detail.get("index", place))
    missing = [role for role in ROLES if role not in roles]
    if missing:
        raise ModelError(
            f"missing head tensor(s) {', '.join(missing)}; the outputs seen were: {'; '.join(seen)}"
        )
    return roles


def _stride_of(name: str, height: int, input_size: int) -> int | None:
    """The stride a tensor describes: from its grid, or from a ``stride8``-style name."""
    if height > 0 and input_size % height == 0:
        stride = input_size // height
        if stride in STRIDES:
            return stride
    match = _NAME_STRIDE.search(name)
    if match:
        return int(match.group(1))
    return None


def decode(
    outputs: dict[str, np.ndarray],
    *,
    conf: float,
    input_size: int = 640,
    frame_size: tuple[int, int] | None = None,
    max_det: int = 100,
) -> list[Detection]:
    """Decode the six head tensors into detections, highest score first.

    ``conf`` is the score floor (a sigmoid of the class logit). ``frame_size`` is the frame the
    model saw, ``(width, height)``: when given, the letterbox padding is undone and the boxes
    are fractions of that frame; without it they are fractions of the square network input,
    which is what a caller that resized without padding wants.
    """
    if not 0.0 < conf < 1.0:
        raise ValueError(f"conf must be in (0, 1), not {conf!r}")
    if max_det <= 0:
        raise ValueError(f"max_det must be positive, not {max_det!r}")

    levels = []
    for stride in STRIDES:
        boxes = outputs.get(f"box{stride}")
        scores = outputs.get(f"cls{stride}")
        if boxes is None or scores is None:
            raise ModelError(f"no box/cls pair for stride {stride} in {sorted(outputs)}")
        box_tensor = _head_tensor(boxes, "box")
        cls_tensor = _head_tensor(scores, "cls")
        if box_tensor.shape[2] != 4:
            raise ModelError(
                f"stride {stride}: the box tensor is {box_tensor.shape}, not (H, W, 4)"
            )
        if box_tensor.shape[:2] != cls_tensor.shape[:2]:
            raise ModelError(
                f"stride {stride}: box grid {box_tensor.shape[:2]} != "
                f"class grid {cls_tensor.shape[:2]}"
            )
        levels.append((box_tensor, cls_tensor))

    num_classes = levels[0][1].shape[-1]
    if any(scores.shape[-1] != num_classes for _, scores in levels):
        raise ModelError(
            "the class tensors disagree on the class count: "
            + ", ".join(str(scores.shape[-1]) for _, scores in levels)
        )
    logits = np.concatenate([scores.reshape(-1, num_classes) for _, scores in levels])
    dists = np.concatenate([boxes.reshape(-1, 4) for boxes, _ in levels])
    centers = np.concatenate([_centers(*boxes.shape[:2]) for boxes, _ in levels])
    strides = np.concatenate(
        [
            np.full(boxes.shape[0] * boxes.shape[1], input_size / boxes.shape[0])
            for boxes, _ in levels
        ]
    )

    total = logits.shape[0]
    k = min(max_det, total)
    best = logits.max(axis=1)
    anchors = np.argpartition(-best, k - 1)[:k] if k < total else np.arange(total)
    anchors = anchors[np.argsort(-best[anchors], kind="stable")]
    candidate = (1.0 / (1.0 + np.exp(-logits[anchors]))).reshape(-1)
    pairs = np.argsort(-candidate, kind="stable")[:k]
    pair_scores = candidate[pairs]
    keep = pair_scores >= conf
    pairs, pair_scores = pairs[keep], pair_scores[keep]
    if not pairs.size:
        return []

    selected = anchors[pairs // num_classes]
    classes = pairs % num_classes
    distance = dists[selected]
    centre = centers[selected]
    scaled = np.concatenate((centre - distance[:, :2], centre + distance[:, 2:]), axis=1)
    scaled = scaled * strides[selected, None]

    pad_x, pad_y, scale = _letterbox(frame_size, input_size)
    # Undo the caller's resize and padding, then express the box as a fraction of the frame
    # (or of the network input when the caller did not say what the frame was).
    width = _extent(frame_size, 0, input_size)
    height = _extent(frame_size, 1, input_size)
    scaled[:, [0, 2]] = np.clip((scaled[:, [0, 2]] - pad_x) / scale, 0.0, width) / width
    scaled[:, [1, 3]] = np.clip((scaled[:, [1, 3]] - pad_y) / scale, 0.0, height) / height

    detections = []
    for box, class_id, score in zip(scaled, classes, pair_scores, strict=True):
        if box[2] <= box[0] or box[3] <= box[1]:
            continue  # a degenerate box is not a detection
        detections.append(
            Detection(
                class_id=int(class_id),
                score=float(score),
                box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            )
        )
    detections.sort(key=lambda det: det.score, reverse=True)
    return detections


def _extent(frame_size: tuple[int, int] | None, axis: int, input_size: int) -> float:
    """The value a box coordinate is divided by: the frame's side, or the network input."""
    if frame_size is None:
        return float(input_size)
    return float(frame_size[axis])


def _letterbox(frame_size: tuple[int, int] | None, input_size: int) -> tuple[float, float, float]:
    """``(pad_x, pad_y, scale)`` of the resize the caller made, for undoing it."""
    if frame_size is None:
        return 0.0, 0.0, 1.0
    width, height = frame_size
    scale = min(input_size / width, input_size / height)
    return (input_size - round(width * scale)) / 2, (input_size - round(height * scale)) / 2, scale


def _centers(height: int, width: int) -> np.ndarray:
    """Cell centres ``(h*w, 2)`` as ``(x, y)`` in grid units, row-major."""
    gy, gx = np.meshgrid(np.arange(height) + 0.5, np.arange(width) + 0.5, indexing="ij")
    return np.stack((gx.ravel(), gy.ravel()), axis=1).astype(np.float32)


def detect_layout(shape: Any) -> str:
    """``"raw"`` for ``(4 + nc, anchors)``, ``"end2end"`` for ``(N, 6)``.

    Both layouts are real: Ultralytics' own ``format="onnx"`` export writes the raw head
    ``(1, 84, 8400)`` for a COCO model, while this repo's ``export_hailo_onnx`` writes the
    end-to-end tensor ``(1, 1000, 6)``. Measured 2026-12-10 by decoding both against
    ``YOLO(...).predict()`` on the same frame: the raw head agreed to under a pixel.
    """
    dims = [int(dim) for dim in shape]
    if len(dims) == 3 and dims[0] == 1:
        dims = dims[1:]
    if len(dims) != 2:
        raise ModelError(f"a detection output must be 2-D or (1, rows, cols), not {tuple(shape)}")
    rows, cols = dims
    # The end-to-end tensor is (N, 6) with many rows, so the *column* count is the signal: a raw
    # head is (4 + nc, anchors) and has many columns. (6, 6) is both a 2-class raw head and a
    # six-row end-to-end tensor; it is read as raw, which is what a 2-class export produces.
    if cols == 6 and rows > 6:
        return "end2end"
    return "raw"


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float, max_det: int) -> np.ndarray:
    """Greedy NMS over ``(n, 4)`` xyxy boxes; returns kept indices, highest score first."""
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if not rest.size:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        union = area_i + area_r - inter
        overlap = np.where(union > 0, inter / union, 0.0)
        order = rest[overlap <= iou]
    return np.asarray(keep, dtype=int)


def _to_frame_fraction(
    box: np.ndarray, input_size: int, frame_size: tuple[int, int] | None
) -> tuple[float, float, float, float]:
    """Input-pixel ``x1, y1, x2, y2`` as frame fractions, undoing a square letterbox.

    ``frame_size`` is the source frame's ``(width, height)``. Without it the result is a
    fraction of the square model input, which is what a squashed feed gives; with it the
    box is mapped back through the letterbox (scale ``min``, centred padding), so every
    ``Detection.box`` in this module means the same thing.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    if frame_size is None:
        return tuple(float(v) for v in np.clip(np.array([x1, y1, x2, y2]) / input_size, 0.0, 1.0))
    width, height = frame_size
    scale = min(input_size / width, input_size / height)
    pad_x = (input_size - width * scale) / 2
    pad_y = (input_size - height * scale) / 2
    mapped = (
        (x1 - pad_x) / scale,
        (y1 - pad_y) / scale,
        (x2 - pad_x) / scale,
        (y2 - pad_y) / scale,
    )
    return (
        float(np.clip(mapped[0] / width, 0.0, 1.0)),
        float(np.clip(mapped[1] / height, 0.0, 1.0)),
        float(np.clip(mapped[2] / width, 0.0, 1.0)),
        float(np.clip(mapped[3] / height, 0.0, 1.0)),
    )


def decode_raw_head(
    output: Any,
    *,
    nc: int,
    conf: float,
    iou: float = 0.45,
    max_det: int = 100,
    input_size: int = 640,
    frame_size: tuple[int, int] | None = None,
) -> list[Detection]:
    """Decode the raw head ``(4 + nc, anchors)``: rows 0-3 are ``cx, cy, w, h`` in input pixels.

    Class probabilities are already through their activation in the exported graph (measured:
    the decoded top row reproduced ``YOLO(...).predict()`` to under a pixel), so they are compared
    to ``conf`` directly. ``frame_size`` maps the box back through a square letterbox; without it
    the box is a fraction of the square model input.
    """
    tensor = np.asarray(output, dtype=np.float32)
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 2 or tensor.shape[0] < 4 + nc:
        raise ModelError(f"a raw head is (4 + {nc}, anchors), not {tensor.shape}")
    pred = tensor.T
    scores = pred[:, 4 : 4 + nc]
    best = scores.max(axis=1)
    cls = scores.argmax(axis=1)
    sel = np.nonzero(best >= conf)[0]
    if not sel.size:
        return []
    centre = pred[sel, :4]
    xyxy = np.stack(
        [
            centre[:, 0] - centre[:, 2] / 2,
            centre[:, 1] - centre[:, 3] / 2,
            centre[:, 0] + centre[:, 2] / 2,
            centre[:, 1] + centre[:, 3] / 2,
        ],
        axis=1,
    )
    found: list[Detection] = []
    for class_id in np.unique(cls[sel]):
        rows = cls[sel] == class_id
        idx = sel[rows]
        boxes = xyxy[rows]
        for j in _nms(boxes, best[idx], iou, max_det):
            found.append(
                Detection(
                    int(class_id),
                    float(best[idx[j]]),
                    _to_frame_fraction(boxes[j], input_size, frame_size),
                )
            )
    found.sort(key=lambda d: -d.score)
    return found[:max_det]


def decode_end2end(
    output: Any,
    *,
    conf: float,
    max_det: int = 100,
    input_size: int = 640,
    frame_size: tuple[int, int] | None = None,
) -> list[Detection]:
    """Decode the end-to-end tensor ``(N, 6)``: ``[x1, y1, x2, y2, score, class_index]``.

    NMS is already inside the graph, so rows are only filtered and clipped.
    """
    tensor = np.asarray(output, dtype=np.float32)
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 2 or tensor.shape[1] != 6:
        raise ModelError(f"an end-to-end output is (N, 6), not {tensor.shape}")
    rows = tensor[tensor[:, 4] >= conf]
    rows = rows[np.argsort(-rows[:, 4])][:max_det]
    return [
        Detection(
            int(row[5]),
            float(row[4]),
            _to_frame_fraction(row[:4], input_size, frame_size),
        )
        for row in rows
    ]


__all__ = [
    "ROLES",
    "STRIDES",
    "Detection",
    "ModelError",
    "decode",
    "decode_end2end",
    "decode_raw_head",
    "detect_layout",
    "group_outputs",
]
