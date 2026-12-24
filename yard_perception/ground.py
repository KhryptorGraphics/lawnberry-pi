"""The ground-type model's classes and its decoder, in the raw picture's geometry.

The model (``ground_v1``, a YOLO26s-sem network) takes the picture letterboxed to 640 x 640 and
gives one score per class for every 8 x 8 pixel cell of that input. ``decode`` reads those scores
at the place of each pixel of the raw picture: one interpolation from the cells to the raw pixels,
with no resized mask in between, and never from a cell in the letterbox padding, so the picture's
edges are read from the picture.

Nothing steers or stops by this mask: AI is advisory (constitution, Principle VI).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .yolo26 import ModelError

#: In model order: the ids in the masks it is trained on (``real/ground_v1/data.yaml``).
CLASSES: tuple[str, ...] = (
    "lawn",
    "path",
    "driveway",
    "gravel",
    "mulch",
    "soil",
    "bed",
    "water",
    "dropoff",
    "hole",
    "hard_obstacle",
    "other",
    "sky_or_far",
)
#: What the scores count as drivable: grass and paved surfaces. Gravel, mulch and soil are not on
#: the list until the owner says so, so that no error rate looks better than it is.
DRIVABLE: tuple[str, ...] = ("lawn", "path", "driveway")
INPUT_SIZE = 640
PAD_VALUE = 114


def letterbox_geometry(
    height: int, width: int, size: int = INPUT_SIZE
) -> tuple[int, int, int, int]:
    """``(new_height, new_width, top, left)`` of a picture letterboxed to a square of ``size``.

    The same rule as Ultralytics' LetterBox, so a host's input is the one the model was trained on.
    """
    ratio = min(size / height, size / width)
    new_height, new_width = max(round(height * ratio), 1), max(round(width * ratio), 1)
    top = round((size - new_height) / 2 - 0.1)
    left = round((size - new_width) / 2 - 0.1)
    return new_height, new_width, top, left


def letterbox(frame: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """A BGR picture as the model's input: ``(1, 3, size, size)`` float32, RGB in 0..1."""
    import cv2  # only hosts that prepare pictures need OpenCV

    height, width = frame.shape[:2]
    new_height, new_width, top, left = letterbox_geometry(height, width, size)
    if (new_height, new_width) != (height, width):
        frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    framed = cv2.copyMakeBorder(
        frame,
        top,
        size - new_height - top,
        left,
        size - new_width - left,
        cv2.BORDER_CONSTANT,
        value=(PAD_VALUE,) * 3,
    )
    return (
        np.ascontiguousarray(framed[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    )


def _reading(
    pixels: int, inner: int, pad: int, stride: float, cells: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each raw pixel along one side: its two cells, and the weight of the second."""
    position = (pad + (np.arange(pixels) + 0.5) * inner / pixels) / stride - 0.5
    # the first and last cell whose centre lies in the picture: beyond them lies padding
    first = min(max(int(np.ceil(pad / stride - 0.5)), 0), cells - 1)
    last = min(max(int(np.floor((pad + inner) / stride - 0.5)), first), cells - 1)
    position = np.clip(position, first, last)
    low = np.floor(position).astype(np.intp)
    return low, np.minimum(low + 1, last), (position - low).astype(np.float32)


def decode(
    scores: Any, frame_hw: tuple[int, int], *, size: int = INPUT_SIZE, band: int = 256
) -> np.ndarray:
    """The class of every pixel of the raw picture: ``(height, width)`` uint8 ids into ``CLASSES``.

    ``scores`` is the model's output, ``(classes, cells, cells)`` or with a leading batch of one.
    Another class count, or a score that is not a number, raises ``ModelError``: neither may come
    out as "lawn".
    """
    grid = np.asarray(scores, dtype=np.float32)
    if grid.ndim == 4 and grid.shape[0] == 1:
        grid = grid[0]
    if (
        grid.ndim != 3
        or grid.shape[0] != len(CLASSES)
        or grid.shape[1] != grid.shape[2]
        or size % grid.shape[1]
    ):
        raise ModelError(
            f"ground scores are ({len(CLASSES)}, n, n) with n a divisor of {size}, not {grid.shape}"
        )
    if not np.isfinite(grid).all():
        raise ModelError("the ground scores hold values that are not numbers")
    height, width = frame_hw
    new_height, new_width, top, left = letterbox_geometry(height, width, size)
    cells = grid.shape[1]
    y0, y1, wy = _reading(height, new_height, top, size / cells, cells)
    x0, x1, wx = _reading(width, new_width, left, size / cells, cells)
    # across the columns once, (classes, cells, width); then down the rows, a band at a time
    across = grid[:, :, x0] * (1.0 - wx) + grid[:, :, x1] * wx
    out = np.zeros((height, width), dtype=np.uint8)
    for start in range(0, height, band):
        rows = slice(start, start + band)
        share = wy[rows, None]
        best = across[0][y0[rows]] * (1.0 - share) + across[0][y1[rows]] * share
        chosen = out[rows]
        for index in range(1, len(CLASSES)):
            value = across[index][y0[rows]] * (1.0 - share) + across[index][y1[rows]] * share
            chosen[value > best] = index
            np.maximum(best, value, out=best)
    return out


__all__ = [
    "CLASSES",
    "DRIVABLE",
    "INPUT_SIZE",
    "PAD_VALUE",
    "ModelError",
    "decode",
    "letterbox",
    "letterbox_geometry",
]
