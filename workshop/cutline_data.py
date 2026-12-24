"""Training and calibration pixels for the cut-line segmenter, as the Alta receives them.

Every image, whatever its source, goes through the same two JPEG generations the Alta's input
has been through on the mower: the camera service's own JPEG (quality ``CAMERA_QUALITY``, a
stand-in: the service's encoder settings are not measured), then the Pi's ``/npu-frame`` route
(``backend/src/api/routers/camera.py:_npu_jpeg``: draft, stretch to a square with bilinear
resampling, JPEG quality 70). The model never sees a cleaner pixel in training than on the mower.

Targets are per stride-8 cell, in ``workshop.cutline_model.CLASS_NAMES`` order (``cut``,
``uncut``, ``not_grass``), plus two codes for partial knowledge:

- ``GRASS`` (3): the cell is grass, cut or uncut not known (a lawn mask that does not say);
- ``IGNORE`` (255): no usable label (mixed cell, unlabelled pixels).

A cell gets a class only when one class covers ``PURITY`` of its pixels.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image

NPU_QUALITY = 70  # backend/src/api/routers/camera.py NPU_FRAME_QUALITY
CAMERA_QUALITY = 85  # stand-in for the camera service's JPEG (not measured)
CUT, UNCUT, NOT_GRASS, GRASS = 0, 1, 2, 3
IGNORE = 255
PURITY = 0.75


def jpeg_round_trip(image: Image.Image, quality: int) -> Image.Image:
    out = io.BytesIO()
    image.convert("RGB").save(out, format="JPEG", quality=quality)
    with Image.open(io.BytesIO(out.getvalue())) as decoded:
        return decoded.convert("RGB")


def npu_pixels(image: Image.Image, size: tuple[int, int] | int = 320) -> np.ndarray:
    """``image`` as the Alta's interpreter receives it: ``H x W x 3`` uint8.

    ``size`` is ``(width, height)`` or one side of the square ``/npu-frame`` output.
    """
    camera = io.BytesIO()
    image.convert("RGB").save(camera, format="JPEG", quality=CAMERA_QUALITY)
    return mower_pixels(camera.getvalue(), size)


def mower_pixels(jpeg: bytes, size: tuple[int, int] | int = 320) -> np.ndarray:
    """The same for a JPEG of the mower's own camera service, which has its first JPEG already."""
    width, height = (size, size) if isinstance(size, int) else size
    with Image.open(io.BytesIO(jpeg)) as decoded:
        decoded.draft("RGB", (width, height))
        stretched = decoded.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(jpeg_round_trip(stretched, NPU_QUALITY), dtype=np.uint8)


def cell_targets(mask: np.ndarray, grid: tuple[int, int], classes: int = 4) -> np.ndarray:
    """Per-cell target of a label mask (values ``0..classes-1`` or ``IGNORE``), ``grid`` = (h, w).

    The mask is stretched to ``grid * 8`` with nearest-neighbour sampling (the image's stretch,
    without inventing labels), then each 8 x 8 cell takes the class that covers ``PURITY`` of it,
    else ``IGNORE``.
    """
    gh, gw = grid
    stretched = np.asarray(
        Image.fromarray(mask.astype(np.uint8)).resize((gw * 8, gh * 8), Image.Resampling.NEAREST)
    )
    cells = stretched.reshape(gh, 8, gw, 8).transpose(0, 2, 1, 3).reshape(gh, gw, 64)
    counts = np.stack([(cells == k).sum(-1) for k in range(classes)], axis=-1)
    best = counts.argmax(-1)
    pure = counts.max(-1) >= PURITY * 64
    return np.where(pure, best, IGNORE).astype(np.uint8)


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


__all__ = [
    "CAMERA_QUALITY",
    "CUT",
    "GRASS",
    "IGNORE",
    "NOT_GRASS",
    "NPU_QUALITY",
    "PURITY",
    "UNCUT",
    "cell_targets",
    "jpeg_round_trip",
    "mower_pixels",
    "npu_pixels",
    "read_jsonl",
]
