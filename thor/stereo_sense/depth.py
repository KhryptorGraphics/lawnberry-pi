"""Rectify the pair, compute disparity, and reduce depth to a grid and obstacles.

The chain is the textbook one, and every step is where the plan says it is:

1. ``stereoRectify`` from the calibration turns the raw pair into rows that share epipolar
   lines, and gives the rectified projection ``P1`` (whose ``fx``/``cx``/``cy`` the obstacle
   math needs) and ``Q`` (which ``reprojectImageTo3D`` inverts).
2. ``StereoSGBM`` gives disparity in sixteenths of a pixel; dividing by 16 gives pixels.
3. ``reprojectImageTo3D`` gives a metric point cloud in the rectified left camera's frame:
   ``Z`` forward, ``Y`` down, ``X`` right.
4. A cell's depth is the MEDIAN of its valid pixels -- not the mean, so a thin stem or a hole
   in the ground does not drag the cell's range.

The mower's own seat, levers, deck and foot plate are in the picture. Once the front edge is
measured, every pixel that shows a point behind it (and no higher than the lens) is taken out
before the grid is made, so the grid never holds the mower (:func:`mower_limit_mm`).

Obstacles are found on the 32x24 grid, not per pixel: the grid is what the Pi receives, so what
is judged here is exactly what the Pi fuses. Each kept cell is put on the ground in the mower's
frame using the mount geometry (the same rotation ``CameraGeometry.project`` uses, so the Thor
and the Pi agree about where "forward" is), filtered to the corridor ahead, and clustered with
8-connectivity.

Everything metric here is UNVALIDATED until the mount is measured: a wrong height moves every
obstacle, a wrong pitch tilts the ground plane into the corridor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from yard_perception.rectify import locate

from .config import EYE_SIZE, DepthSettings, Mount, ObstacleSettings

#: The largest depth a uint16 millimetre value can hold.
MAX_MM = 65535
#: Disparity is computed in sixteenths of a pixel (OpenCV's fixed-point output).
DISP_SCALE = 16.0
#: A cell that shows part of the mower keeps a depth only when at least this share of its
#: pixels show something else: less is the mower's own edge, noise and all.
MOWER_CELL_SHARE = 0.25


class CalibrationError(ValueError):
    """The calibration file is missing, unreadable, or not a stereo calibration."""


@dataclass(frozen=True, slots=True)
class Calibration:
    """One stereo calibration, as ``scripts/stereo_calibrate.py`` wrote it."""

    k_left: np.ndarray
    d_left: np.ndarray
    k_right: np.ndarray
    d_right: np.ndarray
    r: np.ndarray
    t: np.ndarray
    image_size: tuple[int, int]

    @property
    def baseline_m(self) -> float:
        """The lens separation the calibration measured (the ``T`` vector's length)."""
        return float(np.linalg.norm(self.t))


@dataclass(frozen=True, slots=True)
class RectifiedIntrinsics:
    """The rectified left camera: where a pixel at depth ``Z`` sits in metres."""

    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True, slots=True)
class Frame:
    """One processed pair."""

    depth_mm: np.ndarray  # HxW uint16, 0 where no valid depth
    grid_mm: np.ndarray  # grid_h x grid_w uint16, 0 where no valid depth
    valid_fraction: float


def _matrix(data: dict[str, Any], key: str, shape: tuple[int, ...]) -> np.ndarray:
    if key not in data:
        raise CalibrationError(f"the calibration has no {key}")
    try:
        array = np.asarray(data[key], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{key} is not numeric: {exc}") from exc
    if array.size != int(np.prod(shape)):
        raise CalibrationError(f"{key} has {array.size} values, not {int(np.prod(shape))}")
    return array.reshape(shape)


def load_calibration(path: str | Path) -> Calibration:
    """Read the calibration YAML; every matrix is checked for shape and finiteness."""
    file = Path(path)
    try:
        raw = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise CalibrationError(f"{file} cannot be read: {exc}") from exc
    try:
        data = yaml.safe_load(raw) or {}
    except yaml.YAMLError as exc:
        raise CalibrationError(f"{file} is not YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise CalibrationError(f"{file} must hold a mapping")
    size = data.get("image_size")
    if not isinstance(size, list | tuple) or len(size) != 2:
        raise CalibrationError(f"{file} has no image_size [width, height]")
    image_size = (int(size[0]), int(size[1]))
    if image_size != EYE_SIZE:
        raise CalibrationError(
            f"{file} was calibrated at {image_size}, but the stream's eyes are {EYE_SIZE}: "
            "recalibrate on the `both` stream, or fix the composition"
        )
    calibration = Calibration(
        k_left=_matrix(data, "K_left", (3, 3)),
        d_left=_matrix(data, "D_left", (1, 5)),
        k_right=_matrix(data, "K_right", (3, 3)),
        d_right=_matrix(data, "D_right", (1, 5)),
        r=_matrix(data, "R", (3, 3)),
        t=_matrix(data, "T", (3, 1)),
        image_size=image_size,
    )
    for name in ("k_left", "d_left", "k_right", "d_right", "r", "t"):
        if not np.isfinite(getattr(calibration, name)).all():
            raise CalibrationError(f"{file}: {name.upper()} has a non-finite value")
    return calibration


def _sgbm_mode() -> int:
    """``SGBM_3WAY``, whose name moved between OpenCV 4 and 5."""
    for name in ("STEREO_SGBM_MODE_SGBM_3WAY", "StereoSGBM_MODE_SGBM_3WAY"):
        value = getattr(cv2, name, None)
        if value is not None:
            return int(value)
    return 0  # MODE_SGBM


def build_sgbm(settings: DepthSettings) -> cv2.StereoSGBM:
    """The matcher, with the plan's parameters (P1/P2 from the block size)."""
    block = settings.block_size
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=settings.num_disparities,
        blockSize=block,
        P1=8 * 3 * block * block,
        P2=32 * 3 * block * block,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        disp12MaxDiff=1,
        mode=_sgbm_mode(),
    )


def mower_limit_mm(intrinsics: RectifiedIntrinsics, mount: Mount) -> np.ndarray | None:
    """Per pixel, the depth (mm) below which it shows the mower; None until the front edge is set.

    The mower is what lies behind its front edge and no higher than the lens, which stands above
    it. A point ahead of the front edge is never the mower, and neither is one above the lens.
    Only the measured mount goes in: no picture of the mower and no model of it.
    """
    if mount.front_edge_m is None:
        return None
    width, height = EYE_SIZE
    across = (np.arange(width) - intrinsics.cx) / intrinsics.fx
    below = ((np.arange(height) - intrinsics.cy) / intrinsics.fy)[:, None]
    pitch = math.radians(mount.pitch_down_deg)
    yaw = math.radians(mount.yaw_deg)
    # Per metre of depth: how far each ray goes ahead along the mower, and how far down.
    ahead = (math.cos(pitch) - below * math.sin(pitch)) * math.cos(yaw) - across * math.sin(yaw)
    down = math.sin(pitch) + below * math.cos(pitch)
    with np.errstate(divide="ignore"):
        limit = np.where(ahead > 0.0, mount.front_edge_m * 1000.0 / ahead, np.inf)
    return np.where(down >= 0.0, limit, 0.0).astype(np.float32)


class StereoDepth:
    """The rectification maps, the matcher and ``Q``: built once, used per frame."""

    def __init__(
        self, calibration: Calibration, settings: DepthSettings, mount: Mount | None = None
    ) -> None:
        self.settings = settings
        r1, r2, p1, p2, q, _roi1, _roi2 = cv2.stereoRectify(
            calibration.k_left,
            calibration.d_left,
            calibration.k_right,
            calibration.d_right,
            calibration.image_size,
            calibration.r,
            calibration.t,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
        )
        self._left_maps = cv2.initUndistortRectifyMap(
            calibration.k_left,
            calibration.d_left,
            r1,
            p1,
            calibration.image_size,
            cv2.CV_32FC1,
        )
        self._right_maps = cv2.initUndistortRectifyMap(
            calibration.k_right,
            calibration.d_right,
            r2,
            p2,
            calibration.image_size,
            cv2.CV_32FC1,
        )
        self.q = q
        self._left = (calibration.k_left, calibration.d_left, r1, p1)
        self.intrinsics = RectifiedIntrinsics(
            fx=float(p1[0][0]), fy=float(p1[1][1]), cx=float(p1[0][2]), cy=float(p1[1][2])
        )
        self._sgbm = build_sgbm(settings)
        self._mower_mm = None if mount is None else mower_limit_mm(self.intrinsics, mount)

    def to_rectified(self, x: float, y: float) -> tuple[float, float]:
        """A point of the raw left picture, as fractions of it, in the rectified one the grid
        describes (the same mapping the Pi's receiver uses)."""
        width, height = EYE_SIZE
        u, v, *_ = locate(*self._left, x * width, y * height)
        return u / width, v / height

    def compute(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> Frame:
        """Depth for one rectified pair; raises ValueError on a frame of the wrong size."""
        width, height = EYE_SIZE
        for name, image in (("left", left_bgr), ("right", right_bgr)):
            if image is None or image.shape[:2] != (height, width):
                shape = None if image is None else image.shape[:2]
                raise ValueError(f"the {name} eye is {shape}, not {(height, width)}")
        left = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
        right = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
        left_rect = cv2.remap(left, *self._left_maps, interpolation=cv2.INTER_LINEAR)
        right_rect = cv2.remap(right, *self._right_maps, interpolation=cv2.INTER_LINEAR)
        disparity = self._sgbm.compute(left_rect, right_rect).astype(np.float32) / DISP_SCALE
        points = cv2.reprojectImageTo3D(disparity, self.q)
        z = points[..., 2]
        valid = (
            (disparity > 0.0) & (z >= self.settings.min_depth_m) & (z <= self.settings.max_depth_m)
        )
        depth_mm = np.zeros((height, width), np.uint16)
        np.copyto(
            depth_mm,
            np.minimum(z * 1000.0, MAX_MM).astype(np.uint16),
            where=valid,
        )
        mower = None
        if self._mower_mm is not None:
            mower = valid & (depth_mm < self._mower_mm)
            valid &= ~mower
            depth_mm[mower] = 0
        grid = grid_of(depth_mm, valid, self.settings.grid_w, self.settings.grid_h, mower)
        return Frame(depth_mm=depth_mm, grid_mm=grid, valid_fraction=float(valid.mean()))


def grid_of(
    depth_mm: np.ndarray,
    valid: np.ndarray,
    grid_w: int,
    grid_h: int,
    mower: np.ndarray | None = None,
) -> np.ndarray:
    """Per-cell median valid depth in millimetres (``uint16``), 0 for a cell with none.

    ``mower`` marks the pixels that show the mower (already out of ``valid``): a cell that holds
    some keeps a depth only when :data:`MOWER_CELL_SHARE` of it still shows something else.
    """
    height, width = depth_mm.shape
    if width % grid_w or height % grid_h:
        raise ValueError(f"the grid {grid_w}x{grid_h} does not divide {width}x{height}")
    cell_w, cell_h = width // grid_w, height // grid_h
    out = np.zeros((grid_h, grid_w), np.uint16)
    for gy in range(grid_h):
        rows = slice(gy * cell_h, (gy + 1) * cell_h)
        for gx in range(grid_w):
            columns = slice(gx * cell_w, (gx + 1) * cell_w)
            cell_valid = valid[rows, columns]
            if not cell_valid.any():
                continue
            if (
                mower is not None
                and mower[rows, columns].any()
                and int(cell_valid.sum()) < cell_w * cell_h * MOWER_CELL_SHARE
            ):
                continue
            values = depth_mm[rows, columns][cell_valid]
            out[gy, gx] = np.uint16(min(MAX_MM, int(np.median(values))))
    return out


def _components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """8-connected clusters of True cells, as lists of (gy, gx)."""
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    clusters: list[list[tuple[int, int]]] = []
    for gy in range(height):
        for gx in range(width):
            if not mask[gy, gx] or seen[gy, gx]:
                continue
            stack = [(gy, gx)]
            seen[gy, gx] = True
            cells: list[tuple[int, int]] = []
            while stack:
                cy, cx = stack.pop()
                cells.append((cy, cx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < height and 0 <= nx < width and mask[ny, nx]:
                            if not seen[ny, nx]:
                                seen[ny, nx] = True
                                stack.append((ny, nx))
            clusters.append(cells)
    return clusters


def obstacles(
    grid_mm: np.ndarray,
    intrinsics: RectifiedIntrinsics,
    mount: Mount,
    settings: ObstacleSettings,
) -> list[dict[str, Any]]:
    """Obstacles in the corridor ahead, nearest first, as the Pi's result schema holds them.

    Each cell is placed with the mount geometry: ``forward``/``down``/``right`` in the mower's
    frame, then the corridor filter (ahead within ``max_range_m``, inside the half-width, and
    at least ``min_height_m`` above the ground -- the ground itself is not an obstacle). The
    mower's own pixels are not in the grid (:func:`mower_limit_mm`). ``distance_m`` is measured
    from the GNSS antenna, as the Pi expects; the Pi turns it into the distance past the front
    edge.
    """
    grid_h, grid_w = grid_mm.shape
    cell_w = EYE_SIZE[0] / grid_w
    cell_h = EYE_SIZE[1] / grid_h
    pitch = math.radians(mount.pitch_down_deg)
    yaw = math.radians(mount.yaw_deg)
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    kept = np.zeros((grid_h, grid_w), dtype=bool)
    forward_m = np.zeros((grid_h, grid_w))
    right_m = np.zeros((grid_h, grid_w))
    height_m = np.zeros((grid_h, grid_w))
    for gy in range(grid_h):
        v = (gy + 0.5) * cell_h
        for gx in range(grid_w):
            millimetres = int(grid_mm[gy, gx])
            if millimetres <= 0:
                continue
            z = millimetres / 1000.0
            u = (gx + 0.5) * cell_w
            x = (u - intrinsics.cx) * z / intrinsics.fx
            y = (v - intrinsics.cy) * z / intrinsics.fy
            forward = z * cos_p - y * sin_p
            down = z * sin_p + y * cos_p
            ahead = forward * cos_y - x * sin_y + mount.forward_offset_m
            right = forward * sin_y + x * cos_y + mount.right_offset_m
            above = mount.height_m - down
            if ahead < 0.0 or ahead > settings.max_range_m:
                continue
            if abs(right) > settings.corridor_half_width_m:
                continue
            if above < settings.min_height_m:
                continue
            kept[gy, gx] = True
            forward_m[gy, gx] = ahead
            right_m[gy, gx] = right
            height_m[gy, gx] = above

    found: list[dict[str, Any]] = []
    for cells in _components(kept):
        if len(cells) < settings.min_cells:
            continue
        rows = [gy for gy, _ in cells]
        columns = [gx for _, gx in cells]
        box = (max(columns) - min(columns) + 1) * (max(rows) - min(rows) + 1)
        forwards = np.array([forward_m[gy, gx] for gy, gx in cells])
        rights = np.array([right_m[gy, gx] for gy, gx in cells])
        heights = np.array([height_m[gy, gx] for gy, gx in cells])
        found.append(
            {
                "kind": "obstacle",
                "label": None,
                "score": round(len(cells) / max(1, box), 3),
                "distance_m": round(float(forwards.min()), 2),
                "bearing_deg": round(
                    math.degrees(math.atan2(float(rights.mean()), float(forwards.mean()))), 1
                ),
                "width_m": round(float(rights.max() - rights.min()), 2),
                "height_m": round(float(heights.max()), 2),
            }
        )
    found.sort(key=lambda obstacle: obstacle["distance_m"])
    return found


__all__ = [
    "Calibration",
    "CalibrationError",
    "Frame",
    "MOWER_CELL_SHARE",
    "RectifiedIntrinsics",
    "StereoDepth",
    "build_sgbm",
    "grid_of",
    "load_calibration",
    "mower_limit_mm",
    "obstacles",
]
