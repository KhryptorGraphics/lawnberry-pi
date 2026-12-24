"""A ray-cast yard as a rectified stereo pair: the mower as the mast camera sees it, and subjects.

World axes are forward, right and up in metres from the ground below the left lens: the mower's
frame without the antenna offsets. The camera stands behind and above the seat and looks over
it, so the pair shows the seat back, the levers, the deck, the foot plate and the front casters,
as the mower would. Surfaces carry one 3-D noise texture, so both eyes see the same detail; a
ray that meets nothing sees a textured backdrop at infinity, which has no depth. The sizes are
a sketch of a 60 in zero-turn, not measurements.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from thor.stereo_sense.depth import Calibration

FX = FY = 320.0  # 90 degrees across, the camera listing's figure
CX, CY = 320.0, 240.0
BASELINE = 0.06
HEIGHT_M, PITCH_DOWN_DEG = 1.5, 25.0
FRONT_EDGE_M = 2.10  # the foot plate's lip and the casters' fronts

_K = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]])
CALIBRATION = Calibration(
    k_left=_K,
    d_left=np.zeros((1, 5)),
    k_right=_K,
    d_right=np.zeros((1, 5)),
    r=np.eye(3),
    t=np.array([[-BASELINE], [0.0], [0.0]]),
    image_size=(640, 480),
)

# (near corner, far corner) in (forward, right, up).
MOWER = (
    ((0.78, -0.28, 0.65), (0.90, 0.28, 1.15)),  # seat back
    ((0.85, -0.40, 0.45), (1.35, 0.40, 0.65)),  # seat and pan
    ((1.05, -0.36, 0.55), (1.10, -0.31, 1.05)),  # left lever
    ((1.05, 0.31, 0.55), (1.10, 0.36, 1.05)),  # right lever
    ((0.90, -0.76, 0.12), (1.65, 0.76, 0.35)),  # deck
    ((1.45, -0.45, 0.24), (FRONT_EDGE_M, 0.45, 0.32)),  # foot plate
    ((1.86, -0.70, 0.00), (FRONT_EDGE_M, -0.56, 0.33)),  # left front caster
    ((1.86, 0.56, 0.00), (FRONT_EDGE_M, 0.70, 0.33)),  # right front caster
)


def person(ahead_m: float, *, height: float = 1.75, radius: float = 0.2) -> tuple:
    """A standing person (an upright cylinder) whose nearest point is ``ahead_m`` past the front."""
    return (FRONT_EDGE_M + ahead_m + radius, 0.0, radius, height)


def board(ahead_m: float, *, height: float = 0.8, half_width: float = 0.25) -> tuple:
    """A flat board whose face is ``ahead_m`` past the front edge."""
    near = FRONT_EDGE_M + ahead_m
    return ((near, -half_width, 0.0), (near + 0.05, half_width, height))


def render(
    *,
    boxes: tuple = (),
    cylinders: tuple = (),
    height_m: float = HEIGHT_M,
    pitch_down_deg: float = PITCH_DOWN_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    """The (left, right) BGR pair of the mower and the given subjects."""
    pair = []
    for eye_right in (0.0, BASELINE):
        origin, ray, t, gray, sensor = _mower_view(height_m, pitch_down_deg, eye_right)
        hits = [_box(origin, ray, np.array(lo), np.array(hi)) for lo, hi in boxes]
        hits += [_cylinder(origin, ray, *cylinder) for cylinder in cylinders]
        if hits:
            gray, t = gray.copy(), t.copy()
        for index, hit in enumerate(hits, start=len(MOWER) + 1):
            closer = hit < t
            t[closer] = hit[closer]
            gray[closer] = _paint(origin + t[closer][:, None] * ray[closer], index)
        image = np.clip(gray + sensor, 0, 255).astype(np.uint8)
        pair.append(np.repeat(image[..., None], 3, axis=-1))
    return pair[0], pair[1]


@lru_cache(maxsize=8)
def _mower_view(height_m: float, pitch_down_deg: float, eye_right: float) -> tuple:
    """One eye's picture of the mower alone: (origin, rays, depth, gray, sensor noise)."""
    pitch = math.radians(pitch_down_deg)
    u, v = np.meshgrid(np.arange(640), np.arange(480))
    x, y = (u - CX) / FX, (v - CY) / FY
    # One unit of t along a ray is one metre of camera depth.
    ray = np.stack(
        [math.cos(pitch) - y * math.sin(pitch), x, -(math.sin(pitch) + y * math.cos(pitch))],
        axis=-1,
    )
    origin = np.array([0.0, eye_right, height_m])
    with np.errstate(divide="ignore"):
        t = np.where(ray[..., 2] < 0.0, -height_m / ray[..., 2], np.inf)
    surface = np.zeros(t.shape, np.int64)
    for index, (lo, hi) in enumerate(MOWER, start=1):
        hit = _box(origin, ray, np.array(lo), np.array(hi))
        surface[hit < t] = index
        t = np.minimum(t, hit)
    far = ~(t <= 40.0)
    point = origin + np.where(far, 0.0, t)[..., None] * ray
    point[far] = 3.0 * ray[far] / np.linalg.norm(ray[far], axis=-1, keepdims=True)
    gray = _paint(point, surface)
    sensor = np.random.default_rng(int(eye_right * 100) + 1).normal(0.0, 2.0, t.shape)
    return origin, ray, t, gray, sensor


def _paint(point: np.ndarray, surface: np.ndarray | int) -> np.ndarray:
    """The gray level of each 3-D point: three octaves of noise, a shade per surface."""
    texture = 0.5 * _noise(point, 0.03, 3) + 0.3 * _noise(point, 0.09, 5)
    texture += 0.2 * _noise(point, 0.3, 7)
    return 128.0 + (texture - 0.5) * 320.0 + (np.asarray(surface) % 5) * 4


def _noise(point: np.ndarray, cell: float, seed: int) -> np.ndarray:
    """Trilinear value noise in 0..1 on a lattice of ``cell`` metres."""
    scaled = point / cell
    base = np.floor(scaled)
    frac = scaled - base
    lattice = base.astype(np.int64) @ np.array([374761393, 668265263, 2147483647])
    lattice += seed * 1274126177
    out = 0.0
    for dx in (0, 1):
        wx = frac[..., 0] if dx else 1.0 - frac[..., 0]
        for dy in (0, 1):
            wy = frac[..., 1] if dy else 1.0 - frac[..., 1]
            for dz in (0, 1):
                wz = frac[..., 2] if dz else 1.0 - frac[..., 2]
                h = lattice + (dx * 374761393 + dy * 668265263 + dz * 2147483647)
                h &= 0xFFFFFFFF
                h = ((h ^ (h >> 13)) * 1103515245) & 0xFFFFFFFF
                out = out + wx * wy * wz * (((h ^ (h >> 16)) & 0xFFFF) / 65535.0)
    return out


def _box(origin: np.ndarray, ray: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The ray parameter where each ray enters an axis-aligned box (inf for a miss)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        first = (lo - origin) / ray
        second = (hi - origin) / ray
    near = np.nanmax(np.minimum(first, second), axis=-1)
    far = np.nanmin(np.maximum(first, second), axis=-1)
    return np.where((far >= near) & (near > 0.0), near, np.inf)


def _cylinder(
    origin: np.ndarray,
    ray: np.ndarray,
    forward: float,
    right: float,
    radius: float,
    height: float,
) -> np.ndarray:
    """The ray parameter where each ray meets an upright cylinder standing on the ground."""
    ox, oy = origin[0] - forward, origin[1] - right
    a = ray[..., 0] ** 2 + ray[..., 1] ** 2
    b = 2.0 * (ox * ray[..., 0] + oy * ray[..., 1])
    disc = b * b - 4.0 * a * (ox * ox + oy * oy - radius * radius)
    with np.errstate(invalid="ignore"):
        side = (-b - np.sqrt(disc)) / (2.0 * a)
    up = origin[2] + side * ray[..., 2]
    side = np.where((disc >= 0.0) & (side > 0.0) & (up >= 0.0) & (up <= height), side, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        top = (height - origin[2]) / ray[..., 2]
    across = origin[0] + top * ray[..., 0] - forward
    along = origin[1] + top * ray[..., 1] - right
    top = np.where((top > 0.0) & (across**2 + along**2 <= radius**2), top, np.inf)
    return np.minimum(side, top)
