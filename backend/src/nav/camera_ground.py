"""Where on the ground a point of the Pi Camera's picture is: the one geometry of the cut line.

Shared by the estimate on the Pi (``services/cutline_service.py``), the labeller of this mower's
own pictures (``workshop/cutline_autolabel.py``) and the calibration tool that measures it
(``scripts/camera_calibrate.py``). The numbers are ``camera`` in ``config/cutline.yaml``; what is
not measured is null there, and nothing is placed on the ground with it.

A picture is given in fractions of the frame, so the Alta's 320 x 320 stretch of the frame has the
same coordinates as the frame itself. The ground is the plane the mower stands on. Ground positions
are metres ahead of and to the left of the mower's turning point, the middle between its drive
wheels (``nav/mower_outline.py``). Pure: no service imports.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class Intrinsics(BaseModel):
    """The lens, in pixels of the camera frame, from ``scripts/camera_calibrate.py lens``."""

    model_config = ConfigDict(extra="forbid")

    fx: float = Field(gt=0)
    fy: float = Field(gt=0)
    cx: float
    cy: float
    distortion: tuple[float, float, float, float, float] = Field(
        (0.0, 0.0, 0.0, 0.0, 0.0), description="k1, k2, p1, p2, k3 as OpenCV defines them"
    )


class Mount(BaseModel):
    """Where the camera is on the mower, from its turning point (x forward, y left)."""

    model_config = ConfigDict(extra="forbid")

    height_m: float = Field(gt=0, le=3.0)
    pitch_down_deg: float = Field(ge=0, lt=90)
    yaw_deg: float = Field(0.0, ge=-90, le=90, description="Positive: turned to the left")
    roll_deg: float = Field(0.0, ge=-45, le=45, description="Positive: its right side is lower")
    forward_m: float = Field(0.0, ge=-3, le=3)
    left_m: float = Field(0.0, ge=-3, le=3)


class CameraConfig(BaseModel):
    """The Pi Camera v2 frame the Alta segments; unmeasured blocks are null."""

    model_config = ConfigDict(extra="forbid")

    frame: tuple[int, int] = (1920, 1080)
    intrinsics: Intrinsics | None = None
    mount: Mount | None = None
    hidden: list[list[tuple[float, float]]] | None = Field(
        None, description="Outlines, in fractions of the frame, of what is the mower itself"
    )
    look_ahead_m: float = Field(1.0, gt=0, le=10)


def _ideal(xy: np.ndarray, distortion: tuple[float, ...]) -> np.ndarray:
    """Normalised image points without the lens distortion (OpenCV's fixed-point iteration)."""
    k1, k2, p1, p2, k3 = distortion
    if not any(distortion):
        return xy
    x0, y0 = xy[..., 0], xy[..., 1]
    x, y = x0, y0
    for _ in range(12):
        r2 = x * x + y * y
        radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        x, y = (
            (x0 - 2.0 * p1 * x * y - p2 * (r2 + 2.0 * x * x)) / radial,
            (y0 - p1 * (r2 + 2.0 * y * y) - 2.0 * p2 * x * y) / radial,
        )
    return np.stack([x, y], axis=-1)


def ground_points(uv: np.ndarray, camera: CameraConfig) -> np.ndarray:
    """The ground points (x forward, y left, metres) seen at frame fractions ``uv`` (..., 2);
    NaN where the ray does not reach the ground (at or above the horizon). The camera must be
    calibrated and its mount measured."""
    intr, mount = camera.intrinsics, camera.mount
    if intr is None or mount is None:
        raise ValueError("the camera is not calibrated or its mount is not measured")
    pixels = np.asarray(uv, dtype=float) * camera.frame
    seen = _ideal((pixels - (intr.cx, intr.cy)) / (intr.fx, intr.fy), intr.distortion)
    roll, pitch, yaw = np.radians([mount.roll_deg, mount.pitch_down_deg, mount.yaw_deg])
    right = seen[..., 0] * np.cos(roll) - seen[..., 1] * np.sin(roll)
    down = seen[..., 0] * np.sin(roll) + seen[..., 1] * np.cos(roll)
    # Camera axes in the mower frame: forward z, image right x (= -y), image down y.
    ahead = np.cos(pitch) - down * np.sin(pitch)
    fall = np.sin(pitch) + down * np.cos(pitch)
    reach = mount.height_m / np.where(fall > 1e-6, fall, np.nan)
    x = ahead * np.cos(yaw) + right * np.sin(yaw)
    y = ahead * np.sin(yaw) - right * np.cos(yaw)
    return np.stack([mount.forward_m + reach * x, mount.left_m + reach * y], axis=-1)


def ground_point(u: float, v: float, camera: CameraConfig) -> tuple[float, float] | None:
    """One point of ``ground_points``; None when it is not on the ground or not known."""
    if camera.intrinsics is None or camera.mount is None:
        return None
    x, y = ground_points(np.array([u, v]), camera)
    return None if np.isnan(x) else (float(x), float(y))


__all__ = ["CameraConfig", "Intrinsics", "Mount", "ground_point", "ground_points"]
