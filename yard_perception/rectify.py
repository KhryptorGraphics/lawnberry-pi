"""Where a pixel of the raw left picture lies in the rectified one the depth grid is of.

The Pi ranges its Hailo's boxes and the Thor its own boxes in the same grid, so both map
through this one function. ``k`` and ``d`` are the left lens, ``r1`` and ``p1`` the turn and
projection ``cv2.stereoRectify`` gives for the calibration.
"""

from __future__ import annotations

from typing import Any


def locate(
    k: Any, d: Any, r1: Any, p1: Any, u: float, v: float
) -> tuple[float, float, float, float, float]:
    """``(u, v)`` of the raw pixel in the rectified picture, its ray ``(x, y)`` at ``z = 1``
    in the camera's frame, and that ray's length along the rectified axis (what a rectified
    depth is measured along)."""
    import cv2
    import numpy as np

    a, b = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), k, d)[0, 0]
    x, y, z = r1 @ (a, b, 1.0)
    return (
        float(p1[0, 0] * x / z + p1[0, 2]),
        float(p1[1, 1] * y / z + p1[1, 2]),
        float(a),
        float(b),
        float(z),
    )


__all__ = ["locate"]
