"""A chessboard drawn through a known lens from a known place, for the calibration tools' tests.

Every pixel's ray goes through OpenCV's lens model to the board's plane, so nothing of the tools or
of the shared ground geometry (backend/src/nav/camera_ground.py) is used to make the picture.

OpenCV is on the machines that calibrate but is no dependency of the project: a test file that takes
``cv2`` from here is skipped where it is missing."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")


def lens(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """OpenCV's camera matrix; the centre here is counted from the picture's edge."""
    return np.array([[fx, 0.0, cx - 0.5], [0.0, fy, cy - 0.5], [0.0, 0.0, 1.0]])


class Eye:
    """One camera: ``k`` as ``lens`` makes it, ``d`` its distortion, ``size`` (width, height)."""

    def __init__(self, k: np.ndarray, d: np.ndarray, size: tuple[int, int]) -> None:
        self.size = size
        u, v = np.meshgrid(np.arange(size[0] * 2) / 2 - 0.25, np.arange(size[1] * 2) / 2 - 0.25)
        pixels = np.stack([u, v], axis=-1).reshape(-1, 1, 2)
        end = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
        if hasattr(cv2, "undistortPointsIter"):  # OpenCV 4
            flat = cv2.undistortPointsIter(pixels, k, d, None, None, end)
        else:
            flat = cv2.undistortPoints(pixels, k, d, criteria=end)
        flat = flat.reshape(-1, 2)
        self.rays = np.column_stack([flat, np.ones(len(flat))])

    def see(self, axes: np.ndarray, at: np.ndarray, square: float, middle=(0.0, 0.0)) -> np.ndarray:
        """A board of 10 x 7 squares in the plane z = 0, its middle at ``middle``. ``axes``: the
        camera's right, down and forward axes as columns; ``at``: where the camera is."""
        ways = self.rays @ axes.T
        with np.errstate(divide="ignore", invalid="ignore"):
            far = np.where(ways[:, 2] * at[2] < 0, -at[2] / ways[:, 2], np.nan)
            x = (at[0] + far * ways[:, 0] - middle[0]) / square + 5
            y = (at[1] + far * ways[:, 1] - middle[1]) / square + 3.5
            paper = (x > -1) & (x < 11) & (y > -1) & (y < 8)
            board = (x > 0) & (x < 10) & (y > 0) & (y < 7)
        dark = board & ((np.floor(np.nan_to_num(x)) + np.floor(np.nan_to_num(y))) % 2 == 0)
        grey = np.where(dark, 25.0, np.where(paper, 235.0, 120.0))
        width, height = self.size
        grey = grey.reshape(height, 2, width, 2).mean(axis=(1, 3))
        return cv2.GaussianBlur(grey, (0, 0), 0.6).astype(np.uint8)

    def see_held(self, turn: np.ndarray, middle: np.ndarray, square: float) -> np.ndarray:
        """A board held in front of the camera: turned by ``turn``, its middle at ``middle`` in
        the camera's axes (right, down, forward)."""
        return self.see(turn.T, -turn.T @ middle, square)


def jpeg(grey: np.ndarray, quality: int, stretch: int | None = None) -> bytes:
    """The picture as a JPEG; ``stretch``: resized to that square, as /npu-frame does it."""
    picture = Image.fromarray(grey).convert("RGB")
    if stretch:
        picture = picture.resize((stretch, stretch), Image.Resampling.BILINEAR)
    out = io.BytesIO()
    picture.save(out, format="JPEG", quality=quality)
    return out.getvalue()
