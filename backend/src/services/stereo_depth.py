"""The stereo pair as a colourised disparity map: the dashboard's "depth" view.

The ELP USB stereo camera delivers one frame with the left eye beside the right. For every spot
both eyes see, the spot sits a few pixels further left in the right eye than in the left one; that
shift (the *disparity*) is large for what is close and small for what is far. This module finds it
with OpenCV's semi-global block matcher and paints it: red/yellow is close, blue is far, black is
"the eyes did not agree here".

What this is not. It is a VIEW of relative depth, not a range finder:

* There is no calibration. ``config/hardware.yaml`` holds no intrinsics, no baseline and no
  distortion model (the baseline is still unmeasured), so the eyes are matched exactly as the
  camera delivers them, UNRECTIFIED, and the result is in pixels of disparity, never metres. Lens
  distortion and any vertical offset between the eyes cost matches; they are not corrected here.
* A textureless wall, a dark or clipped patch, or a very near object has nothing to match: those
  pixels are black, never blue, and :attr:`DepthResult.valid_fraction` says how much of the
  picture matched.

CPU is bounded by construction: the eyes are shrunk to ``DepthSettings.work_width`` before matching
(480 px wide, a quarter of the pixels of a 1280 px eye) and the caller (the camera service) computes
a frame only when a viewer asks for one, at most ``STEREO_DEPTH_MAX_FPS`` times a second.

OpenCV is imported inside the functions that need it, so this module imports on a machine without
it; ``compute_depth`` then raises :class:`DepthUnavailable` with the reason.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "DEFAULT_SETTINGS",
    "DepthResult",
    "DepthSettings",
    "DepthUnavailable",
    "StereoDepth",
    "colorize_disparity",
    "depth_legend",
]


class DepthUnavailable(RuntimeError):
    """Depth cannot be computed here (OpenCV is missing); the message says why."""


@dataclass(frozen=True)
class DepthSettings:
    """How a pair is matched. The defaults are the Pi 5's budget (see the module docstring)."""

    #: Width of the eyes as the matcher sees them. 480 matches a 1280x960 eye at 0.375x: the
    #: INTER_AREA shrink also averages the camera's grain away before any matching happens.
    work_width: int = 480
    #: Disparity search range at ``work_width``, a multiple of 16. 48 px covers spots down to
    #: about a tenth of the picture's width apart between the eyes; closer ones have no match.
    num_disparities: int = 48
    #: Matching window (odd). 5 keeps edges; the shrink already removed the pixel-level noise.
    block_size: int = 5
    #: A match must beat the runner-up by this many percent (rejects ambiguous spots).
    uniqueness_ratio: int = 10
    #: Connected patches smaller than this many pixels are noise, not surfaces (blanked).
    speckle_window: int = 60
    #: Largest left-to-right disagreement (pixels) before a match is thrown out as an occlusion.
    disp12_max_diff: int = 1
    #: Mean horizontal gradient (Sobel response over one window) below which a spot is flat: a
    #: dark, clipped or blank patch, which the matcher would otherwise report as "far" (zero
    #: disparity) when it simply cannot tell. Such spots are black, not blue.
    min_texture: int = 6

    def __post_init__(self) -> None:
        if self.work_width < 64:
            raise ValueError("work_width must be at least 64 pixels")
        if self.num_disparities < 16 or self.num_disparities % 16:
            raise ValueError("num_disparities must be a positive multiple of 16")
        if self.block_size < 3 or self.block_size % 2 == 0:
            raise ValueError("block_size must be odd and at least 3")
        if self.min_texture < 0:
            raise ValueError("min_texture cannot be negative")


DEFAULT_SETTINGS = DepthSettings()


@dataclass(frozen=True)
class DepthResult:
    """One computed depth frame."""

    #: The colourised map, BGR ``uint8`` ``(height, width, 3)`` at the matcher's working size.
    image: np.ndarray
    #: The disparity, ``int16`` at 1/16 pixel (OpenCV's fixed point), negative where unmatched.
    disparity16: np.ndarray
    #: The disparity the colour scale ends at (pixels at the working width).
    num_disparities: int
    #: Share of pixels that found a match, 0..1.
    valid_fraction: float
    #: How long matching and painting took, in milliseconds.
    compute_ms: float

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


# --- colour -----------------------------------------------------------------------------------

# Far to near, as RGB control points on 0..1. A turbo-like rainbow whose far end is a clear blue
# rather than near-black, so "far" is never confused with the black of "no match".
_RAMP = (
    (0.00, (58, 96, 234)),
    (0.18, (36, 164, 236)),
    (0.34, (30, 214, 178)),
    (0.50, (110, 238, 92)),
    (0.66, (226, 226, 48)),
    (0.82, (250, 144, 34)),
    (1.00, (214, 40, 28)),
)


def _build_lut() -> np.ndarray:
    """256 BGR colours, index 0 = far (small disparity), 255 = near (large disparity)."""
    stops = np.array([p for p, _ in _RAMP], dtype=np.float32)
    rgb = np.array([c for _, c in _RAMP], dtype=np.float32)
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    channels = [np.interp(x, stops, rgb[:, i]) for i in range(3)]
    lut_rgb = np.stack(channels, axis=1)
    return np.rint(lut_rgb[:, ::-1]).astype(np.uint8)  # RGB -> BGR


_LUT = _build_lut()


def colorize_disparity(disparity16: np.ndarray, num_disparities: int) -> np.ndarray:
    """Paint a fixed-point disparity map: BGR ``uint8`` of the same height and width.

    The scale is fixed (0 .. ``num_disparities`` pixels), not stretched to each frame, so a colour
    means the same disparity in every frame and the picture does not flicker as the scene changes.
    Unmatched pixels (negative disparity) are black.
    """
    if disparity16.ndim != 2:
        raise ValueError("a disparity map is two-dimensional")
    index = np.clip(
        disparity16.astype(np.float32) * (255.0 / (16.0 * num_disparities)), 0.0, 255.0
    ).astype(np.uint8)
    painted = _LUT[index]
    painted[disparity16 < 0] = 0
    return painted


def depth_legend(num_disparities: int = DEFAULT_SETTINGS.num_disparities) -> dict[str, Any]:
    """What the colours mean, for a client that draws its own key: the ramp, far to near."""
    return {
        "far": [int(v) for v in _LUT[0][::-1]],  # RGB
        "near": [int(v) for v in _LUT[255][::-1]],
        "unmatched": [0, 0, 0],
        "scale_px": int(num_disparities),
    }


# --- matching ---------------------------------------------------------------------------------


def _cv2() -> Any:
    try:
        import cv2
    except Exception as exc:  # ImportError, or an ABI mismatch with numpy
        raise DepthUnavailable(f"OpenCV is not available to compute depth: {exc}") from exc
    return cv2


class StereoDepth:
    """Computes depth frames. Not thread-safe: one worker thread owns an instance (the matcher
    keeps scratch buffers between frames, which is part of why it is fast)."""

    def __init__(self, settings: DepthSettings = DEFAULT_SETTINGS) -> None:
        self.settings = settings
        self._matcher: Any = None

    def _matcher_for(self, cv2: Any) -> Any:
        if self._matcher is None:
            s = self.settings
            self._matcher = cv2.StereoSGBM_create(
                minDisparity=0,
                numDisparities=s.num_disparities,
                blockSize=s.block_size,
                P1=8 * s.block_size * s.block_size,
                P2=32 * s.block_size * s.block_size,
                disp12MaxDiff=s.disp12_max_diff,
                preFilterCap=31,
                uniquenessRatio=s.uniqueness_ratio,
                speckleWindowSize=s.speckle_window,
                speckleRange=2,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
            )
        return self._matcher

    def _gray_at_work_size(self, cv2: Any, eye: np.ndarray) -> np.ndarray:
        height, width = eye.shape[:2]
        work_w = min(self.settings.work_width, width)
        work_h = max(1, int(round(height * work_w / width)))
        small = (
            eye
            if (work_w, work_h) == (width, height)
            else cv2.resize(eye, (work_w, work_h), interpolation=cv2.INTER_AREA)
        )
        if small.ndim == 2:
            return np.ascontiguousarray(small)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def _flat_spots(self, cv2: Any, left_g: np.ndarray) -> np.ndarray:
        """Boolean map of spots with too little texture to match (see ``min_texture``)."""
        gradient = cv2.convertScaleAbs(cv2.Sobel(left_g, cv2.CV_16S, 1, 0, ksize=3))
        window = self.settings.block_size
        return cv2.blur(gradient, (window, window)) < self.settings.min_texture

    def compute(self, left: np.ndarray, right: np.ndarray) -> DepthResult:
        """Match ``right`` against ``left`` (BGR or grey ``uint8``, same size).

        Raises :class:`DepthUnavailable` without OpenCV and ``ValueError`` for a bad pair.
        """
        if left.shape != right.shape or left.ndim not in (2, 3) or left.dtype != np.uint8:
            raise ValueError("the eyes must be uint8 images of one size")
        cv2 = _cv2()
        started = time.perf_counter()
        left_g = self._gray_at_work_size(cv2, left)
        right_g = self._gray_at_work_size(cv2, right)
        disparity16 = self._matcher_for(cv2).compute(left_g, right_g)
        flat = self._flat_spots(cv2, left_g)
        disparity16[flat] = -16  # OpenCV's own "no match" for minDisparity 0
        painted = colorize_disparity(disparity16, self.settings.num_disparities)
        return DepthResult(
            image=painted,
            disparity16=disparity16,
            num_disparities=self.settings.num_disparities,
            valid_fraction=float(np.count_nonzero(disparity16 >= 0)) / disparity16.size,
            compute_ms=(time.perf_counter() - started) * 1000.0,
        )
