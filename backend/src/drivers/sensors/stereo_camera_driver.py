"""Stereo Camera Driver for ELP-USB960P2CAM-V90.

Provides async lifecycle management and frame capture for the USB stereo camera.
SIM_MODE yields synthetic stereo frames for testing without hardware.

The stereo camera outputs a combined 2560x960 frame (1280x960 per eye). It is a colour sensor
that offers only MJPG (``v4l2-ctl --list-formats-ext``), which OpenCV decodes to BGR as it is.

The camera keeps its UVC picture controls (gain, gamma, sharpness, ...) until it loses power, so a
picture is only as good as what the last session left in it. ``camera.stereo.controls`` in
config/hardware.yaml names the values written each time the camera is opened.
"""

from __future__ import annotations

import errno
import logging
import os
import struct
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ...core.simulation import is_simulation_mode
from ..base import HardwareDriver

logger = logging.getLogger(__name__)

# Try to import OpenCV
try:
    import cv2

    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False

#: V4L2 control ids (linux/v4l2-controls.h): the hex ids ``v4l2-ctl --list-ctrls`` prints for
#: this camera. The ``controls`` of config/hardware.yaml are named after them.
V4L2_CONTROLS: dict[str, int] = {
    "brightness": 0x00980900,
    "contrast": 0x00980901,
    "saturation": 0x00980902,
    "hue": 0x00980903,
    "white_balance_automatic": 0x0098090C,
    "gamma": 0x00980910,
    "gain": 0x00980913,
    "sharpness": 0x0098091B,
    "backlight_compensation": 0x0098091C,
    "auto_exposure": 0x009A0901,  # menu: 1 manual, 3 automatic (aperture priority)
    "exposure_time_absolute": 0x009A0902,  # 100 us units; only read while exposure is manual
}
_VIDIOC_G_CTRL = 0xC008561B  # _IOWR('V', 27, struct v4l2_control)
_VIDIOC_S_CTRL = 0xC008561C  # _IOWR('V', 28, struct v4l2_control)
_VIDIOC_QUERYCTRL = 0xC0445624  # _IOWR('V', 36, struct v4l2_queryctrl)
#: struct v4l2_queryctrl: id, type, name[32], minimum, maximum, step, default_value, flags,
#: reserved[2]
_QUERYCTRL = struct.Struct("=II32siiiiI8x")
_CTRL_FLAG_DISABLED = 0x0001


def _open_for_controls(path: str) -> int:
    """A file descriptor on the device for control ioctls only (it never streams)."""
    return os.open(path, os.O_RDWR | os.O_NONBLOCK)


def _close_for_controls(fd: int) -> None:
    os.close(fd)


def _control_ioctl(fd: int, request: int, control_id: int, value: int = 0) -> int:
    """One VIDIOC_G_CTRL / VIDIOC_S_CTRL on ``fd``: the control's value after the call."""
    import fcntl  # Linux only: imported where it is used

    buffer = bytearray(struct.pack("Ii", control_id, value))
    fcntl.ioctl(fd, request, buffer)
    return int(struct.unpack("Ii", bytes(buffer))[1])


def _query_control(fd: int, control_id: int) -> tuple[int, int, int, int]:
    """VIDIOC_QUERYCTRL on ``fd``: the control's ``(minimum, maximum, step, default)``.

    Raises ``OSError`` for a control the camera does not have or has disabled.
    """
    import fcntl  # Linux only: imported where it is used

    buffer = bytearray(_QUERYCTRL.size)
    _QUERYCTRL.pack_into(buffer, 0, control_id, 0, b"", 0, 0, 0, 0, 0)
    fcntl.ioctl(fd, _VIDIOC_QUERYCTRL, buffer)
    _id, _type, _name, minimum, maximum, step, default, flags = _QUERYCTRL.unpack(bytes(buffer))
    if flags & _CTRL_FLAG_DISABLED:
        raise OSError(errno.EINVAL, "the control is disabled")
    return minimum, maximum, step, default


@dataclass
class StereoFrame:
    """Container for stereo camera frame data."""

    left: np.ndarray  # 1280x960 BGR
    right: np.ndarray  # 1280x960 BGR
    combined: np.ndarray  # 2560x960 BGR
    timestamp: float
    frame_id: int


@dataclass(frozen=True)
class _SimScene:
    """What the simulated pair is made of (built once per eye size, see ``_sim_scene_for``)."""

    ground: np.ndarray  # (h, w, 3) uint8 textured ground
    box: np.ndarray  # (box_h, box_w, 3) uint8 texture of the box
    grain: np.ndarray  # (h, w, 1) uint8 0..10 sensor grain, shifted per eye and frame
    ground_disparity: int  # px the ground sits further left in the right eye
    box_disparity: int  # px the box does: more than the ground, so it is nearer


class StereoCameraDriver(HardwareDriver):
    """Driver for ELP-USB960P2CAM-V90 stereo camera.

    Captures synchronized stereo frames at 2560x960 resolution.
    Supports SIM_MODE for testing without hardware.
    """

    # Default camera settings
    DEFAULT_WIDTH = 2560
    DEFAULT_HEIGHT = 960
    DEFAULT_FPS = 30
    DEFAULT_DEVICE_PATH = "/dev/v4l/by-id/usb-3D_USB_Camera_3D_USB_Camera-video-index0"

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config=config)
        self._device_path = str((config or {}).get("device_path") or self.DEFAULT_DEVICE_PATH)
        self._width: int = config.get("width", self.DEFAULT_WIDTH) if config else self.DEFAULT_WIDTH
        self._height: int = (
            config.get("height", self.DEFAULT_HEIGHT) if config else self.DEFAULT_HEIGHT
        )
        self._fps: int = config.get("framerate", self.DEFAULT_FPS) if config else self.DEFAULT_FPS

        self._controls: dict[str, int] = {
            str(name): int(value) for name, value in ((config or {}).get("controls") or {}).items()
        }
        #: What the last :meth:`apply_controls` did: ``{"applied": {name: value the camera holds},
        #: "failed": {name: why}}``; None until the camera has been opened with controls set.
        self.control_report: dict[str, dict[str, Any]] | None = None

        self._cap: Any = None  # cv2.VideoCapture
        self._frame_count: int = 0
        self._last_frame: StereoFrame | None = None
        self._last_capture_time: float | None = None
        self._sim_cycle: int = 0
        self._sim_scene: _SimScene | None = None
        self._sim_rng = np.random.default_rng(7)

    async def initialize(self) -> None:
        """Initialize stereo camera hardware."""
        if is_simulation_mode():
            self.initialized = True
            return

        if not OPENCV_AVAILABLE:
            raise RuntimeError("OpenCV not available for stereo camera")

        if not self._device_path or not Path(self._device_path).exists():
            raise RuntimeError(f"Stereo camera not found at {self._device_path}")

        api_preference = getattr(cv2, "CAP_V4L2", getattr(cv2, "CAP_ANY", 0))
        self._cap = cv2.VideoCapture(self._device_path, api_preference)

        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open stereo camera at {self._device_path}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self._cap.set(cv2.CAP_PROP_FPS, self._fps)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if actual_w != self._width or actual_h != self._height:
            self._cap.release()
            self._cap = None
            raise RuntimeError(
                f"Stereo camera resolution mismatch: expected {self._width}x{self._height}, "
                f"got {actual_w}x{actual_h}"
            )

        ret, frame = self._cap.read()
        if (
            not ret
            or frame is None
            or frame.shape[1] < self._width
            or frame.shape[0] < self._height
        ):
            self._cap.release()
            self._cap = None
            raise RuntimeError(
                f"Stereo camera at {self._device_path} failed its "
                f"{self._width}x{self._height} probe"
            )

        self.apply_controls()
        self.initialized = True

    def apply_controls(self) -> dict[str, dict[str, Any]] | None:
        """Write ``camera.stereo.controls`` to the camera and read each value back.

        The camera keeps its picture controls until it loses power, so this is what puts the
        picture in a known state whatever an earlier session left. The device is opened a second
        time inside this process (the owner's), for control ioctls only: it never streams from
        that handle. A control the camera refuses, or holds at another value than asked, is
        reported in ``failed``; nothing here stops the camera opening. None when no controls are
        configured, or in simulation.
        """
        if not self._controls or is_simulation_mode():
            return None
        applied: dict[str, Any] = {}
        failed: dict[str, str] = {}
        try:
            fd = _open_for_controls(self._device_path)
        except OSError as exc:
            reason = f"the device cannot be opened for controls: {exc}"
            self.control_report = {
                "applied": applied,
                "failed": {name: reason for name in self._controls},
            }
            logger.warning("Stereo camera controls not applied: %s", exc)
            return self.control_report
        try:
            for name, wanted in self._controls.items():
                control_id = V4L2_CONTROLS.get(name)
                if control_id is None:
                    failed[name] = "not a control this driver knows"
                    continue
                try:
                    _control_ioctl(fd, _VIDIOC_S_CTRL, control_id, wanted)
                    held = _control_ioctl(fd, _VIDIOC_G_CTRL, control_id)
                except OSError as exc:
                    failed[name] = f"the camera refused it: {exc}"
                    continue
                if held == wanted:
                    applied[name] = held
                else:
                    failed[name] = f"asked for {wanted}, the camera holds {held}"
        finally:
            _close_for_controls(fd)
        self.control_report = {"applied": applied, "failed": failed}
        if failed:
            logger.warning("Stereo camera controls not all applied: %s", failed)
        else:
            logger.info("Stereo camera controls applied: %s", applied)
        return self.control_report

    @property
    def baseline_controls(self) -> dict[str, int]:
        """``camera.stereo.controls`` of config/hardware.yaml: what :meth:`apply_controls` writes
        on open, and so the value to fall back on when the camera does not report its default."""
        return dict(self._controls)

    def control_ranges(self, names: Iterable[str] | None = None) -> dict[str, tuple[int, int, int]]:
        """``{name: (minimum, default, maximum)}`` as the camera itself reports them
        (VIDIOC_QUERYCTRL, on a descriptor opened for controls only: no subprocess, and no wait on
        a device that is streaming). A control the camera does not report is absent; ``{}`` in
        simulation or when the device cannot be opened."""
        if is_simulation_mode():
            return {}
        wanted = [
            name
            for name in (names if names is not None else V4L2_CONTROLS)
            if name in V4L2_CONTROLS
        ]
        try:
            fd = _open_for_controls(self._device_path)
        except OSError:
            return {}
        found: dict[str, tuple[int, int, int]] = {}
        try:
            for name in wanted:
                try:
                    low, high, _step, default = _query_control(fd, V4L2_CONTROLS[name])
                except OSError:
                    continue
                found[name] = (low, default, high)
        finally:
            _close_for_controls(fd)
        return found

    async def start(self) -> None:
        """Start camera capture."""
        if not self.initialized:
            raise RuntimeError("Camera not initialized")
        self.running = True

    async def stop(self) -> None:
        """Stop camera and release resources."""
        self.running = False
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    async def health_check(self) -> dict[str, Any]:
        """Return camera health status."""
        return {
            "sensor": "stereo_camera",
            "model": "ELP-USB960P2CAM-V90",
            "initialized": self.initialized,
            "running": self.running,
            "device_path": self._device_path,
            "resolution": f"{self._width}x{self._height}",
            "frame_count": self._frame_count,
            "last_capture_age_s": (
                (time.time() - self._last_capture_time) if self._last_capture_time else None
            ),
            "simulation": is_simulation_mode(),
            "controls": self.control_report,
        }

    async def capture(self) -> StereoFrame | None:
        """Capture a stereo frame (``read``: this blocks for one camera frame time)."""
        return self.read()

    def read(self) -> StereoFrame | None:
        """Capture a stereo frame, blocking until the camera delivers one.

        The camera service, the camera's only owner, calls this on a worker thread so the
        read never holds up its event loop.

        Returns:
            StereoFrame with left, right, and combined images, or None on failure.
        """
        if not self.initialized:
            return None

        if is_simulation_mode():
            return self._generate_sim_frame()

        if self._cap is None or not self._cap.isOpened():
            return None

        ret, frame = self._cap.read()
        if not ret or frame is None:
            return None

        # Split into left/right
        mid = frame.shape[1] // 2
        left = frame[:, :mid].copy()
        right = frame[:, mid:].copy()

        self._frame_count += 1
        self._last_capture_time = time.time()

        stereo_frame = StereoFrame(
            left=left,
            right=right,
            combined=frame,
            timestamp=self._last_capture_time,
            frame_id=self._frame_count,
        )
        self._last_frame = stereo_frame

        return stereo_frame

    def _sim_scene_for(self, h: int, w: int) -> _SimScene:
        """The simulation's fixed scene, built once per eye size: textured ground plus the
        texture of one box. A smooth gradient has nothing for a stereo matcher to lock onto, so
        the ground and the box are random patchwork (coarse blocks, fine blocks, grain)."""
        scene = self._sim_scene
        if scene is not None and scene.ground.shape[:2] == (h, w):
            return scene
        rng = np.random.default_rng(20261212)
        fine = max(2, w // 320)

        def field(rows: int, cols: int, block: int) -> np.ndarray:
            cells = rng.integers(0, 256, (rows // block + 1, cols // block + 1), dtype=np.uint8)
            return np.repeat(np.repeat(cells, block, axis=0), block, axis=1)[:rows, :cols]

        def patchwork(rows: int, cols: int, colour: tuple[int, int, int]) -> np.ndarray:
            """BGR uint8 texture: three block sizes blended, tinted, capped at 245 so up to 10
            levels of grain can be added without wrapping."""
            grey = (
                45 * field(rows, cols, 4 * fine).astype(np.uint16)
                + 35 * field(rows, cols, 2 * fine)
                + 20 * field(rows, cols, max(1, fine // 2))
            ) // 100
            return np.stack([np.minimum(grey * c // 255, 245) for c in colour], axis=-1).astype(
                np.uint8
            )

        box_disparity = max(2, round(w * 0.028))
        box_h = min(h, max(4, h * 38 // 100))
        box_w = min(max(w - box_disparity - 1, 1), max(4, w * 25 // 100))
        scene = _SimScene(
            ground=patchwork(h, w, (110, 245, 150)),
            box=patchwork(box_h, box_w, (80, 140, 245)),
            grain=rng.integers(0, 11, (h, w, 1), dtype=np.uint8),
            ground_disparity=max(1, round(w * 0.009)),
            box_disparity=box_disparity,
        )
        self._sim_scene = scene
        return scene

    def _generate_sim_frame(self) -> StereoFrame:
        """Generate a simulated stereo pair with real parallax.

        Textured ground sits ``ground_disparity`` px further left in the right eye than in the
        left (about 1 % of the eye's width); a box that drifts left and right sits
        ``box_disparity`` px (about 2.8 %): nearer. Each eye gets its own sensor grain. So a
        stereo matcher finds two known disparities, and the box's moves with it.
        """
        h, w = self._height, self._width // 2
        scene = self._sim_scene_for(h, w)
        box_h, box_w = scene.box.shape[:2]
        gd, bd = scene.ground_disparity, scene.box_disparity

        left = scene.ground.copy()
        right = np.roll(scene.ground, -gd, axis=1)  # right(x - d) = left(x)

        # The box drifts about its place; its left edge stays where both eyes can hold it.
        x0 = int(w * 0.35 + w * 0.12 * np.sin(self._sim_cycle / 25))
        x0 = min(max(x0, bd), w - box_w)
        y0 = min(h // 3, h - box_h)
        left[y0 : y0 + box_h, x0 : x0 + box_w] = scene.box
        right[y0 : y0 + box_h, x0 - bd : x0 - bd + box_w] = scene.box

        # Each eye's own grain: the shared field read at a different offset per eye and frame.
        for eye in (left, right):
            dy, dx = (int(v) for v in self._sim_rng.integers(0, 64, 2))
            eye += np.roll(scene.grain, (dy, dx), axis=(0, 1))

        combined = np.hstack([left, right])

        self._sim_cycle += 1
        self._frame_count += 1
        self._last_capture_time = time.time()

        stereo_frame = StereoFrame(
            left=left,
            right=right,
            combined=combined,
            timestamp=self._last_capture_time,
            frame_id=self._frame_count,
        )
        self._last_frame = stereo_frame

        return stereo_frame

    @property
    def last_frame(self) -> StereoFrame | None:
        """Get the most recently captured frame."""
        return self._last_frame

    @property
    def frame_count(self) -> int:
        """Get total frames captured."""
        return self._frame_count


__all__ = ["StereoCameraDriver", "StereoFrame"]
