"""Unit tests for stereo camera driver."""

from __future__ import annotations

import os

import numpy as np
import pytest


@pytest.mark.asyncio
async def test_stereo_camera_driver_sim_mode_initializes():
    """Test that driver initializes in SIM_MODE."""
    os.environ["SIM_MODE"] = "1"

    from backend.src.drivers.sensors.stereo_camera_driver import StereoCameraDriver

    driver = StereoCameraDriver()
    await driver.initialize()

    assert driver.initialized is True


@pytest.mark.asyncio
async def test_stereo_camera_driver_sim_mode_captures_frame():
    """Test that driver captures frames in SIM_MODE."""
    os.environ["SIM_MODE"] = "1"

    from backend.src.drivers.sensors.stereo_camera_driver import StereoCameraDriver

    driver = StereoCameraDriver()
    await driver.initialize()
    await driver.start()

    frame = await driver.capture()

    assert frame is not None
    assert frame.combined.shape == (960, 2560, 3)
    assert frame.left.shape == (960, 1280, 3)
    assert frame.right.shape == (960, 1280, 3)
    assert frame.frame_id == 1

    await driver.stop()


@pytest.mark.asyncio
async def test_stereo_camera_driver_health_check():
    """Test health check returns expected fields."""
    os.environ["SIM_MODE"] = "1"

    from backend.src.drivers.sensors.stereo_camera_driver import StereoCameraDriver

    driver = StereoCameraDriver()
    await driver.initialize()
    await driver.start()

    # Capture a frame first
    await driver.capture()

    health = await driver.health_check()

    assert health["sensor"] == "stereo_camera"
    assert health["model"] == "ELP-USB960P2CAM-V90"
    assert health["initialized"] is True
    assert health["running"] is True
    assert health["simulation"] is True
    assert health["frame_count"] == 1
    assert health["last_capture_age_s"] is not None

    await driver.stop()


@pytest.mark.asyncio
async def test_stereo_camera_driver_multiple_captures():
    """Test multiple frame captures increment frame count."""
    os.environ["SIM_MODE"] = "1"

    from backend.src.drivers.sensors.stereo_camera_driver import StereoCameraDriver

    driver = StereoCameraDriver()
    await driver.initialize()
    await driver.start()

    for i in range(5):
        frame = await driver.capture()
        assert frame.frame_id == i + 1

    assert driver.frame_count == 5

    await driver.stop()


@pytest.mark.asyncio
async def test_stereo_driver_uses_configured_path_and_framerate(tmp_path, monkeypatch):
    import backend.src.drivers.sensors.stereo_camera_driver as camera_module

    class FakeFrame:
        shape = (960, 2560, 3)

    class FakeCapture:
        def __init__(self):
            self.properties = {}

        def isOpened(self):
            return True

        def set(self, prop, value):
            self.properties[prop] = value
            return True

        def get(self, prop):
            return self.properties.get(prop, 0)

        def read(self):
            return True, FakeFrame()

        def release(self):
            pass

    class FakeCV2:
        CAP_PROP_FRAME_WIDTH = 1
        CAP_PROP_FRAME_HEIGHT = 2
        CAP_PROP_FPS = 3
        CAP_V4L2 = 4
        CAP_ANY = 0

        def __init__(self):
            self.capture = None
            self.device_path = None
            self.opened_paths = []

        def VideoCapture(self, device_path, _api_preference):
            self.device_path = device_path
            self.opened_paths.append(device_path)
            self.capture = FakeCapture()
            return self.capture

    device = tmp_path / "stereo-video"
    device.touch()
    fake_cv2 = FakeCV2()
    monkeypatch.setattr(camera_module, "cv2", fake_cv2, raising=False)
    monkeypatch.setattr(camera_module, "OPENCV_AVAILABLE", True)
    monkeypatch.setattr(camera_module, "is_simulation_mode", lambda: False)
    driver = camera_module.StereoCameraDriver(
        {"device_path": str(device), "width": 2560, "height": 960, "framerate": 60}
    )

    await driver.initialize()

    assert fake_cv2.device_path == str(device)
    assert fake_cv2.opened_paths == [str(device)]
    assert fake_cv2.capture.properties[FakeCV2.CAP_PROP_FPS] == 60
    await driver.stop()


# --- the simulated pair has real parallax ------------------------------------------------------


def _best_shift(left, right, rows, cols, mask=None, limit=60):
    """How many pixels further left the right eye holds what the left eye shows in this region:
    the shift with the smallest mean absolute difference (grey, brute force)."""
    grey_left = left.astype(np.int16).sum(axis=2) // 3
    grey_right = right.astype(np.int16).sum(axis=2) // 3
    best = None
    for shift in range(limit):
        a = grey_left[rows, cols]
        b = grey_right[rows, cols.start - shift : cols.stop - shift]
        diff = np.abs(a - b)
        score = float(diff[mask].mean() if mask is not None else diff.mean())
        if best is None or score < best[0]:
            best = (score, shift)
    return best[1]


@pytest.mark.asyncio
async def test_the_simulated_pair_has_a_ground_and_a_nearer_box_at_known_shifts(monkeypatch):
    """A stereo matcher needs texture and parallax: the gradient the simulation used to draw gave
    it neither. Here the ground sits ``ground_disparity`` px further left in the right eye and
    the box (red among green ground) ``box_disparity`` px: nearer, so a larger shift."""
    monkeypatch.setenv("SIM_MODE", "1")
    from backend.src.drivers.sensors.stereo_camera_driver import StereoCameraDriver

    driver = StereoCameraDriver()
    await driver.initialize()
    frame = driver.read()
    scene = driver._sim_scene
    assert frame.left.shape == frame.right.shape == (960, 1280, 3)
    assert scene.box_disparity > scene.ground_disparity

    ground = _best_shift(frame.left, frame.right, slice(800, 900), slice(100, 300))
    assert ground == scene.ground_disparity

    left = frame.left.astype(np.int16)
    box_pixels = left[..., 2] > left[..., 1] + 20  # the box is red; the ground is green
    rows = np.where(box_pixels.any(axis=1))[0]
    cols = np.where(box_pixels.any(axis=0))[0]
    region = (slice(rows[0] + 20, rows[-1] - 20), slice(cols[0] + 20, cols[-1] - 20))
    box = _best_shift(frame.left, frame.right, *region, limit=80)
    assert box == scene.box_disparity


@pytest.mark.asyncio
async def test_each_simulated_eye_has_its_own_grain_and_the_box_moves(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "1")
    from backend.src.drivers.sensors.stereo_camera_driver import StereoCameraDriver

    driver = StereoCameraDriver({"width": 640, "height": 240})
    await driver.initialize()
    first = driver.read()
    for _ in range(12):
        later = driver.read()
    ground = (slice(200, 230), slice(10, 60))
    # the same ground at the same place differs between the eyes (own grain, shifted) ...
    assert not np.array_equal(first.left[ground], first.right[ground])
    # ... and between frames, while the picture as a whole keeps its size and type
    assert not np.array_equal(first.left, later.left)
    assert later.combined.shape == (240, 640, 3) and later.combined.dtype == np.uint8
    assert later.frame_id == 13


@pytest.mark.asyncio
async def test_a_tiny_simulated_eye_still_gets_a_pair(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "1")
    from backend.src.drivers.sensors.stereo_camera_driver import StereoCameraDriver

    driver = StereoCameraDriver({"width": 64, "height": 24})
    await driver.initialize()
    frame = driver.read()
    assert frame.left.shape == (24, 32, 3) and frame.combined.shape == (24, 64, 3)


# --- the picture controls written when the camera opens ----------------------------------------

UVC_DEFAULTS = {
    "auto_exposure": 3,
    "gain": 1,
    "gamma": 100,
    "sharpness": 2,
    "contrast": 0,
    "saturation": 64,
}


class FakeCamera:
    """The control side of a UVC camera behind ``_control_ioctl``: what it holds, what it refuses
    (``OSError``) and what it clamps."""

    def __init__(self, held=None, refuses=(), clamps=None):
        from backend.src.drivers.sensors import stereo_camera_driver as module

        self.module = module
        self.values = {module.V4L2_CONTROLS[name]: value for name, value in (held or {}).items()}
        self.refuses = {module.V4L2_CONTROLS[name] for name in refuses}
        self.clamps = {module.V4L2_CONTROLS[name]: v for name, v in (clamps or {}).items()}
        self.opened: list[str] = []
        self.closed: list[int] = []
        self.written: list[tuple[int, int]] = []

    def open(self, path, flags):
        self.opened.append(path)
        return 77

    def close(self, fd):
        self.closed.append(fd)

    def ioctl(self, fd, request, control_id, value=0):
        assert fd == 77
        if request == self.module._VIDIOC_S_CTRL:
            if control_id in self.refuses:
                raise OSError(22, "Invalid argument")
            self.values[control_id] = self.clamps.get(control_id, value)
            self.written.append((control_id, value))
        return self.values.get(control_id, 0)


def _driver_with_camera(monkeypatch, camera, controls):
    from backend.src.drivers.sensors import stereo_camera_driver as module

    monkeypatch.setattr(module, "is_simulation_mode", lambda: False)
    monkeypatch.setattr(module, "_open_for_controls", lambda path: camera.open(path, 0))
    monkeypatch.setattr(module, "_close_for_controls", camera.close)
    monkeypatch.setattr(module, "_control_ioctl", camera.ioctl)
    return module.StereoCameraDriver({"device_path": "/dev/video-stereo", "controls": controls})


def test_the_configured_controls_are_written_and_read_back(monkeypatch):
    camera = FakeCamera(held={"gain": 8, "gamma": 300, "sharpness": 50, "auto_exposure": 1})
    driver = _driver_with_camera(monkeypatch, camera, UVC_DEFAULTS)
    report = driver.apply_controls()

    # what the camera had been left at is overwritten by the camera's own defaults
    assert report == {"applied": UVC_DEFAULTS, "failed": {}}
    assert driver.control_report is report
    assert camera.opened == ["/dev/video-stereo"] and camera.closed == [77]
    assert [c for c, _ in camera.written] == [camera.module.V4L2_CONTROLS[n] for n in UVC_DEFAULTS]


def test_a_control_the_camera_refuses_or_clamps_is_reported_and_the_rest_still_apply(monkeypatch):
    camera = FakeCamera(refuses=["sharpness"], clamps={"gamma": 120})
    driver = _driver_with_camera(monkeypatch, camera, {**UVC_DEFAULTS, "bogus": 5})
    report = driver.apply_controls()

    assert set(report["applied"]) == {"auto_exposure", "gain", "contrast", "saturation"}
    assert "refused" in report["failed"]["sharpness"]
    assert report["failed"]["gamma"] == "asked for 100, the camera holds 120"
    assert "not a control" in report["failed"]["bogus"]


def test_a_device_that_cannot_be_opened_for_controls_fails_them_all_and_nothing_raises(
    monkeypatch,
):
    camera = FakeCamera()

    def no_device(path, flags):
        raise OSError(13, "Permission denied")

    driver = _driver_with_camera(monkeypatch, camera, {"gain": 1, "gamma": 100})
    monkeypatch.setattr(camera.module, "_open_for_controls", lambda path: no_device(path, 0))
    report = driver.apply_controls()
    assert report["applied"] == {} and set(report["failed"]) == {"gain", "gamma"}
    assert "Permission denied" in report["failed"]["gain"]


def test_no_controls_configured_means_nothing_is_written_or_opened(monkeypatch):
    camera = FakeCamera()
    driver = _driver_with_camera(monkeypatch, camera, None)
    assert driver.apply_controls() is None
    assert camera.opened == [] and driver.control_report is None


def test_simulation_never_touches_a_device_for_controls(monkeypatch):
    camera = FakeCamera()
    driver = _driver_with_camera(monkeypatch, camera, UVC_DEFAULTS)
    monkeypatch.setattr(camera.module, "is_simulation_mode", lambda: True)
    assert driver.apply_controls() is None
    assert camera.opened == []


@pytest.mark.asyncio
async def test_opening_the_camera_writes_the_controls_after_the_probe_read(tmp_path, monkeypatch):
    import backend.src.drivers.sensors.stereo_camera_driver as camera_module

    events: list[str] = []

    class Frame:
        shape = (960, 2560, 3)

    class Capture:
        props: dict = {}

        def isOpened(self):
            return True

        def set(self, prop, value):
            self.props[prop] = value
            return True

        def get(self, prop):
            return self.props.get(prop, 0)

        def read(self):
            events.append("probe read")
            return True, Frame()

        def release(self):
            pass

    class Cv2:
        CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FPS = 1, 2, 3
        CAP_V4L2 = CAP_ANY = 0

        def VideoCapture(self, *_):
            return Capture()

    device = tmp_path / "video"
    device.touch()
    monkeypatch.setattr(camera_module, "cv2", Cv2(), raising=False)
    monkeypatch.setattr(camera_module, "OPENCV_AVAILABLE", True)
    monkeypatch.setattr(camera_module, "is_simulation_mode", lambda: False)
    camera = FakeCamera()
    monkeypatch.setattr(
        camera_module, "_open_for_controls", lambda path: events.append("controls") or 77
    )
    monkeypatch.setattr(camera_module, "_close_for_controls", camera.close)
    monkeypatch.setattr(camera_module, "_control_ioctl", camera.ioctl)

    driver = camera_module.StereoCameraDriver({"device_path": str(device), "controls": {"gain": 1}})
    await driver.initialize()
    assert events == ["probe read", "controls"]
    assert driver.initialized and driver.control_report["applied"] == {"gain": 1}
    assert (await driver.health_check())["controls"] == driver.control_report


def test_the_control_ioctl_speaks_v4l2(monkeypatch):
    """VIDIOC_{G,S}_CTRL carry a ``struct v4l2_control {u32 id; s32 value}``: the request
    numbers are _IOWR('V', 27/28, 8 bytes)."""
    import fcntl
    import struct

    from backend.src.drivers.sensors import stereo_camera_driver as module

    def iowr(number, size):  # linux/ioctl.h: dir=3 (read|write), size, type 'V', nr
        return (3 << 30) | (size << 16) | (ord("V") << 8) | number

    assert module._VIDIOC_G_CTRL == iowr(27, 8) and module._VIDIOC_S_CTRL == iowr(28, 8)
    seen = {}

    def fake_ioctl(fd, request, buffer):
        seen.update(fd=fd, request=request, sent=struct.unpack("Ii", bytes(buffer)))
        buffer[:] = struct.pack("Ii", 0, 41)  # the camera answers with the value it holds

    monkeypatch.setattr(fcntl, "ioctl", fake_ioctl)
    held = module._control_ioctl(9, module._VIDIOC_S_CTRL, module.V4L2_CONTROLS["gain"], 8)
    assert seen == {"fd": 9, "request": module._VIDIOC_S_CTRL, "sent": (0x00980913, 8)}
    assert held == 41


def test_the_control_names_are_the_ids_v4l2_ctl_prints():
    """Read from ``v4l2-ctl --list-ctrls`` on the Pi's stereo camera, 2026-12-12."""
    from backend.src.drivers.sensors.stereo_camera_driver import V4L2_CONTROLS

    assert V4L2_CONTROLS["gain"] == 0x00980913
    assert V4L2_CONTROLS["gamma"] == 0x00980910
    assert V4L2_CONTROLS["sharpness"] == 0x0098091B
    assert V4L2_CONTROLS["auto_exposure"] == 0x009A0901
    assert V4L2_CONTROLS["exposure_time_absolute"] == 0x009A0902


def test_the_shipped_hardware_yaml_names_only_known_controls_at_the_cameras_defaults():
    from pathlib import Path

    import yaml

    from backend.src.drivers.sensors.stereo_camera_driver import V4L2_CONTROLS
    from backend.src.models.hardware_config import CameraDeviceConfig

    root = Path(__file__).resolve().parents[2]
    raw = yaml.safe_load((root / "config" / "hardware.yaml").read_text())["camera"]["stereo"]
    controls = CameraDeviceConfig(**raw).controls
    assert controls and set(controls) <= set(V4L2_CONTROLS)
    # auto exposure on, and the gain/gamma/sharpness/contrast/saturation the camera declares as
    # its defaults (the values found on 2026-12-12 were gain 8, gamma 300, sharpness 50)
    assert controls["auto_exposure"] == 3
    for name, value in UVC_DEFAULTS.items():
        assert controls[name] == value
