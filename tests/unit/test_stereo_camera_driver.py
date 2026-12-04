"""Unit tests for stereo camera driver."""

from __future__ import annotations

import os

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
