from textwrap import dedent
from types import SimpleNamespace

import pytest

from backend.src.core.config_loader import ConfigLoader
from backend.src.services.websocket_hub import WebSocketHub


@pytest.mark.asyncio
async def test_stereo_yaml_configuration_reaches_driver(tmp_path, monkeypatch):
    monkeypatch.setenv("SIM_MODE", "1")
    (tmp_path / "hardware.yaml").write_text(
        dedent(
            """\
            camera:
              primary:
                type: picamera2
                width: 1920
                height: 1080
                framerate: 30
              stereo:
                enabled: true
                type: usb-stereo
                device_path: /dev/v4l/by-id/usb-3D_USB_Camera_3D_USB_Camera-video-index0
                width: 2560
                height: 960
                framerate: 60
            """
        )
    )
    (tmp_path / "limits.yaml").write_text("estop_latency_ms: 100\ntilt_cutoff_latency_ms: 200\n")

    hardware, _ = ConfigLoader(config_dir=str(tmp_path)).load()
    hub = WebSocketHub()
    hub.bind_app_state(SimpleNamespace(hardware_config=hardware))

    manager = await hub._ensure_sensor_manager()

    assert manager.stereo_camera.config["framerate"] == 60
    # The camera service, the camera's only owner, builds its driver from this section.
    from backend.src.drivers.sensors.stereo_camera_driver import StereoCameraDriver

    assert StereoCameraDriver(hardware.camera.stereo.model_dump(exclude_none=True))._fps == 60
    assert manager.stereo_camera.config["device_path"] == (
        "/dev/v4l/by-id/usb-3D_USB_Camera_3D_USB_Camera-video-index0"
    )


@pytest.mark.asyncio
async def test_primary_hardware_config_applies_before_camera_open(monkeypatch):
    from backend.src.models.hardware_config import (
        CameraConfig,
        CameraDeviceConfig,
        HardwareConfig,
    )
    from backend.src.services.camera_stream_service import CameraStreamService

    hardware = HardwareConfig(
        camera=CameraConfig(primary=CameraDeviceConfig(width=1920, height=1080, framerate=30))
    )

    class ConfigLoaderStub:
        def load(self):
            return hardware, None

    monkeypatch.setenv("SIM_MODE", "0")
    monkeypatch.setattr("backend.src.core.config_loader.ConfigLoader", ConfigLoaderStub)
    service = CameraStreamService(sim_mode=False)

    async def verify_camera_config():
        config = service.stream.configuration
        assert (config.width, config.height, config.framerate) == (1920, 1080, 30)
        return True

    async def no_ipc_server():
        return None

    monkeypatch.setattr(service, "_initialize_camera", verify_camera_config)
    monkeypatch.setattr(service, "_setup_ipc_server", no_ipc_server)

    assert await service.initialize()
    await service.shutdown()


@pytest.mark.asyncio
async def test_disabled_stereo_camera_stays_offline_without_driver(monkeypatch):
    import backend.src.drivers.sensors.stereo_camera_driver as camera_module
    from backend.src.models.sensor_data import SensorStatus
    from backend.src.services.sensor_manager import SensorManager

    def unexpected_driver(*_args, **_kwargs):
        raise AssertionError("disabled stereo camera must not create a hardware driver")

    async def unexpected_status():
        raise AssertionError("disabled stereo camera must not be asked for")

    from backend.src.services import camera_ipc_client

    monkeypatch.setattr(camera_module, "StereoCameraDriver", unexpected_driver)
    monkeypatch.setattr(camera_ipc_client, "stereo_status", unexpected_status)
    manager = SensorManager(stereo_config={"enabled": False})
    stereo = manager.stereo_camera

    assert await stereo.initialize() is False
    assert stereo.status == SensorStatus.OFFLINE
    assert await stereo.capture_metadata() is None


def test_stereo_selftest_opens_only_the_configured_image_node(tmp_path, monkeypatch):
    import sys

    from backend.src.models.hardware_config import (
        CameraConfig,
        CameraDeviceConfig,
        HardwareConfig,
    )
    from backend.src.services.hw_selftest import stereo_camera_probe

    device = tmp_path / "stereo-image-node"
    device.touch()
    device_path = str(device)
    hardware = HardwareConfig(
        camera=CameraConfig(
            stereo=CameraDeviceConfig(
                enabled=True,
                device_path=device_path,
                width=2560,
                height=960,
            )
        )
    )

    class ConfigLoaderStub:
        def load(self):
            return hardware, None

    class FakeCapture:
        def isOpened(self):
            return True

        def set(self, _prop, _value):
            return True

        def read(self):
            return True, SimpleNamespace(shape=(960, 2560, 3))

        def release(self):
            pass

    class FakeCV2:
        CAP_V4L2 = 4
        CAP_ANY = 0
        CAP_PROP_FRAME_WIDTH = 1
        CAP_PROP_FRAME_HEIGHT = 2

        def __init__(self):
            self.opened_paths = []

        def VideoCapture(self, path, _preference):
            self.opened_paths.append(path)
            return FakeCapture()

    fake_cv2 = FakeCV2()
    monkeypatch.setattr(ConfigLoader, "load", ConfigLoaderStub.load)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    report = stereo_camera_probe()

    assert report["available"] is True
    assert report["device"] == device_path
    assert fake_cv2.opened_paths == [device_path]
