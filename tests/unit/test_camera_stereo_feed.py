"""The Hailo detector looks through the stereo camera's left eye, and only the camera
service opens that camera.

Topology (owner, 2026-12-07): the USB stereo camera feeds the Hailo-8L detector; the Pi
Camera v2 stream feeds the Libre Alta's NPU. So the CSI frames the camera service streams
are never run through the Hailo, and the backend reads the stereo camera over the camera
socket instead of opening the device.
"""

from __future__ import annotations

import asyncio
import base64
import time
from types import SimpleNamespace

import numpy as np
import pytest

from backend.src.drivers.ai.yolo26 import DetectorSpec
from backend.src.drivers.sensors import stereo_camera_driver
from backend.src.drivers.sensors.stereo_camera_driver import StereoFrame
from backend.src.models import SensorStatus
from backend.src.models.camera_stream import CameraFrame, FrameMetadata
from backend.src.services import camera_ipc_client, hw_selftest
from backend.src.services.camera_stream_service import CameraStreamService
from backend.src.services.sensor_manager import SensorCoordinator, StereoCameraSensorInterface

STEREO = {"enabled": True, "device_path": "/dev/null", "width": 64, "height": 24}


async def _wait_for(predicate, timeout_s: float = 5.0):
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return False


def _service(monkeypatch, config=STEREO) -> CameraStreamService:
    service = CameraStreamService(sim_mode=True)
    monkeypatch.setattr(service, "_stereo_hardware_config", lambda: config)
    service.running = True
    return service


@pytest.mark.asyncio
async def test_the_detector_analyses_the_left_eye(monkeypatch):
    """Detections report the left eye's size (1280x960 from a 2560x960 pair), which is what
    ``hailo_detections`` projects boxes against."""
    service = _service(monkeypatch, {"enabled": True, "width": 2560, "height": 960})
    service._start_stereo_feed()
    try:
        assert await _wait_for(lambda: service._last_ai_frame is not None)
        data = service._detections_data(service._last_ai_frame)
        assert (data["width"], data["height"]) == (1280, 960)
        assert data["frame_id"].startswith("stereo_left_")
        assert data["annotations"][0]["type"] == "object_detection"
        status = service._stereo_status()
        assert status["state"] == "active" and status["error"] is None
        assert (status["width"], status["height"], status["eye_width"]) == (2560, 960, 1280)
        detector = await service._detector_status()
        assert (detector["source"], detector["source_state"]) == ("stereo_left", "active")
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_csi_frames_are_not_run_through_the_hailo():
    """The Pi Camera v2 stream feeds the Alta's NPU; the Hailo never sees it."""
    service = CameraStreamService(sim_mode=True)
    frame = CameraFrame(metadata=FrameMetadata(frame_id="csi", width=640, height=480))
    await service._process_single_frame(frame)
    assert frame.processed_for_ai is False
    assert service._last_ai_frame is None
    assert service._ai_detector is None


@pytest.mark.asyncio
async def test_get_stereo_frame_returns_both_eyes_as_jpegs(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    service = _service(monkeypatch, {"enabled": True, "width": 2560, "height": 960})
    service._start_stereo_feed()
    try:
        assert await _wait_for(lambda: service._stereo_frame is not None)
        answer = await service._get_stereo_frame(None, None)
        assert answer["status"] == "success"
        for eye in ("left", "right"):
            raw = base64.b64decode(answer["data"][eye])
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            assert image.shape == (960, 1280, 3)
        left_only = await service._get_stereo_frame(["left"], 50)
        assert "right" not in left_only["data"]
    finally:
        await service.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("eyes", "quality"),
    [([], None), (["centre"], None), ("left", None), (None, 5), (None, 96), (None, True)],
)
async def test_get_stereo_frame_refuses_bad_requests(eyes, quality):
    service = CameraStreamService(sim_mode=True)
    answer = await service._get_stereo_frame(eyes, quality)
    assert answer["status"] == "error"


@pytest.mark.asyncio
async def test_a_dead_camera_does_not_serve_its_last_frame(monkeypatch):
    """The detector keeps its last analysed frame (with an age); a frame consumer (the
    recorder, the AI loop) gets an error, never a frozen image taken for the live view."""
    service = _service(monkeypatch)
    pair = StereoFrame(
        np.zeros((4, 4, 3), np.uint8),
        np.zeros((4, 4, 3), np.uint8),
        np.zeros((4, 8, 3), np.uint8),
        time.time() - 30.0,
        1,
    )
    service._stereo_frame = pair
    service._stereo_captured_ms = time.monotonic_ns() // 1_000_000 - 30_000
    service._stereo_state = "active"
    answer = await service._get_stereo_frame(None, None)
    assert answer["status"] == "error" and "30" in answer["error"] and "old" in answer["error"]

    # a fresh frame, but the camera has since been declared failed
    service._stereo_captured_ms = time.monotonic_ns() // 1_000_000
    service._stereo_state = "failed"
    service._stereo_error = "no frame from the stereo camera in 15 reads"
    answer = await service._get_stereo_frame(None, None)
    assert answer["status"] == "error" and "no frame from the stereo camera" in answer["error"]
    # the status still reports the last frame and its age
    assert service._stereo_status()["last_frame_age_s"] is not None


@pytest.mark.asyncio
async def test_a_camera_cancelled_while_opening_is_released(monkeypatch, fake_stereo):
    """Shutting down while the camera is being opened must not leave the device open."""
    opening = asyncio.Event()
    loop = asyncio.get_running_loop()

    class _SlowOpen(_FakeStereo):
        async def initialize(self):
            loop.call_soon_threadsafe(opening.set)
            # runs in the stereo worker thread (asyncio.run): long enough to be cancelled
            await asyncio.sleep(0.2)

    monkeypatch.setattr(stereo_camera_driver, "StereoCameraDriver", _SlowOpen)
    service = _service(monkeypatch)
    service._start_stereo_feed()
    await asyncio.wait_for(opening.wait(), 5.0)
    await service.shutdown()
    assert fake_stereo.instances and all(camera.stopped for camera in fake_stereo.instances)


@pytest.mark.asyncio
async def test_a_disabled_stereo_camera_is_stated_not_opened(monkeypatch):
    service = _service(monkeypatch, {"enabled": False})
    service._start_stereo_feed()
    assert service._stereo_task is None
    status = service._stereo_status()
    assert status["state"] == "disabled"
    assert "not enabled" in status["error"]
    answer = await service._get_stereo_frame(None, None)
    assert answer["status"] == "error" and "not enabled" in answer["error"]
    assert (await service._detector_status())["source_state"] == "disabled"


class _FakeStereo:
    """A stereo camera that opens (or not) and then delivers ``frames`` pairs, then nothing."""

    instances: list[_FakeStereo] = []
    open_error: str | None = None
    frames = 0

    def __init__(self, config):
        self.config = config
        self.stopped = False
        self.reads = 0
        _FakeStereo.instances.append(self)

    async def initialize(self):
        if _FakeStereo.open_error:
            raise RuntimeError(_FakeStereo.open_error)

    async def start(self):
        pass

    async def stop(self):
        self.stopped = True

    def read(self):
        self.reads += 1
        if self.reads > _FakeStereo.frames:
            return None
        eye = np.zeros((4, 4, 3), np.uint8)
        combined = np.zeros((4, 8, 3), np.uint8)
        return StereoFrame(eye, eye, combined, 1.0e9, self.reads)


@pytest.fixture
def fake_stereo(monkeypatch):
    _FakeStereo.instances = []
    _FakeStereo.open_error = None
    _FakeStereo.frames = 0
    monkeypatch.setattr(stereo_camera_driver, "StereoCameraDriver", _FakeStereo)
    monkeypatch.setattr(CameraStreamService, "STEREO_REOPEN_S", 0.05)
    return _FakeStereo


@pytest.mark.asyncio
async def test_a_camera_that_stops_delivering_is_released_and_reopened(monkeypatch, fake_stereo):
    fake_stereo.frames = 1
    service = _service(monkeypatch)
    released = []  # what the service said about the camera each time it let go of it
    release = service._close_stereo

    async def recording_release():
        released.append((service._stereo_state, service._stereo_error))
        await release()

    monkeypatch.setattr(service, "_close_stereo", recording_release)
    service._start_stereo_feed()
    try:
        assert await _wait_for(lambda: len(fake_stereo.instances) >= 2)
        first = fake_stereo.instances[0]
        assert first.stopped is True
        assert first.reads == 1 + CameraStreamService.STEREO_MAX_MISSES
        assert service._stereo_frame is not None  # the last pair stays, with its age
        # Read at the release itself: the reopened camera delivers again a moment later.
        state, error = released[0]
        assert state == "failed"
        assert "no frame from the stereo camera" in error
    finally:
        await service.shutdown()
    assert all(camera.stopped for camera in fake_stereo.instances)


@pytest.mark.asyncio
async def test_a_camera_that_cannot_be_opened_says_why_and_is_retried(monkeypatch, fake_stereo):
    fake_stereo.open_error = "Stereo camera not found at /dev/null"
    service = _service(monkeypatch)
    service._start_stereo_feed()
    try:
        assert await _wait_for(lambda: len(fake_stereo.instances) >= 2)
        status = service._stereo_status()
        assert status["state"] == "failed"
        assert "not found at /dev/null" in status["error"]
        assert service._last_ai_frame is None
    finally:
        await service.shutdown()


def test_the_detector_uses_the_eye_pixels_without_a_jpeg():
    """The stereo eye arrives as pixels; the frame carries no JPEG to decode."""
    pytest.importorskip("cv2")
    service = CameraStreamService(sim_mode=True)
    service._ai_spec = DetectorSpec("yolo26", 32, ("person",), 0.25, 100, "t")
    frame = CameraFrame(metadata=FrameMetadata(frame_id="eye", width=64, height=48))
    assert service._frame_to_tensor(frame) is None
    eye = np.zeros((48, 64, 3), np.uint8)
    eye[:, 32:] = 200  # something to see
    tensor, [lb] = service._frame_to_tensor(frame, eye)
    assert tensor.shape == (1, 32, 32, 3)
    assert (lb.src_w, lb.src_h) == (64, 48)


@pytest.mark.asyncio
async def test_the_detector_looks_at_the_middle_a_second_time():
    """On the mower: both looks go to the chip in one call, and the boxes are the picture's."""
    pytest.importorskip("cv2")
    service = CameraStreamService(sim_mode=True)
    service._ai_spec = DetectorSpec("yolo26", 64, ("person",), 0.25, 100, "t", middle_look=True)
    given = []

    class Chip:
        def infer_blocking(self, tensor):
            given.append(tensor)
            heads = {}
            for cells in (8, 4, 2):
                heads[f"box{cells}"] = np.ones((2, cells, cells, 4), np.float32)
                heads[f"cls{cells}"] = np.full((2, cells, cells, 1), -9.0, np.float32)
            heads["cls8"][1, 3, 5] = 2.0  # in the middle only: centre (44, 28), 8 px to each side
            return SimpleNamespace(outputs=heads, model_name="yard", inference_time_ms=97.0)

    eye = np.zeros((96, 128, 3), np.uint8)
    eye[16:80, 32:96] = 200  # the middle
    frame = CameraFrame(metadata=FrameMetadata(frame_id="eye", width=128, height=96))
    [annotation] = service._detect_blocking(frame, Chip(), eye)

    assert given[0].shape == (2, 64, 64, 3) and (given[0][1] == 200).all()
    [person] = annotation["objects"]
    assert person["class"] == "person"
    assert person["bbox"] == pytest.approx([68, 36, 84, 52])
    status = await service._detector_status()
    assert status["middle_look"] is True


@pytest.mark.asyncio
async def test_the_backend_reads_the_stereo_camera_through_the_camera_service(monkeypatch):
    async def status():
        return {
            "state": "active",
            "error": None,
            "frame_count": 7,
            "width": 2560,
            "height": 960,
            "eye_width": 1280,
            "last_frame_age_s": 0.05,
        }

    monkeypatch.setattr(camera_ipc_client, "stereo_status", status)
    stereo = StereoCameraSensorInterface(SensorCoordinator(), config={"enabled": True})
    assert await stereo.initialize() is True
    meta = await stereo.capture_metadata()
    assert meta["frame_count"] == 7
    assert meta["left_shape"] == (960, 1280, 3)
    assert stereo.status == SensorStatus.ONLINE


@pytest.mark.asyncio
async def test_an_unreachable_camera_service_leaves_the_stereo_camera_offline(monkeypatch):
    async def unreachable():
        raise camera_ipc_client.CameraServiceError(camera_ipc_client.UNAVAILABLE_DETAIL)

    monkeypatch.setattr(camera_ipc_client, "stereo_status", unreachable)
    monkeypatch.setattr(camera_ipc_client, "get_stereo_frame", unreachable)
    stereo = StereoCameraSensorInterface(SensorCoordinator(), config={"enabled": True})
    assert await stereo.initialize() is False
    assert stereo.status == SensorStatus.OFFLINE
    assert await stereo.capture_metadata() is None
    assert await stereo.capture_frames() is None
    assert stereo.error == camera_ipc_client.UNAVAILABLE_DETAIL


def test_the_selftest_reports_the_camera_service_account(monkeypatch, tmp_path):
    """With the camera service running, the probe never opens a device the service holds."""
    device = tmp_path / "video0"
    device.touch()

    class _Stereo:
        enabled = True
        device_path = str(device)
        width = 2560
        height = 960

    class _Hardware:
        class camera:  # noqa: N801
            stereo = _Stereo

    class _Loader:
        def load(self):
            return _Hardware, None

    import backend.src.core.config_loader as config_loader

    monkeypatch.setattr(config_loader, "ConfigLoader", _Loader)
    monkeypatch.setattr(
        hw_selftest,
        "_camera_service_stereo",
        lambda: {"state": "failed", "error": "no frame from the stereo camera in 15 reads"},
    )
    report = hw_selftest.stereo_camera_probe()
    assert report["available"] is False
    assert report["source"] == "camera_service"
    assert report["error"] == "no frame from the stereo camera in 15 reads"
