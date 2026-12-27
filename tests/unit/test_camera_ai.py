"""Unit tests for camera AI frame processing (analyzer hook + Hailo path)."""

import numpy as np
import pytest

from backend.src.drivers.ai.hailo_driver import HailoDriver
from backend.src.models.camera_stream import CameraFrame, FrameMetadata
from backend.src.services.camera_stream_service import CameraStreamService
from yard_perception.blind import LEFT_LENS_BLIND


def _frame() -> CameraFrame:
    return CameraFrame(metadata=FrameMetadata(frame_id="f1", width=640, height=640))


@pytest.mark.asyncio
async def test_registered_analyzer_takes_precedence():
    service = CameraStreamService(sim_mode=True)
    calls = {}

    def analyzer(frame):
        calls["seen"] = True
        return [{"type": "custom", "objects": [{"class": "obstacle", "confidence": 0.7}]}]

    service.register_ai_analyzer(analyzer)
    frame = _frame()
    await service._process_frame_for_ai(frame)

    assert calls.get("seen") is True
    assert frame.processed_for_ai is True
    assert frame.ai_annotations[0]["type"] == "custom"


@pytest.mark.asyncio
async def test_async_analyzer_supported():
    service = CameraStreamService(sim_mode=True)

    async def analyzer(frame):
        return [{"type": "async-result"}]

    service.register_ai_analyzer(analyzer)
    frame = _frame()
    await service._process_frame_for_ai(frame)
    assert frame.ai_annotations[0]["type"] == "async-result"


@pytest.mark.asyncio
async def test_onboard_detector_runs_in_sim():
    service = CameraStreamService(sim_mode=True)
    frame = _frame()
    await service._process_frame_for_ai(frame)

    assert frame.processed_for_ai is True
    assert frame.ai_annotations, "Expected detector annotations in sim mode"
    annotation = frame.ai_annotations[0]
    assert annotation["type"] == "object_detection"
    # Real inference timing recorded by the (simulated) Hailo driver.
    assert annotation["processing_time_ms"] >= 0.0
    assert annotation["source"] == "simulation"


STATUS_KEYS = {
    "state",
    "hef_path",
    "tag",
    "classes",
    "conf_threshold",
    "class_conf_thresholds",
    "middle_look",
    "enabled",
    "hardware_available",
    "error",
    "health",
    "source",
    "source_state",
    "source_error",
}


async def test_reload_with_missing_hef_fails_cleanly(tmp_path, monkeypatch):
    missing = tmp_path / "nope" / "detector.hef"
    monkeypatch.setenv("LAWNBERRY_DETECTOR_HEF", str(missing))
    service = CameraStreamService(sim_mode=True)
    service.sim_mode = False

    resp = await service._handle_client_message({"command": "reload_detector"})

    assert resp["status"] == "success"
    assert resp["data"]["state"] == "failed"
    assert str(missing.with_suffix(".json")) in resp["data"]["error"]
    frame = _frame()
    await service._process_frame_for_ai(frame)
    assert frame.processed_for_ai is True
    assert frame.ai_annotations == []


class _StubDriver:
    hardware_available = True

    def __init__(self):
        self.stopped = False
        self.infers = 0

    async def infer(self, tensor):
        self.infers += 1
        raise AssertionError("released detector must not infer")

    async def stop(self):
        self.stopped = True

    async def health_check(self):
        return {"driver": "stub"}


async def test_release_stops_driver_and_stays_down(monkeypatch):
    service = CameraStreamService(sim_mode=True)
    stub = _StubDriver()
    service._ai_detector = stub
    service._ai_detector_state = "active"

    def _no_init(*args, **kwargs):
        raise AssertionError("released detector re-initialized")

    monkeypatch.setattr(HailoDriver, "__init__", _no_init)
    resp = await service._handle_client_message({"command": "release_detector"})

    assert resp["data"]["state"] == "released"
    assert stub.stopped is True
    frame = _frame()
    await service._process_frame_for_ai(frame)
    assert frame.ai_annotations == []
    assert stub.infers == 0


async def test_detector_status_keys():
    service = CameraStreamService(sim_mode=True)
    service._ai_detector = _StubDriver()
    service._ai_detector_state = "active"

    resp = await service._handle_client_message({"command": "detector_status"})

    assert resp["status"] == "success"
    assert set(resp["data"]) == STATUS_KEYS
    assert resp["data"]["health"] == {"driver": "stub"}
    assert resp["data"]["hardware_available"] is True


async def test_release_waits_for_in_flight_hardware_inference():
    """release_detector must not stop the driver while a frame is inside infer_blocking."""
    import asyncio
    import threading

    from backend.src.drivers.ai.yolo26 import DetectorSpec, letterbox_params

    events: list[str] = []
    entered = threading.Event()

    class BlockingDriver(_StubDriver):
        def infer_blocking(self, tensor):
            entered.set()
            threading.Event().wait(0.2)
            events.append("infer_done")
            return "result"

        async def stop(self):
            events.append("stop")

    service = CameraStreamService(sim_mode=True)
    service._ai_detector = BlockingDriver()
    service._ai_detector_state = "active"
    service._ai_spec = DetectorSpec("yolo26", 640, ("a",), 0.25, 100, "t")
    lb = letterbox_params(640, 640, 640)
    service._frame_to_tensor = lambda frame, image_bgr=None: ("tensor", lb)
    service._decode_detections = lambda result, lb: [{"result": result}]

    frame = _frame()
    task = asyncio.create_task(service._process_frame_for_ai(frame))
    await asyncio.get_running_loop().run_in_executor(None, entered.wait, 2)
    resp = await service._handle_client_message({"command": "release_detector"})
    await task

    assert events == ["infer_done", "stop"]
    assert resp["data"]["state"] == "released"
    assert frame.ai_annotations == [{"result": "result"}]


async def test_hardware_inference_failure_is_reported_then_cleared():
    from backend.src.drivers.ai.yolo26 import DetectorSpec, letterbox_params

    class FlakyDriver(_StubDriver):
        fail = True

        def infer_blocking(self, tensor):
            if self.fail:
                raise RuntimeError("HAILO_TIMEOUT")
            return "ok"

    service = CameraStreamService(sim_mode=True)
    driver = FlakyDriver()
    service._ai_detector = driver
    service._ai_detector_state = "active"
    service._ai_spec = DetectorSpec("yolo26", 640, ("a",), 0.25, 100, "t")
    lb = letterbox_params(640, 640, 640)
    service._frame_to_tensor = lambda frame, image_bgr=None: ("tensor", lb)
    service._decode_detections = lambda result, lb: [{"result": result}]

    for _ in range(2):
        await service._process_frame_for_ai(_frame())
    status = (await service._handle_client_message({"command": "detector_status"}))["data"]
    assert status["state"] == "active"
    assert status["error"] == "inference failed (2x): HAILO_TIMEOUT"

    driver.fail = False
    frame = _frame()
    await service._process_frame_for_ai(frame)
    status = (await service._handle_client_message({"command": "detector_status"}))["data"]
    assert frame.ai_annotations == [{"result": "ok"}]
    assert status["error"] is None


def _covered_lens():
    """The stereo eye with its cover on: noise, its brightest hundredth at 7 (as measured)."""
    noise = np.random.default_rng(0).normal(2.5, 2.0, (960, 1280))
    return np.dstack([np.clip(np.rint(noise), 0, 255).astype(np.uint8)] * 3)


def _dusk():
    picture = _covered_lens()
    picture[300:900, 500:700] += 30  # somebody standing there, 30 grey levels above the noise
    return picture


def _night_with_a_lamp():
    picture = _covered_lens()
    picture[200:260, 900:960] = 250
    return picture


def _bird_in_an_empty_sky():
    """Under a hundredth of the picture stands out: it still is something to see."""
    picture = np.full((960, 1280, 3), 150, np.uint8)
    picture[400:448, 600:648] = 60
    return picture


class _SeeingDriver(_StubDriver):
    def infer_blocking(self, tensor):
        self.infers += 1
        return "ok"


def _hailo_service():
    """A service as on the mower: real preprocessing before a stand-in for the chip."""
    pytest.importorskip("cv2")
    from backend.src.drivers.ai.yolo26 import DetectorSpec

    service = CameraStreamService(sim_mode=True)
    service._ai_detector = _SeeingDriver()
    service._ai_detector_state = "active"
    service._ai_spec = DetectorSpec("yolo26", 640, ("a",), 0.25, 100, "t")
    service._decode_detections = lambda result, lbs: []
    return service


async def _reported_error(service):
    reply = await service._handle_client_message({"command": "detector_status"})
    return reply["data"]["error"]


@pytest.mark.parametrize(
    "picture",
    [
        _covered_lens,
        _night_with_a_lamp,
        lambda: np.full((960, 1280, 3), 255, np.uint8),
        lambda: _covered_lens() + 128,
    ],
    ids=["covered", "night", "white", "grey"],
)
async def test_a_picture_with_nothing_to_see_is_not_analysed(picture):
    service = _hailo_service()
    frame = _frame()

    assert await service._process_frame_for_ai(frame, picture()) is False

    assert frame.ai_annotations == [] and service._ai_detector.infers == 0
    assert await _reported_error(service) == LEFT_LENS_BLIND


@pytest.mark.parametrize("picture", [_dusk, _bird_in_an_empty_sky])
async def test_a_picture_with_something_to_see_is_analysed(picture):
    service = _hailo_service()

    assert await service._process_frame_for_ai(_frame(), picture()) is True

    assert service._ai_detector.infers == 1
    assert await _reported_error(service) is None


async def test_a_blind_spell_is_logged_once_and_its_reason_goes_with_a_good_picture(caplog):
    service = _hailo_service()
    covered, seeing = _covered_lens(), _dusk()

    for picture in (covered, covered, seeing, covered):  # at dusk it swings round the limit
        await service._process_frame_for_ai(_frame(), picture)
    assert await _reported_error(service) == LEFT_LENS_BLIND
    assert await service._process_frame_for_ai(_frame(), seeing)

    assert await _reported_error(service) is None
    assert caplog.text.count(LEFT_LENS_BLIND) == 1
    service._ai_blind_at -= 60.0  # it has seen for a minute: covered again is news again
    await service._process_frame_for_ai(_frame(), covered)
    assert caplog.text.count(LEFT_LENS_BLIND) == 2
