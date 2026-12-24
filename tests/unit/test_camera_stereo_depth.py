"""The camera service's depth view: ``get_stereo_depth`` over the pair it already holds.

Depth is matched only when a viewer asks, at most ``STEREO_DEPTH_MAX_FPS`` times a second however
many ask, and never from a pair the camera has stopped delivering. The service owns the camera;
nothing here opens a device.
"""

from __future__ import annotations

import asyncio
import base64
import time

import numpy as np
import pytest

from backend.src.drivers.sensors.stereo_camera_driver import StereoCameraDriver, StereoFrame
from backend.src.services import camera_stream_service as service_module
from backend.src.services.camera_stream_service import CameraStreamService

STEREO = {"enabled": True, "device_path": "/dev/null", "width": 640, "height": 480}


def _sim_pair(frame_id: int = 1, age_s: float = 0.0) -> StereoFrame:
    """A pair from the driver's simulation: textured ground and a nearer box, 320x480 eyes."""
    driver = StereoCameraDriver({"width": 640, "height": 480})
    pair = driver._generate_sim_frame()
    pair.frame_id = frame_id
    pair.timestamp = time.time() - age_s
    return pair


def _hold(service: CameraStreamService, pair: StereoFrame | None) -> None:
    """``pair`` as the feed holds it: with its capture time on the monotonic clock."""
    service._stereo_frame = pair
    if pair is not None:
        age_ms = int(max(0.0, time.time() - pair.timestamp) * 1000)
        service._stereo_captured_ms = time.monotonic_ns() // 1_000_000 - age_ms


def _service(pair: StereoFrame | None = None, state: str = "active") -> CameraStreamService:
    service = CameraStreamService(sim_mode=True)
    _hold(service, pair)
    service._stereo_state = state
    return service


def _decode(answer: dict):
    cv2 = pytest.importorskip("cv2")
    raw = base64.b64decode(answer["data"]["depth"])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


# --- what a depth answer is -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_answer_is_a_jpeg_of_the_depth_map_with_its_facts():
    pytest.importorskip("cv2")
    service = _service(_sim_pair())
    answer = await service._get_stereo_depth(None)
    assert answer["status"] == "success"
    data = answer["data"]
    image = _decode(answer)
    assert image.shape == (data["height"], data["width"], 3)
    assert (data["width"], data["height"]) == (320, 480)  # an eye under the working width is
    # matched at its own size
    assert data["frame_id"] == "depth_000001" and data["source_frame_id"] == 1
    assert data["num_disparities"] == 48 and data["rectified"] is False
    assert data["valid_fraction"] > 0.5  # the simulated scene is textured and has parallax
    assert 0 <= data["age_s"] < 2 and data["compute_ms"] > 0
    assert data["timestamp"].endswith("+00:00")


@pytest.mark.asyncio
async def test_depth_is_matched_only_when_asked():
    """Frames arriving do not cost a match: nothing is computed until a viewer asks."""
    service = _service(_sim_pair())
    assert service._depth_sequence == 0 and service._depth_cache is None
    status = service._stereo_status()["depth"]
    assert status["valid_fraction"] is None  # nothing computed, so no coverage to report
    pytest.importorskip("cv2")
    await service._get_stereo_depth(None)
    assert service._depth_sequence == 1
    assert service._stereo_status()["depth"]["valid_fraction"] > 0.5


@pytest.mark.asyncio
async def test_one_pair_is_matched_once_however_often_it_is_asked_for():
    pytest.importorskip("cv2")
    service = _service(_sim_pair())
    first = await service._get_stereo_depth(None)
    second = await service._get_stereo_depth(None)
    assert first["data"]["frame_id"] == second["data"]["frame_id"] == "depth_000001"
    assert service._depth_sequence == 1


@pytest.mark.asyncio
async def test_a_new_pair_inside_the_period_gets_the_map_already_made(monkeypatch):
    """The cap: at most STEREO_DEPTH_MAX_FPS matches a second, whoever asks."""
    pytest.importorskip("cv2")
    service = _service(_sim_pair(frame_id=1))
    first = await service._get_stereo_depth(None)
    _hold(service, _sim_pair(frame_id=2))  # the camera moved on at once
    second = await service._get_stereo_depth(None)
    assert second["data"]["frame_id"] == first["data"]["frame_id"]
    assert service._depth_sequence == 1

    # once the period has passed, the next pair is matched
    monkeypatch.setattr(CameraStreamService, "STEREO_DEPTH_MAX_FPS", 1000.0)
    await asyncio.sleep(0.01)
    third = await service._get_stereo_depth(None)
    assert third["data"]["frame_id"] == "depth_000002" and third["data"]["source_frame_id"] == 2


@pytest.mark.asyncio
async def test_a_camera_that_restarts_its_frame_counter_is_not_mistaken_for_the_old_pair(
    monkeypatch,
):
    """Frame ids restart at 1 when the camera is reopened: the pair is named by its capture time
    too, so a new pair with an old id is not answered with the old map."""
    pytest.importorskip("cv2")
    monkeypatch.setattr(CameraStreamService, "STEREO_DEPTH_MAX_FPS", 1000.0)
    service = _service(_sim_pair(frame_id=1))
    await service._get_stereo_depth(None)
    await asyncio.sleep(0.01)
    _hold(service, _sim_pair(frame_id=1))  # same id, a later capture
    again = await service._get_stereo_depth(None)
    assert again["data"]["frame_id"] == "depth_000002"


@pytest.mark.asyncio
async def test_viewers_asking_together_share_one_match():
    pytest.importorskip("cv2")
    service = _service(_sim_pair())
    answers = await asyncio.gather(*(service._get_stereo_depth(60 + i) for i in range(4)))
    assert {a["data"]["frame_id"] for a in answers} == {"depth_000001"}
    assert service._depth_sequence == 1
    # each got the JPEG quality it asked for: they are not all one file
    assert len({a["data"]["depth"] for a in answers}) > 1


@pytest.mark.asyncio
async def test_the_depth_command_is_served_over_the_ipc_protocol():
    pytest.importorskip("cv2")
    service = _service(_sim_pair())
    answer = await service._handle_client_message({"command": "get_stereo_depth", "quality": 55})
    assert answer["status"] == "success" and answer["data"]["frame_id"] == "depth_000001"
    refused = await service._handle_client_message({"command": "get_stereo_depth", "quality": 5})
    assert refused["status"] == "error" and "quality" in refused["error"]


# --- what it refuses ------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("quality", [5, 96, True, "70", 70.5])
async def test_a_bad_quality_is_refused(quality):
    answer = await _service(_sim_pair())._get_stereo_depth(quality)
    assert answer["status"] == "error" and "quality" in answer["error"]


@pytest.mark.asyncio
async def test_no_pair_yet_is_refused_with_the_reason():
    service = _service(None, state="failed")
    service._stereo_error = "the stereo camera cannot be opened: [Errno 2] No such device"
    answer = await service._get_stereo_depth(None)
    assert answer["status"] == "error" and "cannot be opened" in answer["error"]
    assert service._depth_sequence == 0


@pytest.mark.asyncio
async def test_a_dead_camera_does_not_serve_depth_from_its_last_pair():
    """Like the eyes: a frozen pair must never be taken for the live view."""
    pytest.importorskip("cv2")
    service = _service(_sim_pair(age_s=30.0))
    answer = await service._get_stereo_depth(None)
    assert answer["status"] == "error" and "30" in answer["error"] and "old" in answer["error"]

    service = _service(_sim_pair(), state="failed")
    service._stereo_error = "no frame from the stereo camera in 15 reads"
    answer = await service._get_stereo_depth(None)
    assert answer["status"] == "error" and "no frame from the stereo camera" in answer["error"]
    assert service._depth_sequence == 0


@pytest.mark.asyncio
async def test_depth_is_aged_by_the_capture_clock_not_the_wall_clock():
    """A stepped wall clock (NTP after boot) must not make a frozen pair look live."""
    pytest.importorskip("cv2")
    service = _service(_sim_pair())  # the wall clock says it was captured just now
    service._stereo_captured_ms -= 30_000  # the monotonic clock: 30 s ago
    answer = await service._get_stereo_depth(None)
    assert answer["status"] == "error" and "30.0 s old" in answer["error"]
    assert service._depth_sequence == 0


@pytest.mark.asyncio
async def test_without_opencv_depth_is_unavailable_and_says_so(monkeypatch):
    monkeypatch.setattr(service_module, "OPENCV_AVAILABLE", False)
    service = _service(_sim_pair())
    answer = await service._get_stereo_depth(None)
    assert answer["status"] == "error" and "OpenCV" in answer["error"]
    depth = service._stereo_status()["depth"]
    assert depth["available"] is False and "OpenCV" in depth["error"]


@pytest.mark.asyncio
async def test_a_match_that_fails_is_reported_and_remembered_not_raised(monkeypatch):
    monkeypatch.setattr(service_module, "OPENCV_AVAILABLE", True)

    class Broken:
        def compute(self, left, right):
            raise RuntimeError("matcher exploded")

    service = _service(_sim_pair())
    service._depth_engine = Broken()
    answer = await service._get_stereo_depth(None)
    assert answer["status"] == "error" and "matcher exploded" in answer["error"]
    assert "matcher exploded" in service._stereo_status()["depth"]["error"]
    assert service._depth_sequence == 0  # no frame was made, so none is claimed


# --- the status -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_status_describes_the_depth_view_before_anything_is_computed():
    service = _service(_sim_pair())
    depth = service._stereo_status()["depth"]
    assert depth == {
        "available": service_module.OPENCV_AVAILABLE,
        "error": None if service_module.OPENCV_AVAILABLE else depth["error"],
        "max_fps": 5.0,
        "width": 320,
        "height": 480,
        "num_disparities": 48,
        "rectified": False,
        "valid_fraction": None,
    }


@pytest.mark.asyncio
async def test_the_status_has_no_depth_size_before_the_first_pair():
    depth = _service(None)._stereo_status()["depth"]
    assert depth["width"] is None and depth["height"] is None


@pytest.mark.asyncio
async def test_eyes_wider_than_the_working_width_are_reported_at_the_matching_size():
    big = np.zeros((960, 1280, 3), np.uint8)
    service = _service(StereoFrame(big, big, np.hstack([big, big]), time.time(), 1))
    depth = service._stereo_status()["depth"]
    assert (depth["width"], depth["height"]) == (480, 360)


@pytest.mark.asyncio
async def test_coverage_is_only_reported_while_it_is_recent(monkeypatch):
    pytest.importorskip("cv2")
    service = _service(_sim_pair())
    await service._get_stereo_depth(None)
    assert service._stereo_status()["depth"]["valid_fraction"] is not None
    monkeypatch.setattr(CameraStreamService, "STEREO_DEPTH_STATUS_S", 0.0)
    assert service._stereo_status()["depth"]["valid_fraction"] is None


@pytest.mark.asyncio
async def test_the_status_carries_the_pictures_control_report():
    """What the camera was told when it was opened: so an operator can see what it holds."""
    service = _service(_sim_pair())
    assert service._stereo_status()["controls"] is None  # no driver, or none configured

    class Driver:
        control_report = {"applied": {"gain": 1}, "failed": {"gamma": "the camera refused it"}}

    service._stereo_driver = Driver()
    assert service._stereo_status()["controls"] == Driver.control_report


@pytest.mark.asyncio
async def test_the_sim_feed_serves_depth_end_to_end(monkeypatch):
    """SIM_MODE: the feed makes synthetic pairs and depth is computed from them, no hardware."""
    pytest.importorskip("cv2")
    service = CameraStreamService(sim_mode=True)
    monkeypatch.setattr(service, "_stereo_hardware_config", lambda: STEREO)
    service.running = True
    service._start_stereo_feed()
    try:
        deadline = asyncio.get_running_loop().time() + 60
        while service._stereo_frame is None and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.02)
        assert service._stereo_frame is not None
        answer = await service._get_stereo_depth(None)
        assert answer["status"] == "success" and answer["data"]["valid_fraction"] > 0.5
        assert service._stereo_status()["depth"]["valid_fraction"] > 0.5
    finally:
        await service.shutdown()
