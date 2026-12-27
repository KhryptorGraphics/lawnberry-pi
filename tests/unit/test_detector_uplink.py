"""From the Hailo's raw tensors to the uplink: the confidence limit of a class, and what the
uplink and the dashboard say of a detector that is not looking.

The camera service runs under SIM_MODE on a socket in a temp dir, with the real decoder on
scripted head tensors; the backend reads it over that socket and the uplink is decoded from the
datagram as the Thor would.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from backend.src.drivers.ai.yolo26 import load_spec_file
from backend.src.models.camera_stream import CameraFrame, FrameMetadata
from backend.src.models.thor_link import DetectorStatus, decode_uplink, encode
from backend.src.nav.thor_strategist import ThorStrategist
from backend.src.services import camera_ipc_client
from backend.src.services.camera_stream_service import CameraStreamService
from backend.src.services.hailo_detections import (
    CameraGeometry,
    DetectionFeed,
    hailo_detector_entry,
)
from backend.src.services.navigation_service import NavigationService
from backend.src.services.thor_link_wiring import _with_detector_state
from backend.src.services.thor_plan_follower import GnssSnapshot, ThorPlanFollower
from yard_perception.blind import LEFT_LENS_BLIND

pytest.importorskip("cv2")

KEY = bytes(range(32))
NAMES = ("person", "toy", "hose")
GEOMETRY = CameraGeometry(hfov_deg=62.2, vfov_deg=48.8, height_m=1.0, pitch_down_deg=30.0)
#: What the eye sees: the stand-in Hailo reads no pixels, the camera service does.
SCENE = np.dstack([np.tile(np.arange(640) % 256, (480, 1)).astype(np.uint8)] * 3)
COVERED = np.random.default_rng(0).integers(0, 8, (480, 640, 3), dtype=np.uint8)


class Detector:
    """A Hailo that sees one toy at 0.3 confidence; ``hang`` makes its next frame never end."""

    def __init__(self) -> None:
        self.hang: threading.Event | None = None
        self.hardware_available = True

    def infer_blocking(self, tensor):
        if self.hang is not None:
            self.hang.wait(10)
        outputs = {}
        for level, grid in enumerate((80, 40, 20)):
            outputs[f"box{level}"] = np.zeros((1, grid, grid, 4), np.float32)
            outputs[f"cls{level}"] = np.full((1, grid, grid, len(NAMES)), -20.0, np.float32)
        outputs["box0"][0, 40, 40] = 2.0  # a 32 px box in the middle of the picture
        outputs["cls0"][0, 40, 40, NAMES.index("toy")] = math.log(0.3 / 0.7)
        return SimpleNamespace(outputs=outputs, model_name="yolo26s", inference_time_ms=1.0)

    async def stop(self) -> None:
        pass

    async def health_check(self) -> dict:
        return {}


def _spec(tmp_path, class_limits):
    body = {
        "schema": "lawnberry-detector/1",
        "arch": "yolo26",
        "input_size": 640,
        "class_names": list(NAMES),
        "conf_threshold": 0.25,
        "max_det": 100,
        "tag": "t",
    }
    if class_limits:
        body |= {"schema": "lawnberry-detector/3", "class_conf_thresholds": class_limits}
    path = tmp_path / "detector.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return load_spec_file(path)


@pytest.fixture
async def camera(tmp_path, monkeypatch):
    service = CameraStreamService(sim_mode=True)
    service.socket_path = str(tmp_path / "cam.sock")
    monkeypatch.setattr(camera_ipc_client, "SOCKET_PATH", service.socket_path)
    service._ai_spec = _spec(tmp_path, None)
    service._ai_detector = Detector()
    service._ai_detector_state = "active"
    service._stereo_state = "active"
    service.stream.ai_processing_enabled = True
    await service._setup_ipc_server()
    yield service
    await service.shutdown()


async def _analyse(service: CameraStreamService, picture: np.ndarray = SCENE) -> bool:
    """One frame of the stereo eye, as the camera service's feed loop analyses it."""
    frame = CameraFrame(
        metadata=FrameMetadata(
            frame_id="stereo_left_000001",
            width=640,
            height=480,
            captured_mono_ms=time.monotonic_ns() // 1_000_000,
        )
    )
    analysed = await service._process_frame_for_ai(frame, picture)
    if analysed:
        service._last_ai_frame = frame
    return analysed


def _feed() -> DetectionFeed:
    return DetectionFeed(GEOMETRY, min_conf=0.4, max_age_s=0.5, period_s=0.2)


def _wire(feed: DetectionFeed | None):
    """The next uplink of the link's builder, through the datagram."""
    gnss = lambda: GnssSnapshot(40.0, -83.0, "rtk_fixed", 0.1)  # noqa: E731
    detections = None if feed is None else feed.uplink_detections
    follower = ThorPlanFollower(NavigationService(), None, gnss, detections=detections)
    return decode_uplink(encode(_with_detector_state(follower.build_uplink, feed)(), KEY), KEY)


@pytest.mark.parametrize(
    ("class_limits", "on_the_wire"),
    [
        (None, False),  # the single limits: the decoder's 0.25 passes it, the uplink's 0.4 does not
        ({"toy": 0.25}, True),
        ({"toy": 0.5}, False),
        ({"hose": 0.5}, False),  # another class's limit leaves this one at the single limits
    ],
)
async def test_the_limit_of_a_class_decides_from_the_decoder_to_the_wire(
    camera, tmp_path, class_limits, on_the_wire
):
    camera._ai_spec = _spec(tmp_path, class_limits)
    assert await _analyse(camera)
    feed = _feed()
    await feed.poll_once()

    uplink = _wire(feed)

    seen = [(d.cls, d.conf) for d in uplink.detections]
    assert seen == ([("toy", 0.3)] if on_the_wire else [])
    assert uplink.detector.state == "live"


async def _says(state: str, *, feed: DetectionFeed) -> DetectorStatus:
    """The uplink and the dashboard entry after one more poll: both must say ``state``."""
    await feed.poll_once()
    uplink = _wire(feed)
    entry = await hailo_detector_entry()
    assert uplink.detector.state == state
    assert entry["detector"]["state"] == state
    assert entry["online"] is (state == "live")
    return uplink.detector


async def test_a_detector_that_hangs_is_stale_not_clear(camera, tmp_path):
    camera._ai_spec = _spec(tmp_path, {"toy": 0.25})
    assert await _analyse(camera)
    feed = _feed()
    await _says("live", feed=feed)

    release = camera._ai_detector.hang = threading.Event()
    hanging = asyncio.create_task(_analyse(camera))
    await asyncio.sleep(0.6)

    status = await _says("stale", feed=feed)
    assert status.age_s >= 0.6
    assert _wire(feed).detections == []  # its last boxes are no longer what is there
    release.set()
    await hanging


async def test_a_covered_lens_is_stale_and_says_why_until_it_sees_again(camera, tmp_path):
    camera._ai_spec = _spec(tmp_path, {"toy": 0.25})
    feed = _feed()
    assert not await _analyse(camera, COVERED)  # covered since the start: nothing to report
    await _says("down", feed=feed)
    assert (await hailo_detector_entry())["error"] == LEFT_LENS_BLIND
    assert await _analyse(camera)
    await _says("live", feed=feed)

    await asyncio.sleep(0.6)
    assert not await _analyse(camera, COVERED)

    await _says("stale", feed=feed)
    assert _wire(feed).detections == []
    assert (await hailo_detector_entry())["error"] == LEFT_LENS_BLIND
    assert await _analyse(camera)
    await _says("live", feed=feed)
    assert (await hailo_detector_entry())["error"] is None


async def test_one_dark_picture_between_good_ones_changes_nothing(camera, tmp_path):
    camera._ai_spec = _spec(tmp_path, {"toy": 0.25})
    feed = _feed()
    for picture, analysed in ((SCENE, True), (COVERED, False), (SCENE, True)):
        assert await _analyse(camera, picture) is analysed
        await _says("live", feed=feed)
        assert [d.cls for d in _wire(feed).detections] == ["toy"]
    assert (await hailo_detector_entry())["error"] is None


def _ll(east: float, north: float) -> tuple[float, float]:
    return 40.0 + north / 111_320.0, -83.0 + east / (111_320.0 * math.cos(math.radians(40.0)))


async def test_the_planner_holds_the_mower_while_the_lens_is_covered(camera):
    """The whole way, camera service to the planner: no boxes from a covered lens must not be
    read as a free row. The toy stays under the uplink's limit: the planner gets no box at all."""
    planner = ThorStrategist([_ll(0, 0), _ll(20, 0), _ll(20, 15), _ll(0, 15)])
    row = [i for i, leg in enumerate(planner.legs) if leg.blade][1]
    start, end = planner.legs[row - 1], planner.legs[row]
    lat, lon = planner.frame.ll((start.x + end.x) / 2, (start.y + end.y) / 2)
    nav = NavigationService()
    nav.navigation_state.heading = math.degrees(math.atan2(end.x - start.x, end.y - start.y))
    feed = _feed()
    follower = ThorPlanFollower(
        nav,
        None,
        lambda: GnssSnapshot(lat, lon, "rtk_fixed", 0.1),
        detections=feed.uplink_detections,
    )
    follower.index = row
    seq = 0

    async def answer(picture: np.ndarray):
        nonlocal seq
        seq += 1
        await _analyse(camera, picture)
        await feed.poll_once()
        report = _with_detector_state(follower.build_uplink, feed)()
        report = report.model_copy(update={"sid": 7, "seq": seq, "t_ms": seq * 100})
        return planner.on_uplink(decode_uplink(encode(report, KEY), KEY))

    moving = await answer(SCENE)
    assert not moving.pause and moving.waypoints

    await asyncio.sleep(0.6)  # longer than the 0.5 s the feed allows the newest picture
    held = await answer(COVERED)
    assert held.pause and not held.waypoints and held.plan_id == "detector stale"

    moving = await answer(SCENE)
    assert not moving.pause and moving.waypoints


@pytest.mark.parametrize("how", ["ai processing off", "detector released", "no stereo camera"])
async def test_a_detector_switched_off_says_off(camera, how):
    assert await _analyse(camera)
    feed = _feed()
    await _says("live", feed=feed)

    if how == "ai processing off":
        camera.stream.ai_processing_enabled = False
    elif how == "detector released":
        await camera._handle_client_message({"command": "release_detector"})
    else:
        camera._stereo_state = "disabled"

    await _says("off", feed=feed)


@pytest.mark.parametrize("what", ["_ai_detector_state", "_stereo_state"])
async def test_a_detector_or_camera_that_failed_is_down(camera, what):
    assert await _analyse(camera)
    feed = _feed()
    await _says("live", feed=feed)

    setattr(camera, what, "failed")

    await _says("down", feed=feed)


async def test_a_killed_camera_service_is_down_at_once(camera):
    assert await _analyse(camera)
    feed = _feed()
    await _says("live", feed=feed)

    await camera.shutdown()

    await _says("down", feed=feed)  # its last frame is still younger than the limit


async def test_a_detector_that_never_analysed_a_frame_is_down(camera):
    await _says("down", feed=_feed())


def test_without_camera_geometry_the_uplink_says_the_detector_is_off():
    uplink = _wire(None)
    assert uplink.detector.state == "off" and uplink.detections == []
