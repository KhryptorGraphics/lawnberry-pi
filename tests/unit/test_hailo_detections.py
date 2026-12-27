"""The camera service's detections: over the real IPC socket, on the ground, on the uplink (WP9.5).

The camera service runs under SIM_MODE on a socket in a temp dir; the backend's client talks to
it over that socket exactly as on the Pi. The VLA slot is exercised the same way (``infer_vla``
carries a whole 224x224x3 float frame on one line).
"""

import asyncio
import math
import time

import numpy as np
import pytest

from backend.src.models.camera_stream import CameraFrame, FrameMetadata
from backend.src.models.thor_link import MAX_DETECTIONS
from backend.src.services import camera_ipc_client
from backend.src.services.camera_stream_service import CameraStreamService
from backend.src.services.hailo_detections import (
    CameraGeometry,
    DetectionFeed,
    hailo_detector_entry,
)
from backend.src.services.navigation_service import NavigationService
from backend.src.services.thor_link_wiring import DetectionSettings, detections_off_reason
from backend.src.services.thor_plan_follower import GnssSnapshot, ThorPlanFollower

# A camera 1 m up, tilted 30 degrees down: the image centre meets the ground 1/tan(30) m ahead.
GEOMETRY = CameraGeometry(hfov_deg=62.2, vfov_deg=48.8, height_m=1.0, pitch_down_deg=30.0)
AHEAD_M = 1.0 / math.tan(math.radians(30.0))


def _box(cls, conf, bbox):
    return {"class": cls, "class_id": 0, "confidence": conf, "bbox": bbox}


def _annotations(*objects):
    return [{"type": "object_detection", "source": "hardware", "model": "t", "objects": objects}]


@pytest.fixture
async def camera(tmp_path, monkeypatch):
    service = CameraStreamService(sim_mode=True)
    service.socket_path = str(tmp_path / "cam.sock")
    monkeypatch.setattr(camera_ipc_client, "SOCKET_PATH", service.socket_path)
    await service._setup_ipc_server()
    yield service
    await service.shutdown()


def _frame(width=640, height=480):
    return CameraFrame(metadata=FrameMetadata(frame_id="f1", width=width, height=height))


async def test_get_detections_reports_the_analysed_frame_over_the_socket(camera, monkeypatch):
    """The detector's frames are the stereo camera's left eye (here a simulated 1280x480
    pair, so a 640x480 eye)."""
    camera.stream.ai_processing_enabled = True
    camera.register_ai_analyzer(
        lambda frame: _annotations(_box("person", 0.9, [300, 100, 340, 240]))
    )
    with pytest.raises(camera_ipc_client.CameraServiceError, match="No analysed frame"):
        await camera_ipc_client.get_detections()

    stereo = {"enabled": True, "width": 1280, "height": 480}
    monkeypatch.setattr(camera, "_stereo_hardware_config", lambda: stereo)
    camera.running = True
    camera._start_stereo_feed()
    for _ in range(250):
        if camera._last_ai_frame is not None:
            break
        await asyncio.sleep(0.02)
    data = await camera_ipc_client.get_detections()

    assert data["frame_id"].startswith("stereo_left_")
    assert (data["width"], data["height"]) == (640, 480)
    assert 0.0 <= data["age_s"] < 5.0
    assert data["annotations"][0]["objects"][0]["class"] == "person"
    entry = await hailo_detector_entry()
    assert entry["id"] == "hailo"
    assert entry["detections"] == [
        {"class": "person", "confidence": 0.9, "bbox": [300, 100, 340, 240]}
    ]
    assert entry["frame"]["frame_id"] == data["frame_id"]


async def test_the_vla_runs_on_the_camera_services_hailo_slot_over_the_socket(camera, tmp_path):
    hef = tmp_path / "vla.hef"
    hef.write_bytes(b"\0")
    with pytest.raises(camera_ipc_client.CameraServiceError, match="no VLA model loaded"):
        await camera_ipc_client.infer_vla({"input": np.zeros((224, 224, 3), np.float32)})

    status = await camera_ipc_client.load_vla(str(hef))
    assert status["state"] == "active" and status["hef_path"] == str(hef)
    outputs, ms = await camera_ipc_client.infer_vla(
        {"input": np.random.rand(224, 224, 3).astype(np.float32)}
    )
    assert outputs["output"].shape == (1, 1000) and ms >= 0.0

    with pytest.raises(camera_ipc_client.CameraServiceError, match="not the model's inputs"):
        await camera_ipc_client.infer_vla({"wrong": np.zeros((224, 224, 3), np.float32)})


def test_a_box_is_placed_where_its_foot_meets_the_ground():
    bearing, distance = GEOMETRY.project([310, 100, 330, 240], 640, 480)  # foot at the centre
    assert bearing == pytest.approx(0.0, abs=1e-9)
    assert distance == pytest.approx(AHEAD_M)

    right_bearing, _ = GEOMETRY.project([600, 100, 640, 240], 640, 480)
    # On a tilted camera a ray off to the side meets the ground at a wider angle than in the image.
    a = (1240 / 640 - 1.0) * math.tan(math.radians(62.2 / 2))
    assert right_bearing == pytest.approx(math.degrees(math.atan2(a, math.cos(math.radians(30)))))
    turned = CameraGeometry(**{**GEOMETRY.__dict__, "yaw_deg": 90.0})
    assert turned.project([310, 100, 330, 240], 640, 480)[0] == pytest.approx(90.0)


def test_a_foot_at_or_above_the_horizon_or_too_far_is_not_placed():
    level = CameraGeometry(hfov_deg=62.2, vfov_deg=48.8, height_m=1.0, pitch_down_deg=0.0)
    assert level.project([310, 0, 330, 200], 640, 480) is None  # above the image centre
    short = CameraGeometry(**{**GEOMETRY.__dict__, "max_range_m": 1.0})
    assert short.project([310, 100, 330, 240], 640, 480) is None
    assert GEOMETRY.project([1, 2, 3], 640, 480) is None
    assert GEOMETRY.project([310, 100, 330, 240], 0, 480) is None


@pytest.mark.parametrize("yaw_deg", [0.0, 20.0])
@pytest.mark.parametrize(
    ("box", "told", "cut_at"),
    [
        ([0, 50, 300, 300], (), [0]),
        ([400, 0, 625, 470], (), [625]),  # a detector's box stops short of the side of the picture
        ([5, 0, 640, 470], (), [5, 640]),
        ([25, 100, 480, 240], (), []),
        # The detector's second look ends inside the picture.
        ([160, 100, 400, 240], ["left"], [160]),
        ([200, 100, 480, 240], ["right"], [480]),
        ([160, 100, 480, 240], ["left", "right"], [160, 480]),
        ([0, 100, 480, 240], ["left", "right"], [0, 480]),
    ],
)
def test_where_the_side_of_the_picture_cuts_a_box_off(box, told, cut_at, yaw_deg):
    turned = CameraGeometry(**{**GEOMETRY.__dict__, "yaw_deg": yaw_deg})

    def aside(x0, x1):  # of the mower's axis, in metres
        bearing, distance = turned.project([x0, box[1], x1, box[3]], 640, 480)
        return distance * math.sin(math.radians(bearing))

    ends = [aside(x, x) - aside(box[0], box[2]) for x in cut_at]
    assert turned.cut(box, 640, 480, None, told) == (pytest.approx(ends) if ends else None)


async def test_the_uplink_says_where_a_box_is_cut_off():
    """Its foot is 2 m along the lens axis: half of half the picture is tan(31.1) = 0.60 m."""
    feed = _feed(
        GEOMETRY,
        [
            _box("fence", 0.9, [0, 100, 320, 240]),
            _box("post", 0.8, [310, 100, 330, 240]),
            # The detector says so of what its second look saw only up to column 480.
            _box("hedge", 0.7, [320, 100, 480, 240]) | {"cut_off": ["right"]},
        ],
    )
    await feed.poll_once()
    (fence, post, hedge), _ = feed.uplink_detections()
    assert fence.cut_m == [pytest.approx(-0.6033, abs=1e-3)] and post.cut_m is None
    assert fence.model_dump(by_alias=True)["x"] == [-0.6]
    assert hedge.cut_m == [pytest.approx(0.6033 / 2, abs=1e-3)]


def _feed(geometry, objects, age_s=0.05):
    captured = time.monotonic_ns() // 1_000_000 - int(age_s * 1000)
    data = {"frame_id": "f", "width": 640, "height": 480, "captured_mono_ms": captured}
    data["annotations"] = _annotations(*objects)

    async def fetch():
        return data

    return DetectionFeed(geometry, min_conf=0.4, max_age_s=0.5, period_s=0.2, fetch=fetch)


async def test_the_feed_keeps_confident_fresh_placeable_boxes_up_to_one_uplink():
    feed = _feed(
        GEOMETRY, [_box("person", 0.9, [310, 100, 330, 240]), _box("toy", 0.3, [0, 0, 9, 9])]
    )
    await feed.poll_once()
    detections, left_out = feed.uplink_detections()
    assert [(d.cls, round(d.range_m, 3)) for d in detections] == [("person", round(AHEAD_M, 3))]
    assert left_out == 0

    many = _feed(
        GEOMETRY, [_box(f"rock{i}", 0.5 + i / 100, [310, 100, 330, 240]) for i in range(20)]
    )
    await many.poll_once()
    detections, left_out = many.uplink_detections()
    assert len(detections) == MAX_DETECTIONS and left_out == 20 - MAX_DETECTIONS
    assert detections[0].conf == pytest.approx(0.69)  # the most confident first

    stale = _feed(GEOMETRY, [_box("person", 0.9, [310, 100, 330, 240])], age_s=0.6)
    await stale.poll_once()
    assert stale.uplink_detections() == ([], 0)


async def test_the_uplink_carries_the_feeds_detections_and_none_without_geometry():
    feed = _feed(GEOMETRY, [_box("person", 0.9, [310, 100, 330, 240])])
    await feed.poll_once()
    nav = NavigationService()
    gnss = lambda: GnssSnapshot(40.0, -83.0, "rtk_fixed", 0.1)  # noqa: E731
    follower = ThorPlanFollower(nav, None, gnss, detections=feed.uplink_detections)

    uplink = follower.build_uplink()
    assert uplink.lat == 40.0 and uplink.detections[0].cls == "person"
    assert uplink.detections_dropped is None

    blind = _feed(None, [_box("person", 0.9, [310, 100, 330, 240])])
    await blind.poll_once()
    assert (
        ThorPlanFollower(nav, None, gnss, detections=blind.uplink_detections)
        .build_uplink()
        .detections
        == []
    )


def test_unmeasured_camera_geometry_keeps_detections_off_and_says_why():
    settings = DetectionSettings()
    assert settings.geometry() is None
    assert detections_off_reason(settings).startswith("camera geometry not measured")
    measured = DetectionSettings(hfov_deg=62.2, vfov_deg=48.8, height_m=1.0, pitch_down_deg=30.0)
    assert measured.geometry() == GEOMETRY and detections_off_reason(measured) is None
