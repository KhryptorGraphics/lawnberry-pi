"""The Hailo uplink's range: the Thor's depth where it has one, the flat-ground geometry else.

``DetectionFeed`` is the one place the two layers meet. A box's range and bearing are over the
ground, from the point under its foot: measured by the Thor's stereo depth when it has one
there, and from ``CameraGeometry.project`` otherwise. A box the geometry cannot place is left
out, depth or no depth.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import time

import pytest
import yaml

from backend.src.services.hailo_detections import CameraGeometry, DetectionFeed
from backend.src.services.thor_stereo_service import ThorStereoService

#: A camera that places a box's foot at ~2.0 m on flat ground (12 deg down, 0.55 m up).
GEOMETRY = CameraGeometry(
    hfov_deg=56.0,
    vfov_deg=44.0,
    height_m=0.55,
    pitch_down_deg=12.0,
    yaw_deg=0.0,
    forward_offset_m=0.0,
    right_offset_m=0.0,
    max_range_m=20.0,
)
#: A box whose foot is low in the frame: placeable on the ground, well inside the range.
BOX = [300.0, 300.0, 340.0, 400.0]
FRAME_W, FRAME_H = 640, 480


class FakeDepth:
    """The ``DepthSource`` protocol: the point under every foot (None: no depth there)."""

    def __init__(self, point: tuple[float, float, float] | None) -> None:
        self.point = point
        self.asked: list[tuple] = []

    def point_at(self, bbox, width, height) -> tuple[float, float, float] | None:
        self.asked.append((bbox, width, height))
        return self.point


def _annotations(box=BOX, *, cls: str = "person", conf: float = 0.9, age_s: float = 0.05) -> dict:
    return {
        "frame_id": "stereo_000001",
        "timestamp": "2026-12-10T05:00:00+00:00",
        "captured_mono_ms": time.monotonic_ns() // 1_000_000 - int(age_s * 1000),
        "width": FRAME_W,
        "height": FRAME_H,
        "annotations": [
            {
                "type": "object_detection",
                "source": "hardware",
                "objects": [{"class": cls, "confidence": conf, "bbox": box}],
            }
        ],
    }


def _feed(depth_source=None, *, data: dict | None = None, geometry=GEOMETRY) -> DetectionFeed:
    async def fetch() -> dict:
        return data if data is not None else _annotations()

    return DetectionFeed(
        geometry,
        min_conf=0.4,
        max_age_s=0.5,
        period_s=0.2,
        depth_source=depth_source,
        fetch=fetch,
    )


async def test_the_range_is_over_the_ground_not_along_the_lens_axis():
    # A point 3.5 m ahead over the ground and 0.35 m below the lens: along the 12 deg
    # down-pointing axis it is farther than over the ground.
    p = math.radians(12.0)
    along = 3.5 * math.cos(p) + 0.35 * math.sin(p)
    depth = FakeDepth((0.0, 0.35 * math.cos(p) - 3.5 * math.sin(p), along))
    feed = _feed(depth)
    await feed.poll_once()
    kept, dropped = feed.uplink_detections()
    assert dropped == 0 and len(kept) == 1
    assert kept[0].range_m == pytest.approx(3.5) and along > 3.49
    assert kept[0].cls == "person" and kept[0].conf == pytest.approx(0.9)
    assert kept[0].bearing_deg == pytest.approx(0.0, abs=1e-9)
    assert depth.asked == [(BOX, FRAME_W, FRAME_H)]


async def test_where_a_box_is_cut_off_goes_with_the_measured_distance():
    """A box covers twice as much ground at twice the distance."""
    for along in (3.0, 6.0):
        wide = _annotations(box=[0.0, 100.0, 640.0, 300.0])
        feed = _feed(FakeDepth((0.0, 0.3, along)), data=wide)
        await feed.poll_once()
        (seen,), _ = feed.uplink_detections()
        half = along * math.tan(math.radians(GEOMETRY.hfov_deg / 2))
        assert seen.cut_m == pytest.approx([-half, half])


async def test_no_depth_at_all_is_the_geometry_alone():
    feed = _feed(None)
    await feed.poll_once()
    kept, _ = feed.uplink_detections()
    assert [(d.bearing_deg, d.range_m) for d in kept] == [GEOMETRY.project(BOX, 640, 480)]


async def test_a_box_without_depth_under_it_keeps_the_geometry_range():
    depth = FakeDepth(None)
    feed = _feed(depth)
    await feed.poll_once()
    kept, _ = feed.uplink_detections()
    assert [(d.bearing_deg, d.range_m) for d in kept] == [GEOMETRY.project(BOX, 640, 480)]
    assert len(depth.asked) == 1


async def test_a_box_the_geometry_cannot_place_is_left_out_even_with_depth():
    # The foot at the very top of the frame is at or above the horizon: no ground to meet.
    data = _annotations(box=[300.0, 10.0, 340.0, 20.0])
    depth = FakeDepth((0.0, 0.0, 2.0))
    feed = _feed(depth, data=data)
    await feed.poll_once()
    kept, _ = feed.uplink_detections()
    assert kept == []
    assert depth.asked == []  # nothing to range: the box never reached the depth lookup


async def test_an_old_frame_is_not_uplinked_at_all():
    feed = _feed(FakeDepth((0.0, 0.0, 2.5)), data=_annotations(age_s=5.0))
    await feed.poll_once()
    assert feed.uplink_detections() == ([], 0)


# --- the whole chain: raw box -> rectified grid -> ground, against closed form -----------------

KEY = bytes(range(32))
PEER = "192.168.1.93"
#: A real-shaped left lens (barrel distortion) and a right one turned a little against it, so
#: rectification moves pixels and turns the axis the depth is measured along.
K = [[450.0, 0.0, 322.0], [0.0, 450.0, 236.0], [0.0, 0.0, 1.0]]
D = [-0.12, 0.02, 0.001, -0.001, 0.0]
R = [0.01, 0.025, 0.004]  # Rodrigues vector, rad
T = [-0.06, 0.001, 0.002]
MOUNT = CameraGeometry(
    hfov_deg=70.8,
    vfov_deg=56.1,
    height_m=1.4,
    pitch_down_deg=25.0,
    yaw_deg=4.0,
    forward_offset_m=0.3,
    right_offset_m=-0.1,
)


def _calibration(path) -> str:
    """The calibration file as ``scripts/stereo_calibrate.py`` writes it; its id."""
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    rotation, _ = cv2.Rodrigues(np.array(R))
    document = {
        "image_size": [640, 480],
        "K_left": K,
        "D_left": D,
        "K_right": K,
        "D_right": D,
        "R": rotation.tolist(),
        "T": T,
    }
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _camera_point(ahead: float, right: float) -> tuple[float, float, float]:
    """The ground point ``ahead``/``right`` of the antenna, in the camera's frame."""
    yaw, pitch = math.radians(MOUNT.yaw_deg), math.radians(MOUNT.pitch_down_deg)
    da, dr = ahead - MOUNT.forward_offset_m, right - MOUNT.right_offset_m
    f, r = da * math.cos(yaw) + dr * math.sin(yaw), dr * math.cos(yaw) - da * math.sin(yaw)
    h = MOUNT.height_m
    return (r, h * math.cos(pitch) - f * math.sin(pitch), f * math.cos(pitch) + h * math.sin(pitch))


def _accept(service: ThorStereoService, calibration_id: str, grid_mm) -> None:
    body = json.dumps(
        {
            "v": 1,
            "boot_id": 7,
            "seq": 1,
            "frame_mono_ms": time.monotonic_ns() // 1_000_000,
            "infer_ms": 1.0,
            "calibration_id": calibration_id,
            "depth_valid": True,
            "depth_grid": {"w": 32, "h": 24, "mm": grid_mm},
        }
    ).encode()
    signature = hmac.new(KEY, body, hashlib.sha256).hexdigest()
    assert service.ingest(body, signature, PEER) == (202, {"ok": True})


@pytest.mark.parametrize(
    ("ahead", "right"),
    [(2.3, 0.0), (2.8, -1.3), (2.8, 1.3), (1.6, 0.3), (5.3, -1.1)],
    ids=["centre", "left", "right", "near-bottom", "far-top"],
)
async def test_a_raw_box_is_ranged_over_the_ground_from_the_rectified_depth(tmp_path, ahead, right):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    from thor.stereo_sense.config import DepthSettings
    from thor.stereo_sense.depth import StereoDepth, load_calibration

    path = tmp_path / "stereo_calibration.yaml"
    calibration_id = _calibration(path)
    point = np.array(_camera_point(ahead, right))
    k, d = np.array(K), np.array(D)
    ((u, v),) = cv2.projectPoints(point.reshape(1, 3), np.zeros(3), np.zeros(3), k, d)[0][0:1, 0]
    assert 0 < u < 640 and 0 < v < 480

    # The depth as the Thor computes it: along the rectified axis, in the rectified grid.
    rotation, _ = cv2.Rodrigues(np.array(R))
    move = np.array(T).reshape(3, 1)
    r1, _, p1, *_ = cv2.stereoRectify(
        k, d, k, d, (640, 480), rotation, move, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )
    rectified = r1 @ point
    u_r = p1[0, 0] * rectified[0] / rectified[2] + p1[0, 2]
    v_r = p1[1, 1] * rectified[1] / rectified[2] + p1[1, 2]
    # ... and it is the pixel the Thor's own maps read for it (the same rectification).
    maps = StereoDepth(load_calibration(path), DepthSettings())._left_maps
    assert maps[0][round(v_r), round(u_r)] == pytest.approx(u, abs=1.0)
    assert maps[1][round(v_r), round(u_r)] == pytest.approx(v, abs=1.0)
    grid = [0] * (32 * 24)
    for row in range(int(v_r // 20) - 1, int(v_r // 20) + 2):
        for column in range(int(u_r // 20) - 1, int(u_r // 20) + 2):
            grid[row * 32 + column] = round(rectified[2] * 1000)

    service = ThorStereoService(KEY, PEER, calibration_path=path)
    _accept(service, calibration_id, grid)
    # The Hailo's box, in pixels of the raw 1280x960 eye, with its foot on the object.
    data = _annotations(box=[2 * u - 30, 2 * v - 120, 2 * u + 30, 2 * v])
    data.update(width=1280, height=960)
    feed = _feed(service, data=data, geometry=MOUNT)
    await feed.poll_once()
    (seen,), _ = feed.uplink_detections()

    assert seen.range_m == pytest.approx(math.hypot(ahead, right), abs=0.005)
    assert seen.bearing_deg == pytest.approx(math.degrees(math.atan2(right, ahead)), abs=0.05)
    assert abs(rectified[2] - seen.range_m) > 0.05  # not the distance along the lens axis
