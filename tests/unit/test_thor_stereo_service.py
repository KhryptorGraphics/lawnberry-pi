"""``ThorStereoService``: what it accepts, what it refuses, and how it answers "how far".

The service is the only place the Thor's bytes are trusted, so every refusal is pinned here:
the source address, the signature, the schema, the frame's age, the session's sequence. The
depth lookup is pinned too -- it is what ranges the Hailo's boxes on the uplink.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path

import pytest
import yaml

from backend.src.services.thor_stereo_service import (
    FRESH_AGE_MS,
    ThorStereoService,
    get_thor_stereo_service,
    set_thor_stereo_service,
)

KEY = bytes(range(32))
PEER = "192.168.1.93"
START_MS = 1_000_000


class Clock:
    """A monotonic clock the test moves by hand."""

    def __init__(self, now: int = START_MS + 100) -> None:
        self.now = now

    def __call__(self) -> int:
        return self.now


def _grid(w: int = 32, h: int = 24, fill: int = 0) -> dict:
    return {"w": w, "h": h, "mm": [fill] * (w * h)}


def _result(**overrides) -> dict:
    payload = {
        "v": 1,
        "boot_id": 7,
        "seq": 1,
        "frame_id": "stereo_000001",
        "frame_mono_ms": START_MS,
        "infer_ms": 41.2,
        "model": "ssdlite_mobiledet_coco_qat_postprocess",
        "calibration_id": "abc123def456",
        "depth_valid": True,
        "depth_grid": _grid(),
        "obstacles": [
            {
                "kind": "obstacle",
                "label": None,
                "score": 0.8,
                "distance_m": 2.02,
                "bearing_deg": -3.5,
                "width_m": 0.4,
                "height_m": 0.55,
            }
        ],
        "detections": [],
    }
    payload.update(overrides)
    return payload


def _body(payload: dict) -> bytes:
    return json.dumps(payload, separators=(",", ":")).encode()


def _sign(body: bytes, key: bytes = KEY) -> str:
    return hmac.new(key, body, hashlib.sha256).hexdigest()


@pytest.fixture
def service() -> ThorStereoService:
    return ThorStereoService(KEY, PEER, clock=Clock())


def test_a_signed_result_from_the_peer_is_accepted(service):
    payload = _result()
    body = _body(payload)
    status, answer = service.ingest(body, _sign(body), PEER)
    assert (status, answer) == (202, {"ok": True})
    state = service.status()
    assert state["id"] == "thor_stereo" and state["online"] is True
    assert state["accepted"] == 1 and state["rejected"] == 0
    assert state["frame_id"] == "stereo_000001" and state["seq"] == 1
    assert state["age_ms"] == 100
    assert state["obstacles"][0]["distance_m"] == 2.02


def test_status_says_what_the_thors_detector_did(service):
    body = _body(_result(detector={"state": "off", "reason": "yard.onnx does not exist"}))
    assert service.ingest(body, _sign(body), PEER)[0] == 202
    assert service.status()["detector"] == {"state": "off", "reason": "yard.onnx does not exist"}
    # A Thor that does not say: unknown, not "live".
    body = _body(_result(seq=2))
    assert service.ingest(body, _sign(body), PEER)[0] == 202
    assert service.status()["detector"] is None


def test_the_grid_never_reaches_the_status_payload(service):
    body = _body(_result())
    service.ingest(body, _sign(body), PEER)
    state = service.status()
    assert "depth_grid" not in state and "mm" not in json.dumps(state)


def test_without_a_key_every_result_is_refused():
    disabled = ThorStereoService(None, PEER, clock=Clock())
    body = _body(_result())
    status, answer = disabled.ingest(body, _sign(body), PEER)
    assert status == 503 and "link key" in answer["error"]
    assert disabled.status()["online"] is False
    assert disabled.status()["error"] is not None


def test_a_result_from_another_host_is_refused(service):
    body = _body(_result())
    status, answer = service.ingest(body, _sign(body), "192.168.1.64")
    assert status == 401 and "192.168.1.93 only" in answer["error"]
    assert service.status()["accepted"] == 0


def test_a_bad_signature_is_refused(service):
    body = _body(_result())
    wrong = _sign(body, bytes(range(1, 33)))
    status, answer = service.ingest(body, wrong, PEER)
    assert status == 401 and "signature" in answer["error"]
    status, _ = service.ingest(body, "", PEER)
    assert status == 401


def test_a_body_over_the_limit_is_refused_before_it_is_parsed():
    small = ThorStereoService(KEY, PEER, max_body_bytes=64, clock=Clock())
    body = _body(_result())
    status, answer = small.ingest(body, _sign(body), PEER)
    assert status == 413 and "over the 64-byte limit" in answer["error"]


@pytest.mark.parametrize(
    ("overrides", "needle"),
    [
        ({"depth_grid": None}, "depth_grid"),
        ({"depth_grid": {"w": 4, "h": 3, "mm": [0] * 11}}, "values"),
        ({"depth_grid": {"w": 4, "h": 3, "mm": [0] * 12, "extra": 1}}, "extra"),
        ({"v": 2}, "v"),
        ({"depth_valid": "yes"}, "depth_valid"),
        ({"obstacles": [{"kind": "obstacle", "score": 2.0}]}, "score"),
    ],
)
def test_a_body_that_is_not_a_result_is_refused(service, overrides, needle):
    payload = _result(**overrides)
    if "depth_grid" in overrides and overrides["depth_grid"] is None:
        payload.pop("depth_grid")
    body = _body(payload)
    status, answer = service.ingest(body, _sign(body), PEER)
    assert status == 422, answer
    assert needle in answer["error"]


def test_a_stale_result_is_refused(service):
    clock = Clock(START_MS + 5_000)  # 5 s after the stamp: over the 2 s limit
    late = ThorStereoService(KEY, PEER, clock=clock)
    body = _body(_result())
    status, answer = late.ingest(body, _sign(body), PEER)
    assert status == 409 and "ms old" in answer["error"]


def test_a_stamp_from_the_future_is_refused(service):
    body = _body(_result(frame_mono_ms=START_MS + 60_000))
    status, answer = service.ingest(body, _sign(body), PEER)
    assert status == 409 and "future" in answer["error"]


def test_a_zero_boot_id_is_refused(service):
    body = _body(_result(boot_id=0))
    status, answer = service.ingest(body, _sign(body), PEER)
    assert status == 409 and "boot id 0" in answer["error"]


def test_the_sequence_must_advance(service):
    for seq in (1, 2, 3):
        body = _body(_result(seq=seq))
        assert service.ingest(body, _sign(body), PEER)[0] == 202
    replay = _body(_result(seq=3))
    status, answer = service.ingest(replay, _sign(replay), PEER)
    assert status == 409 and "does not follow" in answer["error"]
    older = _body(_result(seq=2))
    assert service.ingest(older, _sign(older), PEER)[0] == 409
    ahead = _body(_result(seq=4))
    assert service.ingest(ahead, _sign(ahead), PEER)[0] == 202
    assert service.status()["seq"] == 4


def test_a_new_boot_id_starts_a_new_session(service):
    body = _body(_result(seq=9))
    assert service.ingest(body, _sign(body), PEER)[0] == 202
    # A restart picks a new id and counts from 1 again; that must not look like a replay.
    restarted = _body(_result(boot_id=99, seq=1))
    assert service.ingest(restarted, _sign(restarted), PEER)[0] == 202
    assert service.status()["boot_id"] == 99
    # ... and the old session's late frames are refused by the sequence, not accepted.
    stale_session = _body(_result(seq=10))
    assert service.ingest(stale_session, _sign(stale_session), PEER)[0] == 409


def test_a_stale_result_goes_offline_and_stops_being_fresh():
    clock = Clock()
    service = ThorStereoService(KEY, PEER, clock=clock)
    body = _body(_result())
    assert service.ingest(body, _sign(body), PEER)[0] == 202
    assert service.online() is True and service.fresh() is True
    clock.now += FRESH_AGE_MS + 1
    assert service.fresh() is False and service.online() is True
    clock.now += 3_000
    assert service.online() is False
    assert service.status()["obstacles"] == []


def test_a_capture_time_sent_back_again_does_not_renew_the_age():
    clock = Clock()
    service = ThorStereoService(KEY, PEER, clock=clock)
    body = _body(_result(seq=1))
    assert service.ingest(body, _sign(body), PEER)[0] == 202
    clock.now += 500
    body = _body(_result(seq=2))  # a new result over the same picture
    assert service.ingest(body, _sign(body), PEER)[0] == 202
    assert service.status()["age_ms"] == 600 and service.fresh() is False


def test_a_result_without_usable_depth_is_never_fresh():
    service = ThorStereoService(KEY, PEER, clock=Clock())
    body = _body(_result(depth_valid=False))
    assert service.ingest(body, _sign(body), PEER)[0] == 202
    assert service.fresh() is False
    assert service.status()["depth_valid"] is False


def _straight_calibration(tmp_path) -> tuple[Path, str]:
    """A calibration whose rectification moves nothing (no distortion, no turn), and its id."""
    pytest.importorskip("cv2")
    k = [[450.0, 0.0, 320.0], [0.0, 450.0, 240.0], [0.0, 0.0, 1.0]]
    document = {
        "image_size": [640, 480],
        "K_left": k,
        "D_left": [0.0] * 5,
        "K_right": k,
        "D_right": [0.0] * 5,
        "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "T": [-0.06, 0.0, 0.0],
    }
    path = tmp_path / "stereo_calibration.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _ranging(tmp_path, grid: dict, *, clock: Clock | None = None) -> ThorStereoService:
    """A service with that calibration and one accepted result over ``grid``."""
    path, calibration_id = _straight_calibration(tmp_path)
    service = ThorStereoService(KEY, PEER, clock=clock or Clock(), calibration_path=path)
    body = _body(_result(depth_grid=grid, calibration_id=calibration_id))
    assert service.ingest(body, _sign(body), PEER)[0] == 202
    return service


def test_the_point_is_read_from_the_grid_under_the_boxs_foot(tmp_path):
    grid = _grid()
    # The cell at row 13, column 16 is u 320..340, v 260..280 of a 640x480 frame.
    grid["mm"][13 * 32 + 16] = 2_000
    service = _ranging(tmp_path, grid)
    # A box whose foot is at (330, 260) in a 640x480 frame: that cell, along the foot's ray.
    point = pytest.approx((10 / 450 * 2.0, 20 / 450 * 2.0, 2.0))
    assert service.point_at([320, 240, 340, 260], 640, 480) == point
    # A box far to the left has no valid depth under it.
    assert service.point_at([0, 240, 20, 260], 640, 480) is None
    # The same box in a 1280x960 frame lands on the same cell (the frame is scaled).
    assert service.point_at([640, 480, 680, 520], 1280, 960) == point


def test_no_point_for_rubbish_or_a_picture_of_another_shape(tmp_path):
    service = _ranging(tmp_path, _grid(fill=1_500))
    assert service.point_at([1, 2, 3], 640, 480) is None
    assert service.point_at("nope", 640, 480) is None
    assert service.point_at([0, 0, 10, 10], 0, 480) is None
    assert service.point_at([0, 0, 10, 10], 640, 640) is None
    assert service.point_at([0, 0, 10, 10], 640, 480)[2] == pytest.approx(1.5)


def test_no_point_from_a_result_that_is_no_longer_fresh(tmp_path):
    clock = Clock()
    service = _ranging(tmp_path, _grid(fill=1_500), clock=clock)
    assert service.point_at([0, 0, 10, 10], 640, 480) is not None
    clock.now += FRESH_AGE_MS
    assert service.point_at([0, 0, 10, 10], 640, 480) is None


@pytest.mark.parametrize("spoil", ["missing", "another", "unreadable"])
def test_without_the_thors_calibration_no_depth_is_claimed(tmp_path, spoil):
    service = _ranging(tmp_path, _grid(fill=1_500))
    path = tmp_path / "stereo_calibration.yaml"
    if spoil == "missing":
        path.unlink()
    elif spoil == "another":  # recalibrated here, not on the Thor
        path.write_text(path.read_text(encoding="utf-8").replace("450.0", "451.0"))
    else:
        path.write_text("image_size: [640, 480]\n", encoding="utf-8")
        calibration_id = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        body = _body(_result(seq=2, depth_grid=_grid(fill=1_500), calibration_id=calibration_id))
        assert service.ingest(body, _sign(body), PEER)[0] == 202
    assert service.point_at([0, 0, 10, 10], 640, 480) is None


def test_no_point_before_anything_arrives(service):
    assert service.point_at([0, 0, 10, 10], 640, 480) is None


def test_the_process_wide_default_refuses_results():
    set_thor_stereo_service(None)
    fallback = get_thor_stereo_service()
    assert fallback.status()["online"] is False
    assert fallback.ingest(b"{}", "00", PEER)[0] == 503
    installed = ThorStereoService(KEY, PEER, clock=Clock())
    set_thor_stereo_service(installed)
    assert get_thor_stereo_service() is installed
    set_thor_stereo_service(None)
