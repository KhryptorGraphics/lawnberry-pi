"""A frozen camera is not a live one: a picture carries the time it was captured, what feeds a
detector or the depth layer gives no old one and says how old it is, and a time sent back by the
Alta ages its result from that capture.

The camera service runs under SIM_MODE on a socket in a temp dir, behind the real router. A
camera freezes as it does on the Pi: no new frame arrives and the newest one stays.
"""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
import time

import httpx
import numpy as np
import pytest
from fastapi import FastAPI

from backend.src.api.routers import camera
from backend.src.drivers.sensors.stereo_camera_driver import StereoFrame
from backend.src.services import camera_ipc_client
from backend.src.services.camera_stream_service import CameraStreamService
from backend.src.services.peer_detector_service import PeerDetectorService
from tests.unit._alta_npu_wire import datagram, loopback_environ

pytest.importorskip("cv2")

DAY_S = 86_400.0


def _now_ms() -> int:
    return time.monotonic_ns() // 1_000_000


@pytest.fixture
async def service(monkeypatch):
    with tempfile.TemporaryDirectory(prefix="lbcam") as directory:  # AF_UNIX: a short path
        service = CameraStreamService(sim_mode=True)
        service.socket_path = os.path.join(directory, "camera.sock")
        monkeypatch.setattr(camera_ipc_client, "SOCKET_PATH", service.socket_path)
        monkeypatch.setattr(camera, "_stereo_streams", camera._StreamSlots(1))
        await service._setup_ipc_server()
        try:
            yield service
        finally:
            await service.shutdown()


def _last_pictures(service: CameraStreamService, age_s: float) -> int:
    """Both cameras' newest pictures, captured ``age_s`` ago; the capture time."""
    captured = _now_ms() - int(age_s * 1000)
    service.stream.current_frame = service._create_frame_object(
        *service._generate_simulated_frame(), captured
    )
    eye = np.zeros((48, 64, 3), np.uint8)
    service._stereo_frame = StereoFrame(eye, eye, np.hstack([eye, eye]), time.time() - age_s, 1)
    service._stereo_captured_ms = captured
    service._stereo_state = "active"
    return captured


async def _get(path: str) -> httpx.Response:
    app = FastAPI()
    app.include_router(camera.router, prefix="/api/v2/camera")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://lawnberry") as http:
        return await asyncio.wait_for(http.get(path), timeout=10)


@pytest.mark.parametrize("age_s", [1.0, 5.0, 3 * DAY_S], ids=["1s", "5s", "3days"])
@pytest.mark.parametrize("path", ["npu-frame", "stereo/stream.mjpeg"])
async def test_a_frozen_camera_gives_no_picture_and_says_how_old(service, path, age_s):
    _last_pictures(service, age_s)

    response = await _get(f"/api/v2/camera/{path}")

    assert response.status_code == 503
    said = float(re.search(r"([\d.]+) s old", response.text)[1])
    assert said == pytest.approx(age_s, abs=0.3)


async def test_a_live_picture_goes_out_with_its_capture_time_not_a_new_one(service):
    captured = _last_pictures(service, 0.2)

    for path in ("npu-frame", "stereo/frame"):
        response = await _get(f"/api/v2/camera/{path}")
        assert response.status_code == 200
        assert int(response.headers["x-frame-mono-ms"]) == captured
        assert 0.2 <= float(response.headers["x-frame-age-s"]) < 0.5


async def test_a_view_shows_a_slightly_old_picture_with_its_age_and_no_frozen_one(service):
    _last_pictures(service, 1.0)
    response = await _get("/api/v2/camera/stereo/frame")
    assert response.status_code == 200 and float(response.headers["x-frame-age-s"]) >= 1.0

    _last_pictures(service, 5.0)
    assert (await _get("/api/v2/camera/stereo/frame")).status_code == 503
    assert (await _get("/api/v2/camera/frame")).json()["data"]["age_s"] >= 5.0


async def test_a_running_stream_sends_nothing_more_when_the_camera_freezes(service, monkeypatch):
    monkeypatch.setattr(camera, "STEREO_STREAM_GIVE_UP_S", 1.0)
    monkeypatch.setattr(camera, "STEREO_BACKOFF_MAX_S", 0.2)
    _last_pictures(service, 0.0)

    response = await _get("/api/v2/camera/stereo/stream.mjpeg?fps=15")  # returns when it ends

    assert response.status_code == 200
    assert response.content.count(b"Content-Type: image/jpeg") == 1


async def test_a_capture_time_sent_back_twice_does_not_make_the_picture_younger(service):
    _last_pictures(service, 0.1)
    echo = int((await _get("/api/v2/camera/npu-frame")).headers["x-frame-mono-ms"])
    alta = PeerDetectorService(loopback_environ(1), sim=False)

    assert alta.handle_datagram(datagram(seq=1, frame_mono_ms=echo), "127.0.0.1")
    first = alta.status()["age_ms"]
    await asyncio.sleep(0.2)
    assert alta.handle_datagram(datagram(seq=2, frame_mono_ms=echo), "127.0.0.1")

    assert first >= 100 and alta.status()["age_ms"] >= first + 200


def test_a_capture_time_from_before_a_restart_is_refused():
    alta = PeerDetectorService(loopback_environ(1), sim=False)
    before_restart = _now_ms() + 3_600_000  # the old run's clock was ahead of this one's

    assert not alta.handle_datagram(datagram(frame_mono_ms=before_restart), "127.0.0.1")
    assert alta.status()["online"] is False and alta.status()["age_ms"] is None
    assert camera_ipc_client.capture_age_s(before_restart) is None
