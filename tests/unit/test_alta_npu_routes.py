"""GET /api/v2/camera/npu-frame and GET /api/v2/ai/detectors against the real routers.

The frames come from the real camera service in SIM_MODE, serving its IPC socket from a temporary
directory; the Alta NPU entry from a running detection receiver fed over loopback UDP.
"""

from __future__ import annotations

import asyncio
import io
import os
import tempfile

import httpx
import pytest
from fastapi import FastAPI

from backend.src.api.routers import ai_control, camera
from backend.src.middleware.rate_limiting import GENERAL_BURST, register_global_rate_limiter
from backend.src.services import camera_ipc_client
from backend.src.services import peer_detector_service as detector_module
from backend.src.services.camera_stream_service import CameraStreamService
from backend.src.services.peer_detector_service import PeerDetectorService, monotonic_ms
from tests.unit._alta_npu_wire import datagram, free_udp_port, loopback_environ, send

Image = pytest.importorskip("PIL.Image")

ALTA = ("10.73.56.2", 40312)
STRANGER = ("192.168.1.50", 50000)


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(camera.router, prefix="/api/v2/camera")
    app.include_router(ai_control.router, prefix="/api/v2/ai")
    return app


async def _get(path: str, *, client=ALTA, headers=None) -> httpx.Response:
    transport = httpx.ASGITransport(app=_app(), client=client)
    async with httpx.AsyncClient(transport=transport, base_url="http://lawnberry") as http:
        return await http.get(path, headers=headers)


@pytest.fixture(autouse=True)
def detector_config(monkeypatch):
    """The production defaults: the Alta is 10.73.56.2, no controller-link peer configured."""
    monkeypatch.delenv("LAWNBERRY_CONTROLLER_PEER_ADDRESS", raising=False)
    monkeypatch.setattr(
        detector_module, "_peer_detector_service", PeerDetectorService({}, sim=True)
    )


@pytest.fixture
def no_camera(monkeypatch):
    """No camera service: its socket path names nothing."""
    with tempfile.TemporaryDirectory(prefix="lbcam") as directory:
        monkeypatch.setattr(camera_ipc_client, "SOCKET_PATH", os.path.join(directory, "none"))
        yield


@pytest.fixture
async def camera_service(monkeypatch):
    """The camera service (SIM) on a socket of its own. A short path: AF_UNIX allows 107 bytes."""
    with tempfile.TemporaryDirectory(prefix="lbcam") as directory:
        service = CameraStreamService(sim_mode=True)
        service.socket_path = os.path.join(directory, "camera.sock")
        monkeypatch.setattr(camera_ipc_client, "SOCKET_PATH", service.socket_path)
        assert await service.initialize()
        try:
            yield service
        finally:
            await service.shutdown()


def _publish_sim_frame(service: CameraStreamService) -> None:
    """One SIM frame (1280 x 720, a green test card), made current as the capture loop does."""
    service.stream.current_frame = service._create_frame_object(
        *service._generate_simulated_frame()
    )


async def test_npu_frame_is_a_stretched_square_jpeg_with_its_capture_time(camera_service):
    before = monotonic_ms()
    _publish_sim_frame(camera_service)
    captured = monotonic_ms()
    await asyncio.sleep(0.05)
    response = await _get("/api/v2/camera/npu-frame")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["cache-control"] == "no-store"
    # The stamp is the picture's, not the request's: the Alta's result is aged from capture.
    assert before <= int(response.headers["x-frame-mono-ms"]) <= captured
    assert float(response.headers["x-frame-age-s"]) >= 0.05
    image = Image.open(io.BytesIO(response.content))
    assert (image.format, image.size) == ("JPEG", (320, 320))
    # Stretched, not letterboxed: the 16:9 card fills the square, so row 30 is still the card's
    # green where a letterbox would have its black bar (rows 0-69).
    red, green, blue = image.convert("RGB").getpixel((160, 30))
    assert green > 80 and red < 60 and blue < 60


@pytest.mark.parametrize(("asked", "served"), [(10, 64), (64, 64), (512, 512), (5000, 1280)])
async def test_npu_frame_size_is_clamped(camera_service, asked, served):
    _publish_sim_frame(camera_service)
    response = await _get(f"/api/v2/camera/npu-frame?size={asked}")
    assert response.status_code == 200
    assert Image.open(io.BytesIO(response.content)).size == (served, served)


@pytest.mark.parametrize(
    ("client", "headers", "status"),
    [
        (ALTA, None, 200),
        (("127.0.0.1", 50000), None, 200),
        (STRANGER, None, 403),
        (("10.73.56.3", 50000), None, 403),
        # Relayed by a local forwarder (the UI server) for a LAN browser: not this host's request.
        (("127.0.0.1", 50000), {"X-Forwarded-For": "192.168.1.50"}, 403),
        (("127.0.0.1", 50000), {"X-Forwarded-For": "127.0.0.1"}, 200),
    ],
)
async def test_npu_frame_serves_the_peer_and_this_host_only(
    camera_service, client, headers, status
):
    _publish_sim_frame(camera_service)
    response = await _get("/api/v2/camera/npu-frame", client=client, headers=headers)
    assert response.status_code == status
    if status == 403:
        assert response.text == (
            "NPU frames are served to the controller peer and to this host only."
        )


async def test_the_controller_link_peer_may_fetch_frames_too(camera_service, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_CONTROLLER_PEER_ADDRESS", "10.73.56.9")
    monkeypatch.setattr(
        detector_module, "_peer_detector_service", PeerDetectorService({}, sim=True)
    )
    _publish_sim_frame(camera_service)
    response = await _get("/api/v2/camera/npu-frame", client=("10.73.56.9", 50000))
    assert response.status_code == 200


async def test_npu_frame_is_503_without_the_camera_service(no_camera):
    response = await _get("/api/v2/camera/npu-frame")
    assert response.status_code == 503
    assert response.text == camera_ipc_client.UNAVAILABLE_DETAIL


async def test_npu_frame_is_503_before_the_first_frame(camera_service):
    response = await _get("/api/v2/camera/npu-frame")
    assert (response.status_code, response.text) == (503, "No frame available")


async def test_a_stranger_gets_403_even_without_a_camera(no_camera):
    response = await _get("/api/v2/camera/npu-frame", client=STRANGER)
    assert response.status_code == 403


async def test_the_alta_is_not_rate_limited_at_its_frame_rate(no_camera, monkeypatch):
    """The Alta's frame requests have an allowance of their own: at 5 Hz they would use up all the
    general limit gives this address."""
    for name in ("RATE", "BURST", "EXEMPT", "OVERRIDES"):
        monkeypatch.delenv(f"GLOBAL_RATE_LIMIT_{name}", raising=False)  # tests/conftest.py's
    app = _app()
    register_global_rate_limiter(app)
    transport = httpx.ASGITransport(app=app, client=ALTA)
    async with httpx.AsyncClient(transport=transport, base_url="http://lawnberry") as http:
        frames = [(await http.get("/api/v2/camera/npu-frame")).status_code for _ in range(30)]
        general = 2 * GENERAL_BURST
        others = [(await http.get("/api/v2/ai/detectors")).status_code for _ in range(general)]
    assert frames == [503] * 30
    assert others[:GENERAL_BURST] == [200] * GENERAL_BURST and 429 in others


@pytest.fixture
async def alta_receiver(monkeypatch):
    port = free_udp_port()
    service = PeerDetectorService(loopback_environ(port), sim=False)
    await service.start()
    monkeypatch.setattr(detector_module, "_peer_detector_service", service)
    try:
        yield service, port
    finally:
        await service.stop()


async def test_detectors_lists_the_hailo_and_the_alta_npu(camera_service, alta_receiver):
    await send(alta_receiver, datagram(detections=((0, 91, 0, 0, 65535, 32768),)))
    response = await _get("/api/v2/ai/detectors", client=STRANGER)

    assert response.status_code == 200
    hailo, alta, thor = response.json()["detectors"]
    # The camera service's detector (services/hailo_detections.py): a fresh service has not
    # loaded it and has not analysed a frame, and the entry says both.
    assert hailo == {
        "id": "hailo",
        "online": False,
        "state": "unloaded",
        "model": None,
        "hardware_available": False,
        "error": None,
        "detector": {"state": "down", "age_s": None},
        "frame": None,
        "detections": [],
        "detections_error": "No analysed frame yet",
    }
    assert alta["id"] == "alta_npu" and alta["online"] is True and alta["delegate"] == "npu"
    # ``datagram`` sends what a detector that does not name its list sends: the id alone.
    assert alta["detections"] == [
        {"class_id": 0, "class": None, "score": 91, "box": [0.0, 0.0, 1.0, 0.50001]}
    ]
    assert (alta["accepted"], alta["rejected"]) == (1, 0)
    assert alta.keys() == alta_receiver[0].status().keys()
    # The Thor's stereo layer (services/thor_stereo_service.py): no key and no result in this
    # rig, so it is offline with its own reason, and the vision guard never speaks.
    assert thor["id"] == "thor_stereo" and thor["online"] is False
    # No lifespan here, so no guard is installed: the key is present and null.
    assert "guard" in thor and thor["guard"] is None
    assert "depth_grid" not in thor


async def test_detectors_says_why_each_is_offline(no_camera):
    response = await _get("/api/v2/ai/detectors")

    hailo, alta, thor = response.json()["detectors"]
    assert hailo == {
        "id": "hailo",
        "online": False,
        "state": None,
        "model": None,
        "hardware_available": False,
        "error": camera_ipc_client.UNAVAILABLE_DETAIL,
        "detector": {"state": "down", "age_s": None},
        "frame": None,
        "detections": [],
    }
    assert alta["online"] is False and alta["detections"] == []
    assert alta["detail"] == "SIM_MODE: the link to the Alta NPU is not opened in simulation."
    assert thor["id"] == "thor_stereo" and thor["online"] is False
