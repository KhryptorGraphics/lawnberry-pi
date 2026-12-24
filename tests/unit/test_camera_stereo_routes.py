"""GET /api/v2/camera/stereo/{status,frame,stream.mjpeg} against the real router.

The camera service is faked where the backend meets it: ``camera_ipc_client.send_command``
answers the two IPC commands the way ``CameraStreamService`` does (its envelopes and error
texts), so the encoding the router does on the way out and its refusals are the real ones.
"""

from __future__ import annotations

import asyncio
import base64
import io
import time

import httpx
import pytest
from fastapi import FastAPI
from starlette.requests import ClientDisconnect

from backend.src.api.routers import camera
from backend.src.middleware.rate_limiting import register_global_rate_limiter
from backend.src.services import camera_ipc_client

Image = pytest.importorskip("PIL.Image")

RED = (200, 30, 30)
BLUE = (30, 30, 200)
GREEN = (30, 200, 30)  # the depth map, in these tests
STALE = "The newest stereo frame is 3.1 s old (stereo camera active)"
NO_FRAME = "No stereo frame yet (the stereo camera cannot be opened: [Errno 2] No such device)"


def _jpeg(color: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, format="JPEG", quality=95)
    return out.getvalue()


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


class FakeCameraService:
    """What the camera service answers on its socket; ``calls`` is what it was asked."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.refusal: str | None = None  # an error envelope's text, for get_stereo_frame
        self.unavailable = False
        self.fresh_ids = True  # a new frame_id on every get_stereo_frame
        self.sequence = 0
        self.age_ms = 31  # how old the newest pair is when it is asked for
        self.status = {
            "state": "active",
            "error": None,
            "device_path": "/dev/v4l/by-id/stereo",
            "frame_count": 120,
            "width": 128,
            "height": 48,
            "eye_width": 64,
            "last_frame_age_s": 0.04,
        }

    async def send_command(self, command: str, *, timeout: float = 5.0, **extra) -> dict:
        self.calls.append({"command": command, **extra})
        if self.unavailable:
            return {
                "status": "error",
                "error": camera_ipc_client.UNAVAILABLE_DETAIL,
                "unavailable": True,
            }
        if command == "stereo_status":
            return {"status": "success", "data": self.status}
        if command == "get_stereo_depth":
            if self.refusal is not None:
                return {"status": "error", "error": self.refusal}
            if self.fresh_ids:
                self.sequence += 1
            return {
                "status": "success",
                "data": {
                    "frame_id": f"depth_{self.sequence:06d}",
                    "source_frame_id": 7,
                    "timestamp": "2026-12-07T06:24:00+00:00",
                    "age_s": 0.044,
                    "depth": _b64(_jpeg(GREEN)),
                    "width": 64,
                    "height": 48,
                    "num_disparities": 48,
                    "valid_fraction": 0.42,
                    "rectified": False,
                },
            }
        assert command == "get_stereo_frame"
        if self.refusal is not None:
            return {"status": "error", "error": self.refusal}
        if self.fresh_ids:
            self.sequence += 1
        data = {
            "frame_id": f"stereo_{self.sequence:06d}",
            "timestamp": "2026-12-07T06:24:00+00:00",
            "captured_mono_ms": time.monotonic_ns() // 1_000_000 - self.age_ms,
            "age_s": self.age_ms / 1000,
        }
        for eye in extra["eyes"]:
            data[eye] = _b64(_jpeg(RED if eye == "left" else BLUE))
        return {"status": "success", "data": data}

    def frame_requests(self) -> list[dict]:
        return [c for c in self.calls if c["command"] == "get_stereo_frame"]

    def depth_requests(self) -> list[dict]:
        return [c for c in self.calls if c["command"] == "get_stereo_depth"]


@pytest.fixture
def service(monkeypatch) -> FakeCameraService:
    fake = FakeCameraService()
    monkeypatch.setattr(camera_ipc_client, "send_command", fake.send_command)
    monkeypatch.setattr(camera, "_stereo_streams", camera._StreamSlots(camera.STEREO_MAX_STREAMS))
    return fake


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(camera.router, prefix="/api/v2/camera")
    return app


async def _get(path: str, app: FastAPI | None = None) -> httpx.Response:
    transport = httpx.ASGITransport(app=app or _app())
    async with httpx.AsyncClient(transport=transport, base_url="http://lawnberry") as http:
        return await http.get(path)


# --- status -------------------------------------------------------------------------------


async def test_status_is_the_camera_services_answer(service):
    response = await _get("/api/v2/camera/stereo/status")
    assert response.status_code == 200
    assert response.json() == {"status": "success", "data": service.status}
    assert service.calls == [{"command": "stereo_status"}]


async def test_status_reports_a_failed_camera_as_the_service_does(service):
    service.status = {**service.status, "state": "failed", "error": "no frame in 15 reads"}
    body = (await _get("/api/v2/camera/stereo/status")).json()
    assert body["data"]["state"] == "failed" and body["data"]["error"] == "no frame in 15 reads"


async def test_status_without_the_camera_service_is_a_state_not_an_error(service):
    service.unavailable = True
    response = await _get("/api/v2/camera/stereo/status")
    assert response.status_code == 200
    assert response.json() == {
        "status": "unavailable",
        "available": False,
        "detail": camera_ipc_client.UNAVAILABLE_DETAIL,
    }


# --- frame --------------------------------------------------------------------------------


async def test_frame_is_the_services_jpeg_with_its_age_and_id(service):
    response = await _get("/api/v2/camera/stereo/frame?eye=right&quality=50")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert 0.031 <= float(response.headers["x-frame-age-s"]) < 0.5
    assert int(response.headers["x-frame-mono-ms"]) <= time.monotonic_ns() // 1_000_000 - 31
    assert response.headers["x-frame-id"] == "stereo_000001"
    assert response.headers["cache-control"] == "no-store"
    assert response.content == _jpeg(BLUE)  # relayed as it came, not re-encoded
    assert service.frame_requests() == [
        {"command": "get_stereo_frame", "eyes": ["right"], "quality": 50}
    ]


async def test_frame_defaults_to_the_left_eye(service):
    response = await _get("/api/v2/camera/stereo/frame")
    assert response.content == _jpeg(RED)
    assert service.frame_requests()[0]["eyes"] == ["left"]
    assert service.frame_requests()[0]["quality"] == camera.STEREO_FRAME_QUALITY


@pytest.mark.parametrize(
    ("refusal", "needle"),
    [(STALE, "3.1 s old"), (NO_FRAME, "cannot be opened")],
)
async def test_frame_refused_by_the_service_is_a_503_with_its_reason(service, refusal, needle):
    service.refusal = refusal
    response = await _get("/api/v2/camera/stereo/frame")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "error" and needle in body["reason"]
    assert "unavailable" not in body


async def test_frame_without_the_camera_service_is_a_503_saying_so(service):
    service.unavailable = True
    response = await _get("/api/v2/camera/stereo/frame")
    assert response.status_code == 503
    assert response.json()["reason"] == camera_ipc_client.UNAVAILABLE_DETAIL
    assert response.json()["unavailable"] is True


async def test_frame_with_an_undecodable_eye_is_a_503(service, monkeypatch):
    async def corrupt(command, **extra):
        if command == "get_stereo_frame":
            return {"status": "success", "data": {"frame_id": "x", "left": "***not base64***"}}
        return {"status": "success", "data": {}}

    monkeypatch.setattr(camera_ipc_client, "send_command", corrupt)
    response = await _get("/api/v2/camera/stereo/frame")
    assert response.status_code == 503 and "base64" in response.json()["reason"]


@pytest.mark.parametrize(
    "query",
    [
        "eye=both",
        "eye=up",
        "eye=",
        "quality=9",
        "quality=96",
        "quality=high",
        "quality=",
        "quality=50.5",
        "eye=depth&quality=96",
    ],
)
async def test_frame_bad_parameters_are_a_400_and_never_reach_the_camera(service, query):
    response = await _get(f"/api/v2/camera/stereo/frame?{query}")
    assert response.status_code == 400
    assert response.json()["status"] == "error" and response.json()["reason"]
    assert service.calls == []


# --- stream: parameters and refusals ------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "eye=up",
        "eye=",
        "fps=fast",
        "fps=nan",
        "fps=",
        "quality=5",
        "quality=100",
        "quality=x",
        "eye=depth&fps=fast",
        "eye=depth&quality=5",
    ],
)
async def test_stream_bad_parameters_are_a_400(service, query):
    response = await _get(f"/api/v2/camera/stereo/stream.mjpeg?{query}")
    assert response.status_code == 400
    assert service.calls == []
    assert camera._stereo_streams.active == 0


@pytest.mark.parametrize(
    ("refusal", "needle"),
    [(STALE, "3.1 s old"), (NO_FRAME, "cannot be opened")],
)
async def test_stream_asked_for_while_the_camera_is_not_delivering_is_a_503(
    service, refusal, needle
):
    service.refusal = refusal
    response = await _get("/api/v2/camera/stereo/stream.mjpeg?eye=both")
    assert response.status_code == 503
    assert needle in response.json()["reason"]
    assert camera._stereo_streams.active == 0  # the refused request holds no slot


async def test_stream_without_the_camera_service_is_a_503(service):
    service.unavailable = True
    response = await _get("/api/v2/camera/stereo/stream.mjpeg")
    assert response.status_code == 503 and response.json()["unavailable"] is True
    assert camera._stereo_streams.active == 0


@pytest.mark.parametrize(
    ("asked", "served"),
    [(None, 10.0), ("1", 1.0), ("0.2", 1.0), ("7", 7.0), ("15", 15.0), ("500", 15.0), ("-3", 1.0)],
)
async def test_stream_fps_defaults_to_ten_and_is_clamped_to_1_through_15(
    service, monkeypatch, asked, served
):
    seen: dict = {}

    async def no_parts(first, view, quality, fps, lease):
        seen.update(view=view, quality=quality, fps=fps)
        lease.release()
        return
        yield  # an async generator

    monkeypatch.setattr(camera, "_stereo_parts", no_parts)
    query = "" if asked is None else f"&fps={asked}"
    response = await _get(f"/api/v2/camera/stereo/stream.mjpeg?eye=right{query}")
    assert response.status_code == 200
    assert seen == {"view": "right", "quality": camera.STEREO_STREAM_QUALITY, "fps": served}


async def test_only_a_few_streams_are_served_at_once(service, monkeypatch):
    monkeypatch.setattr(camera, "_stereo_streams", camera._StreamSlots(1))
    held = camera._stereo_streams.acquire()
    assert held is not None
    response = await _get("/api/v2/camera/stereo/stream.mjpeg")
    assert response.status_code == 503 and "already being served" in response.json()["reason"]
    assert service.calls == []
    held.release()
    held.release()  # a lease gives its slot back once
    assert camera._stereo_streams.active == 0
    assert camera._stereo_streams.acquire() is not None


# --- stream: the multipart body -----------------------------------------------------------


def _head(part: bytes) -> dict[str, str]:
    """One part's headers by name (the first line is the boundary, the body follows the blank)."""
    end = part.index(b"\r\n\r\n")
    fields: dict[str, str] = {}
    for line in part[:end].decode().split("\r\n")[1:]:
        name, _, value = line.partition(":")
        fields[name.strip()] = value.strip()
    return fields


def _payload(part: bytes) -> bytes:
    """The JPEG of one part, as Content-Length frames it."""
    end = part.index(b"\r\n\r\n")
    return part[end + 4 : end + 4 + int(_head(part)["Content-Length"])]


def _raw_parts(body: bytes) -> list[bytes]:
    """Every part of a multipart/x-mixed-replace body as bytes, headers included."""
    parts, at = [], 0
    marker = f"--{camera._BOUNDARY}\r\n".encode()
    while (start := body.find(marker, at)) != -1:
        head_end = body.index(b"\r\n\r\n", start)
        length = int(body[start:head_end].decode().split("Content-Length: ")[1].split("\r\n")[0])
        parts.append(body[start : head_end + 4 + length])
        at = head_end + 4 + length
    return parts


def _parts(body: bytes) -> list[bytes]:
    """The JPEGs of a multipart/x-mixed-replace body (Content-Length framed)."""
    parts, at = [], 0
    marker = f"--{camera._BOUNDARY}\r\n".encode()
    while (start := body.find(marker, at)) != -1:
        head_end = body.index(b"\r\n\r\n", start)
        head = body[start:head_end].decode()
        assert "Content-Type: image/jpeg" in head
        # Parsed by name: a part may carry more headers than these (the Pi Camera's parts add
        # X-Frame-Id and X-Frame-Mono-Ms after Content-Length).
        length = next(
            int(line.split(":", 1)[1])
            for line in head.split("\r\n")
            if line.lower().startswith("content-length:")
        )
        parts.append(body[head_end + 4 : head_end + 4 + length])
        at = head_end + 4 + length
    return parts


async def _serve_until(app, path: str, query: str, *, parts: int, asgi: str | None):
    """Run the ASGI app on one request; the client goes away after ``parts`` body chunks.

    ``asgi`` is the ASGI spec version the server declares: before 2.4 Starlette listens for
    ``http.disconnect``; from 2.4 a send to a gone client raises ``OSError``. Returns (status,
    headers, body chunks seen, whether the app returned).
    """
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": query.encode(),
        "root_path": "",
        "headers": [(b"host", b"lawnberry")],
        "client": ("192.168.1.50", 50000),
        "server": ("lawnberry", 80),
    }
    if asgi:
        scope["asgi"] = {"version": "3.0", "spec_version": asgi}
    gone = asyncio.Event()
    seen: list[bytes] = []
    start: dict = {}

    async def receive():
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if gone.is_set() and asgi:
            raise OSError("client disconnected")
        if message["type"] == "http.response.start":
            start.update(message)
        elif message.get("body"):
            seen.append(message["body"])
            if len(seen) >= parts:
                gone.set()

    try:
        await asyncio.wait_for(app(scope, receive, send), timeout=10)
    except ClientDisconnect:  # what Starlette raises for a send to a gone client (ASGI 2.4)
        pass
    return start.get("status"), dict(start.get("headers", [])), seen


@pytest.mark.parametrize("asgi", [None, "2.4"])
async def test_stream_yields_distinct_parts_then_stops_when_the_client_goes(service, asgi):
    status, headers, chunks = await _serve_until(
        _app(), "/api/v2/camera/stereo/stream.mjpeg", "eye=left&fps=15", parts=3, asgi=asgi
    )
    assert status == 200
    assert (
        headers[b"content-type"]
        == f"multipart/x-mixed-replace; boundary={camera._BOUNDARY}".encode()
    )
    assert headers[b"cache-control"] == b"no-store"
    assert _parts(b"".join(chunks)) == [_jpeg(RED)] * len(chunks)
    assert len(chunks) >= 3
    asked = len(service.calls)
    await asyncio.sleep(0.3)  # the app has returned: nothing asks the camera any more
    assert len(service.calls) == asked
    assert camera._stereo_streams.active == 0
    # every pull asked for the one eye, at the stream's quality
    assert {tuple(c["eyes"]) for c in service.frame_requests()} == {("left",)}
    assert {c["quality"] for c in service.frame_requests()} == {camera.STEREO_STREAM_QUALITY}


@pytest.mark.parametrize("eye", ["left", "right", "both"])
async def test_every_stream_part_carries_the_frames_identity(service, eye):
    """A depth consumer needs the pair's id and the host clock it was handed over at."""
    _status, _headers, chunks = await _serve_until(
        _app(), "/api/v2/camera/stereo/stream.mjpeg", f"eye={eye}&fps=15", parts=3, asgi=None
    )
    parts = _raw_parts(b"".join(chunks))
    assert len(parts) >= 3
    heads = [_head(part) for part in parts]
    for head in heads:
        assert head["Content-Type"] == "image/jpeg"
        assert head["X-Frame-Id"].startswith("stereo_")  # the camera service's own id
        assert int(head["X-Frame-Mono-Ms"]) > 0  # this host's monotonic clock, in ms
    ids = [int(head["X-Frame-Id"].split("_")[1]) for head in heads]
    monos = [int(head["X-Frame-Mono-Ms"]) for head in heads]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)  # a newer pair in every part
    assert monos == sorted(monos)  # the clock never goes back
    assert all(_payload(part).startswith(b"\xff\xd8") for part in parts)  # still JPEGs


async def test_both_is_one_jpeg_with_the_left_eye_beside_the_right(service):
    _status, _headers, chunks = await _serve_until(
        _app(), "/api/v2/camera/stereo/stream.mjpeg", "eye=both&fps=15", parts=1, asgi=None
    )
    first = _parts(chunks[0])[0]
    with Image.open(io.BytesIO(first)) as picture:
        assert picture.size == (64, 24)  # two 64x48 eyes, each at half size, side by side
        left, right = picture.convert("RGB").getpixel((8, 12)), picture.getpixel((56, 12))
    assert left[0] > 150 > left[2]  # red on the left
    assert right[2] > 150 > right[0]  # blue on the right
    assert tuple(service.frame_requests()[0]["eyes"]) == ("left", "right")


async def test_a_frame_already_sent_is_not_sent_again(service):
    service.fresh_ids = False  # the camera has one new frame; every pull answers with it
    # drive the generator directly: it must yield the first part and then nothing more
    lease = camera._stereo_streams.acquire()
    first = await camera._next_stereo_jpeg("left", 70)
    parts = camera._stereo_parts(first, "left", 70, 15.0, lease)
    part = await parts.__anext__()
    assert _payload(part) == first[1] and _head(part)["X-Frame-Id"] == first[0]
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(parts.__anext__(), timeout=0.4)
    await parts.aclose()
    assert camera._stereo_streams.active == 0
    assert len(service.frame_requests()) >= 3  # it kept asking, and did not repeat itself


# --- stream: the camera stops delivering --------------------------------------------------


@pytest.fixture
def quick_backoff(monkeypatch):
    monkeypatch.setattr(camera, "STEREO_BACKOFF_MIN_S", 0.05)
    monkeypatch.setattr(camera, "STEREO_BACKOFF_MAX_S", 0.1)
    monkeypatch.setattr(camera, "STEREO_STREAM_GIVE_UP_S", 0.6)


async def test_a_stream_whose_camera_stops_backs_off_and_then_ends(service, quick_backoff):
    lease = camera._stereo_streams.acquire()
    first = await camera._next_stereo_jpeg("left", 70)
    parts = camera._stereo_parts(first, "left", 70, 15.0, lease)
    part = await parts.__anext__()
    assert _payload(part) == first[1] and _head(part)["X-Frame-Id"] == first[0]
    service.refusal = STALE
    asked = len(service.calls)
    loop = asyncio.get_running_loop()
    started = loop.time()
    rest = [part async for part in parts]  # ends by itself: no frame for the give-up time
    elapsed = loop.time() - started
    assert elapsed >= 0.6 and rest == []
    attempts = len(service.calls) - asked
    # it waited between asks (50, 100, 100... ms) instead of spinning: ~8 asks, not hundreds
    assert 4 <= attempts <= 14, attempts
    assert camera._stereo_streams.active == 0


async def test_a_stream_resumes_when_the_camera_delivers_again(service, quick_backoff):
    lease = camera._stereo_streams.acquire()
    first = await camera._next_stereo_jpeg("left", 70)
    parts = camera._stereo_parts(first, "left", 70, 15.0, lease)
    await parts.__anext__()
    service.refusal = NO_FRAME
    pending = asyncio.ensure_future(parts.__anext__())
    await asyncio.sleep(0.2)
    assert not pending.done()  # held open while the camera is down
    service.refusal = None
    resumed = await asyncio.wait_for(pending, timeout=2)
    assert _payload(resumed) == _jpeg(RED) and _head(resumed)["X-Frame-Id"].startswith("stereo_")
    await parts.aclose()
    assert camera._stereo_streams.active == 0


# --- rate limits --------------------------------------------------------------------------


async def test_the_stereo_status_and_frame_limits_match_the_other_camera_polls(
    service, monkeypatch
):
    for name in (
        "GLOBAL_RATE_LIMIT_RATE",
        "GLOBAL_RATE_LIMIT_BURST",
        "GLOBAL_RATE_LIMIT_OVERRIDES",
        "GLOBAL_RATE_LIMIT_EXEMPT",
    ):
        monkeypatch.delenv(name, raising=False)
    app = _app()
    register_global_rate_limiter(app)
    transport = httpx.ASGITransport(app=app, client=("192.168.1.50", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://lawnberry") as http:
        status = [(await http.get("/api/v2/camera/stereo/status")).status_code for _ in range(40)]
        frame = [(await http.get("/api/v2/camera/stereo/frame")).status_code for _ in range(40)]
        stream = [
            (await http.get("/api/v2/camera/stereo/stream.mjpeg?eye=up")).status_code
            for _ in range(14)
        ]
    # the 36-request burst of the camera polls (the general limit would stop at 20) ...
    assert status[:36] == [200] * 36 and 429 in status[36:]
    assert frame[:36] == [200] * 36 and 429 in frame[36:]
    # ... and a stream is not exempt like the CSI one: 10 starts, then refused
    assert stream[:10] == [400] * 10 and stream[-1] == 429


# --- depth: the colourised disparity map --------------------------------------------------


async def test_the_depth_frame_is_the_services_map_with_its_age_id_and_coverage(service):
    response = await _get("/api/v2/camera/stereo/frame?eye=depth&quality=60")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["x-frame-id"] == "depth_000001"
    assert response.headers["x-frame-age-s"] == "0.044"
    assert response.headers["x-depth-valid-fraction"] == "0.42"
    assert response.headers["cache-control"] == "no-store"
    assert response.content == _jpeg(GREEN)  # relayed as it came
    assert service.depth_requests() == [{"command": "get_stereo_depth", "quality": 60}]
    assert service.frame_requests() == []  # no eye pair was pulled for it


async def test_the_depth_frame_defaults_to_the_frame_quality(service):
    await _get("/api/v2/camera/stereo/frame?eye=depth")
    assert service.depth_requests()[0]["quality"] == camera.STEREO_FRAME_QUALITY


@pytest.mark.parametrize(
    ("refusal", "needle"),
    [
        (STALE, "3.1 s old"),
        (NO_FRAME, "cannot be opened"),
        ("OpenCV is unavailable to compute depth", "OpenCV"),
    ],
)
async def test_a_depth_frame_the_service_cannot_make_is_a_503_with_its_reason(
    service, refusal, needle
):
    service.refusal = refusal
    response = await _get("/api/v2/camera/stereo/frame?eye=depth")
    assert response.status_code == 503
    assert needle in response.json()["reason"] and "unavailable" not in response.json()


async def test_depth_without_the_camera_service_is_a_503_saying_so(service):
    service.unavailable = True
    for path in ("frame", "stream.mjpeg"):
        response = await _get(f"/api/v2/camera/stereo/{path}?eye=depth")
        assert response.status_code == 503 and response.json()["unavailable"] is True
    assert camera._stereo_streams.active == 0


@pytest.mark.parametrize(
    ("asked", "served"),
    [(None, 5.0), ("1", 1.0), ("0.2", 1.0), ("3", 3.0), ("5", 5.0), ("10", 5.0), ("500", 5.0)],
)
async def test_a_depth_stream_is_held_to_five_frames_a_second(service, monkeypatch, asked, served):
    """Depth is matched on the Pi's CPU: the stream never asks faster than the service computes."""
    seen: dict = {}

    async def no_parts(first, view, quality, fps, lease):
        seen.update(view=view, quality=quality, fps=fps)
        lease.release()
        return
        yield  # an async generator

    monkeypatch.setattr(camera, "_stereo_parts", no_parts)
    query = "" if asked is None else f"&fps={asked}"
    response = await _get(f"/api/v2/camera/stereo/stream.mjpeg?eye=depth{query}")
    assert response.status_code == 200
    assert seen == {"view": "depth", "quality": camera.STEREO_STREAM_QUALITY, "fps": served}


async def test_the_raw_views_are_still_allowed_their_full_rate(service, monkeypatch):
    seen: dict = {}

    async def no_parts(first, view, quality, fps, lease):
        seen["fps"] = fps
        lease.release()
        return
        yield

    monkeypatch.setattr(camera, "_stereo_parts", no_parts)
    await _get("/api/v2/camera/stereo/stream.mjpeg?eye=both&fps=15")
    assert seen["fps"] == 15.0


async def test_the_depth_stream_yields_one_part_per_new_map_and_only_asks_for_depth(service):
    status, headers, chunks = await _serve_until(
        _app(), "/api/v2/camera/stereo/stream.mjpeg", "eye=depth&fps=5", parts=3, asgi=None
    )
    assert status == 200
    assert (
        headers[b"content-type"]
        == f"multipart/x-mixed-replace; boundary={camera._BOUNDARY}".encode()
    )
    assert _parts(b"".join(chunks)) == [_jpeg(GREEN)] * len(chunks)
    # computed on demand, for this stream alone: no eye pair is pulled, and once the client
    # has gone nothing asks the camera service for another map
    assert service.depth_requests() and service.frame_requests() == []
    asked = len(service.calls)
    await asyncio.sleep(0.5)
    assert len(service.calls) == asked
    assert camera._stereo_streams.active == 0
    assert {c["quality"] for c in service.depth_requests()} == {camera.STEREO_STREAM_QUALITY}


async def test_a_depth_map_already_sent_is_not_sent_again(service):
    """The service answers a pull inside its period with the map it already made: same id."""
    service.fresh_ids = False
    lease = camera._stereo_streams.acquire()
    first = await camera._next_stereo_jpeg("depth", 70)
    parts = camera._stereo_parts(first, "depth", 70, 5.0, lease)
    assert _parts(await parts.__anext__()) == [first[1]]
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(parts.__anext__(), timeout=0.6)
    await parts.aclose()
    assert camera._stereo_streams.active == 0
    assert len(service.depth_requests()) >= 3  # it kept asking, and did not repeat itself


async def test_depth_is_not_computed_for_the_raw_views(service):
    """Asking for an eye, or both, never makes the camera service match anything."""
    await _get("/api/v2/camera/stereo/frame?eye=left")
    await _serve_until(
        _app(), "/api/v2/camera/stereo/stream.mjpeg", "eye=both&fps=15", parts=2, asgi=None
    )
    assert service.depth_requests() == []
