"""Camera status/frame/stream REST routes.

Thin HTTP proxy over the dedicated lawnberry-camera.service's IPC socket --
this router never touches camera hardware directly. Response shapes mirror
the IPC protocol's {"status": ..., "data": ...} envelope verbatim, since the
frontend (ControlView.vue) was already written against that shape.

``/npu-frame`` is the exception: a resized JPEG for the Alta's NPU detector
(docs/alta-npu-detections.md), stamped with this host's monotonic clock at its capture, which
the Alta sends back with its detections so they can be aged on it.

``/stereo/*`` serve the USB stereo camera (the Hailo detector's camera; ``/frame`` and
``/stream.mjpeg`` are the Pi Camera v2's, whose stream the Alta's NPU detector reads). The
camera service alone opens the stereo camera; these routes relay JPEGs over its IPC socket.

A picture's age is judged from its capture time. ``/npu-frame`` and the stereo stream feed a
detector and the depth layer, so they give no picture that is older than
``camera_ipc_client.LIVE_FRAME_MAX_AGE_S`` or of unknown age.

``eye=depth`` is the colourised disparity map the camera service computes from the pair, on
demand and at most ``STEREO_DEPTH_MAX_FPS`` times a second (docs/stereo-depth.md). It is a view
only, nothing computes on it: the camera service's own age limit applies to it.
"""

import asyncio
import base64
import io
import logging
import math
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from ...core.off_loop import Lane
from ...core.peer_address import is_loopback_address
from ...models.camera_stream import PictureControls
from ...services import camera_ipc_client
from ...services.peer_detector_service import get_peer_detector_service
from ..deps import require_operator_auth

logger = logging.getLogger(__name__)

router = APIRouter()

_BOUNDARY = "lawnberryframe"

#: Apart, so that somebody who watches never delays the pictures the Alta detects on.
_NPU = Lane("npu-frame")
_VIEWS = Lane("stereo-view")


def _age_headers(captured_mono_ms: object) -> dict[str, str]:
    """``X-Frame-Mono-Ms`` (this host's monotonic clock at capture: a consumer elsewhere sends it
    back so that its result can be aged here) and ``X-Frame-Age-S`` (the age as sent, for that
    consumer); neither when the capture time is not known."""
    age = camera_ipc_client.capture_age_s(captured_mono_ms)
    if age is None:
        return {}
    return {"X-Frame-Mono-Ms": str(captured_mono_ms), "X-Frame-Age-S": f"{age:.3f}"}


def _mjpeg_part(jpeg: bytes, *, frame_id: str = "", captured_mono_ms: object = None) -> bytes:
    """One part of the multipart body, with the picture's identity (``X-Frame-Id``) and age.

    A consumer that computes depth needs both: the id to know which pair it got (the stereo
    pair is one part), and the capture time to age the result against.
    """
    head = f"--{_BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n"
    if frame_id:
        head += f"X-Frame-Id: {frame_id}\r\n"
    for name, value in _age_headers(captured_mono_ms).items():
        head += f"{name}: {value}\r\n"
    return (head + "\r\n").encode() + jpeg + b"\r\n"


NPU_FRAME_MIN_SIZE = 64
NPU_FRAME_MAX_SIZE = 1280
NPU_FRAME_QUALITY = 70


@router.get("/status")
async def camera_status() -> JSONResponse:
    result = await camera_ipc_client.send_command("get_status")
    if result.get("unavailable"):
        # A state, not an error: the camera service's socket is absent.
        return JSONResponse(
            {
                "status": "unavailable",
                "available": False,
                "detail": camera_ipc_client.UNAVAILABLE_DETAIL,
            }
        )
    return JSONResponse(result)


@router.get("/frame")
async def camera_frame() -> JSONResponse:
    return JSONResponse(await camera_ipc_client.send_command("get_frame"))


def _npu_frame_client(request: Request) -> bool:
    """True for the Alta (the configured controller peer) and for this host itself.

    A local forwarder (the UI server, nginx) relays other machines' requests from the loopback
    and names them in ``X-Forwarded-For``: a request relayed for anyone but the loopback is not
    this host's.
    """
    host = request.client.host if request.client else None
    if get_peer_detector_service().is_peer(host):
        return True
    if not is_loopback_address(host):
        return False
    hops = [
        hop.strip()
        for line in request.headers.getlist("x-forwarded-for")
        for hop in line.split(",")
        if hop.strip()
    ]
    return all(is_loopback_address(hop) for hop in hops)


def _npu_jpeg(encoded: str, size: int) -> bytes:
    """The camera's JPEG stretched to ``size`` x ``size``, re-encoded at ``NPU_FRAME_QUALITY``.

    Stretched, not letterboxed, so a box's fractions of the square are fractions of the frame.
    """
    from PIL import Image

    with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
        image.draft("RGB", (size, size))  # the JPEG decoder skips detail the resize would drop
        square = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    out = io.BytesIO()
    square.save(out, format="JPEG", quality=NPU_FRAME_QUALITY)
    return out.getvalue()


@router.get("/npu-frame")
async def camera_npu_frame(request: Request, size: int = 320) -> Response:
    """The latest frame as a ``size`` x ``size`` JPEG, for the Alta's NPU detector.

    ``size`` is clamped to 64..1280. ``X-Frame-Mono-Ms`` is this host's monotonic clock in whole
    ms when the frame was captured; the Alta echoes it in its detection datagram
    (services/peer_detector_service.py), so the set's age includes the camera's delay.
    ``X-Frame-Age-S`` is the frame's age as sent. 403 for anyone but the configured controller
    peer and this host; 503, with the reason, when there is no frame to give: the newest one is
    older than ``LIVE_FRAME_MAX_AGE_S`` (the reason says how old) or its age is not known.
    """
    if not _npu_frame_client(request):
        return PlainTextResponse(
            "NPU frames are served to the controller peer and to this host only.",
            status_code=403,
        )
    size = max(NPU_FRAME_MIN_SIZE, min(NPU_FRAME_MAX_SIZE, size))
    result = await camera_ipc_client.send_command("get_frame")
    frame = result.get("data") if result.get("status") == "success" else None
    encoded = frame.get("data") if isinstance(frame, dict) else None
    if not encoded:
        reason = result.get("error") or "The camera service returned no frame."
        return PlainTextResponse(str(reason), status_code=503)
    captured_mono_ms = (frame.get("metadata") or {}).get("captured_mono_ms")
    try:
        camera_ipc_client.live_age_s(captured_mono_ms)
    except camera_ipc_client.CameraServiceError as exc:
        return PlainTextResponse(str(exc), status_code=503)
    try:
        jpeg = await _NPU.run(_npu_jpeg, encoded, size)
    except (ValueError, OSError) as exc:  # not base64; not an image Pillow can read
        return PlainTextResponse(
            f"The camera's latest frame could not be decoded: {exc}", status_code=503
        )
    return Response(
        jpeg,
        media_type="image/jpeg",
        headers={**_age_headers(captured_mono_ms), "Cache-Control": "no-store"},
    )


@router.post("/start", dependencies=[Depends(require_operator_auth)])
async def camera_start() -> JSONResponse:
    result = await camera_ipc_client.send_command("start_streaming")
    if result.get("status") == "error" and "error" not in result:
        result["error"] = result.get("message", "Failed to start streaming")
    return JSONResponse(result)


@router.get("/stream.mjpeg")
async def camera_stream_mjpeg() -> StreamingResponse:
    async def generate():
        async for frame in camera_ipc_client.frame_stream():
            jpeg_b64 = frame.get("data")
            if not jpeg_b64:
                continue
            try:
                jpeg_bytes = base64.b64decode(jpeg_b64)
            except (ValueError, TypeError):
                continue
            metadata = frame.get("metadata") or {}
            yield _mjpeg_part(
                jpeg_bytes,
                frame_id=str(metadata.get("frame_id", "")),
                captured_mono_ms=metadata.get("captured_mono_ms"),
            )

    return StreamingResponse(
        generate(), media_type=f"multipart/x-mixed-replace; boundary={_BOUNDARY}"
    )


# --- the USB stereo camera (the Hailo detector's camera) -------------------------------------

STEREO_FRAME_QUALITY = 85
STEREO_STREAM_QUALITY = 70
STEREO_QUALITY_MIN = 10  # the camera service's own limits (get_stereo_frame)
STEREO_QUALITY_MAX = 95
STEREO_DEFAULT_FPS = 10.0
STEREO_MIN_FPS = 1.0
STEREO_MAX_FPS = 15.0
# The depth view is matched on the Pi's CPU: a depth stream is held to the camera service's own
# cap (``CameraStreamService.STEREO_DEPTH_MAX_FPS``), so asking for more only repeats a frame.
STEREO_DEPTH_MAX_FPS = 5.0
# While the camera does not deliver, a running stream asks again after this long, doubling up to
# the maximum, and ends after ``STEREO_STREAM_GIVE_UP_S`` without a frame: the client's next
# request is then answered with the reason (503), not with a stream that shows nothing.
STEREO_BACKOFF_MIN_S = 0.5
STEREO_BACKOFF_MAX_S = 2.0
STEREO_STREAM_GIVE_UP_S = 30.0
# Streams served at once. Each pulls and re-encodes frames, on a Pi that also runs the mower.
STEREO_MAX_STREAMS = 4


def _stereo_refusal(status_code: int, reason: str, **extra: object) -> JSONResponse:
    return JSONResponse(
        {"status": "error", "reason": reason, **extra},
        status_code=status_code,
        headers={"Cache-Control": "no-store"},
    )


def _stereo_quality(raw: str | None, default: int) -> int:
    """The ``quality`` query value; ``ValueError`` naming the limits when it is not valid."""
    if raw is None:
        return default
    try:
        quality = int(raw)
    except ValueError:
        quality = -1
    if not STEREO_QUALITY_MIN <= quality <= STEREO_QUALITY_MAX:
        raise ValueError(
            f"quality must be an integer from {STEREO_QUALITY_MIN} to {STEREO_QUALITY_MAX}"
        )
    return quality


def _stereo_jpeg(pair: dict, view: str, quality: int) -> bytes:
    """One JPEG for ``view`` from a pair of the camera service's eyes (``left``/``right`` bytes).

    One eye is relayed as it is. ``both`` is the left eye beside the right in ONE image, each
    decoded at half size (the JPEG decoder skips the detail): 1280x960 eyes give a 1280x480
    picture, which is what a dashboard shows and a third of the bytes.
    """
    if view != "both":
        return pair[view]
    from PIL import Image

    eyes = []
    for eye in ("left", "right"):
        with Image.open(io.BytesIO(pair[eye])) as image:
            image.draft("RGB", (max(1, image.width // 2), max(1, image.height // 2)))
            eyes.append(image.convert("RGB"))
    canvas = Image.new("RGB", (sum(e.width for e in eyes), max(e.height for e in eyes)))
    x = 0
    for eye_image in eyes:
        canvas.paste(eye_image, (x, 0))
        x += eye_image.width
    out = io.BytesIO()
    canvas.save(out, format="JPEG", quality=quality)
    return out.getvalue()


@router.get("/stereo/status")
async def stereo_status() -> JSONResponse:
    """The stereo camera as the camera service sees it (``state`` active | failed | disabled,
    ``error``, ``frame_count``, ``width``/``height``/``eye_width``, ``last_frame_age_s``).

    Same envelope as ``/status``: the service's own answer, or ``status: unavailable`` when its
    socket is absent -- a state, not an error.
    """
    result = await camera_ipc_client.send_command("stereo_status")
    if result.get("unavailable"):
        return JSONResponse(
            {
                "status": "unavailable",
                "available": False,
                "detail": camera_ipc_client.UNAVAILABLE_DETAIL,
            }
        )
    return JSONResponse(result)


@router.get("/stereo/frame")
async def stereo_frame(eye: str = "left", quality: str | None = None) -> Response:
    """The newest frame of one eye, or of the depth map, as ``image/jpeg``, to be looked at.

    ``eye=depth`` is the colourised disparity map of the newest pair (red close, blue far, black
    unmatched); ``X-Depth-Valid-Fraction`` is the share of it that matched. ``X-Frame-Age-S`` is
    the frame's age as sent and, for an eye, ``X-Frame-Mono-Ms`` its capture time (both left out
    when not known), ``X-Frame-Id`` its identity. 400 for an ``eye`` other than left/right/depth
    or a ``quality`` outside 10..95; 503, with ``{"status": "error", "reason": ...}``, when there
    is no fresh frame to give (none yet, older than the service's limit, the camera failed or
    disabled, or the service not running).
    """
    if eye not in ("left", "right", "depth"):
        return _stereo_refusal(400, "eye must be left, right or depth")
    try:
        q = _stereo_quality(quality, STEREO_FRAME_QUALITY)
    except ValueError as exc:
        return _stereo_refusal(400, str(exc))
    if eye == "depth":
        try:
            depth = await camera_ipc_client.get_stereo_depth(q)
        except camera_ipc_client.CameraServiceUnavailable as exc:
            return _stereo_refusal(503, str(exc), unavailable=True)
        except camera_ipc_client.CameraServiceError as exc:
            return _stereo_refusal(503, str(exc))
        return Response(
            depth["depth"],
            media_type="image/jpeg",
            headers={
                "X-Frame-Age-S": str(depth.get("age_s", "")),
                "X-Frame-Id": str(depth.get("frame_id", "")),
                "X-Depth-Valid-Fraction": str(depth.get("valid_fraction", "")),
                "Cache-Control": "no-store",
            },
        )
    try:
        pair = await camera_ipc_client.get_stereo_jpegs((eye,), q)
    except camera_ipc_client.CameraServiceUnavailable as exc:
        return _stereo_refusal(503, str(exc), unavailable=True)
    except camera_ipc_client.CameraServiceError as exc:
        return _stereo_refusal(503, str(exc))
    return Response(
        pair[eye],
        media_type="image/jpeg",
        headers={
            **_age_headers(pair.get("captured_mono_ms")),
            "X-Frame-Id": str(pair.get("frame_id", "")),
            "Cache-Control": "no-store",
        },
    )


class _StreamSlots:
    """How many stereo streams are being served; a lease gives its slot back once."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.active = 0

    def acquire(self) -> "_StreamLease | None":
        if self.active >= self.limit:
            return None
        self.active += 1
        return _StreamLease(self)


class _StreamLease:
    def __init__(self, slots: _StreamSlots) -> None:
        self._slots: _StreamSlots | None = slots

    def release(self) -> None:
        if self._slots is not None:
            self._slots.active -= 1
            self._slots = None


_stereo_streams = _StreamSlots(STEREO_MAX_STREAMS)


class _StereoStreamResponse(StreamingResponse):
    """A stream that closes its body and gives its slot back however the request ends.

    A client that goes away ends ``__call__`` by an exception (from the ASGI 2.4 server) or by
    cancellation; neither runs a generator's ``finally`` until it is collected, and a slot held
    that long could refuse the next viewer.
    """

    def __init__(self, parts: AsyncIterator[bytes], lease: _StreamLease, **kwargs) -> None:
        super().__init__(parts, **kwargs)
        self._parts = parts
        self._lease = lease

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._parts.aclose()  # type: ignore[attr-defined]
            self._lease.release()


async def _next_stereo_jpeg(view: str, quality: int) -> tuple[str, bytes, object]:
    """(frame id, JPEG, capture time) of the newest pair; ``CameraServiceError`` when it cannot
    be had, or, for an eye view, is older than ``LIVE_FRAME_MAX_AGE_S`` or of unknown age (the
    message says how old).

    ``view`` ``depth`` is the camera service's disparity map: its frame id changes only when the
    service computes a new map, so a stream pulling faster than that sends nothing twice.
    """
    if view == "depth":
        depth = await camera_ipc_client.get_stereo_depth(quality)
        return str(depth.get("frame_id", "")), depth["depth"], depth.get("captured_mono_ms")
    eyes = ("left", "right") if view == "both" else (view,)
    pair = await camera_ipc_client.get_stereo_jpegs(eyes, quality)
    captured_mono_ms = pair.get("captured_mono_ms")
    camera_ipc_client.live_age_s(captured_mono_ms)
    try:
        jpeg = await _VIEWS.run(_stereo_jpeg, pair, view, quality)
    except (ValueError, OSError) as exc:  # an eye Pillow cannot read
        raise camera_ipc_client.CameraServiceError(
            f"the camera's newest stereo frame could not be decoded: {exc}"
        ) from exc
    return str(pair.get("frame_id", "")), jpeg, captured_mono_ms


async def _stereo_parts(
    first: tuple[str, bytes, object],
    view: str,
    quality: int,
    fps: float,
    lease: _StreamLease,
) -> AsyncIterator[bytes]:
    """The multipart body: ``first``, then the newest live pair every ``1 / fps`` s.

    A pair already sent is not sent again. While the camera delivers no live pair, nothing is
    sent: the stream asks again after a growing pause (``STEREO_BACKOFF_*``: it neither spins nor
    drops the connection at once) and ends after ``STEREO_STREAM_GIVE_UP_S`` without one. Closing
    the generator (the client went away) gives the stream's slot back.
    """
    loop = asyncio.get_running_loop()
    period = 1.0 / fps
    sent_id, jpeg, captured_mono_ms = first
    backoff = STEREO_BACKOFF_MIN_S
    failing_since: float | None = None
    try:
        yield _mjpeg_part(jpeg, frame_id=sent_id, captured_mono_ms=captured_mono_ms)
        while True:
            started = loop.time()
            try:
                frame_id, jpeg, captured_mono_ms = await _next_stereo_jpeg(view, quality)
            except camera_ipc_client.CameraServiceError as exc:
                if failing_since is None:
                    failing_since = started
                    logger.info("Stereo stream: no live frame: %s", exc)
                if started - failing_since >= STEREO_STREAM_GIVE_UP_S:
                    logger.info(
                        "Stereo stream ended: no live frame for %.0f s (%s)",
                        started - failing_since,
                        exc,
                    )
                    return
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, STEREO_BACKOFF_MAX_S)
                continue
            failing_since, backoff = None, STEREO_BACKOFF_MIN_S
            if frame_id != sent_id:
                sent_id = frame_id
                yield _mjpeg_part(jpeg, frame_id=sent_id, captured_mono_ms=captured_mono_ms)
            await asyncio.sleep(max(0.0, period - (loop.time() - started)))
    finally:
        lease.release()


@router.get("/stereo/stream.mjpeg")
async def stereo_stream_mjpeg(
    eye: str = "left", fps: str | None = None, quality: str | None = None
) -> Response:
    """The stereo camera as ``multipart/x-mixed-replace`` JPEGs.

    ``eye`` is left, right, ``both`` (left beside right, composed here into ONE JPEG per part,
    each eye at half size) or ``depth`` (the colourised disparity map, computed by the camera
    service only while a stream like this one asks for it). ``fps`` defaults to 10 (5 for
    ``depth``) and is clamped to 1..15 (1..5 for ``depth``); ``quality``
    (10..95, default 70) is the JPEG quality. Each part is the camera's newest pair, never one
    sent before, never one older than ``LIVE_FRAME_MAX_AGE_S`` (``depth``: than the camera
    service's own limit). 400 for a bad ``eye``, ``fps``
    or ``quality``. When the camera has no live pair as the stream is asked for, 503 with
    ``{"status": "error", "reason": ...}``, saying how old the newest one is (so an ``<img>``
    fails visibly); 503 too when ``STEREO_MAX_STREAMS`` are already served. A running stream
    sends nothing while there is no live pair and ends after ``STEREO_STREAM_GIVE_UP_S`` s.
    """
    if eye not in ("left", "right", "both", "depth"):
        return _stereo_refusal(400, "eye must be left, right, both or depth")
    try:
        q = _stereo_quality(quality, STEREO_STREAM_QUALITY)
    except ValueError as exc:
        return _stereo_refusal(400, str(exc))
    cap = STEREO_DEPTH_MAX_FPS if eye == "depth" else STEREO_MAX_FPS
    try:
        rate = min(STEREO_DEFAULT_FPS, cap) if fps is None else float(fps)
    except ValueError:
        rate = float("nan")
    if math.isnan(rate):
        return _stereo_refusal(400, "fps must be a number")
    rate = max(STEREO_MIN_FPS, min(cap, rate))

    lease = _stereo_streams.acquire()
    if lease is None:
        return _stereo_refusal(503, f"{STEREO_MAX_STREAMS} stereo streams are already being served")
    try:
        first = await _next_stereo_jpeg(eye, q)
    except camera_ipc_client.CameraServiceUnavailable as exc:
        lease.release()
        return _stereo_refusal(503, str(exc), unavailable=True)
    except camera_ipc_client.CameraServiceError as exc:
        lease.release()
        return _stereo_refusal(503, str(exc))
    except BaseException:
        lease.release()
        raise
    return _StereoStreamResponse(
        _stereo_parts(first, eye, q, rate, lease),
        lease,
        media_type=f"multipart/x-mixed-replace; boundary={_BOUNDARY}",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


# --------------------------------------------------------------------- picture controls


#: The controls the GUI edits. Ranges and strict typing live in the shared model, so a request
#: cannot put the camera into a state the settings model would refuse.
def _picture_reply(result: dict) -> JSONResponse:
    """The picture fields plus what the driver accepted."""
    data = result.get("data") if isinstance(result.get("data"), dict) else {}
    # A ``configure`` acknowledgement carries the applied values as ``controls``; a status
    # report carries them inside the stream configuration.
    reported = data.get("controls") if isinstance(data.get("controls"), dict) else None
    if reported is None:
        reported = data.get("configuration")
    configuration = reported if isinstance(reported, dict) else {}
    return JSONResponse(
        {
            "status": result.get("status", "error"),
            "detail": result.get("error") or result.get("message"),
            "available": not result.get("unavailable", False),
            "controls": {name: configuration.get(name) for name in PictureControls.model_fields},
            "picture_controls": data.get("picture_controls") or {},
        }
    )


@router.get("/config")
async def camera_config() -> JSONResponse:
    """The picture controls, their current values, and what the camera accepted.

    The camera service is the only process that holds the device, so its own report is the
    answer - including the controls it refused (``picture_controls.refused``), which a GUI must
    show rather than pretend the slider worked.
    """
    return _picture_reply(await camera_ipc_client.send_command("get_status"))


@router.post("/config", dependencies=[Depends(require_operator_auth)])
async def set_camera_config(body: PictureControls) -> JSONResponse:
    """Apply the picture controls to the running camera.

    Only the fields the request named are sent, so one slider cannot rewrite the others. A
    change here never restarts the camera: the service applies the controls in place, so the
    stream keeps running while an operator brightens the picture.
    """
    patch = body.model_dump(exclude_unset=True)
    if not patch:
        raise HTTPException(status_code=422, detail="name at least one picture control")
    # One shared IPC deadline with the panel's local bridge. The bridge's subprocess bound and
    # the browser's picture POST both wait 20 s, so a stalled camera always frees this call
    # first and both clients receive the 503 rather than timing out blind.
    applied = await camera_ipc_client.send_command(
        "configure",
        timeout=camera_ipc_client.PICTURE_CONFIGURE_TIMEOUT,
        configuration=patch,
    )
    if applied.get("status") != "success":
        raise HTTPException(
            status_code=503,
            detail=applied.get("error") or applied.get("message") or "the camera refused it",
        )
    return _picture_reply(await camera_ipc_client.send_command("get_status"))
