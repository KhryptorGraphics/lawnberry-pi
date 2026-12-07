"""Camera status/frame/stream REST routes.

Thin HTTP proxy over the dedicated lawnberry-camera.service's IPC socket --
this router never touches camera hardware directly. Response shapes mirror
the IPC protocol's {"status": ..., "data": ...} envelope verbatim, since the
frontend (ControlView.vue) was already written against that shape.

``/npu-frame`` is the exception: a resized JPEG for the Alta's NPU detector
(docs/alta-npu-detections.md), stamped with this host's monotonic clock so the
detections that come back can be aged on it.
"""

import asyncio
import base64
import io

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from ...core.peer_address import is_loopback_address
from ...services import camera_ipc_client
from ...services.peer_detector_service import get_peer_detector_service, monotonic_ms
from ..deps import require_operator_auth

router = APIRouter()

_BOUNDARY = "lawnberryframe"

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


def _npu_jpeg(raw: bytes, size: int) -> bytes:
    """The camera's JPEG stretched to ``size`` x ``size``, re-encoded at ``NPU_FRAME_QUALITY``.

    Stretched, not letterboxed, so a box's fractions of the square are fractions of the frame.
    """
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as image:
        image.draft("RGB", (size, size))  # the JPEG decoder skips detail the resize would drop
        square = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    out = io.BytesIO()
    square.save(out, format="JPEG", quality=NPU_FRAME_QUALITY)
    return out.getvalue()


@router.get("/npu-frame")
async def camera_npu_frame(request: Request, size: int = 320) -> Response:
    """The latest frame as a ``size`` x ``size`` JPEG, for the Alta's NPU detector.

    ``size`` is clamped to 64..1280. ``X-Frame-Mono-Ms`` is this host's monotonic clock in whole
    ms when the frame was fetched from the camera service; the Alta echoes it in its detection
    datagram (services/peer_detector_service.py). 403 for anyone but the configured controller
    peer and this host; 503, with the reason, when there is no frame to give.
    """
    if not _npu_frame_client(request):
        return PlainTextResponse(
            "NPU frames are served to the controller peer and to this host only.",
            status_code=403,
        )
    size = max(NPU_FRAME_MIN_SIZE, min(NPU_FRAME_MAX_SIZE, size))
    result = await camera_ipc_client.send_command("get_frame")
    fetched_ms = monotonic_ms()
    frame = result.get("data") if result.get("status") == "success" else None
    encoded = frame.get("data") if isinstance(frame, dict) else None
    if not encoded:
        reason = result.get("error") or "The camera service returned no frame."
        return PlainTextResponse(str(reason), status_code=503)
    try:
        jpeg = await asyncio.to_thread(_npu_jpeg, base64.b64decode(encoded), size)
    except (ValueError, OSError) as exc:  # not base64; not an image Pillow can read
        return PlainTextResponse(
            f"The camera's latest frame could not be decoded: {exc}", status_code=503
        )
    return Response(
        jpeg,
        media_type="image/jpeg",
        headers={"X-Frame-Mono-Ms": str(fetched_ms), "Cache-Control": "no-store"},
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
            yield (
                (
                    f"--{_BOUNDARY}\r\n"
                    "Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpeg_bytes)}\r\n\r\n"
                ).encode()
                + jpeg_bytes
                + b"\r\n"
            )

    return StreamingResponse(
        generate(), media_type=f"multipart/x-mixed-replace; boundary={_BOUNDARY}"
    )
