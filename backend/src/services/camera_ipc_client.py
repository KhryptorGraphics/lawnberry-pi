"""Thin IPC client for the dedicated lawnberry-camera.service.

Per the constitution, camera-stream.service exclusively owns the camera;
everything else (the main backend process included) consumes frames via its
Unix socket IPC protocol rather than opening the camera itself. This module
is that consumer for the HTTP-facing camera routes. The camera service also
owns the Hailo: the backend's VLA runs there (``load_vla``, ``infer_vla``) and
the detector's results are read with ``get_detections``.

Every picture and analysed frame the service hands out carries ``captured_mono_ms``, this
host's monotonic clock when it was captured; whoever uses one judges its age
(``capture_age_s``, ``live_age_s``). Another host is sent an age, never that number as a
time of its own.
"""

import asyncio
import json
import logging
import math
import os
import time
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ..drivers.ai.tensor_wire import decode_tensors, encode_tensors

logger = logging.getLogger(__name__)

#: The deployment root the Pi uses; ``LAWNBERRY_DATA_DIR`` moves both ends of the socket.
DEFAULT_DATA_DIR = "/apps/lawnberry-pi/data"


def socket_path() -> str:
    """Where the camera service's socket lives, from the data directory the backend uses."""
    return str(Path(os.getenv("LAWNBERRY_DATA_DIR") or DEFAULT_DATA_DIR) / "lawnberry-camera.sock")


#: Read at call time by the commands below, so a test can point it at a temporary socket.
SOCKET_PATH = socket_path()
UNAVAILABLE_DETAIL = "The camera service is not running or cannot be reached."
_TIMEOUT = 5.0
# The picture writers' deadline (the HTTP writer and the panel's local bridge share it), so a
# stalled camera frees both edges in a defined order.
PICTURE_CONFIGURE_TIMEOUT = 15.0
# One VLA inference: the drive loop ticks at 5 Hz, so an answer later than this is no answer.
VLA_INFER_TIMEOUT = 1.0
# Loading a HEF configures the Hailo, and may restart the detector on a fresh VDevice.
VLA_LOAD_TIMEOUT = 30.0
# A base64-encoded JPEG frame line comfortably exceeds asyncio's 64KB
# default readline() limit; frame lines share this connection (see below).
_LIMIT = 8 * 1024 * 1024
#: A picture older than this is not what the camera sees now: what feeds a detector, the depth
#: layer or a drive loop refuses it.
LIVE_FRAME_MAX_AGE_S = 0.5


class CameraServiceError(RuntimeError):
    """The camera service could not do what was asked; the message says why."""


class CameraServiceUnavailable(CameraServiceError):
    """The camera service's socket is absent: it is not running, or not on this machine."""


def capture_age_s(captured_mono_ms: Any, *, now_ms: float | None = None) -> float | None:
    """Seconds since a picture was captured, on this host's monotonic clock; None when its
    age is not known: no capture time, or one later than now (not a reading of this clock)."""
    if isinstance(captured_mono_ms, bool) or not isinstance(captured_mono_ms, int | float):
        return None
    if now_ms is None:
        now_ms = time.monotonic_ns() // 1_000_000
    age_ms = now_ms - captured_mono_ms
    return age_ms / 1000.0 if math.isfinite(age_ms) and age_ms >= 0 else None


def live_age_s(captured_mono_ms: Any) -> float:
    """The age of a picture that is used as what the camera sees now; ``CameraServiceError``,
    saying how old it is, when that age is not known or over ``LIVE_FRAME_MAX_AGE_S``."""
    age = capture_age_s(captured_mono_ms)
    if age is None:
        raise CameraServiceError("the age of the newest camera frame is not known")
    if age > LIVE_FRAME_MAX_AGE_S:
        raise CameraServiceError(f"the newest camera frame is {age:.1f} s old")
    return age


async def send_command(command: str, *, timeout: float = _TIMEOUT, **extra: Any) -> dict[str, Any]:
    """Open a connection, send one command, read one response, close."""
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_unix_connection(SOCKET_PATH, limit=_LIMIT), timeout=timeout
        )
    except (OSError, TimeoutError) as exc:
        # The camera service is not running (or not on this machine). No errno
        # string for the operator; the cause goes to the log.
        logger.debug("Camera IPC socket %s unavailable: %r", SOCKET_PATH, exc)
        return {"status": "error", "error": UNAVAILABLE_DETAIL, "unavailable": True}

    try:
        writer.write(json.dumps({"command": command, **extra}).encode() + b"\n")
        await writer.drain()
        # Connecting adds us to the broadcast set immediately, so a
        # streamed {"type":"frame",...} push can race ahead of the actual
        # command response on the same connection -- skip past any.
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return {"status": "error", "error": "Camera IPC timed out"}
            line = await asyncio.wait_for(reader.readline(), timeout=remaining)
            if not line:
                return {"status": "error", "error": "Camera service closed the connection"}
            message = json.loads(line.decode())
            if message.get("type") == "frame":
                continue
            return message
    except (OSError, TimeoutError, ValueError) as exc:
        return {"status": "error", "error": f"Camera IPC error: {exc}"}
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except OSError:
            pass


async def frame_stream() -> AsyncIterator[dict[str, Any]]:
    """Connect once and yield each frame the service pushes, until disconnected.

    Connecting is itself the "subscribe" action: the service adds any
    connected client to its broadcast set and pushes {"type":"frame",...}
    messages without the client needing to send a command.
    """
    reader, writer = await asyncio.wait_for(
        asyncio.open_unix_connection(SOCKET_PATH, limit=_LIMIT), timeout=_TIMEOUT
    )
    try:
        while True:
            try:
                line = await reader.readline()
            except ValueError:
                continue
            if not line:
                break
            try:
                message = json.loads(line.decode())
            except json.JSONDecodeError:
                continue
            if message.get("type") == "frame":
                yield message.get("data", {})
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except OSError:
            pass


def _data(result: dict[str, Any]) -> dict[str, Any]:
    """The ``data`` of a successful answer; ``CameraServiceError`` with the service's reason."""
    if result.get("status") != "success":
        if result.get("unavailable"):
            raise CameraServiceUnavailable(result.get("error") or UNAVAILABLE_DETAIL)
        raise CameraServiceError(result.get("error") or "the camera service refused the request")
    data = result.get("data")
    if not isinstance(data, dict):
        raise CameraServiceError("the camera service answered without data")
    return data


async def vla_status() -> dict[str, Any]:
    """The VLA slot on the camera service's Hailo: state, HEF, vstream names and shapes."""
    return _data(await send_command("vla_status"))


async def load_vla(hef_path: str) -> dict[str, Any]:
    """Ask the camera service to load the VLA HEF at ``hef_path``; its status afterwards."""
    return _data(await send_command("load_vla", hef_path=hef_path, timeout=VLA_LOAD_TIMEOUT))


async def infer_vla(inputs: Mapping[str, np.ndarray]) -> tuple[dict[str, np.ndarray], float]:
    """One VLA inference on the camera service's Hailo: (outputs by vstream name, Hailo ms).

    ``inputs`` are named as the HEF's input vstreams, one frame each. Raises
    ``CameraServiceError`` when the service is unreachable, has no model loaded or the
    inference failed.
    """
    data = _data(
        await send_command("infer_vla", inputs=encode_tensors(inputs), timeout=VLA_INFER_TIMEOUT)
    )
    return decode_tensors(data.get("outputs")), float(data.get("inference_time_ms", 0.0))


async def get_detections() -> dict[str, Any]:
    """The newest analysed frame's identity, size and detector annotations (no image)."""
    return _data(await send_command("get_detections"))


async def detector_status() -> dict[str, Any]:
    """The camera service's object detector: state, model tag, classes, Hailo, error."""
    return _data(await send_command("detector_status"))


async def stereo_status() -> dict[str, Any]:
    """The stereo camera, the detector's eye: state, error, frame count, size, frame age."""
    return _data(await send_command("stereo_status"))


async def get_stereo_jpegs(
    eyes: tuple[str, ...] = ("left", "right"), quality: int = 85
) -> dict[str, Any]:
    """The newest stereo pair as the camera service encoded it: ``frame_id``, ``timestamp``,
    ``age_s`` and each requested eye as JPEG ``bytes`` (``left``, ``right``).

    For the HTTP routes, which relay the JPEGs as they are. Raises ``CameraServiceError`` with
    the service's reason when there is no fresh frame (none yet, older than the service's limit,
    or the camera failed) and ``CameraServiceUnavailable`` when its socket is absent.
    """
    import base64
    import binascii

    data = _data(await send_command("get_stereo_frame", eyes=list(eyes), quality=quality))
    for eye in eyes:
        encoded = data.get(eye)
        if not isinstance(encoded, str):
            raise CameraServiceError(f"the camera service sent no {eye} eye")
        try:
            data[eye] = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise CameraServiceError(f"the {eye} eye is not base64: {exc}") from exc
    return data


async def get_stereo_depth(quality: int = 70) -> dict[str, Any]:
    """The newest stereo pair as the camera service's colourised disparity map.

    ``frame_id`` (a new one for each map the service computes), ``source_frame_id``,
    ``timestamp``, ``age_s`` (of the pair it was made from), ``width``/``height``,
    ``num_disparities``, ``valid_fraction`` (share of pixels that matched) and ``depth`` as JPEG
    ``bytes``. The service computes it only when asked and at most a few times a second, so a
    viewer pulling faster than that is handed the same ``frame_id`` again. Raises
    ``CameraServiceError`` with the service's reason when there is no fresh pair (or OpenCV is
    missing there) and ``CameraServiceUnavailable`` when its socket is absent.
    """
    import base64
    import binascii

    data = _data(await send_command("get_stereo_depth", quality=quality))
    encoded = data.get("depth")
    if not isinstance(encoded, str):
        raise CameraServiceError("the camera service sent no depth map")
    try:
        data["depth"] = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise CameraServiceError(f"the depth map is not base64: {exc}") from exc
    return data


async def get_stereo_frame(
    eyes: tuple[str, ...] = ("left", "right"), quality: int = 85
) -> dict[str, Any]:
    """The newest live stereo pair: ``frame_id``, ``timestamp``, ``age_s`` and each requested eye
    decoded to a BGR array (``left``, ``right``).

    For what decides about motion: a pair whose age is not known or over
    ``LIVE_FRAME_MAX_AGE_S`` is a ``CameraServiceError``.
    """
    import base64

    import cv2

    data = _data(await send_command("get_stereo_frame", eyes=list(eyes), quality=quality))
    data["age_s"] = round(live_age_s(data.get("captured_mono_ms")), 3)

    def decode(encoded: Any, eye: str) -> Any:
        if not isinstance(encoded, str):
            raise CameraServiceError(f"the camera service sent no {eye} eye")
        raw = np.frombuffer(base64.b64decode(encoded), np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if image is None:
            raise CameraServiceError(f"the {eye} eye is not a decodable JPEG")
        return image

    # Two 1280x960 JPEG decodes take tens of ms: not on the event loop that serves the API.
    for eye in eyes:
        data[eye] = await asyncio.to_thread(decode, data.get(eye), eye)
    return data
