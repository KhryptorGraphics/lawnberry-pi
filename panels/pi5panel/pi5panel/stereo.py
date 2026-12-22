"""The USB stereo camera on the Vision tab: its state, and either its depth map or a still of
each eye.

The camera service (`lawnberry-camera.service`) is the only process that opens the camera;
the backend reads it over a socket and serves `GET /api/v2/camera/stereo/status` and
`GET /api/v2/camera/stereo/frame?eye=left|right`. The panel proxies both and measures each
frame's mean brightness itself, because a dark room (the Pi's room at night) gives black
frames, and that is a scene, not a camera fault: the tab says which of the two it is looking
at. The depth map (`eye=depth`) is the camera service's own colourised disparity map of the
unrectified pair: relative depth, never metres; a depth view asks the backend for the map only,
and the eyes view for the eyes only. Nothing here opens a camera or commands anything.
"""

from __future__ import annotations

import threading
import time

from .backend import section
from .errors import UnavailableError, ValidationError
from .jpegstats import JpegError, jpeg_stats

STATUS_PATH = "/api/v2/camera/stereo/status"
FRAME_PATH = "/api/v2/camera/stereo/frame"
EYES = ("left", "right")
DEPTH = "depth"
FRAMES = (*EYES, DEPTH)
VIEWS = ("depth", "eyes")
DEPTH_QUALITY = 70
# What a backend that has no depth view answers for eye=depth: its old router refused any other
# eye with 400 (422 and 404 for other builds). Said as it is, never shown as a camera fault.
DEPTH_PREDATES = "This backend predates the depth view: it does not know eye=depth."
ROUTE_MISSING = "stereo route not available on this backend"
DARK_BELOW = 12.0  # mean luma of 255 under which a frame is called dark (the CSI view agrees)
FRESH_WITHIN_S = 2.0  # the backend refuses frames older than this, and so does the panel
STATUS_KEYS = (
    "state",
    "error",
    "frame_count",
    "width",
    "height",
    "eye_width",
    "last_frame_age_s",
)
DEPTH_KEYS = (
    "available",
    "error",
    "max_fps",
    "width",
    "height",
    "num_disparities",
    "rectified",
    "valid_fraction",
)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if value == value and abs(value) != float("inf") else None


def _header_number(headers, name):
    try:
        return _number(float(headers.get(name, "")))
    except ValueError:
        return None


def trim_status(data) -> dict:
    """The camera service's stereo status. The backend may wrap it in `data`; a service it
    cannot reach is `{"status": "unavailable"}` (the state is then "unavailable")."""
    if isinstance(data, dict) and isinstance(data.get("data"), dict):
        data = data["data"]
    if not isinstance(data, dict):
        return {"state": "unknown"}
    out = {key: data.get(key) for key in STATUS_KEYS}
    if out["state"] is None:
        out["state"] = "unavailable" if data.get("status") == "unavailable" else "unknown"
    if data.get("status") == "unavailable":
        out["error"] = out["error"] or data.get("error") or data.get("reason")
    out["depth"] = trim_depth(data.get("depth"))
    return out


def trim_depth(block):
    """The camera service's `depth` block of the status; None when it reports none (a camera
    service that predates the depth view)."""
    if not isinstance(block, dict):
        return None
    return {key: block.get(key) for key in DEPTH_KEYS}


class Stereo:
    def __init__(self, backend, *, wall=time.time):
        self._backend = backend
        self._wall = wall
        self._lock = threading.Lock()
        # eye -> (frame id, size and brightness): a frame is measured once however many
        # tabs and polls ask for it
        self._measured: dict[str, tuple[str, dict]] = {}

    # ---- one eye

    def _measure(self, eye: str, frame_id: str, payload: bytes) -> dict:
        with self._lock:
            cached = self._measured.get(eye)
            if cached is not None and cached[0] == frame_id and frame_id:
                return cached[1]
        try:
            stats = jpeg_stats(payload)
            result = {
                "width": stats.width,
                "height": stats.height,
                "brightness": None if stats.mean_luma is None else round(stats.mean_luma, 1),
            }
        except JpegError:
            result = {"width": None, "height": None, "brightness": None}
        if eye == DEPTH:
            result["brightness"] = None  # a colour map's luma says nothing about the room
        with self._lock:
            self._measured[eye] = (frame_id, result)
        return result

    def _fetch(self, eye) -> tuple[bytes, str, float | None, dict, dict]:
        """(JPEG bytes, frame id, age in seconds, size and brightness, headers) of one eye, or
        of the depth map."""
        if eye not in FRAMES:
            raise ValidationError("Choose an eye: left, right or depth.")
        query = f"eye=depth&quality={DEPTH_QUALITY}" if eye == DEPTH else f"eye={eye}"
        reply = self._backend.get_image(f"{FRAME_PATH}?{query}", max_age=0.5)
        if eye == DEPTH and reply.status in (400, 404, 422):
            raise UnavailableError(DEPTH_PREDATES)
        if reply.status == 404:
            raise UnavailableError(ROUTE_MISSING)
        if not reply.ok:
            raise UnavailableError(reply.error or "The stereo camera has no frame.")
        if not reply.body.startswith(b"\xff\xd8"):
            raise UnavailableError("The backend returned a stereo frame that is not a JPEG image.")
        frame_id = reply.headers.get("x-frame-id", "")
        try:
            age = _number(float(reply.headers.get("x-frame-age-s", "")))
        except ValueError:
            age = None
        return reply.body, frame_id, age, self._measure(eye, frame_id, reply.body), reply.headers

    def frame(self, eye) -> tuple[bytes, dict[str, str]]:
        """The newest JPEG of one eye and headers describing it. Raises ValidationError for
        an eye that does not exist, UnavailableError with the backend's own reason when it
        has no fresh frame."""
        payload, frame_id, age, measured, backend_headers = self._fetch(eye)

        def text(value) -> str:
            return "" if value is None else str(value)

        headers = {
            "X-Frame-Eye": eye,
            "X-Frame-Id": frame_id,
            "X-Frame-Age-S": text(age),
            "X-Frame-Width": text(measured["width"]),
            "X-Frame-Height": text(measured["height"]),
            "X-Frame-Brightness": text(measured["brightness"]),
        }
        if eye == DEPTH:
            headers["X-Depth-Valid-Fraction"] = text(
                _header_number(backend_headers, "x-depth-valid-fraction")
            )
        return payload, headers

    def _eye(self, eye: str) -> dict:
        try:
            payload, frame_id, age, measured, _headers = self._fetch(eye)
        except UnavailableError as exc:
            return {"ok": False, "error": str(exc)}
        brightness = measured["brightness"]
        return {
            "ok": True,
            "error": None,
            "frame_id": frame_id or None,
            "age_s": None if age is None else round(age, 2),
            "fresh": None if age is None else age <= FRESH_WITHIN_S,
            "width": measured["width"],
            "height": measured["height"],
            "bytes": len(payload),
            "brightness": brightness,
            "dark": None if brightness is None else brightness < DARK_BELOW,
        }

    def _depth(self, status: dict) -> dict:
        """The depth map of the newest pair, described. Not asked for when the camera service
        says it cannot make it; a backend without the view says so (`predates`)."""
        block = status.get("depth")
        if isinstance(block, dict) and block.get("available") is False:
            return {
                "ok": False,
                "predates": False,
                "error": block.get("error") or "The camera service cannot compute the depth view.",
            }
        try:
            payload, frame_id, age, measured, headers = self._fetch(DEPTH)
        except UnavailableError as exc:
            return {"ok": False, "predates": str(exc) == DEPTH_PREDATES, "error": str(exc)}
        return {
            "ok": True,
            "predates": False,
            "error": None,
            "frame_id": frame_id or None,
            "age_s": None if age is None else round(age, 2),
            "fresh": None if age is None else age <= FRESH_WITHIN_S,
            "width": measured["width"],
            "height": measured["height"],
            "bytes": len(payload),
            "valid_fraction": _header_number(headers, "x-depth-valid-fraction"),
        }

    # ---- the tab

    def state(self, view: str = "eyes") -> dict:
        """The tab's data. `view` names what the tab shows, and only that is fetched from the
        backend: `depth` the depth map, `eyes` a still of each eye (the default, as before)."""
        if view not in VIEWS:
            raise ValidationError("Choose a view: depth or eyes.")
        wall = self._wall()
        reply = self._backend.get(STATUS_PATH, max_age=1.0)
        if reply.status == 404:
            stereo = section(reply, wall, available=False, error=ROUTE_MISSING, data=None)
            return {"stereo": stereo, "view": view, "eyes": None, "depth": None, "read_at": wall}
        data = trim_status(reply.data) if reply.ok else None
        stereo = section(reply, wall, available=reply.ok, data=data)
        eyes = depth = None
        if data is not None and data["state"] == "active":
            if view == "depth":
                depth = self._depth(data)
            else:
                eyes = {eye: self._eye(eye) for eye in EYES}
        return {"stereo": stereo, "view": view, "eyes": eyes, "depth": depth, "read_at": wall}
