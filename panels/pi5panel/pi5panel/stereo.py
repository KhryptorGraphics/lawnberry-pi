"""The USB stereo camera on the Vision tab: its state, and a still of each eye.

The camera service (`lawnberry-camera.service`) is the only process that opens the camera;
the backend reads it over a socket and serves `GET /api/v2/camera/stereo/status` and
`GET /api/v2/camera/stereo/frame?eye=left|right`. The panel proxies both and measures each
frame's mean brightness itself, because a dark room (the Pi's room at night) gives black
frames, and that is a scene, not a camera fault: the tab says which of the two it is looking
at. Nothing here opens a camera or commands anything.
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


def _number(value):
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if value == value and abs(value) != float("inf") else None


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
    return out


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
        with self._lock:
            self._measured[eye] = (frame_id, result)
        return result

    def _fetch(self, eye) -> tuple[bytes, str, float | None, dict]:
        """(JPEG bytes, frame id, age in seconds, size and brightness) of one eye."""
        if eye not in EYES:
            raise ValidationError("Choose an eye: left or right.")
        reply = self._backend.get_image(f"{FRAME_PATH}?eye={eye}", max_age=0.5)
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
        return reply.body, frame_id, age, self._measure(eye, frame_id, reply.body)

    def frame(self, eye) -> tuple[bytes, dict[str, str]]:
        """The newest JPEG of one eye and headers describing it. Raises ValidationError for
        an eye that does not exist, UnavailableError with the backend's own reason when it
        has no fresh frame."""
        payload, frame_id, age, measured = self._fetch(eye)

        def text(value) -> str:
            return "" if value is None else str(value)

        return payload, {
            "X-Frame-Eye": eye,
            "X-Frame-Id": frame_id,
            "X-Frame-Age-S": text(age),
            "X-Frame-Width": text(measured["width"]),
            "X-Frame-Height": text(measured["height"]),
            "X-Frame-Brightness": text(measured["brightness"]),
        }

    def _eye(self, eye: str) -> dict:
        try:
            payload, frame_id, age, measured = self._fetch(eye)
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

    # ---- the tab

    def state(self) -> dict:
        wall = self._wall()
        reply = self._backend.get(STATUS_PATH, max_age=1.0)
        if reply.status == 404:
            stereo = section(reply, wall, available=False, error=ROUTE_MISSING, data=None)
            return {"stereo": stereo, "eyes": None, "read_at": wall}
        data = trim_status(reply.data) if reply.ok else None
        stereo = section(reply, wall, available=reply.ok, data=data)
        eyes = None
        if data is not None and data["state"] == "active":
            eyes = {eye: self._eye(eye) for eye in EYES}
        return {"stereo": stereo, "eyes": eyes, "read_at": wall}
