"""The camera service's Hailo object detector, as the backend reads it (camera IPC).

The camera service owns the Hailo and runs the detector on the frames it analyses
(``camera_stream_service``); ``get_detections`` returns the newest analysed frame's boxes, in
that frame's pixels, with the frame's age.

* ``hailo_detector_entry`` is the ``hailo`` block of ``GET /api/v2/ai/detectors``.
* ``DetectionFeed`` polls the boxes for the Thor uplink and turns each into a bearing and a range
  on the ground (``CameraGeometry``). One camera tells how far away a thing is only from where its
  foot meets the ground in the image, which takes the camera's field of view, height and tilt
  (``detections`` in ``config/thor_link.yaml``): without them no detection goes up.

Advisory: nothing here stops the mower. The Thor plans around what it is told; the local stop
chain (``safety/obstacle_stop.py``) does not read it.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from typing import Any

from ..models.thor_link import MAX_DETECTIONS, Detection
from . import camera_ipc_client

#: A class name on the uplink is at most this long (``Detection.cls``).
_MAX_CLASS_CHARS = 24
#: The newest boxes for the uplink: what they were and how many were left out.
UplinkDetections = tuple[list[Detection], int]


def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class CameraGeometry:
    """Where the detector's camera looks, measured on the mower; turns a box into a place.

    Angles in degrees; ``pitch_down_deg`` is the optical axis below the horizontal, ``yaw_deg``
    the optical axis clockwise from the mower's forward axis. ``height_m`` is the lens above
    the ground. The offsets place the camera relative to the GNSS antenna (the position the
    uplink reports): ahead of it and to its right. The fields of view are those of the frames
    the detector sees, which depend on the sensor mode the camera service runs.
    """

    hfov_deg: float
    vfov_deg: float
    height_m: float
    pitch_down_deg: float
    yaw_deg: float = 0.0
    forward_offset_m: float = 0.0
    right_offset_m: float = 0.0
    max_range_m: float = 20.0

    def project(self, bbox: Any, width: Any, height: Any) -> tuple[float, float] | None:
        """(bearing in degrees clockwise from the mower's heading, range in m) of the box's
        foot, the middle of its bottom edge, on flat ground; None when the foot is at or above
        the horizon, farther than ``max_range_m``, or the box or frame size is not usable.
        """
        if not (_finite(width) and _finite(height) and width > 0 and height > 0):
            return None
        if not isinstance(bbox, list | tuple) or len(bbox) != 4 or not all(map(_finite, bbox)):
            return None
        x1, _, x2, y2 = (float(v) for v in bbox)
        # Normalised image coordinates of the foot: -1..1, right and down positive.
        u = (x1 + x2) / width - 1.0
        v = 2.0 * y2 / height - 1.0
        a = u * math.tan(math.radians(self.hfov_deg) / 2.0)
        b = v * math.tan(math.radians(self.vfov_deg) / 2.0)
        # The ray through the foot in a level frame: forward, right, down.
        pitch = math.radians(self.pitch_down_deg)
        forward = math.cos(pitch) - b * math.sin(pitch)
        down = math.sin(pitch) + b * math.cos(pitch)
        if down <= 1e-9:
            return None  # the foot is at or above the horizon: no ground to meet
        t = self.height_m / down
        f, r = t * forward, t * a
        yaw = math.radians(self.yaw_deg)
        ahead = f * math.cos(yaw) - r * math.sin(yaw) + self.forward_offset_m
        right = f * math.sin(yaw) + r * math.cos(yaw) + self.right_offset_m
        distance = math.hypot(ahead, right)
        if distance > self.max_range_m:
            return None
        return math.degrees(math.atan2(right, ahead)), distance


def detected_objects(annotations: Any) -> Iterator[dict[str, Any]]:
    """Every object of the ``object_detection`` annotations, as the camera service wrote it."""
    if not isinstance(annotations, list):
        return
    for annotation in annotations:
        if not isinstance(annotation, dict) or annotation.get("type") != "object_detection":
            continue
        for obj in annotation.get("objects") or []:
            if isinstance(obj, dict):
                yield obj


def _source(annotations: Any) -> str | None:
    """Who produced the boxes: ``hardware`` (the Hailo) or ``simulation``."""
    if isinstance(annotations, list):
        for annotation in annotations:
            if isinstance(annotation, dict) and annotation.get("type") == "object_detection":
                return annotation.get("source")
    return None


async def hailo_detector_entry() -> dict[str, Any]:
    """The ``hailo`` block of ``GET /api/v2/ai/detectors``: the detector's state on the camera
    service and the newest analysed frame's boxes (pixels of that frame), with its age.

    ``online`` is true only while the detector is active; the boxes are reported as they are,
    however old (``frame.age_s`` says how old).
    """
    entry: dict[str, Any] = {
        "id": "hailo",
        "online": False,
        "state": None,
        "model": None,
        "hardware_available": False,
        "error": None,
        "frame": None,
        "detections": [],
    }
    try:
        status = await camera_ipc_client.detector_status()
    except camera_ipc_client.CameraServiceError as exc:
        entry["error"] = str(exc)
        return entry
    entry.update(
        online=status.get("state") == "active",
        state=status.get("state"),
        model=status.get("tag"),
        hardware_available=bool(status.get("hardware_available")),
        error=status.get("error"),
    )
    try:
        data = await camera_ipc_client.get_detections()
    except camera_ipc_client.CameraServiceError as exc:
        entry["detections_error"] = str(exc)  # e.g. no frame analysed yet
        return entry
    annotations = data.get("annotations")
    entry["frame"] = {
        "frame_id": data.get("frame_id"),
        "timestamp": data.get("timestamp"),
        "age_s": data.get("age_s"),
        "width": data.get("width"),
        "height": data.get("height"),
        "source": _source(annotations),
    }
    entry["detections"] = [
        {"class": o.get("class"), "confidence": o.get("confidence"), "bbox": o.get("bbox")}
        for o in detected_objects(annotations)
    ]
    return entry


class DetectionFeed:
    """Polls the camera service's newest detections and hands them to the Thor uplink.

    ``uplink_detections`` (called on every uplink) turns the newest boxes into ``Detection``s:
    boxes under ``min_conf``, from a frame older than ``max_age_s`` or that ``geometry`` cannot
    place on the ground are left out, and so is everything when there is no geometry.
    """

    def __init__(
        self,
        geometry: CameraGeometry | None,
        *,
        min_conf: float,
        max_age_s: float,
        period_s: float,
        fetch: Callable[[], Awaitable[dict[str, Any]]] = camera_ipc_client.get_detections,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.geometry = geometry
        self.min_conf = min_conf
        self.max_age_s = max_age_s
        self.period_s = period_s
        self._fetch = fetch
        self._clock = clock
        self._data: dict[str, Any] | None = None
        self._received: float | None = None  # clock() when ``_data`` arrived
        self.error: str | None = None  # why the last poll got nothing
        self.polls = 0
        self.failures = 0
        self.sent = 0  # detections handed to uplinks
        self._task: asyncio.Task | None = None

    async def poll_once(self) -> None:
        """Read the newest analysed frame's boxes once; a failure keeps the reason."""
        self.polls += 1
        try:
            data = await self._fetch()
        except camera_ipc_client.CameraServiceError as exc:
            self.failures += 1
            self.error = str(exc)
            return
        self._data, self._received, self.error = data, self._clock(), None

    def frame_age_s(self) -> float | None:
        """Age of the newest boxes' frame now: its age when read, plus the time since."""
        data = self._data
        if data is None or self._received is None or not _finite(data.get("age_s")):
            return None
        return float(data["age_s"]) + (self._clock() - self._received)

    def uplink_detections(self) -> UplinkDetections:
        """(the detections for this uplink, nearest-first among the most confident; how many
        placeable ones were left out because an uplink carries at most ``MAX_DETECTIONS``)."""
        data = self._data
        age = self.frame_age_s()
        if self.geometry is None or data is None or age is None or age > self.max_age_s:
            return [], 0
        found: list[Detection] = []
        for obj in detected_objects(data.get("annotations")):
            cls, conf = obj.get("class"), obj.get("confidence")
            if not (isinstance(cls, str) and cls and _finite(conf) and 0.0 <= conf <= 1.0):
                continue
            if conf < self.min_conf:
                continue
            place = self.geometry.project(obj.get("bbox"), data.get("width"), data.get("height"))
            if place is None:
                continue
            bearing, distance = place
            found.append(
                Detection(
                    cls=cls[:_MAX_CLASS_CHARS],
                    bearing_deg=bearing,
                    range_m=distance,
                    conf=float(conf),
                )
            )
        found.sort(key=lambda d: (-d.conf, d.range_m))
        kept = found[:MAX_DETECTIONS]
        self.sent += len(kept)
        return kept, len(found) - len(kept)

    def status(self) -> dict[str, Any]:
        return {
            "geometry": self.geometry is not None,
            "frame_age_s": self.frame_age_s(),
            "error": self.error,
            "polls": self.polls,
            "failures": self.failures,
            "sent": self.sent,
        }

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _run(self) -> None:
        while True:
            await self.poll_once()
            await asyncio.sleep(self.period_s)


__all__ = [
    "CameraGeometry",
    "DetectionFeed",
    "UplinkDetections",
    "detected_objects",
    "hailo_detector_entry",
]
