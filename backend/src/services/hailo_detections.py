"""The camera service's Hailo object detector, as the backend reads it (camera IPC).

The camera service owns the Hailo and runs the detector on the frames it analyses
(``camera_stream_service``); ``get_detections`` returns the newest analysed frame's boxes, in
that frame's pixels, with the frame's capture time and what says whether the detector is meant
to be looking.

* ``hailo_detector_entry`` is the ``hailo`` block of ``GET /api/v2/ai/detectors``.
* ``DetectionFeed`` polls the boxes for the Thor uplink and turns each into a bearing and a range
  over the ground (``CameraGeometry``). One camera tells how far away a thing is from where its
  foot meets the ground in the image, which takes the camera's field of view, height and tilt
  (``detections`` in ``config/thor_link.yaml``): without them no detection goes up. The Thor's
  stereo depth, where it has one, replaces the flat-ground assumption.
* ``detector_state`` is the judgement both share: an empty list of detections means "nothing
  seen" only while the detector is ``live``.

Advisory: nothing here stops the mower. The Thor plans around what it is told; the local stop
chain (``safety/obstacle_stop.py``) does not read it.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from ..core.site import site
from ..models.thor_link import (
    MAX_CUT_M,
    MAX_DETECTIONS,
    MAX_DETECTOR_AGE_S,
    Detection,
    DetectorStatus,
)
from . import camera_ipc_client

logger = logging.getLogger(__name__)


class DepthSource(Protocol):
    """The Thor's stereo depth, as the uplink needs it (``services/thor_stereo_service.py``).

    ``point_at`` gives the point under a detection's foot in the camera's frame (metres: right,
    down, along the lens axis), or None when there is none to use: no recent depth, no
    calibration to find the foot in it, or no depth there. Keeping it a protocol means this
    module needs no import of the stereo service, and the unit tests can pass a fake.
    """

    def point_at(self, bbox: Any, width: Any, height: Any) -> tuple[float, float, float] | None: ...


#: A detector whose newest processed frame is older than this is not looking now; the default of
#: ``detections.max_age_s``.
DETECTOR_MAX_AGE_S = camera_ipc_client.LIVE_FRAME_MAX_AGE_S
#: A class name on the uplink is at most this long (``Detection.cls``).
_MAX_CLASS_CHARS = 24
#: A box that ends this near the side of the picture (a share of its width) is cut off by it.
_AT_THE_SIDE = 0.03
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
        """(bearing in degrees clockwise from the mower's heading, range over the ground in m)
        of the box's foot, the middle of its bottom edge, on flat ground; None when the foot is
        at or above the horizon, farther than ``max_range_m``, or the box or frame size is not
        usable.
        """
        if not (_finite(width) and _finite(height) and width > 0 and height > 0):
            return None
        if not isinstance(bbox, list | tuple) or len(bbox) != 4 or not all(map(_finite, bbox)):
            return None
        x1, _, x2, y2 = (float(v) for v in bbox)
        ground = self._ground_at(y2, height)
        if ground is None:
            return None  # the foot is at or above the horizon: no ground to meet
        along, forward = ground
        u = (x1 + x2) / width - 1.0  # of the foot in the picture: -1 left, 1 right
        return self._place(forward, along * u * math.tan(math.radians(self.hfov_deg) / 2.0))

    def cut(
        self,
        bbox: Any,
        width: Any,
        height: Any,
        along_m: float | None = None,
        cut_off: Collection[str] = (),
    ) -> list[float] | None:
        """Where the side of the picture cuts off a box that ``project`` has placed: metres from
        its place, across the mower's heading (right positive). None: it does not.

        ``along_m`` is the measured distance along the lens axis; None: that of flat ground.
        ``cut_off``: the sides ("left", "right") at which the detector saw no more of the picture
        (``join_looks`` in ``drivers/ai/yolo26.py``).
        """
        x1, _, x2, y2 = bbox
        near = _AT_THE_SIDE * width
        left, right = x1 <= near or "left" in cut_off, x2 >= width - near or "right" in cut_off
        sides = [side for side, at in ((-1.0, left), (1.0, right)) if at]
        if not sides:
            return None
        if along_m is None:
            ground = self._ground_at(y2, height)
            along_m = ground[0] if ground is not None else 0.0
        half = along_m * (x2 - x1) / width * math.tan(math.radians(self.hfov_deg) / 2.0)
        half *= math.cos(math.radians(self.yaw_deg))
        return [max(-MAX_CUT_M, min(MAX_CUT_M, side * half)) for side in sides]

    def _ground_at(self, y: float, height: float) -> tuple[float, float] | None:
        """How far away flat ground is at row ``y`` of the picture: along the lens axis, and over
        the ground ahead of the lens. None at or above the horizon."""
        b = (2.0 * y / height - 1.0) * math.tan(math.radians(self.vfov_deg) / 2.0)
        pitch = math.radians(self.pitch_down_deg)
        down = math.sin(pitch) + b * math.cos(pitch)
        if down <= 1e-9:
            return None
        along = self.height_m / down
        return along, along * (math.cos(pitch) - b * math.sin(pitch))

    def from_point(self, point: tuple[float, float, float]) -> tuple[float, float] | None:
        """The same (bearing, range over the ground) of a point measured in the camera's frame
        (m: right, down, along the lens axis); None when it is farther than ``max_range_m``.
        """
        x, y, z = point
        pitch = math.radians(self.pitch_down_deg)
        return self._place(z * math.cos(pitch) - y * math.sin(pitch), x)

    def _place(self, f: float, r: float) -> tuple[float, float] | None:
        """``f`` m ahead of the lens along its yaw and ``r`` m to its right, on the ground, as
        (bearing, range) from where the uplink's position is (the offsets); None beyond
        ``max_range_m``."""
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


def detector_state(
    report: Mapping[str, Any] | None, age_s: float | None, max_age_s: float
) -> DetectorStatus:
    """The detector's state, judged by the age of the newest frame the model really processed.

    ``report`` is the camera service's word on whether the detector is meant to be looking
    (``detector_status``, or the ``detector`` block of ``get_detections``), None when the
    service cannot be asked; ``age_s`` is None when no frame was processed or its age is not
    known.
    """
    age = None if age_s is None else min(age_s, MAX_DETECTOR_AGE_S)
    if report is None:  # a recent frame of a service that is gone is no live detector
        return DetectorStatus(state="down", age_s=age)
    if (
        report.get("state") == "released"
        or report.get("source_state") == "disabled"
        or report.get("enabled") is False
    ):
        return DetectorStatus(state="off", age_s=age)
    if age is None or "failed" in (report.get("state"), report.get("source_state")):
        return DetectorStatus(state="down", age_s=age)
    return DetectorStatus(state="live" if age <= max_age_s else "stale", age_s=age)


#: ``max_age_s`` of the running feed, so that the dashboard judges the detector as the uplink does.
_feed_max_age_s: float | None = None


async def hailo_detector_entry() -> dict[str, Any]:
    """The ``hailo`` block of ``GET /api/v2/ai/detectors``: the detector's state on the camera
    service and the newest analysed frame's boxes (pixels of that frame), with its age.

    ``detector`` is what the Thor uplink says of it (``detector_state``) and ``online`` is true
    only while that is ``live``. The boxes are reported as they are, however old
    (``frame.age_s`` says how old; None: not known).
    """
    max_age_s = DETECTOR_MAX_AGE_S if _feed_max_age_s is None else _feed_max_age_s
    entry: dict[str, Any] = {
        "id": "hailo",
        "online": False,
        "state": None,
        "model": None,
        "hardware_available": False,
        "error": None,
        "detector": detector_state(None, None, max_age_s).model_dump(),
        "frame": None,
        "detections": [],
    }
    try:
        status = await camera_ipc_client.detector_status()
    except camera_ipc_client.CameraServiceError as exc:
        entry["error"] = str(exc)
        return entry
    entry.update(
        state=status.get("state"),
        model=status.get("tag"),
        hardware_available=bool(status.get("hardware_available")),
        error=status.get("error"),
        detector=detector_state(status, None, max_age_s).model_dump(),
    )
    try:
        data = await camera_ipc_client.get_detections()
    except camera_ipc_client.CameraServiceError as exc:
        entry["detections_error"] = str(exc)  # e.g. no frame analysed yet
        return entry
    annotations = data.get("annotations")
    age = camera_ipc_client.capture_age_s(data.get("captured_mono_ms"))
    judged = detector_state(data.get("detector", status), age, max_age_s)
    entry.update(online=judged.state == "live", detector=judged.model_dump())
    entry["frame"] = {
        "frame_id": data.get("frame_id"),
        "timestamp": data.get("timestamp"),
        "age_s": None if age is None else round(age, 3),
        "width": data.get("width"),
        "height": data.get("height"),
        "source": _source(annotations),
    }
    if age is None:
        entry["detections_error"] = "The age of the newest analysed frame is not known."
    entry["detections"] = [
        {"class": o.get("class"), "confidence": o.get("confidence"), "bbox": o.get("bbox")}
        for o in detected_objects(annotations)
    ]
    return entry


class DetectionFeed:
    """Polls the camera service's newest detections and hands them to the Thor uplink.

    ``uplink_detections`` (called on every uplink) turns the newest boxes into ``Detection``s:
    boxes under the confidence limit of their class, from a frame that is older than
    ``max_age_s`` or of unknown age, or that ``geometry`` cannot place on the ground are left
    out, and so is everything when there is no geometry. ``detector`` says on the same uplink
    whether the detector was looking at all.

    A box with its class's limit from the detector's sidecar (``conf_limit``) has passed it
    in the decoder; ``min_conf`` is the limit of every other box.
    """

    def __init__(
        self,
        geometry: CameraGeometry | None,
        *,
        min_conf: float,
        max_age_s: float,
        period_s: float,
        depth_source: DepthSource | None = None,
        fetch: Callable[[], Awaitable[dict[str, Any]]] = camera_ipc_client.get_detections,
        status_fetch: Callable[[], Awaitable[dict[str, Any]]] = camera_ipc_client.detector_status,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.geometry = geometry
        self.min_conf = min_conf
        self.max_age_s = max_age_s
        self.period_s = period_s
        # The Thor's stereo depth, when it is running: a box's range then comes from measured
        # depth instead of from the flat-ground assumption below (None: geometry only).
        self._depth_source = depth_source
        self._fetch = fetch
        self._status_fetch = status_fetch
        self._clock = clock
        self._data: dict[str, Any] | None = None
        # The camera service's word on the detector as of the last poll; None: it could not be
        # asked (or has not been yet).
        self._report: Mapping[str, Any] | None = None
        self.error: str | None = None  # why the last poll got nothing
        self.polls = 0
        self.failures = 0
        self.sent = 0  # detections handed to uplinks
        self._task: asyncio.Task | None = None

    async def poll_once(self) -> None:
        """Read the newest analysed frame's boxes once; a failure keeps the reason, and asks
        for the detector's state instead."""
        self.polls += 1
        try:
            data = await self._fetch()
        except camera_ipc_client.CameraServiceError as exc:
            self.failures += 1
            self.error = str(exc)
            try:
                self._report = await self._status_fetch()
            except camera_ipc_client.CameraServiceError:
                self._report = None
            return
        self._data, self.error = data, None
        self._report = data.get("detector", {})

    def frame_age_s(self) -> float | None:
        """Age of the newest boxes' frame now, from its capture; None when not known."""
        if self._data is None:
            return None
        return camera_ipc_client.capture_age_s(
            self._data.get("captured_mono_ms"), now_ms=self._clock() * 1000.0
        )

    def detector(self) -> DetectorStatus:
        """The detector's state as of this uplink (``detector_state``)."""
        return detector_state(self._report, self.frame_age_s(), self.max_age_s)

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
            if "conf_limit" not in obj and conf < self.min_conf:
                continue
            bbox, width, height = obj.get("bbox"), data.get("width"), data.get("height")
            place = self.geometry.project(bbox, width, height)
            if place is None:
                continue
            # The Thor's depth under this box's foot beats an assumed flat ground: an obstacle
            # in tall grass, or on a slope, is exactly where the assumption is wrong. Everything
            # said about the place comes from the one point either way.
            along = None
            if self._depth_source is not None:
                point = self._depth_source.point_at(bbox, width, height)
                measured = None if point is None else self.geometry.from_point(point)
                if point is not None and measured is not None:
                    place, along = measured, point[2]
            bearing, distance = place
            found.append(
                Detection(
                    cls=cls[:_MAX_CLASS_CHARS],
                    bearing_deg=bearing,
                    range_m=distance,
                    conf=float(conf),
                    cut_m=self.geometry.cut(bbox, width, height, along, obj.get("cut_off", ())),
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
            "detector": self.detector().state,
            "error": self.error,
            "polls": self.polls,
            "failures": self.failures,
            "sent": self.sent,
        }

    async def start(self) -> None:
        global _feed_max_age_s
        if self._task is None or self._task.done():
            _feed_max_age_s = self.max_age_s
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        global _feed_max_age_s
        _feed_max_age_s = None
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _run(self) -> None:
        while True:
            try:
                await self.poll_once()
            except Exception:
                # The feed goes on: a dead task would leave the detector "stale" for good.
                logger.exception("%s uplink: reading the detections failed", site().gpu_host_name)
            await asyncio.sleep(self.period_s)


__all__ = [
    "DETECTOR_MAX_AGE_S",
    "CameraGeometry",
    "DetectionFeed",
    "UplinkDetections",
    "detected_objects",
    "detector_state",
    "hailo_detector_entry",
]
