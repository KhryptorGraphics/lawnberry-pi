"""What a recording reads, and what it says when something is not there.

The telemetry loop alone reads the sensors: a second reader would split the GPS sentences on the
shared port. A recording takes what that loop has just read, and the pictures from the socket of the
camera service, which alone opens the cameras. A value that is not there stays None in the frame:
0.0 would be a standing mower that faces north.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import fields
from datetime import UTC, datetime
from typing import Any

import numpy as np

from yard_perception.blind import LEFT_LENS_BLIND, sees_nothing

from ..core.off_loop import Lane
from ..models.mower_data_frame import (
    ControlAction,
    GPSData,
    IMUData,
    MotorState,
    MowerDataFrame,
    PowerState,
    RTKFixType,
    ToFData,
    TractorCommand,
    UltrasonicData,
)
from . import camera_ipc_client

logger = logging.getLogger(__name__)

#: A reading that the telemetry loop (5 times a second) has not refreshed for so long is no reading.
READING_MAX_AGE_S = 1.0
#: A camera that hangs must not slow the other rows down: one short wait, then a pause.
_PICTURE_WAIT_S = 1.0
_CAMERA_PAUSE_S = 2.0

_PICTURES = Lane("recording-pictures")

_GPS_NUMBERS = [f.name for f in fields(GPSData) if f.name != "rtk_fix_type"]
# IMUData field -> ImuReading attribute.
_IMU_FIELDS = {
    "roll": "roll",
    "pitch": "pitch",
    "yaw": "yaw",
    "linear_accel_x": "accel_x",
    "linear_accel_y": "accel_y",
    "linear_accel_z": "accel_z",
    "angular_vel_x": "gyro_x",
    "angular_vel_y": "gyro_y",
    "angular_vel_z": "gyro_z",
}


def valid_tof_mm(reading: Any) -> float | None:
    """A ToF reading's distance in mm when the sensor called it valid, else None (no reading).

    A reading the VL53L0X flags (``range_status`` not ``valid``: out of range, signal fail...)
    is no distance, whatever number it carries.
    """
    if reading is None or getattr(reading, "range_status", None) != "valid":
        return None
    distance = getattr(reading, "distance", None)
    if distance is None or not math.isfinite(distance):
        return None
    return float(distance)


def imu_block(imu: Any) -> IMUData:
    """The IMU block of a frame, as read. A value the sensor did not give stays None.

    Never 0.0: a zero roll/pitch/yaw reads as a level mower facing north, and a
    recording cannot tell it from a real measurement. ``imu`` may be None (no reading).
    """
    return IMUData(
        **{field: getattr(imu, source, None) for field, source in _IMU_FIELDS.items()},
        calibration_status=getattr(imu, "calibration_status", None) or "unknown",
    )


def power_block(power: Any) -> PowerState:
    return PowerState(
        battery_voltage=power.battery_voltage,
        battery_current=power.battery_current,
        battery_soc=_estimate_soc(power.battery_voltage),
        # Charging when current flows into the battery.
        charging=bool((power.battery_current or 0.0) > 0.05),
    )


def _estimate_soc(voltage: float | None) -> float | None:
    """Battery state of charge from its voltage; None without one."""
    if voltage is None:
        return None
    min_v, max_v = 11.5, 13.0
    return round(min(max((voltage - min_v) / (max_v - min_v), 0.0), 1.0) * 100.0, 1)


def rtk_fix(gps: Any) -> RTKFixType:
    status = str(getattr(gps, "rtk_status", None) or "").upper()
    for word, fix in (
        ("FIXED", RTKFixType.FIXED),
        ("FLOAT", RTKFixType.FLOAT),
        ("DGPS", RTKFixType.DGPS),
    ):
        if word in status:
            return fix
    return RTKFixType.SINGLE if (getattr(gps, "satellites", None) or 0) >= 6 else RTKFixType.NONE


def resized(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """``image`` at ``size`` (width, height)."""
    import cv2

    if (image.shape[1], image.shape[0]) == tuple(size):
        return image
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


class RecordingSources:
    """Fills the frames of one recording."""

    def __init__(
        self,
        manager: Any | None,
        *,
        no_manager: str = "",
        pictures: bool,
        stereo_size: tuple[int, int] | None = None,
        pi_size: tuple[int, int] | None = None,
    ) -> None:
        self._manager = manager
        self._no_manager = no_manager
        self._pictures = pictures
        self._cameras: list[_Camera] = []
        if pictures and stereo_size and manager is not None:
            self._cameras.append(_Camera("Stereo camera", self._stereo, stereo_size))
        if pictures and pi_size:
            self._cameras.append(_Camera("Pi Camera", _pi_camera, pi_size))

    async def fill(self, frame: MowerDataFrame) -> dict[str, str]:
        """Put into ``frame`` what there is; returns what is missing and why."""
        missing: dict[str, str] = {}
        if self._manager is None:
            missing["Sensors"] = self._no_manager
        self._position(frame, missing)
        self._imu(frame, missing)
        self._ranges(frame, missing)
        self._battery(frame, missing)
        self._command(frame, missing)
        frame.action = ControlAction(steering=None, throttle=None, blade_command=None)
        frame.motor = MotorState(**{f.name: None for f in fields(MotorState)})
        if not self._pictures:
            missing["Pictures"] = "msgpack is not installed here, and JSON cannot hold them"
        reasons = await asyncio.gather(*(camera.fill(frame) for camera in self._cameras))
        for camera, reason in zip(self._cameras, reasons, strict=True):
            if reason:
                missing[camera.name] = reason
        return missing

    def _sensor(self, name: str) -> Any:
        return getattr(self._manager, name) if self._manager is not None else None

    def _position(self, frame: MowerDataFrame, missing: dict[str, str]) -> None:
        sensor = self._sensor("gps")
        gps, age_s = _fresh(getattr(sensor, "last_reading", None))
        if gps is None or gps.latitude is None or gps.longitude is None:
            frame.gps = GPSData(**dict.fromkeys(_GPS_NUMBERS))  # no fix is its default
            if sensor is not None:
                missing["Position"] = _why(sensor, "no current position")
            return
        frame.gps = GPSData(
            latitude=gps.latitude,
            longitude=gps.longitude,
            altitude=gps.altitude,
            rtk_fix_type=rtk_fix(gps),
            hdop=gps.hdop,
            vdop=None,
            num_satellites=gps.satellites,
            speed_mps=gps.speed,
            heading=gps.heading,
            age_s=round(age_s + (getattr(gps, "age_s", None) or 0.0), 3),
        )

    def _imu(self, frame: MowerDataFrame, missing: dict[str, str]) -> None:
        sensor = self._sensor("imu")
        imu, _ = _fresh(getattr(sensor, "last_reading", None))
        frame.imu = imu_block(imu)
        if imu is None and sensor is not None:
            missing["IMU"] = _why(sensor, "no current reading")

    def _ranges(self, frame: MowerDataFrame, missing: dict[str, str]) -> None:
        sensor = self._sensor("tof")
        left, _ = _fresh(getattr(sensor, "left_reading", None))
        right, _ = _fresh(getattr(sensor, "right_reading", None))
        frame.tof = ToFData(left_mm=valid_tof_mm(left), right_mm=valid_tof_mm(right))
        # The dataset's three range slots carry the ToF pair (500 cm where there is no reading).
        frame.ultrasonic = UltrasonicData.from_tof(frame.tof)
        if (left is None or right is None) and sensor is not None:
            missing["Range sensors"] = _why(sensor, "no current reading")

    def _battery(self, frame: MowerDataFrame, missing: dict[str, str]) -> None:
        sensor = self._sensor("power")
        power, _ = _fresh(getattr(sensor, "last_reading", None))
        if power is not None and not power.stale and power.battery_voltage is not None:
            frame.power = power_block(power)
        elif sensor is not None:
            missing["Battery"] = _why(sensor, "no current reading")

    def _command(self, frame: MowerDataFrame, missing: dict[str, str]) -> None:
        """What the backend's one tractor service last commanded. Reads its memory only."""
        from . import tractor_service

        tractor = tractor_service.get_tractor_service()
        if not tractor.enabled or tractor.last_command is None:
            missing["Lever and blade commands"] = (
                "nothing has been commanded yet"
                if tractor.enabled
                else "the tractor platform is off (config/tractor.yaml)"
            )
            return
        at, source = tractor.last_command
        state = tractor.state
        frame.command = TractorCommand(
            left=state.left_lever,
            right=state.right_lever,
            throttle=state.throttle,
            blade=state.blade_engaged,
            source=source,
            authorized=state.authorized,
            age_s=round(time.monotonic() - at, 3),
        )

    async def _stereo(self) -> dict[str, np.ndarray]:
        stereo = self._manager.stereo_camera
        pair = await stereo.capture_frames()
        if pair is None:
            raise camera_ipc_client.CameraServiceError(stereo.error or "no live picture")
        if sees_nothing(pair["left"]):  # said at the start of the drive, not found after it
            raise camera_ipc_client.CameraServiceError(LEFT_LENS_BLIND)
        return {"stereo_left": pair["left"], "stereo_right": pair["right"]}


async def _pi_camera() -> dict[str, np.ndarray]:
    """The Pi Camera's newest live picture, decoded."""
    answer = await camera_ipc_client.send_command("get_frame")
    data = answer.get("data") if answer.get("status") == "success" else None
    if not isinstance(data, dict) or not data.get("data"):
        raise camera_ipc_client.CameraServiceError(answer.get("error") or "no picture")
    camera_ipc_client.live_age_s((data.get("metadata") or {}).get("captured_mono_ms"))

    def decoded() -> np.ndarray:
        import cv2

        raw = np.frombuffer(base64.b64decode(data["data"]), np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if image is None:
            raise camera_ipc_client.CameraServiceError("the picture cannot be decoded")
        return image

    return {"pi_camera_rgb": await _PICTURES.run(decoded)}


class _Camera:
    def __init__(
        self,
        name: str,
        fetch: Callable[[], Awaitable[dict[str, np.ndarray]]],
        size: tuple[int, int],
    ) -> None:
        self.name = name
        self._fetch, self._size = fetch, size
        self._reason = ""
        self._not_before = 0.0

    async def fill(self, frame: MowerDataFrame) -> str:
        """The pictures into ``frame``, or the reason why there are none."""
        if time.monotonic() < self._not_before:
            return self._reason
        try:
            async with asyncio.timeout(_PICTURE_WAIT_S):
                for eye, image in (await self._fetch()).items():
                    setattr(frame, eye, await _PICTURES.run(resized, image, self._size))
            self._reason = ""
        except TimeoutError:
            self._reason = f"no answer within {_PICTURE_WAIT_S:.0f} s"
        except Exception as exc:  # whatever a camera does, the position is still recorded
            self._reason = str(exc) or type(exc).__name__
        if self._reason:
            self._not_before = time.monotonic() + _CAMERA_PAUSE_S
        return self._reason


def _fresh(reading: Any) -> tuple[Any, float]:
    """The reading and its age in seconds; no reading when nobody refreshes it any more."""
    if reading is None:
        return None, 0.0
    age_s = (datetime.now(UTC) - reading.timestamp).total_seconds()
    return (reading if abs(age_s) <= READING_MAX_AGE_S else None), max(age_s, 0.0)


def _why(sensor: Any, otherwise: str) -> str:
    return getattr(sensor, "unavailable_reason", None) or otherwise


__all__ = [
    "RecordingSources",
    "imu_block",
    "power_block",
    "resized",
    "rtk_fix",
    "valid_tof_mm",
]
