"""The IMU, Vision and Mower tabs: what the LawnBerry backend reports, read-only.

The Pi 5 has no IMU of its own: the Sense HAT sits on the Libre Alta, which streams it
to the backend over the Ethernet link. The USB stereo camera feeds the Hailo detector
and the Pi Camera (CSI) stream feeds the Alta's NPU detector; the backend's camera
routes serve the CSI stream. Nothing here can command the mower.
"""

from __future__ import annotations

import base64
import binascii
import time

from .backend import section
from .errors import UnavailableError

IMU_PATH = "/api/v2/sensors/imu/status"
TRACTOR_PATH = "/api/v2/tractor/state"
CAMERA_STATUS_PATH = "/api/v2/camera/status"
CAMERA_FRAME_PATH = "/api/v2/camera/frame"
DETECTORS_PATH = "/api/v2/ai/detectors"
HEALTH_PATH = "/health"
SENSORS_PATH = "/api/v2/sensors/health"
CONTROLLERS_PATH = "/api/v2/controllers"
DETECTORS_MISSING = "detectors route not available on this backend"
MAX_FRAME_BYTES = 8 * 1024 * 1024


def _pick(data, keys) -> dict:
    return {key: data.get(key) for key in keys} if isinstance(data, dict) else {}


def trim_imu(data) -> dict | None:
    if not isinstance(data, dict):
        return None
    reading = data.get("last_reading") if isinstance(data.get("last_reading"), dict) else None
    return {
        **_pick(data, ("initialized", "running", "last_read_age_s", "source", "detail", "stream")),
        "reading": _pick(
            reading,
            (
                "roll",
                "pitch",
                "yaw",
                "yaw_relative",
                "accel_x",
                "accel_y",
                "accel_z",
                "calibration_status",
                "heading_reference",
                "source",
                "age_s",
                "timestamp",
            ),
        )
        if reading
        else None,
    }


def trim_camera(data) -> dict | None:
    """The camera status without the frame it embeds (about 50 kB of base64)."""
    if not isinstance(data, dict):
        return None
    status = data.get("data") if isinstance(data.get("data"), dict) else data
    frame = status.get("current_frame") if isinstance(status.get("current_frame"), dict) else {}
    configuration = status.get("configuration") or {}
    statistics = status.get("statistics") or {}
    return {
        **_pick(
            status,
            (
                "stream_id",
                "device_path",
                "mode",
                "is_active",
                "last_frame_time",
                "client_count",
                "error_message",
                "error_count",
                "restart_count",
                "ai_processing_enabled",
            ),
        ),
        "sensor": (status.get("capabilities") or {}).get("sensor_type"),
        "configuration": _pick(configuration, ("width", "height", "framerate", "format")),
        "statistics": _pick(
            statistics,
            ("current_fps", "average_fps", "target_fps", "frames_captured", "frames_dropped"),
        ),
        "frame": _pick(
            frame.get("metadata"), ("frame_id", "timestamp", "width", "height", "size_bytes")
        ),
    }


def trim_tractor(data) -> dict | None:
    if not isinstance(data, dict):
        return None
    return _pick(
        data,
        (
            "enabled",
            "emergency_stop_active",
            "authorized",
            "interlock_reason",
            "engine",
            "engine_state",
            "engine_running",
            "blade_engaged",
            "moving",
            "stop_unconfirmed",
            "tilt",
            "tilt_protection_active",
            "interlocks",
            "last_updated",
        ),
    )


def trim_health(data) -> dict | None:
    if not isinstance(data, dict):
        return None
    sensor_health = data.get("sensor_health") if isinstance(data.get("sensor_health"), dict) else {}
    subsystems = data.get("subsystems") if isinstance(data.get("subsystems"), dict) else {}
    return {
        "overall_status": data.get("overall_status"),
        "status": data.get("status"),
        "timestamp": data.get("timestamp"),
        "sensor_health": _pick(sensor_health, ("status", "detail", "components", "last_checked")),
        "subsystems": {
            name: _pick(value, ("status", "detail"))
            for name, value in subsystems.items()
            if isinstance(value, dict)
        },
    }


class Sensors:
    def __init__(self, backend, *, wall=time.time):
        self._backend = backend
        self._wall = wall

    # ---- IMU

    def imu(self) -> dict:
        wall = self._wall()
        # The panel polls at 2 Hz; these ages coalesce the backend reads so the
        # IMU tab cannot trip the backend's per-client rate limit on its own.
        imu = self._backend.get(IMU_PATH, max_age=0.5)
        tractor = self._backend.get(TRACTOR_PATH, max_age=1.0)
        return {
            "imu": section(imu, wall, data=trim_imu(imu.data) if imu.ok else None),
            "tilt": section(
                tractor,
                wall,
                data=tractor.data.get("tilt")
                if tractor.ok and isinstance(tractor.data, dict)
                else None,
            ),
            "read_at": wall,
        }

    # ---- Vision

    def detectors(self, wall: float) -> dict:
        reply = self._backend.get(DETECTORS_PATH, max_age=0.5)
        if reply.status == 404:
            return section(reply, wall, available=False, error=DETECTORS_MISSING, data=None)
        data = reply.data if reply.ok and isinstance(reply.data, dict) else None
        return section(reply, wall, available=reply.ok, data=data)

    def vision(self) -> dict:
        wall = self._wall()
        camera = self._backend.get(CAMERA_STATUS_PATH, max_age=1.0)
        return {
            "camera": section(camera, wall, data=trim_camera(camera.data) if camera.ok else None),
            "detectors": self.detectors(wall),
            "read_at": wall,
        }

    def frame(self) -> tuple[bytes, dict[str, str]]:
        """The newest CSI camera frame as JPEG bytes, and headers describing it."""
        reply = self._backend.get(CAMERA_FRAME_PATH, max_age=0.5)
        if not reply.ok:
            raise UnavailableError(reply.error or "The camera has no frame.")
        data = reply.data.get("data") if isinstance(reply.data, dict) else None
        frame = data if isinstance(data, dict) else {}
        encoded = frame.get("data")
        metadata = frame.get("metadata") if isinstance(frame.get("metadata"), dict) else {}
        if not isinstance(encoded, str) or not encoded:
            raise UnavailableError("The backend returned a frame without image data.")
        if str(metadata.get("format", "jpeg")).lower() not in ("jpeg", "jpg"):
            raise UnavailableError(f"The camera frame is {metadata.get('format')}, not JPEG.")
        try:
            payload = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise UnavailableError("The camera frame is not valid base64.") from None
        if len(payload) > MAX_FRAME_BYTES or not payload.startswith(b"\xff\xd8"):
            raise UnavailableError("The camera frame is not a JPEG image.")
        headers = {
            "X-Frame-Id": str(metadata.get("frame_id", "")),
            "X-Frame-Timestamp": str(metadata.get("timestamp", "")),
            "X-Frame-Width": str(metadata.get("width", "")),
            "X-Frame-Height": str(metadata.get("height", "")),
        }
        return payload, headers

    # ---- Mower

    def mower(self) -> dict:
        wall = self._wall()
        health = self._backend.get(HEALTH_PATH, max_age=1.0)
        sensors = self._backend.get(SENSORS_PATH, max_age=1.0)
        tractor = self._backend.get(TRACTOR_PATH, max_age=0.5)
        controllers = self._backend.get(CONTROLLERS_PATH, max_age=1.0)
        controller_data = (
            controllers.data if controllers.ok and isinstance(controllers.data, dict) else {}
        )
        return {
            "health": section(health, wall, data=trim_health(health.data) if health.ok else None),
            "sensors": section(sensors, wall, data=sensors.data if sensors.ok else None),
            "tractor": section(
                tractor, wall, data=trim_tractor(tractor.data) if tractor.ok else None
            ),
            "controllers": section(
                controllers,
                wall,
                data={
                    "estop_latched": controller_data.get("estop_latched"),
                    "authority": controller_data.get("authority"),
                    "failover": _pick(
                        controller_data.get("failover"), ("state", "reason", "detail")
                    ),
                    "peer": _pick(controller_data.get("peer"), ("status", "detail")),
                }
                if controllers.ok
                else None,
            ),
            "read_at": wall,
        }
