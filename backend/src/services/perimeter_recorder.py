"""Perimeter Recording Service for AI Training Data Collection (BEAD-103).

Records multi-modal sensor data during manual operation to create training
datasets for autonomous mowing AI. Captures synchronized data from:
- Stereo camera (left/right images, depth)
- Pi Camera RGB
- GPS/RTK position
- IMU orientation
- The front ToF pair (obstacle ranges; also the three range slots of the dataset)
- Motor/control state
- Power system state

Data is stored as MowerDataFrames serialized to MessagePack for efficient
storage and later upload to Thor training server.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..models.mower_data_frame import (
    HAS_MSGPACK,
    GPSData,
    IMUData,
    MowerDataFrame,
    MowerState,
    PowerState,
    RecordingSession,
    RTKFixType,
    ToFData,
    UltrasonicData,
)

logger = logging.getLogger(__name__)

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


def _valid_tof_mm(reading: Any) -> float | None:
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


def _imu_block(imu: Any) -> IMUData:
    """The IMU block of a frame, as read. A value the sensor did not give stays None.

    Never 0.0: a zero roll/pitch/yaw reads as a level mower facing north, and a
    recording cannot tell it from a real measurement. ``imu`` may be None (no reading).
    """
    return IMUData(
        **{field: getattr(imu, source, None) for field, source in _IMU_FIELDS.items()},
        calibration_status=getattr(imu, "calibration_status", None) or "unknown",
    )


class RecordingState:
    """Recording session states."""

    IDLE = "idle"
    RECORDING = "recording"
    PAUSED = "paused"
    STOPPING = "stopping"


@dataclass
class RecordingConfig:
    """Configuration for recording sessions."""

    # Capture rate
    target_fps: float = 10.0  # Target frames per second

    # Image settings
    capture_stereo: bool = True
    capture_pi_camera: bool = True
    stereo_resolution: tuple = (960, 540)  # Downscaled for training
    pi_camera_resolution: tuple = (1280, 720)

    # Storage settings
    storage_dir: Path = field(default_factory=lambda: Path("data/recordings"))
    max_session_frames: int = 36000  # 1 hour at 10fps
    compress_images: bool = False  # Use msgpack default encoding

    # Filtering
    min_gps_satellites: int = 4
    require_rtk_fix: bool = False


class PerimeterRecordingService:
    """Service for recording training data during manual mowing operations.

    Captures synchronized multi-modal sensor data for AI training.
    Sessions are stored as MessagePack files for efficient upload to Thor.

    Example usage:
        recorder = PerimeterRecordingService(sensor_manager)
        await recorder.initialize()

        session = await recorder.start_recording("lawn_perimeter_001")
        # ... manual driving ...
        await recorder.stop_recording()

        # Access recorded data
        sessions = recorder.list_sessions()
    """

    def __init__(
        self,
        sensor_manager: Any = None,
        camera_service: Any = None,
        config: RecordingConfig | None = None,
    ):
        """Initialize the recording service.

        Args:
            sensor_manager: SensorManager instance for sensor data.
            camera_service: Camera stream service for Pi Camera.
            config: Recording configuration.
        """
        self._sensor_manager = sensor_manager
        self._camera_service = camera_service
        self.config = config or RecordingConfig()

        # Session state
        self._state = RecordingState.IDLE
        self._current_session: RecordingSession | None = None
        self._session_frames: list[MowerDataFrame] = []
        self._frame_counter = 0

        # Recording task
        self._recording_task: asyncio.Task | None = None
        self._capture_interval = 1.0 / self.config.target_fps

        # Statistics
        self._total_frames_recorded = 0
        self._total_sessions = 0
        self._last_frame_time = 0.0
        self._avg_capture_time_ms = 0.0

        # Callbacks for real-time streaming
        self._frame_callbacks: list[Callable[[MowerDataFrame], None]] = []

        # Initialize storage
        self.config.storage_dir.mkdir(parents=True, exist_ok=True)

        self.initialized = False

    async def initialize(self) -> bool:
        """Initialize the recording service."""
        try:
            # Verify MessagePack is available
            if not HAS_MSGPACK:
                logger.warning("msgpack not available - recordings will be limited to JSON")

            # Verify storage directory is writable
            test_file = self.config.storage_dir / ".write_test"
            try:
                test_file.touch()
                test_file.unlink()
            except Exception as e:
                logger.error(f"Storage directory not writable: {e}")
                return False

            self.initialized = True
            logger.info(
                f"PerimeterRecordingService initialized, storage: {self.config.storage_dir}"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to initialize recording service: {e}")
            return False

    async def start_recording(
        self,
        name: str,
        session_type: str = "perimeter",
        notes: str = "",
    ) -> RecordingSession:
        """Start a new recording session.

        Args:
            name: Human-readable name for the session.
            session_type: Type of recording (perimeter, training, calibration).
            notes: Optional notes about the session.

        Returns:
            RecordingSession metadata.

        Raises:
            RuntimeError: If already recording or not initialized.
        """
        if not self.initialized:
            raise RuntimeError("Recording service not initialized")

        if self._state == RecordingState.RECORDING:
            raise RuntimeError("Already recording - stop current session first")

        # Create session
        session_id = str(uuid.uuid4())
        timestamp = datetime.now(UTC)

        self._current_session = RecordingSession(
            session_id=session_id,
            name=name,
            start_time=timestamp,
            session_type=session_type,
            notes=notes,
            data_file=self.config.storage_dir / f"{session_id}.msgpack",
        )

        # Reset frame buffer
        self._session_frames = []
        self._frame_counter = 0

        # Start recording loop
        self._state = RecordingState.RECORDING
        self._recording_task = asyncio.create_task(self._recording_loop())

        self._total_sessions += 1
        logger.info(f"Started recording session: {name} ({session_id})")

        return self._current_session

    async def stop_recording(self) -> RecordingSession:
        """Stop the current recording session and save to disk.

        Returns:
            Final RecordingSession with frame count and file path.

        Raises:
            RuntimeError: If not currently recording.
        """
        if self._state not in (RecordingState.RECORDING, RecordingState.PAUSED):
            raise RuntimeError("Not currently recording")

        self._state = RecordingState.STOPPING

        # Cancel recording task
        if self._recording_task:
            self._recording_task.cancel()
            try:
                await self._recording_task
            except asyncio.CancelledError:
                pass
            self._recording_task = None

        # Finalize session
        if self._current_session:
            self._current_session.end_time = datetime.now(UTC)
            self._current_session.frame_count = len(self._session_frames)

            # Calculate total distance from GPS points
            self._current_session.total_distance_m = self._calculate_total_distance()

            # Save to disk
            await self._save_session()

            logger.info(
                f"Stopped recording: {self._current_session.name}, "
                f"{self._current_session.frame_count} frames"
            )

        session = self._current_session
        self._state = RecordingState.IDLE
        self._current_session = None
        self._session_frames = []

        return session

    async def pause_recording(self) -> None:
        """Pause the current recording session."""
        if self._state != RecordingState.RECORDING:
            raise RuntimeError("Not currently recording")

        self._state = RecordingState.PAUSED
        logger.info(
            f"Paused recording: {self._current_session.name if self._current_session else 'unknown'}"  # noqa: E501
        )

    async def resume_recording(self) -> None:
        """Resume a paused recording session."""
        if self._state != RecordingState.PAUSED:
            raise RuntimeError("Recording is not paused")

        self._state = RecordingState.RECORDING
        logger.info(
            f"Resumed recording: {self._current_session.name if self._current_session else 'unknown'}"  # noqa: E501
        )

    async def _recording_loop(self) -> None:
        """Main recording loop - captures frames at target FPS."""
        logger.info(f"Recording loop started at {self.config.target_fps} fps")

        while self._state in (RecordingState.RECORDING, RecordingState.PAUSED):
            loop_start = time.perf_counter()

            if self._state == RecordingState.RECORDING:
                try:
                    frame = await self._capture_frame()
                    if frame:
                        self._session_frames.append(frame)
                        self._frame_counter += 1
                        self._total_frames_recorded += 1

                        # Notify callbacks
                        for callback in self._frame_callbacks:
                            try:
                                callback(frame)
                            except Exception as e:
                                logger.warning(f"Frame callback error: {e}")

                        # Check frame limit
                        if len(self._session_frames) >= self.config.max_session_frames:
                            logger.warning("Max session frames reached, auto-stopping")
                            await self.stop_recording()
                            return

                except Exception as e:
                    logger.error(f"Frame capture error: {e}")

            # Maintain target frame rate
            elapsed = time.perf_counter() - loop_start
            sleep_time = max(0, self._capture_interval - elapsed)

            if sleep_time > 0:
                await asyncio.sleep(sleep_time)

            # Update timing stats
            capture_time = time.perf_counter() - loop_start
            self._avg_capture_time_ms = self._avg_capture_time_ms * 0.9 + capture_time * 1000 * 0.1
            self._last_frame_time = time.time()

    async def _capture_frame(self) -> MowerDataFrame | None:
        """Capture a single multi-modal data frame."""
        frame_start = time.perf_counter()

        # Initialize frame with identifiers
        frame = MowerDataFrame(
            session_id=self._current_session.session_id if self._current_session else "",
            frame_id=self._frame_counter,
            mower_state=MowerState.PERIMETER_RECORDING,
            recording_name=self._current_session.name if self._current_session else "",
        )
        frame.imu = _imu_block(None)  # nothing read yet: unknown, not zero

        # Capture sensor data concurrently
        tasks = []

        if self._sensor_manager and hasattr(self._sensor_manager, "read_all_sensors"):
            tasks.append(self._capture_sensor_data(frame))

        if self.config.capture_stereo and self._sensor_manager:
            tasks.append(self._capture_stereo_images(frame))

        if self.config.capture_pi_camera and self._camera_service:
            tasks.append(self._capture_pi_camera(frame))

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # The dataset's three range slots carry the ToF pair (500 cm where there is no reading).
        frame.ultrasonic = UltrasonicData.from_tof(frame.tof)

        # Update capture timing
        (time.perf_counter() - frame_start) * 1000

        return frame

    async def capture_frame(self) -> MowerDataFrame | None:
        """Capture one multi-modal frame on demand, without an active recording.

        Reuses the same sensor/camera assembly as recording so consumers like the
        autonomous AI inference loop see exactly the modalities the model was
        trained on. Safe to call when not recording.
        """
        frame = await self._capture_frame()
        if frame is not None:
            # The inference input vector is numeric and its model was trained on recordings
            # that held 0.0 for a missing IMU value. Only this on-demand frame keeps that;
            # recorded frames keep None (see _imu_block).
            frame.imu = IMUData(
                **{k: 0.0 if v is None else v for k, v in dataclasses.asdict(frame.imu).items()}
            )
        return frame

    async def _capture_sensor_data(self, frame: MowerDataFrame) -> None:
        """Capture GPS, IMU, ToF, and power data."""
        try:
            sensor_data = await self._sensor_manager.read_all_sensors()

            # GPS
            if sensor_data.gps:
                gps = sensor_data.gps
                frame.gps = GPSData(
                    latitude=gps.latitude or 0.0,
                    longitude=gps.longitude or 0.0,
                    altitude=gps.altitude or 0.0,
                    rtk_fix_type=self._map_rtk_fix(gps),
                    hdop=gps.hdop or 99.0,
                    num_satellites=gps.satellites or 0,
                    speed_mps=getattr(gps, "speed", 0.0) or 0.0,
                    heading=getattr(gps, "heading", 0.0) or 0.0,
                )

            # IMU
            # No IMU reading is no IMU values (None), never a level, north-facing zero.
            frame.imu = _imu_block(sensor_data.imu)

            # ToF: a distance only where the sensor called it valid
            frame.tof = ToFData(
                left_mm=_valid_tof_mm(sensor_data.tof_left),
                right_mm=_valid_tof_mm(sensor_data.tof_right),
            )

            # Power
            if sensor_data.power:
                power = sensor_data.power
                frame.power = PowerState(
                    battery_voltage=power.battery_voltage or 0.0,
                    battery_current=power.battery_current or 0.0,
                    battery_soc=(
                        self._estimate_soc(power.battery_voltage) if power.battery_voltage else 0.0
                    ),
                    # Charging when current flows into the battery.
                    charging=bool((power.battery_current or 0.0) > 0.05),
                )

        except Exception as e:
            logger.warning(f"Sensor data capture error: {e}")

    async def _capture_stereo_images(self, frame: MowerDataFrame) -> None:
        """Capture stereo camera images."""
        try:
            if (
                hasattr(self._sensor_manager, "stereo_camera")
                and self._sensor_manager.stereo_camera._driver
            ):
                stereo_frame = await self._sensor_manager.stereo_camera._driver.capture()
                if stereo_frame:
                    # Store images (optionally resized)
                    if stereo_frame.left is not None:
                        frame.stereo_left = self._resize_image(
                            stereo_frame.left, self.config.stereo_resolution
                        )
                    if stereo_frame.right is not None:
                        frame.stereo_right = self._resize_image(
                            stereo_frame.right, self.config.stereo_resolution
                        )
                    # Depth/disparity map if available
                    if hasattr(stereo_frame, "depth") and stereo_frame.depth is not None:
                        frame.stereo_depth = stereo_frame.depth

        except Exception as e:
            logger.warning(f"Stereo capture error: {e}")

    async def _capture_pi_camera(self, frame: MowerDataFrame) -> None:
        """Capture Pi Camera RGB image."""
        try:
            if hasattr(self._camera_service, "capture_frame"):
                pi_frame = await self._camera_service.capture_frame()
                if pi_frame and hasattr(pi_frame, "data") and pi_frame.data is not None:
                    frame.pi_camera_rgb = self._resize_image(
                        pi_frame.data, self.config.pi_camera_resolution
                    )
        except Exception as e:
            logger.warning(f"Pi camera capture error: {e}")

    def _resize_image(self, image: np.ndarray, target_size: tuple) -> np.ndarray:
        """Resize image if needed."""
        try:
            import cv2

            if image.shape[1] != target_size[0] or image.shape[0] != target_size[1]:
                return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        except ImportError:
            pass
        return image

    def _map_rtk_fix(self, gps_reading: Any) -> RTKFixType:
        """Map GPS reading to RTKFixType enum."""
        if hasattr(gps_reading, "rtk_status") and gps_reading.rtk_status:
            status = str(gps_reading.rtk_status).upper()
            if "FIXED" in status:
                return RTKFixType.FIXED
            elif "FLOAT" in status:
                return RTKFixType.FLOAT
            elif "DGPS" in status:
                return RTKFixType.DGPS

        # Fallback based on satellites
        if hasattr(gps_reading, "satellites") and gps_reading.satellites:
            if gps_reading.satellites >= 6:
                return RTKFixType.SINGLE

        return RTKFixType.NONE

    def _estimate_soc(self, voltage: float | None) -> float:
        """Estimate battery state of charge from voltage."""
        if voltage is None:
            return 0.0

        min_v, max_v = 11.5, 13.0
        if voltage <= min_v:
            return 0.0
        if voltage >= max_v:
            return 100.0

        return round((voltage - min_v) / (max_v - min_v) * 100.0, 1)

    def _calculate_total_distance(self) -> float:
        """Calculate total distance traveled from GPS points."""
        if len(self._session_frames) < 2:
            return 0.0

        try:
            from math import atan2, cos, radians, sin, sqrt

            total_distance = 0.0
            prev_lat, prev_lon = None, None

            for frame in self._session_frames:
                if frame.gps and frame.gps.latitude != 0.0 and frame.gps.longitude != 0.0:
                    if prev_lat is not None and prev_lon is not None:
                        # Haversine formula
                        R = 6371000  # Earth radius in meters
                        lat1, lat2 = radians(prev_lat), radians(frame.gps.latitude)
                        dlat = lat2 - lat1
                        dlon = radians(frame.gps.longitude - prev_lon)

                        a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
                        c = 2 * atan2(sqrt(a), sqrt(1 - a))
                        total_distance += R * c

                    prev_lat = frame.gps.latitude
                    prev_lon = frame.gps.longitude

            return round(total_distance, 2)

        except Exception as e:
            logger.warning(f"Distance calculation error: {e}")
            return 0.0

    async def _save_session(self) -> None:
        """Save session data to disk."""
        if not self._current_session or not self._session_frames:
            return

        try:
            if HAS_MSGPACK:
                # Save as MessagePack
                import msgpack

                data = {
                    "session": self._current_session.to_dict(),
                    "frames": [f.to_dict(include_images=True) for f in self._session_frames],
                }

                file_path = self._current_session.data_file
                with open(file_path, "wb") as f:
                    msgpack.pack(data, f, use_bin_type=True)

                logger.info(
                    f"Saved session to {file_path} ({file_path.stat().st_size / 1e6:.1f} MB)"
                )
            else:
                # Fallback to JSON (without images)
                import json

                data = {
                    "session": self._current_session.to_dict(),
                    "frames": [f.to_dict(include_images=False) for f in self._session_frames],
                }

                file_path = self.config.storage_dir / f"{self._current_session.session_id}.json"
                with open(file_path, "w") as f:
                    json.dump(data, f)

                logger.info(f"Saved session to {file_path} (JSON fallback, no images)")

        except Exception as e:
            logger.error(f"Failed to save session: {e}")

    def list_sessions(self) -> list[dict[str, Any]]:
        """List all recorded sessions."""
        sessions = []

        for file_path in self.config.storage_dir.glob("*.msgpack"):
            try:
                if HAS_MSGPACK:
                    import msgpack

                    with open(file_path, "rb") as f:
                        data = msgpack.unpack(f, raw=False)
                        sessions.append(data.get("session", {}))
            except Exception as e:
                logger.warning(f"Failed to read session {file_path}: {e}")

        for file_path in self.config.storage_dir.glob("*.json"):
            try:
                import json

                with open(file_path) as f:
                    data = json.load(f)
                    sessions.append(data.get("session", {}))
            except Exception as e:
                logger.warning(f"Failed to read session {file_path}: {e}")

        return sorted(sessions, key=lambda s: s.get("start_time", ""), reverse=True)

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Get a specific session by ID."""
        # Check MessagePack first
        msgpack_path = self.config.storage_dir / f"{session_id}.msgpack"
        if msgpack_path.exists() and HAS_MSGPACK:
            import msgpack

            with open(msgpack_path, "rb") as f:
                return msgpack.unpack(f, raw=False)

        # Check JSON fallback
        json_path = self.config.storage_dir / f"{session_id}.json"
        if json_path.exists():
            import json

            with open(json_path) as f:
                return json.load(f)

        return None

    async def delete_session(self, session_id: str) -> bool:
        """Delete a session by ID."""
        deleted = False

        for ext in [".msgpack", ".json"]:
            file_path = self.config.storage_dir / f"{session_id}{ext}"
            if file_path.exists():
                file_path.unlink()
                deleted = True
                logger.info(f"Deleted session: {session_id}")

        return deleted

    def add_frame_callback(self, callback: Callable[[MowerDataFrame], None]) -> None:
        """Add callback for real-time frame notifications."""
        self._frame_callbacks.append(callback)

    def remove_frame_callback(self, callback: Callable[[MowerDataFrame], None]) -> None:
        """Remove a frame callback."""
        if callback in self._frame_callbacks:
            self._frame_callbacks.remove(callback)

    @property
    def state(self) -> str:
        """Current recording state."""
        return self._state

    @property
    def current_session(self) -> RecordingSession | None:
        """Current recording session if active."""
        return self._current_session

    @property
    def frame_count(self) -> int:
        """Number of frames in current session."""
        return len(self._session_frames)

    async def health_check(self) -> dict[str, Any]:
        """Return health status for /health endpoint."""
        return {
            "service": "perimeter_recorder",
            "initialized": self.initialized,
            "state": self._state,
            "current_session": self._current_session.session_id if self._current_session else None,
            "current_session_name": self._current_session.name if self._current_session else None,
            "frame_count": len(self._session_frames),
            "total_frames_recorded": self._total_frames_recorded,
            "total_sessions": self._total_sessions,
            "target_fps": self.config.target_fps,
            "avg_capture_time_ms": round(self._avg_capture_time_ms, 2),
            "storage_dir": str(self.config.storage_dir),
            "msgpack_available": HAS_MSGPACK,
        }


# Singleton instance management
_recorder_instance: PerimeterRecordingService | None = None


def get_perimeter_recorder() -> PerimeterRecordingService:
    """Get or create the PerimeterRecordingService singleton."""
    global _recorder_instance
    if _recorder_instance is None:
        _recorder_instance = PerimeterRecordingService()
    return _recorder_instance


def set_perimeter_recorder(recorder: PerimeterRecordingService) -> None:
    """Set the PerimeterRecordingService singleton (for dependency injection)."""
    global _recorder_instance
    _recorder_instance = recorder


__all__ = [
    "PerimeterRecordingService",
    "RecordingConfig",
    "RecordingState",
    "get_perimeter_recorder",
    "set_perimeter_recorder",
]
