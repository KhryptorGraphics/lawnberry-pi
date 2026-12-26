"""Perimeter Recording Service for AI Training Data Collection (BEAD-103).

Records multi-modal sensor data during manual operation to create training
datasets for autonomous mowing AI. Captures synchronized data from:
- Stereo camera (left/right images)
- Pi Camera RGB
- GPS/RTK position
- IMU orientation
- The front ToF pair (obstacle ranges; also the three range slots of the dataset)
- Power system state

What a recording reads is in ``recording_sources.py``, its file in ``recording_files.py``. The same
object builds the frames of the AI drive loop (``capture_frame``), from the sensors given to its
constructor and from nothing else: pressing "record" must not give that loop sensors to drive by.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..core.off_loop import Lane, bulk, store
from ..core.site import site
from ..core.tasks import end_task
from ..models.mower_data_frame import (
    HAS_MSGPACK,
    GPSData,
    MowerDataFrame,
    MowerState,
    RecordingSession,
    ToFData,
    UltrasonicData,
)
from ..nav.geoutils import haversine_m
from . import recording_files
from .recording_files import SessionFile
from .recording_sources import (
    RecordingSources,
    imu_block,
    power_block,
    resized,
    rtk_fix,
    valid_tof_mm,
)

logger = logging.getLogger(__name__)

#: The disk work of a recording in progress, so that it keeps no page waiting.
_SAVES = Lane("recording-save")
#: Without MessagePack a recording is JSON, and there the pictures have no place.
PICTURES_KEPT = HAS_MSGPACK
#: A recording leaves this much for the database, the E-stop latch and the logs.
MIN_FREE_BYTES = 1 << 30


def _free_bytes(folder: Path) -> int:
    return shutil.disk_usage(folder).free


def _storage_dir() -> Path:
    return Path(os.getenv("LAWNBERRY_DATA_DIR") or "data") / "recordings"


class RecordingState:
    """Recording session states."""

    IDLE = "idle"
    STARTING = "starting"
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
    storage_dir: Path = field(default_factory=_storage_dir)
    max_session_frames: int = 36000  # 1 hour at 10fps


class _DiskLow(RuntimeError):
    """The disk has to be left to the rest of the backend."""


class _Running:
    """The recording in progress. All but ``session`` and ``sources`` belongs to the save lane."""

    def __init__(self, session: RecordingSession, sources: RecordingSources) -> None:
        self.session, self.sources = session, sources
        folder = session.data_file.parent
        folder.mkdir(parents=True, exist_ok=True)
        self._check_disk(folder)
        self.file = SessionFile(folder, session)
        self._gaps: Counter[str] = Counter()
        self._reasons: dict[str, str] = {}
        self._last_position: tuple[float, float] | None = None
        self._distance_m = 0.0

    @staticmethod
    def _check_disk(folder: Path) -> None:
        free = _free_bytes(folder)
        if free < MIN_FREE_BYTES:
            raise _DiskLow(
                f"the disk has only {free / 1e9:.1f} GB free, and {MIN_FREE_BYTES / 1e9:.1f} GB "
                "stay with the backend"
            )

    def add(self, frame: MowerDataFrame, missing: dict[str, str]) -> None:
        self._check_disk(self.file.path.parent)
        self.file.add(frame)
        self._gaps.update(missing.keys())
        self._reasons.update(missing)
        if frame.gps.latitude is not None:
            here = (frame.gps.latitude, frame.gps.longitude)
            if self._last_position is not None:
                self._distance_m += haversine_m(*self._last_position, *here)
            self._last_position = here

    def finish(self) -> None:
        frames = self.file.frames
        if not frames:
            self.file.discard()
            self.session.data_file = None
            return
        self.session.frame_count = frames
        self.session.total_distance_m = round(self._distance_m, 2)
        self.session.missing = [
            f"{name}: missing in {'all' if gaps == frames else f'{gaps} of'} {frames} frames "
            f"({self._reasons[name]})"
            for name, gaps in self._gaps.items()
        ]
        try:
            self.file.finish(self.session)
        except BaseException:
            self.file.discard()
            raise
        logger.info(
            f"Saved session to {self.file.path} ({self.file.path.stat().st_size / 1e6:.1f} MB)"
        )


class PerimeterRecordingService:
    """Service for recording training data during manual mowing operations."""

    def __init__(
        self,
        sensor_manager: Any = None,
        config: RecordingConfig | None = None,
    ):
        """``sensor_manager`` feeds ``capture_frame``; a recording finds the live one itself."""
        self._sensor_manager = sensor_manager
        self.config = config or RecordingConfig()

        # Session state
        self._state = RecordingState.IDLE
        self._running: _Running | None = None
        self._ended_because: str | None = None

        # Recording task
        self._recording_task: asyncio.Task | None = None
        self._capture_interval = 1.0 / self.config.target_fps

        # Statistics
        self._total_frames_recorded = 0
        self._total_sessions = 0
        self._avg_capture_time_ms = 0.0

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
            RecordingSession metadata; ``missing`` says which sources give nothing now.

        Raises:
            RuntimeError: If already recording, or the disk is almost full.
        """
        if self._state == RecordingState.STOPPING:
            raise RuntimeError("The last recording is still being saved")
        if self._state != RecordingState.IDLE:
            raise RuntimeError("Already recording - stop current session first")

        self._state = RecordingState.STARTING
        try:
            session_id = str(uuid.uuid4())
            suffix = ".msgpack" if HAS_MSGPACK else ".json"
            session = RecordingSession(
                session_id=session_id,
                name=name,
                session_type=session_type,
                notes=notes,
                data_file=self.config.storage_dir / f"{session_id}{suffix}",
            )
            sources = await self._live_sources()
            missing = await sources.fill(MowerDataFrame())
            session.missing = [f"{what}: {why}" for what, why in missing.items()]
            session.start_time = datetime.now(UTC)
            self._running = await _SAVES.run(_Running, session, sources)
        except BaseException:
            self._state = RecordingState.IDLE
            raise

        self._ended_because = None
        self._state = RecordingState.RECORDING
        self._recording_task = asyncio.create_task(self._recording_loop(self._running))
        self._total_sessions += 1
        logger.info(f"Started recording session: {name} ({session_id})")
        return session

    async def _live_sources(self) -> RecordingSources:
        """The backend's one sensor manager and the camera service."""
        from .websocket_hub import websocket_hub

        manager, why = None, ""
        try:
            manager = await websocket_hub._ensure_sensor_manager()
        except Exception as exc:
            why = f"the sensor manager did not start ({exc})"
        config = self.config
        return RecordingSources(
            manager,
            no_manager=why,
            pictures=PICTURES_KEPT,
            stereo_size=config.stereo_resolution if config.capture_stereo else None,
            pi_size=config.pi_camera_resolution if config.capture_pi_camera else None,
        )

    async def stop_recording(self) -> RecordingSession:
        """Stop the current recording session and give its file its name.

        Returns:
            Final RecordingSession with frame count, file path and what was missing.

        Raises:
            RuntimeError: If not currently recording.
            OSError: If the disk refused the file; the recording is lost then.
        """
        if self._state not in (RecordingState.RECORDING, RecordingState.PAUSED):
            ended = f"; the last recording ended by itself: {self._ended_because}"
            raise RuntimeError(f"Not currently recording{ended if self._ended_because else ''}")
        running, self._running = self._running, None
        task, self._recording_task = self._recording_task, None
        self._state = RecordingState.STOPPING
        try:
            await end_task(task, "Recording loop")  # the loop itself calls this when it must end
            session = running.session
            session.end_time = datetime.now(UTC)
            session.ended_because = self._ended_because
            await _SAVES.run(running.finish)
        finally:
            self._state = RecordingState.IDLE
        logger.info(f"Stopped recording: {session.name}, {session.frame_count} frames")
        await self._queue_upload(session)
        return session

    async def _queue_upload(self, session: RecordingSession) -> None:
        """Best effort: hand the file to the Thor uploader when THOR_UPLOAD_ENABLED is 1."""
        if os.getenv("THOR_UPLOAD_ENABLED", "0") != "1" or session.data_file is None:
            return
        if session.data_file.suffix != ".msgpack":
            logger.warning(
                "Not uploaded: the %s reads MessagePack only, not %s",
                site().gpu_host_name,
                session.data_file,
            )
            return
        try:
            from .thor_uploader import get_thor_uploader

            uploader = get_thor_uploader()
            await uploader.initialize()
            await uploader.start_processing()
            await uploader.queue_upload(str(session.data_file), session.session_id)
            gpu = site().gpu_host_name
            logger.info("Queued session %s for %s upload", session.session_id, gpu)
        except Exception as exc:
            gpu = site().gpu_host_name
            logger.warning("Failed to queue %s upload for %s: %s", gpu, session.session_id, exc)

    async def shutdown(self) -> None:
        """Save a recording that is still running when the backend ends."""
        if self._state in (RecordingState.RECORDING, RecordingState.PAUSED):
            self._ended_because = "the backend was stopped"
            await self.stop_recording()

    async def pause_recording(self) -> None:
        """Pause the current recording session."""
        if self._state != RecordingState.RECORDING:
            raise RuntimeError("Not currently recording")

        self._state = RecordingState.PAUSED
        logger.info("Paused recording: %s", self._running.session.name)

    async def resume_recording(self) -> None:
        """Resume a paused recording session."""
        if self._state != RecordingState.PAUSED:
            raise RuntimeError("Recording is not paused")

        self._state = RecordingState.RECORDING
        logger.info("Resumed recording: %s", self._running.session.name)

    async def _recording_loop(self, running: _Running) -> None:
        """Capture frames at the target rate, or as fast as the disk takes them."""
        while True:
            loop_start = time.perf_counter()
            if self._state == RecordingState.RECORDING:
                because = await self._record_one(running)
                if because:
                    logger.warning("Recording ends by itself: %s", because)
                    self._ended_because = because
                    try:
                        await self.stop_recording()
                    except Exception as exc:
                        self._ended_because = f"{because}; it could not be saved ({exc})"
                        logger.error("The recording could not be saved: %s", exc)
                    return
                capture_ms = (time.perf_counter() - loop_start) * 1000
                self._avg_capture_time_ms = self._avg_capture_time_ms * 0.9 + capture_ms * 0.1
            elapsed = time.perf_counter() - loop_start
            await asyncio.sleep(max(0.0, self._capture_interval - elapsed))

    async def _record_one(self, running: _Running) -> str | None:
        """Record one frame; returns why the recording has to end, if it has."""
        frame = MowerDataFrame(
            session_id=running.session.session_id,
            mower_state=MowerState.PERIMETER_RECORDING,
            recording_name=running.session.name,
        )
        try:
            missing = await running.sources.fill(frame)
            await _SAVES.run(running.add, frame, missing)
        except _DiskLow as exc:
            return str(exc)
        except Exception as exc:
            return f"a frame could not be written ({exc})"
        self._total_frames_recorded += 1
        if running.file.frames >= self.config.max_session_frames:
            return f"it reached its limit of {self.config.max_session_frames} frames"
        return None

    # ---- one frame for the AI drive loop -----------------------------------------------------

    async def capture_frame(self) -> MowerDataFrame | None:
        """Capture one multi-modal frame on demand, without an active recording.

        For the autonomous AI inference loop. A value a sensor did not give
        stays None: the AI loop does not infer on a made-up one (missing_model_input).
        """
        frame = MowerDataFrame(session_id="", mower_state=MowerState.PERIMETER_RECORDING)
        frame.imu = imu_block(None)  # nothing read yet: unknown, not zero
        if self._sensor_manager is not None:
            await asyncio.gather(self._capture_sensor_data(frame), self._capture_stereo(frame))
        # The dataset's three range slots carry the ToF pair (500 cm where there is no reading).
        frame.ultrasonic = UltrasonicData.from_tof(frame.tof)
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
                    rtk_fix_type=rtk_fix(gps),
                    hdop=gps.hdop or 99.0,
                    num_satellites=gps.satellites or 0,
                    speed_mps=getattr(gps, "speed", 0.0) or 0.0,
                    heading=getattr(gps, "heading", 0.0) or 0.0,
                )

            # No IMU reading is no IMU values (None), never a level, north-facing zero.
            frame.imu = imu_block(sensor_data.imu)

            # ToF: a distance only where the sensor called it valid
            frame.tof = ToFData(
                left_mm=valid_tof_mm(sensor_data.tof_left),
                right_mm=valid_tof_mm(sensor_data.tof_right),
            )

            if sensor_data.power:
                frame.power = power_block(sensor_data.power)

        except Exception as e:
            logger.warning(f"Sensor data capture error: {e}")

    async def _capture_stereo(self, frame: MowerDataFrame) -> None:
        """Store the newest stereo pair, fetched from the camera service (its only owner)."""
        try:
            stereo = getattr(self._sensor_manager, "stereo_camera", None)
            pair = await stereo.capture_frames() if stereo is not None else None
            if pair is not None:
                frame.stereo_left = resized(pair["left"], self.config.stereo_resolution)
                frame.stereo_right = resized(pair["right"], self.config.stereo_resolution)
        except Exception as e:
            logger.warning(f"Stereo capture error: {e}")

    # ---- finished recordings -------------------------------------------------------------------

    def list_sessions(self) -> list[dict[str, Any]]:
        """List all recorded sessions. Reads files: from the event loop, through ``bulk``."""
        return recording_files.list_sessions(self.config.storage_dir)

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        """One session's block and its number of frames; None when there is none."""
        return await self._read(session_id, recording_files.counted)

    async def get_session_json(self, session_id: str) -> bytes | None:
        """The whole recording as one JSON document; None when there is none."""
        return await self._read(session_id, recording_files.as_json)

    async def _read(self, session_id: str, use: Any) -> Any:
        folder = self.config.storage_dir
        return await bulk.run(recording_files.read_session, folder, session_id, use)

    async def delete_session(self, session_id: str) -> bool:
        """Delete a session by ID."""
        return await bulk.run(self._delete_files, session_id)

    def _delete_files(self, session_id: str) -> bool:
        deleted = False

        for ext in [".msgpack", ".json"]:
            file_path = self.config.storage_dir / f"{session_id}{ext}"
            if file_path.exists():
                file_path.unlink()
                deleted = True
                logger.info(f"Deleted session: {session_id}")

        return deleted

    @property
    def state(self) -> str:
        """Current recording state."""
        return self._state

    @property
    def current_session(self) -> RecordingSession | None:
        """Current recording session if active."""
        return self._running.session if self._running else None

    @property
    def frame_count(self) -> int:
        """Number of frames in current session."""
        return self._running.file.frames if self._running else 0

    def _can_save(self) -> bool:
        folder = self.config.storage_dir
        while not folder.exists() and folder != folder.parent:
            folder = folder.parent
        return os.access(folder, os.W_OK)

    async def health_check(self) -> dict[str, Any]:
        """Return health status for /health endpoint."""
        session = self.current_session
        return {
            "service": "perimeter_recorder",
            "initialized": await store.run(self._can_save),
            "state": self._state,
            "current_session": session.session_id if session else None,
            "current_session_name": session.name if session else None,
            "ended_because": self._ended_because,
            "frame_count": self.frame_count,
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
