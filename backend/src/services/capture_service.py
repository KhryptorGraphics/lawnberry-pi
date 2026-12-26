"""W1 capture logger: one session dir, five JSONL streams, integrity gate.

On-disk contract (``capture_integrity.check_session``): ``manifest.json`` plus
``gps.jsonl`` / ``imu.jsonl`` / ``commands.jsonl`` / ``camera.jsonl``; every
record carries ``t_ns`` from ONE monotonic clock; per-stream max gaps
(gps 0.5 s, imu 0.05 s, commands 0.5 s, camera 0.2 s); cross-stream start/end
skew <= 1 s; ``rtk_fixed`` >= 95% of GPS rows.

Design:
- One asyncio task per polled stream. GPS/IMU rows are sample-and-hold on the
  sensor interfaces' cached ``last_reading``: the telemetry loop already drives
  the serial reads, and a second poller would interleave NMEA on the shared
  port. ``t_ns`` is stamped when the record is *formed*, so a held row is
  honest — "at this instant the logger observed this state".
- ``commands.jsonl`` rows come from the tractor ``on_change`` hook (change
  rows) plus a heartbeat of the held state (the gap budget applies while the
  vehicle is stationary too).
- ``state.jsonl`` (not part of the gate; sessions from before it have none) says
  what the software was doing: the mission, its state and the waypoint it drives
  to, the E-stop, the heading, the link to the other controller. Read from memory
  only, through accessors that command nothing. A read that fails is null, with the
  reason under ``why``. ``scripts/field_trial_results.py`` needs it. ``engine`` is the
  mark from the charging voltage: nothing reports that the blade really turns.
- ``camera.jsonl`` indexes JPEGs pulled from lawnberry-camera.service's IPC
  frame stream (the constitution reserves ``/dev/video0`` to that unit). ``t_ns`` is
  when a picture arrived, ``cap_ms`` when the camera service began to take it, on the
  same clock in ms. The service does not know the exposure time.
- Buffered writers flush every ``flush_every`` rows and on stop: bounded loss
  (<= flush_every rows) on a Pi crash, which the gap gate then catches — that
  is the point of the gate.
- ``stop_session`` runs ``check_session`` immediately, in a thread (it parses every
  row, and the safety checks share this event loop); a failing session is renamed
  to ``<name>.rejected`` (never deleted).

Sessions live on the Pi's own disk (``LAWNBERRY_DATA_DIR/captures``); finished
sessions are rsync-ed to the workshop data root afterwards — an offload step,
never a live dependency.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import inspect
import json
import logging
import os
import platform
import re
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Future
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..core.off_loop import Lane
from ..core.simulation import is_simulation_mode
from ..core.site import site
from .capture_integrity import IntegrityReport, check_session

logger = logging.getLogger(__name__)

_DISK = Lane("capture")

DEFAULT_GPS_INTERVAL_S = 0.1
DEFAULT_IMU_INTERVAL_S = 0.02
DEFAULT_COMMAND_INTERVAL_S = 0.2
DEFAULT_STATE_INTERVAL_S = 0.1
DEFAULT_FLUSH_EVERY = 100
_FLUSH_CHARS = 8192

# One part of a ``state.jsonl`` row: its keys, and what reads their values from memory.
StateRead = tuple[tuple[str, ...], Callable[[], tuple[Any, ...]]]

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class CaptureError(RuntimeError):
    """Session could not be started (bad name, already active, dir exists)."""


def _fix_of(reading: Any) -> str:
    """Map a GpsReading to the integrity contract's ``fix`` vocabulary."""
    status = (getattr(reading, "rtk_status", None) or "").upper()
    if "FIXED" in status:
        return "rtk_fixed"
    if "FLOAT" in status:
        return "rtk_float"
    if "DGPS" in status:
        return "dgps_fix"
    if (getattr(reading, "satellites", None) or 0) >= 6:
        return "gps_fix"
    return "no_fix"


class _JsonlWriter:
    """Append-only buffered JSONL writer with a per-stream monotonic clamp.

    ``check_session`` requires strictly increasing ``t_ns``; two records formed
    inside one clock tick are clamped to last+1 rather than rejected.

    ``write`` touches no file: rows come from the event loop, some of them from inside a lever
    command. The lane appends every ``flush_every`` rows or 8 KB, which is what a kill can lose;
    an append that failed is raised by the next ``write`` or by ``close``. Opened and closed in
    the lane.
    """

    def __init__(self, path: Path, flush_every: int):
        self._fh = path.open("w", encoding="utf-8")
        self._flush_every = flush_every
        self._rows: list[str] = []
        self._chars = 0
        self._failed: OSError | None = None
        self._last_t = -1
        self.records = 0

    def write(self, rec: dict[str, Any], t_ns: int) -> None:
        if self._failed is not None:
            raise self._failed
        if t_ns <= self._last_t:
            t_ns = self._last_t + 1
        self._last_t = t_ns
        rec["t_ns"] = t_ns
        row = json.dumps(rec, separators=(",", ":"), default=str) + "\n"
        self._rows.append(row)
        self._chars += len(row)
        self.records += 1
        if len(self._rows) >= self._flush_every or self._chars >= _FLUSH_CHARS:
            rows, self._rows, self._chars = self._rows, [], 0
            _DISK.submit(self._append, rows)

    def _append(self, rows: list[str]) -> None:
        try:
            self._fh.writelines(rows)
            self._fh.flush()
        except OSError as exc:
            self._failed = self._failed or exc

    def close(self) -> None:
        self._append(self._rows)
        self._rows = []
        self._fh.close()
        if self._failed is not None:
            raise self._failed


class CaptureService:
    """Records one teleop session at a time into the capture-integrity format.

    Providers (``sensor_provider``/``tractor_provider``) default to the live
    backend singletons and are resolved at ``start_session`` time, so
    constructing the service never touches hardware (SIM-safe). Tests pass
    fakes plus an injected ``clock``/``frame_source``.
    """

    def __init__(
        self,
        data_dir: Path | str | None = None,
        *,
        sensor_provider: Callable[[], Any] | None = None,
        tractor_provider: Callable[[], Any] | None = None,
        frame_source: Callable[[], AsyncIterator[dict[str, Any]]] | None = None,
        state_reads: Callable[[], tuple[StateRead, ...]] | None = None,
        clock: Callable[[], int] = time.monotonic_ns,
        gps_interval: float = DEFAULT_GPS_INTERVAL_S,
        imu_interval: float = DEFAULT_IMU_INTERVAL_S,
        command_interval: float = DEFAULT_COMMAND_INTERVAL_S,
        state_interval: float = DEFAULT_STATE_INTERVAL_S,
        flush_every: int = DEFAULT_FLUSH_EVERY,
    ):
        base = data_dir or os.getenv("LAWNBERRY_DATA_DIR") or "data"
        self.data_dir = Path(base) / "captures"
        self._sensor_provider = sensor_provider
        self._tractor_provider = tractor_provider
        self._frame_source = frame_source
        self._state_source = state_reads  # called once per session
        self._state_reads: tuple[StateRead, ...] = ()
        self._clock = clock
        self._gps_interval = gps_interval
        self._imu_interval = imu_interval
        self._command_interval = command_interval
        self._state_interval = state_interval
        self._flush_every = flush_every

        self._dir: Path | None = None
        self._name: str | None = None
        self._writers: dict[str, _JsonlWriter] = {}
        self._tasks: list[asyncio.Task] = []
        self._prev_on_change: Callable[..., None] | None = None
        self._tractor: Any = None
        self._cmd_state: dict[str, Any] = {}
        self._frame_seq = 0
        self._camera_error: str | None = None
        self._started_mono: int | None = None
        self._started_utc: datetime | None = None
        self._starting = False
        self._stopping = False
        self._last_report: IntegrityReport | None = None

    # ----------------------------- lifecycle -----------------------------

    @staticmethod
    async def _resolve(provider: Callable[[], Any] | None) -> Any:
        if provider is None:
            return None
        result = provider()
        return await result if inspect.isawaitable(result) else result

    async def start_session(self, name: str) -> Path:
        if self._dir is not None:
            raise CaptureError(f"session already active: {self._name}")
        if not _NAME_RE.match(name):
            raise CaptureError(f"invalid session name {name!r} (want {_NAME_RE.pattern})")
        session_dir = self.data_dir / name
        if session_dir.exists():
            raise CaptureError(f"session dir already exists: {session_dir}")

        sensor = await self._resolve(self._sensor_provider)
        tractor = await self._resolve(self._tractor_provider)
        frames = self._frame_source or self._default_frame_source

        self._dir = session_dir
        self._name = name
        self._tractor = tractor
        self._camera_error = None
        self._frame_seq = 0
        self._cmd_state = {
            "left": 0.0,
            "right": 0.0,
            "throttle": 0.0,
            "blade": False,
            "source": "operator",
        }
        self._state_reads = self._state_source() if self._state_source else ()
        streams = ("gps", "imu", "commands", "camera", *(("state",) if self._state_reads else ()))
        self._starting = True  # the folder is claimed above; until it stands nothing may stop it
        try:
            self._writers = await _DISK.run(self._open, session_dir, streams)
            self._started_mono = self._clock()
            self._started_utc = datetime.now(UTC)
            await _DISK.run(self._write_manifest, running=True, sensor=sensor, tractor=tractor)
        except BaseException:
            self._dir, self._writers = None, {}
            raise
        finally:
            self._starting = False

        if tractor is not None:
            self._prev_on_change = getattr(tractor, "on_change", None)
            tractor.on_change = self._on_tractor_change

        self._tasks = [
            asyncio.create_task(
                self._poll_loop("gps", sensor, self._gps_interval, self._gps_record)
            ),
            asyncio.create_task(
                self._poll_loop("imu", sensor, self._imu_interval, self._imu_record)
            ),
            asyncio.create_task(self._command_loop()),
            asyncio.create_task(self._camera_loop(frames)),
        ]
        if self._state_reads:
            self._tasks.append(
                asyncio.create_task(
                    self._poll_loop("state", None, self._state_interval, self._state_record)
                )
            )
        logger.info("capture session started: %s", session_dir)
        return session_dir

    def _open(self, session_dir: Path, streams: tuple[str, ...]) -> dict[str, _JsonlWriter]:
        (session_dir / "frames").mkdir(parents=True, exist_ok=False)
        return {s: _JsonlWriter(session_dir / f"{s}.jsonl", self._flush_every) for s in streams}

    async def stop_session(self) -> IntegrityReport:
        if self._dir is None:
            raise CaptureError("no active session")
        if self._starting:
            raise CaptureError("the session is being started")
        if self._stopping:
            raise CaptureError("the session is being stopped and checked")
        self._stopping = True
        try:
            return await self._stop(self._dir, str(self._name))
        finally:
            self._stopping = False

    async def _stop(self, session_dir: Path, name: str) -> IntegrityReport:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        if self._tractor is not None:
            self._tractor.on_change = self._prev_on_change
            self._prev_on_change = None
        counts = {s: w.records for s, w in self._writers.items()}
        for w in self._writers.values():
            await _DISK.run(w.close)
        self._writers = {}

        report = await _DISK.run(check_session, session_dir)
        await _DISK.run(self._write_manifest, running=False, report=report, counts=counts)
        self._last_report = report
        self._dir = None
        self._name = None
        self._tractor = None
        self._started_mono = None
        self._started_utc = None

        if not report.ok:
            rejected = session_dir.with_name(f"{name}.rejected")
            if rejected.exists():
                rejected = session_dir.with_name(
                    f"{name}.rejected.{datetime.now(UTC):%Y%m%dT%H%M%S}"
                )
            await _DISK.run(session_dir.rename, rejected)
            logger.warning(
                "capture session %s REJECTED (%s) -> %s",
                name,
                "; ".join(report.problems),
                rejected.name,
            )
        else:
            logger.info("capture session %s ok: %s", name, counts)
        return report

    def status(self) -> dict[str, Any]:
        return {
            "active": self._dir is not None,
            "session": self._name,
            "dir": str(self._dir) if self._dir else None,
            "records": {s: w.records for s, w in self._writers.items()},
            "camera_error": self._camera_error,
            "last_report": (
                {
                    "ok": self._last_report.ok,
                    "problems": self._last_report.problems,
                    "stats": self._last_report.stats,
                }
                if self._last_report
                else None
            ),
        }

    # ------------------------------ streams ------------------------------

    def _on_tractor_change(self, kind: str, values: dict[str, Any], source: str) -> None:
        """TractorControlService.on_change hook: change row + held-state update."""
        for key in ("left", "right", "throttle", "blade"):
            if key in values:
                self._cmd_state[key] = values[key]
        self._cmd_state["source"] = source
        if self._dir is not None and "commands" in self._writers:
            self._writers["commands"].write(
                {**self._cmd_state, "kind": "change", "change": kind}, self._clock()
            )

    async def _poll_loop(
        self, stream: str, sensor: Any, interval: float, form: Callable[[Any], dict[str, Any]]
    ) -> None:
        while True:
            t = self._clock()
            try:
                self._writers[stream].write(form(sensor), t)
            except KeyError:  # stopped between iterations
                return
            await asyncio.sleep(interval)

    @staticmethod
    def _gps_record(sensor: Any) -> dict[str, Any]:
        r = getattr(getattr(sensor, "gps", None), "last_reading", None)
        if r is None:
            return {
                "lat": None,
                "lon": None,
                "alt": None,
                "sats": None,
                "hdop": None,
                "speed": None,
                "fix": "no_fix",
                "fix_utc": None,
                "corr_age_s": None,
            }
        read_at = getattr(r, "timestamp", None)
        return {
            "lat": r.latitude,
            "lon": r.longitude,
            "alt": r.altitude,
            "acc": r.accuracy,
            "sats": r.satellites,
            "hdop": r.hdop,
            "speed": getattr(r, "speed", None),
            "fix": _fix_of(r),
            # The reading's own time: the row repeats it until the next one arrives.
            "fix_utc": read_at.isoformat() if read_at else None,
            "corr_age_s": getattr(r, "correction_age_s", None),
        }

    @staticmethod
    def _imu_record(sensor: Any) -> dict[str, Any]:
        r = getattr(getattr(sensor, "imu", None), "last_reading", None)
        if r is None:
            return {"roll": None, "pitch": None, "yaw": None, "cal": "unknown"}
        return {
            "roll": r.roll,
            "pitch": r.pitch,
            "yaw": r.yaw,
            "ax": r.accel_x,
            "ay": r.accel_y,
            "az": r.accel_z,
            "gx": r.gyro_x,
            "gy": r.gyro_y,
            "gz": r.gyro_z,
            "cal": r.calibration_status or "unknown",
        }

    def _state_record(self, _sensor: Any) -> dict[str, Any]:
        row: dict[str, Any] = {}
        why: dict[str, str] = {}
        for keys, read in self._state_reads:
            try:
                row.update(zip(keys, read(), strict=True))
            except Exception as exc:  # recording must never break; the row says what is missing
                row.update(dict.fromkeys(keys))
                why[keys[0]] = f"{type(exc).__name__}: {exc}"
        return {**row, "why": why} if why else row

    async def _command_loop(self) -> None:
        """Heartbeat of the held command state (change rows come from the hook)."""
        while True:
            t = self._clock()
            try:
                self._writers["commands"].write({**self._cmd_state, "kind": "hold"}, t)
            except KeyError:
                return
            await asyncio.sleep(self._command_interval)

    def _default_frame_source(self) -> AsyncIterator[dict[str, Any]]:
        from .camera_ipc_client import frame_stream

        return frame_stream()

    async def _camera_loop(self, frames: Callable[[], AsyncIterator[dict[str, Any]]]) -> None:
        assert self._dir is not None
        frames_dir = self._dir / "frames"
        writing: Future[int] | None = None
        try:
            async for frame in frames():
                t = self._clock()
                b64 = frame.get("data")
                if not b64:
                    continue
                try:
                    raw = base64.b64decode(b64, validate=True)
                except (binascii.Error, ValueError):
                    continue
                if writing is not None:  # one picture waits at most, however slow the disk
                    await asyncio.shield(asyncio.wrap_future(writing))
                seq = self._frame_seq
                self._frame_seq += 1
                # Before its row, and not awaited in between: a stop leaves no picture unnamed.
                writing = _DISK.submit((frames_dir / f"{seq:06d}.jpg").write_bytes, raw)
                meta = frame.get("metadata") or {}
                self._writers["camera"].write(
                    {
                        "path": f"frames/{seq:06d}.jpg",
                        "seq": meta.get("sequence_number"),
                        "w": meta.get("width"),
                        "h": meta.get("height"),
                        "cap_ms": meta.get("captured_mono_ms"),
                        "bytes": len(raw),
                    },
                    t,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._camera_error = f"{type(exc).__name__}: {exc}"
            logger.error("capture camera stream died: %s", self._camera_error)

    # ------------------------------ manifest ------------------------------

    def _write_manifest(
        self,
        *,
        running: bool,
        report: IntegrityReport | None = None,
        sensor: Any = None,
        tractor: Any = None,
        counts: dict[str, int] | None = None,
    ) -> None:
        assert self._dir is not None
        manifest: dict[str, Any] = {
            "schema": "capture-v1",
            "session": self._name,
            "started_utc": self._started_utc.isoformat() if self._started_utc else None,
            "ended_utc": None if running else datetime.now(UTC).isoformat(),
            "running": running,
            "simulated": is_simulation_mode(),
            "host": platform.node(),
            "mower": site().mower_name,  # tells two mowers' data apart when it is joined
            "clock": "monotonic_ns",
            "clock_epoch_offset_ns": time.time_ns() - self._clock(),
            "intervals_s": {
                "gps": self._gps_interval,
                "imu": self._imu_interval,
                "commands": self._command_interval,
                "camera": None,  # every IPC frame, no polling interval
                "state": self._state_interval if self._state_reads else None,
            },
            "sampling": "gps/imu rows are sample-and-hold of the telemetry loop's "
            "last_reading, stamped at record formation",
            "sources": {
                "gps": type(getattr(sensor, "gps", None)).__name__ if sensor else None,
                "camera": "injected" if self._frame_source else "lawnberry-camera IPC",
                "commands": ("TractorControlService.on_change + heartbeat" if tractor else None),
            },
            "records": counts
            if counts is not None
            else {s: w.records for s, w in self._writers.items()},
            "camera_error": self._camera_error,
        }
        if self._started_mono is not None:
            manifest["duration_s"] = round((self._clock() - self._started_mono) / 1e9, 3)
        if report is not None:
            manifest["integrity"] = {
                "ok": report.ok,
                "problems": report.problems,
                "stats": report.stats,
            }
        tmp = self._dir / "manifest.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        tmp.replace(self._dir / "manifest.json")


def live_state_reads() -> tuple[StateRead, ...]:
    """What the backend is doing now, for one session: see ``state.jsonl`` above."""
    from ..safety.estop_handler import estop_active, latch_reason
    from .controller_link_service import get_controller_link_service
    from .mission_service import current_mission_service
    from .tractor_service import get_tractor_service

    seen: dict[str, Any] = {"mission": None}

    def mission() -> tuple[Any, ...]:
        """The mission that drives, or drove last; its path once, the first time it drives."""
        service = current_mission_service()
        if service is None:  # nobody has asked for a mission since the start
            return None, None, None, None, None, None
        driver, plan, waypoint = service.driver(), None, None
        if driver in service.missions:
            waypoint = service.nav_service.navigation_state.current_waypoint_index
            if driver != seen["mission"]:
                seen["mission"] = driver
                plan = [[w.lat, w.lon, w.blade_on] for w in service.missions[driver].waypoints]
        status = service.mission_statuses.get(seen["mission"])
        if status is None:
            return driver, seen["mission"], None, None, waypoint, plan
        reason = status.pause_reason or status.failure_reason
        return driver, status.mission_id, status.status, reason, waypoint, plan

    def heading() -> tuple[Any, ...]:
        service = current_mission_service()
        if service is None:
            raise LookupError("no mission service yet")
        report = service.nav_service.heading_report()
        return report["heading"], report["heading_source"]

    return (
        (("driver", "mission", "status", "reason", "waypoint", "plan"), mission),
        (("estop", "estop_reason"), lambda: (estop_active(), latch_reason())),
        (("engine",), lambda: (get_tractor_service().state.engine.value,)),
        (("heading", "heading_source"), heading),
        (("link", "link_age_ms"), lambda: get_controller_link_service().peer_view()),
    )


_capture_service: CaptureService | None = None


def get_capture_service() -> CaptureService:
    """Live singleton wired to the backend's sensor/tractor/camera seams."""
    global _capture_service
    if _capture_service is None:
        from .tractor_service import get_tractor_service
        from .websocket_hub import websocket_hub

        async def _sensors() -> Any:
            # The telemetry loop creates the manager on first poll; a capture
            # started before that creates it here instead of failing.
            if websocket_hub._sensor_manager is None:
                await websocket_hub._ensure_sensor_manager()
            return websocket_hub._sensor_manager

        _capture_service = CaptureService(
            sensor_provider=_sensors,
            tractor_provider=get_tractor_service,
            state_reads=live_state_reads,
        )
    return _capture_service


__all__ = ["CaptureError", "CaptureService", "get_capture_service", "live_state_reads"]
