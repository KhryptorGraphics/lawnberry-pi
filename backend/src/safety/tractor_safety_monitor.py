"""Tractor safety monitor (Constitution Principle VI follow-up).

Two gaps the tractor platform inherited from the mower platform's safety
system but never had wired to it: IMU tilt-cutoff (<200ms, blade/PTO) and a
software watchdog heartbeat. Both close here in one small periodic task
rather than inside ``TractorControlService`` itself, so actuation stays a
pure actuation/interlock concern and sensor fusion stays out of it.

Polls at 50ms (20Hz) -- 4x margin under the 200ms constitutional tilt-cutoff
deadline, since that deadline is threshold-breach-to-blade-stop, not
threshold-breach-to-next-poll.

SIM-safe: the default IMU reader lazily reaches into the sensor manager the
same way the rest of the backend does (``websocket_hub._ensure_sensor_manager``)
and simply returns ``None`` on any failure, in which case tilt is not
evaluated that tick -- this task must never raise into its own loop.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from ..core.simulation import is_simulation_mode
from ..models.tractor_control import TiltSource, TiltStatus
from .safety_triggers import SafetyTriggerManager, get_safety_trigger_manager
from .watchdog import Watchdog

if TYPE_CHECKING:
    from ..services.tractor_service import TractorControlService

logger = logging.getLogger(__name__)

TILT_NOT_READING = "tilt sensor not reading — tilt protection inactive"

ImuReader = Callable[[], Awaitable[tuple[float, float] | None]]


async def _default_imu_reader() -> tuple[float, float] | None:
    try:
        # The hub INSTANCE (the module of the same name has no sensor manager):
        # the same IMU the telemetry reports.
        from ..services.websocket_hub import websocket_hub

        sm = await websocket_hub._ensure_sensor_manager()
        reading = await sm.imu.read_imu()
        if reading is None or reading.roll is None or reading.pitch is None:
            return None
        return float(reading.roll), float(reading.pitch)
    except Exception:
        logger.debug("Tilt: the IMU could not be read", exc_info=True)
        return None


def unmonitored_tilt(limit_deg: float | None) -> TiltStatus:
    """Tilt while no monitor is running (platform disabled): it never protects.

    In SIM the roll/pitch that telemetry reports are shown, marked simulated,
    so the two read-outs agree; off SIM it is unavailable.
    """
    status = TiltStatus(limit_deg=limit_deg, detail=TILT_NOT_READING)
    if not is_simulation_mode():
        return status
    try:
        from ..services.websocket_hub import websocket_hub

        reading = websocket_hub._sensor_manager.imu.last_reading
        roll, pitch = float(reading.roll), float(reading.pitch)
    except Exception:  # no sensor manager yet, or no reading
        return status
    return status.model_copy(
        update={
            "source": TiltSource.SIMULATED,
            "roll_deg": roll,
            "pitch_deg": pitch,
            "detail": "simulated reading; the tilt monitor is not running — "
            "tilt protection inactive",
        }
    )


class TractorSafetyMonitor:
    """Periodic tilt-cutoff + watchdog-heartbeat task for the tractor platform."""

    def __init__(
        self,
        tractor: TractorControlService,
        watchdog: Watchdog,
        tilt_threshold_degrees: float,
        trigger_manager: SafetyTriggerManager | None = None,
        imu_reader: ImuReader = _default_imu_reader,
        poll_interval_s: float = 0.05,
    ) -> None:
        self._tractor = tractor
        self._watchdog = watchdog
        self._threshold = float(tilt_threshold_degrees)
        self._triggers = trigger_manager or get_safety_trigger_manager()
        self._imu_reader = imu_reader
        self._poll_interval_s = poll_interval_s
        self._task: asyncio.Task | None = None
        self._stop_evt = asyncio.Event()
        self._tilted = False
        # Last good reading and when; a reading older than this is not trusted.
        self._reading: tuple[float, float] | None = None
        self._reading_at = 0.0
        self._stale_after_s = max(1.0, 5 * poll_interval_s)
        self._clock: Callable[[], float] = time.monotonic
        self._warned_no_tilt = False
        tractor.tilt_limit_deg = self._threshold
        tractor.tilt_provider = self.tilt_status

    def tilt_status(self) -> TiltStatus:
        """Roll/pitch with their source; unavailable (null) unless a reading is fresh."""
        age = self._clock() - self._reading_at
        if self._reading is None or age > self._stale_after_s:
            return TiltStatus(limit_deg=self._threshold, detail=TILT_NOT_READING)
        return TiltStatus(
            source=TiltSource.SIMULATED if is_simulation_mode() else TiltSource.REAL,
            roll_deg=self._reading[0],
            pitch_deg=self._reading[1],
            limit_deg=self._threshold,
            age_s=round(age, 3),
            tilt_protection_active=True,
        )

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_evt.clear()
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stop_evt.set()
        if self._task:
            await self._task
        # A stopped monitor vouches for nothing and must not veto a clear for ever.
        if self._tractor.tilt_provider == self.tilt_status:
            self._tractor.tilt_provider = None

    async def _run(self) -> None:
        while not self._stop_evt.is_set():
            # This task's own liveness IS the control-loop heartbeat: it runs
            # continuously whenever the tractor platform is armed, independent
            # of whether any drive/blade command happens to be in flight.
            self._watchdog.heartbeat()
            try:
                await self._check_tilt()
            except Exception:
                logger.exception("Tractor tilt-cutoff check failed")
            try:
                await asyncio.wait_for(self._stop_evt.wait(), timeout=self._poll_interval_s)
            except TimeoutError:
                pass

    async def _check_tilt(self) -> None:
        reading = await self._imu_reader()
        if reading is not None and not all(math.isfinite(v) for v in reading):
            reading = None  # NaN/inf is no reading: it proves nothing and must not latch
        if reading is None:
            if not self._warned_no_tilt:
                self._warned_no_tilt = True
                logger.warning(
                    "Tilt sensor is not reading: tilt protection is INACTIVE. "
                    "The blade will not be dropped on a rollover."
                )
            return
        roll_deg, pitch_deg = reading
        self._reading, self._reading_at = (roll_deg, pitch_deg), self._clock()
        triggered = self._triggers.trigger_tilt(roll_deg, pitch_deg, self._threshold)
        if triggered and not self._tilted:
            self._tilted = True
            if self._tractor.state.blade_engaged:
                logger.warning(
                    "Tilt cutoff: roll=%.1f pitch=%.1f >= %.1f deg -- disengaging blade",
                    roll_deg,
                    pitch_deg,
                    self._threshold,
                )
                await self._tractor.engage_blade(False)
        elif not triggered and self._tilted:
            self._tilted = False
            self._triggers.clear_tilt()
