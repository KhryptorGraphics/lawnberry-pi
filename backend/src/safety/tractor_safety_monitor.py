"""Tractor safety monitor (Constitution Principle VI follow-up).

Two gaps the tractor platform inherited from the mower platform's safety
system but never had wired to it: IMU tilt-cutoff (<200ms, blade/PTO) and a
software watchdog heartbeat. The tilt-cutoff closes here in one small periodic
task rather than inside ``TractorControlService`` itself, so actuation stays a
pure actuation/interlock concern and sensor fusion stays out of it.

This task feeds the watchdog's ``safety_monitor`` source only after a *completed*
tilt cycle (a hung or failing check is not a heartbeat). It is **not** the
actuation heartbeat: that one comes from the tractor's own read-back of its
outputs (``supervise_once``), so a healthy event loop can no longer vouch for a
broken command path (finish F08, audit N-04). ``start_tractor_safety`` wires the
two-source watchdog, the self-check and this monitor; the lifespan calls it.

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
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..core.simulation import is_simulation_mode
from ..models.tractor_control import TiltSource, TiltStatus
from .estop_handler import EstopHandler
from .safety_triggers import SafetyTriggerManager, get_safety_trigger_manager
from .watchdog import ACTUATION_SOURCE, SAFETY_MONITOR_SOURCE, Watchdog

if TYPE_CHECKING:
    from ..services.tractor_service import TractorControlService

logger = logging.getLogger(__name__)

TILT_NOT_READING = "tilt sensor not reading — tilt protection inactive"
#: Off simulation, the IMU reads but no tilt monitor runs. Both platforms start one, so it failed
#: to start or was stopped.
TILT_UNMONITORED = (
    "the IMU reads, but the tilt monitor is not running (see the backend's log) — "
    "tilt protection inactive"
)
#: Command-source label of the tilt cutoff's blade-off (capture logs): a safety action, never a
#: person's (not in ``obstacle_stop.MANUAL_SOURCES``). Blade-off is never gated, whatever label.
TILT_CUTOFF_SOURCE = "tilt_cutoff"

ImuReader = Callable[[], Awaitable[tuple[float, float] | None]]

#: How long ``stop()`` waits for the loop (a possibly hung tilt check) before cancelling it.
_STOP_GRACE_S = 1.0
#: The watchdog window must cover this many self-check periods, or a healthy machine trips.
MIN_WINDOW_PERIODS = 3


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
    """Tilt while no monitor is running (it failed to start, or was stopped): it never protects.

    In SIM the roll/pitch that telemetry reports are shown, marked simulated,
    so the two read-outs agree. Off SIM there is never a value: the detail says
    whether the IMU is not reading at all or only nothing acts on its reading.
    """
    status = TiltStatus(limit_deg=limit_deg, detail=TILT_NOT_READING)
    try:
        from ..services.websocket_hub import websocket_hub

        reading = websocket_hub._sensor_manager.imu.last_reading
        roll, pitch = float(reading.roll), float(reading.pitch)
    except Exception:  # no sensor manager yet, or no reading
        return status
    if not is_simulation_mode():
        return status.model_copy(update={"detail": TILT_UNMONITORED})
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
    """Periodic tilt-cutoff task for the tractor platform; feeds the watchdog's monitor source."""

    def __init__(
        self,
        tractor: TractorControlService,
        watchdog: Watchdog | None,
        tilt_threshold_degrees: float,
        trigger_manager: SafetyTriggerManager | None = None,
        imu_reader: ImuReader = _default_imu_reader,
        poll_interval_s: float = 0.05,
    ) -> None:
        if watchdog is not None and SAFETY_MONITOR_SOURCE not in watchdog.required_sources:
            # Fail at start-up, not by raising inside the loop that protects the blade.
            raise ValueError(
                f"the watchdog does not require the {SAFETY_MONITOR_SOURCE!r} heartbeat source"
            )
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
        self._had_reading = False  # a reading was seen: its loss is a state change, not silence
        self._lost = False  # the last cycle had no reading: the monitor vouches for nothing
        tractor.tilt_limit_deg = self._threshold
        tractor.tilt_provider = self.tilt_status

    def tilt_status(self) -> TiltStatus:
        """Roll/pitch with their source; unavailable (null) unless a reading is fresh."""
        age = self._clock() - self._reading_at
        # A cycle that returned no reading ends the voucher at once, not after the grace
        # window: the grace exists for a monitor that stopped calling, not for a dead sensor.
        if self._lost or self._reading is None or age > self._stale_after_s:
            return TiltStatus(limit_deg=self._threshold, detail=TILT_NOT_READING)
        return TiltStatus(
            source=TiltSource.SIMULATED if is_simulation_mode() else TiltSource.REAL,
            roll_deg=self._reading[0],
            pitch_deg=self._reading[1],
            limit_deg=self._threshold,
            age_s=round(age, 3),
            tilt_protection_active=True,
        )

    @property
    def running(self) -> bool:
        """True while the tilt-check task exists and has not ended (stopped or crashed)."""
        task = self._task
        return task is not None and not task.done()

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_evt.clear()
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stop_evt.set()
        task, self._task = self._task, None
        if task is not None:
            try:
                await asyncio.wait_for(task, timeout=_STOP_GRACE_S)
            except TimeoutError:
                # A hung IMU read must not hang shutdown; wait_for cancelled the task.
                logger.warning("Tilt monitor did not stop within %.1f s; cancelled", _STOP_GRACE_S)
        # A stopped monitor vouches for nothing and must not veto a clear for ever.
        if self._tractor.tilt_provider == self.tilt_status:
            self._tractor.tilt_provider = None

    async def _run(self) -> None:
        while not self._stop_evt.is_set():
            try:
                await self._check_tilt()
            except Exception:
                # No heartbeat: a tilt check that keeps failing is a dead blade protection,
                # and the watchdog must see that rather than a loop that merely turns.
                logger.exception("Tractor tilt-cutoff check failed")
            else:
                if self._watchdog is not None:
                    self._watchdog.heartbeat(SAFETY_MONITOR_SOURCE)
            try:
                await asyncio.wait_for(self._stop_evt.wait(), timeout=self._poll_interval_s)
            except TimeoutError:
                pass

    async def _imu_lost(self) -> None:
        """A reading became no reading while the platform is enabled: revoke, stop, no latch.

        An IMU that stops is not evidence of a rollover, so the E-stop is not latched: the
        machine may be recovered and re-authorised. What it must not do is keep cutting or
        driving on the last command (owner ruling R29), and the ``imu_reading`` gate keeps
        motion, throttle and the blade refused until a reading returns.
        """
        if not self._had_reading:
            return
        self._had_reading = False
        if not self._tractor.enabled:
            return
        logger.warning(
            "IMU reading lost: revoking authorisation and stopping (blade off, levers "
            "neutral, mission paused). Not an E-stop: re-authorise once the IMU reads again."
        )
        try:
            await self._tractor.revoke_and_stop(source="safety_monitor", why="imu_lost")
        except Exception:
            logger.exception("IMU loss: revoke and stop failed")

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
            self._lost = True
            await self._imu_lost()
            return
        self._had_reading = True
        self._lost = False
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
                await self._tractor.engage_blade(False, source=TILT_CUTOFF_SOURCE)
        elif not triggered and self._tilted:
            self._tilted = False
            self._triggers.clear_tilt()


@dataclass(slots=True)
class TractorSafety:
    """What ``start_tractor_safety`` brought up; ``None`` fields did not start."""

    watchdog: Watchdog | None = None
    monitor: TractorSafetyMonitor | None = None


async def start_tractor_safety(
    tractor: TractorControlService,
    *,
    watchdog_timeout_ms: int,
    tilt_threshold_degrees: float,
) -> TractorSafety:
    """Bring up the tractor's watchdog, actuation self-check and tilt monitor (finish F08).

    The watchdog requires two heartbeats, each fed by the code that did the work: the
    actuation self-check (``supervise_once``: the PCA9685 reads back as written and running, no
    write fault, deadman running, a stop confirmed) and the tilt monitor's completed cycle. A
    trip latches the E-stop, revokes the tractor's own authorisation and awaits its
    ``emergency_stop`` (labelled ``watchdog``), repeated every second while a source is silent.

    Fails closed (audit N-05): if anything does not start, or the window is shorter than
    ``MIN_WINDOW_PERIODS`` self-check periods (it would trip a healthy machine), whatever started
    is stopped, the E-stop is driven and the ``actuation_verified`` gate refuses motion,
    blade-on and authorise until the backend restarts. Never raises.
    """
    safety = TractorSafety()
    try:
        min_window_ms = 1000.0 * MIN_WINDOW_PERIODS * tractor.supervise_interval_s
        if watchdog_timeout_ms < min_window_ms:
            raise ValueError(
                f"watchdog_timeout_ms={watchdog_timeout_ms} is shorter than "
                f"{MIN_WINDOW_PERIODS} actuation self-check periods ({min_window_ms:.0f} ms): "
                "it would trip a healthy machine"
            )

        async def _watchdog_stop() -> dict:
            return await tractor.emergency_stop("watchdog")

        watchdog = Watchdog(
            EstopHandler(tractor),  # revokes the authorisation the actuation gates read
            timeout_ms=watchdog_timeout_ms,
            on_timeout=_watchdog_stop,
            required_sources=(ACTUATION_SOURCE, SAFETY_MONITOR_SOURCE),
        )
        safety.watchdog = watchdog
        tractor.attach_heartbeat(lambda: watchdog.heartbeat(ACTUATION_SOURCE))
        safety.monitor = TractorSafetyMonitor(
            tractor, watchdog, tilt_threshold_degrees=tilt_threshold_degrees
        )
        await watchdog.start()
        await tractor.start_supervision()
        await safety.monitor.start()
    except Exception:
        logger.exception("Tractor safety wiring failed to start: failing closed")
        await fail_tractor_closed(tractor, safety)
        return TractorSafety()
    return safety


async def fail_tractor_closed(
    tractor: TractorControlService, safety: TractorSafety | None = None
) -> None:
    """The safety wiring did not come up: stop whatever started, drive the E-stop, and require
    the self-check, which is not running, so the ``actuation_verified`` gate refuses motion,
    blade-on and authorise until the backend restarts. Never raises."""
    tractor.supervision_required = True  # not running: actuation_verified stays unmet
    try:
        await stop_tractor_safety(tractor, safety or TractorSafety())
        result = await tractor.emergency_stop("startup_failure")
        if result.get("status") != "emergency_stop":
            logger.critical("Start-up fail-closed stop NOT confirmed: %s", result.get("failed"))
    except Exception:
        logger.exception("Start-up fail-closed stop failed")


async def stop_tractor_safety(tractor: TractorControlService, safety: TractorSafety) -> None:
    """Watchdog first, then its feeders: stopping a feeder under a live watchdog would trip it."""
    if safety.watchdog is not None:
        await safety.watchdog.stop()
    tractor.attach_heartbeat(None)
    await tractor.stop_supervision()
    if safety.monitor is not None:
        await safety.monitor.stop()
