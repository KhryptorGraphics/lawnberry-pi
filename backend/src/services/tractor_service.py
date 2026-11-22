"""Zero-turn mower actuation service (Toro TimeCutter, twin-lever hydrostatic drive).

Coordinates the mower's actuators through a PCA9685 I2C PWM driver (left/right
drive-lever + throttle servos) and GPIO relays (starter, blade PTO), enforcing
the standard interlocks:

- **Start sequence**: the starter is press-and-hold. It cranks only when
  authorized, both drive levers neutral, and the blade/PTO off, and only while
  the operator keeps re-asserting the hold: the relay drops on release, when
  the keepalive stops arriving (link loss, closed tab), at the maximum crank
  time, on an E-stop, or when an interlock stops holding. A rest time is
  enforced between cranks.
- **Blade/PTO**: engages only with the engine running and not in reverse;
  commanding both levers back into reverse auto-disengages the blade (Reverse
  Operation System). Reverse is deliberately both levers back together -- a
  single lever back is a routine pivot turn, not reverse.
- **E-stop**: blade and starter relays off first, then both levers to neutral
  and throttle to idle -- the engine keeps running (per configuration). The
  latch is the shared one in ``safety.estop_handler``; this service holds no
  E-stop state of its own. The servo writes run in their own task, so a stop
  raised by the very task the latch cancels (a mission, the AI loop) still
  completes.
- **Shutdown**: ``park()`` writes the same safe outputs without latching; the
  PCA9685 holds its last pulse, so a stopping process must leave it neutral.

SIM-safe: positional commands degrade to state-tracking when no PCA9685 board
is present, and relays only touch GPIO on real hardware.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import yaml

from ..drivers.actuators import RelayActuator, ServoActuator, ServoCalibration
from ..drivers.actuators.pca9685_driver import PCA9685Driver
from ..models.tractor_control import (
    LEVER_NEUTRAL_EPS,
    EngineState,
    TractorCommand,
    TractorState,
)
from ..safety.estop_handler import estop_active, latch_durable, latch_estop, unlatch_estop

logger = logging.getLogger(__name__)


def _load_tractor_config() -> dict[str, Any]:
    """Load ``config/tractor.yaml`` if present; otherwise return {} (use defaults)."""
    config_dir = os.getenv("LAWNBERRY_CONFIG_DIR", "config")
    path = os.path.join(config_dir, "tractor.yaml")
    try:
        with open(path) as fh:
            return yaml.safe_load(fh) or {}
    except FileNotFoundError:
        return {}
    except Exception as exc:  # pragma: no cover - malformed config
        logger.warning("Failed to load %s: %s; using defaults", path, exc)
        return {}


def _servo_cal(raw: dict | None, channel: int, bidirectional: bool) -> ServoCalibration:
    raw = raw or {}
    return ServoCalibration(
        channel=int(raw.get("channel", channel)),
        us_min=int(raw.get("us_min", 1000)),
        us_center=int(raw.get("us_center", 1500)),
        us_max=int(raw.get("us_max", 2000)),
        bidirectional=bool(raw.get("bidirectional", bidirectional)),
    )


class TractorControlService:
    """Actuation + interlock coordinator for the zero-turn mower.

    Every accepted actuation notifies an optional ``on_change`` callback
    (see ``_notify``) so the W1 capture service can log ``commands.jsonl``
    without polling; the emergency-stop path logs its safing values once,
    after the servos.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        cfg = config if config is not None else _load_tractor_config()
        self.enabled = bool(cfg.get("enabled", False))
        self._pca9685 = PCA9685Driver(cfg.get("pca9685", {}) or {})

        # PCA9685 channels are 0-indexed.
        act = cfg.get("actuators", {}) or {}
        self.left_lever = ServoActuator("left_lever", _servo_cal(act.get("left_lever"), 0, True))
        self.throttle = ServoActuator("throttle", _servo_cal(act.get("throttle"), 1, False))
        self.right_lever = ServoActuator("right_lever", _servo_cal(act.get("right_lever"), 2, True))

        relays = cfg.get("relays", {}) or {}
        starter_cfg = relays.get("starter", {}) or {}
        blade_cfg = relays.get("blade_pto", {}) or {}
        self.starter = RelayActuator(
            "starter", int(starter_cfg.get("gpio", 5)), bool(starter_cfg.get("active_high", True))
        )
        self.blade_pto = RelayActuator(
            # Default moved off GPIO 6 (spec/hardware.yaml: ToF Left Interrupt) to GPIO 26.
            "blade_pto",
            int(blade_cfg.get("gpio", 26)),
            bool(blade_cfg.get("active_high", True)),
        )
        # Press-and-hold starter limits (seconds). Tune on the machine.
        self.crank_max_s = float(starter_cfg.get("max_crank_s", 5.0))
        self.crank_keepalive_timeout_s = float(starter_cfg.get("keepalive_timeout_s", 0.6))
        self.crank_rest_s = float(starter_cfg.get("rest_s", 10.0))
        # Longest one safing PWM write may take before it counts as failed, so a
        # hung I2C bus cannot hold up the other channels. Tune on the machine.
        self.safing_write_timeout_s = float(cfg.get("safing_write_timeout_s", 0.5))
        self._safing_tasks: set[asyncio.Task] = set()
        self._clock: Callable[[], float] = time.monotonic  # injectable for tests
        self._crank_started_at: float | None = None
        self._crank_keepalive_at: float = 0.0
        self._crank_ended_at: float | None = None
        self._crank_engine_before = EngineState.OFF
        self._crank_task: asyncio.Task | None = None
        self._crank_backstop: threading.Timer | None = None

        il = cfg.get("interlocks", {}) or {}
        self.require_levers_neutral_to_start = bool(il.get("require_levers_neutral_to_start", True))
        self.require_blade_off_to_start = bool(il.get("require_blade_off_to_start", True))
        self.require_engine_running_for_blade = bool(
            il.get("require_engine_running_for_blade", True)
        )
        self.disengage_blade_in_reverse = bool(il.get("disengage_blade_in_reverse", True))

        # Safe initial state: both levers neutral, blade off, engine off.
        self._state = TractorState(enabled=self.enabled)
        # Capture-stream hook; called on_change(kind, values, source) after every
        # accepted actuation. None when nothing subscribed.
        self.on_change: Callable[[str, dict[str, Any], str], None] | None = None
        self.initialized = False

    @property
    def state(self) -> TractorState:
        """Live state; ``emergency_stop_active`` is a view of the shared latch."""
        self._state.emergency_stop_active = estop_active()
        self._state.crank_elapsed_s = (
            round(self._clock() - self._crank_started_at, 3)
            if self._crank_started_at is not None
            else 0.0
        )
        return self._state

    def _notify(self, kind: str, source: str, **values: Any) -> None:
        """Fire the capture hook. Logging must never break actuation."""
        if self.on_change is None:
            return
        try:
            self.on_change(kind, values, source)
        except Exception:
            logger.exception("tractor on_change hook failed (kind=%s)", kind)

    # ----------------------------- lifecycle -----------------------------

    async def initialize(self) -> None:
        # Bring the PCA9685 up first so the parking commands below actually reach it.
        await self._pca9685.initialize()
        # Park everything safely: levers centered, throttle idle, blade off.
        await self._apply_servo(self.left_lever, 0.0, "left_lever")
        await self._apply_servo(self.right_lever, 0.0, "right_lever")
        await self._apply_servo(self.throttle, 0.0, "throttle")
        self.blade_pto.set(False)
        self.starter.set(False)  # a crashed process may have left it energized
        self.state.blade_engaged = False
        self.initialized = True

    # ----------------------------- helpers -------------------------------

    def authorize(self) -> None:
        self.state.authorized = True

    def revoke(self) -> None:
        self.state.authorized = False
        self._end_crank("interlock")

    def _reject(self, reason: str) -> dict[str, Any]:
        self.state.interlock_reason = reason
        self.state.last_updated = datetime.now(UTC)
        logger.info("Tractor command rejected: %s", reason)
        return {"status": "rejected", "reason": reason}

    def _ok(self, **extra: Any) -> dict[str, Any]:
        self.state.interlock_reason = None
        self.state.last_updated = datetime.now(UTC)
        return {"status": "ok", **extra}

    async def _send_pwm(self, channel: int, us: int) -> None:
        """Send a single-channel PWM command via the PCA9685 I2C driver.

        Hardware-absent (SIM_MODE / board not wired) degrades to a no-op
        inside the driver itself, so the commanded state is still tracked and
        SIM/tests stay deterministic. A write failure on hardware that was
        previously confirmed present is deliberately NOT caught here: it
        propagates to the caller (interlocks, ``emergency_stop``) so a real
        mid-mission transport fault is visible instead of a false "ok".
        """
        await self._pca9685.set_pwm_us(channel, us)

    async def _apply_servo(self, actuator: ServoActuator, value: float, field: str) -> None:
        us = actuator.command(value)
        await self._send_pwm(actuator.cal.channel, us)
        setattr(self.state, field, actuator.value)

    # --------------------------- actuator API ----------------------------

    async def set_levers(
        self, left: float, right: float, source: str = "operator"
    ) -> dict[str, Any]:
        """Command both drive levers together.

        The single chokepoint for lever commands: ``set_left_lever``,
        ``set_right_lever`` and ``apply()`` all funnel through here, so the
        e-stop guard and the reverse-entry blade auto-disengage exist in
        exactly one place instead of being duplicated per entry point.
        """
        if self.state.emergency_stop_active:
            return self._reject("emergency stop active")
        # Reverse Operation System: if this command would put both levers back
        # (reverse) while the blade is engaged, drop the blade first -- before
        # moving the levers. A single lever going negative is a pivot turn,
        # not reverse; see TractorState.reversing.
        would_reverse = left < -LEVER_NEUTRAL_EPS and right < -LEVER_NEUTRAL_EPS
        if would_reverse and self.state.blade_engaged and self.disengage_blade_in_reverse:
            logger.info("ROS: disengaging blade before entering reverse")
            await self.engage_blade(False)
        await self._apply_servo(self.left_lever, left, "left_lever")
        await self._apply_servo(self.right_lever, right, "right_lever")
        if self.state.emergency_stop_active:
            # The PWM writes yield on hardware; an E-stop that landed meanwhile
            # must win, so re-assert neutral after our own last write.
            await self._apply_servo(self.left_lever, 0.0, "left_lever")
            await self._apply_servo(self.right_lever, 0.0, "right_lever")
            return self._reject("emergency stop active")
        self._notify("levers", source, left=self.state.left_lever, right=self.state.right_lever)
        return self._ok(
            left_lever=self.state.left_lever,
            right_lever=self.state.right_lever,
            moving=self.state.moving,
        )

    async def set_left_lever(self, value: float, source: str = "operator") -> dict[str, Any]:
        return await self.set_levers(value, self.state.right_lever, source=source)

    async def set_right_lever(self, value: float, source: str = "operator") -> dict[str, Any]:
        return await self.set_levers(self.state.left_lever, value, source=source)

    async def set_throttle(self, value: float, source: str = "operator") -> dict[str, Any]:
        if self.state.emergency_stop_active:
            return self._reject("emergency stop active")
        await self._apply_servo(self.throttle, value, "throttle")
        if self.state.emergency_stop_active:  # E-stop landed mid-write: idle wins
            await self._apply_servo(self.throttle, 0.0, "throttle")
            return self._reject("emergency stop active")
        self._notify("throttle", source, throttle=self.state.throttle)
        return self._ok(throttle=self.state.throttle)

    async def engage_blade(self, on: bool, source: str = "operator") -> dict[str, Any]:
        if on:
            if self.state.emergency_stop_active:
                return self._reject("emergency stop active")
            if not self.state.authorized:
                return self._reject("motors not authorized")
            if self.require_engine_running_for_blade and not self.state.engine_running:
                return self._reject("engine must be running to engage blade")
            if self.disengage_blade_in_reverse and self.state.reversing:
                return self._reject("cannot engage blade while in reverse")
        self.blade_pto.set(on)
        self.state.blade_engaged = bool(on)
        self._notify("blade", source, blade=self.state.blade_engaged)
        return self._ok(blade_engaged=self.state.blade_engaged)

    # ------------------------- press-and-hold starter -------------------------

    def _crank_blocker(self) -> tuple[str, str] | None:
        """(end reason, message) for the first interlock that forbids cranking."""
        if self.state.emergency_stop_active:
            return "emergency_stop", "emergency stop active"
        if not self.state.authorized:
            return "interlock", "motors not authorized"
        if self.require_blade_off_to_start and self.state.blade_engaged:
            return "interlock", "blade/PTO must be disengaged to start"
        if self.require_levers_neutral_to_start and (
            abs(self.state.left_lever) > LEVER_NEUTRAL_EPS
            or abs(self.state.right_lever) > LEVER_NEUTRAL_EPS
        ):
            return "interlock", "drive levers must be neutral to start"
        return None

    def _crank_reply(self) -> dict[str, Any]:
        st = self.state
        return {
            "cranking": st.cranking,
            "crank_id": st.crank_id,
            "crank_elapsed_s": st.crank_elapsed_s,
            "crank_end_reason": st.crank_end_reason,
            "engine": st.engine.value,
            "max_crank_s": self.crank_max_s,
            "keepalive_timeout_s": self.crank_keepalive_timeout_s,
        }

    async def start_crank(self, source: str = "operator") -> dict[str, Any]:
        """Energize the starter relay. The ONLY call that can turn it on.

        While already cranking this is a keepalive: it never restarts the
        maximum-crank clock, so holding the button cannot crank past the limit.
        """
        if self._crank_started_at is not None:
            return self.keepalive_crank(self.state.crank_id)
        blocker = self._crank_blocker()
        if blocker is not None:
            return self._reject(blocker[1])
        now = self._clock()
        if self._crank_ended_at is not None:
            rest_left = self.crank_rest_s - (now - self._crank_ended_at)
            if rest_left > 0:
                return self._reject(f"starter resting ({rest_left:.1f} s left)")

        self._crank_engine_before = self.state.engine
        self._crank_started_at = now
        self._crank_keepalive_at = now
        self._state.crank_id += 1
        self._state.cranking = True
        self._state.crank_end_reason = None
        self._state.engine = EngineState.STARTING
        self.starter.set(True)
        # Backstop that does not need the event loop: if the loop stalls, the
        # relay still drops shortly after the maximum crank time.
        self._crank_backstop = threading.Timer(
            self.crank_max_s + self.crank_keepalive_timeout_s, self.starter.set, [False]
        )
        self._crank_backstop.daemon = True
        self._crank_backstop.start()
        try:
            self._crank_task = asyncio.get_running_loop().create_task(self._crank_watch())
        except RuntimeError:  # no loop (sync caller): crank_tick() must be driven by hand
            self._crank_task = None
        self._notify("starter", source, cranking=True)
        return self._ok(**self._crank_reply())

    def keepalive_crank(self, crank_id: int | None = None) -> dict[str, Any]:
        """Re-assert the hold. Extends the deadman only; never energizes the relay."""
        self.crank_tick()
        if self._crank_started_at is None or (
            crank_id is not None and crank_id != self.state.crank_id
        ):
            return {"status": "rejected", "reason": "not cranking", **self._crank_reply()}
        self._crank_keepalive_at = self._clock()
        return {"status": "ok", **self._crank_reply()}

    def stop_crank(self, reason: str = "released") -> dict[str, Any]:
        """Release the starter. Safe direction: always accepted."""
        self._end_crank(reason)
        self.starter.set(False)
        return {"status": "ok", **self._crank_reply()}

    def crank_tick(self) -> None:
        """Enforce the crank limits now. Cheap; called by the watch task and on keepalive."""
        if self._crank_started_at is None:
            return
        now = self._clock()
        blocker = self._crank_blocker()
        if blocker is not None:
            self._end_crank(blocker[0])
        elif now - self._crank_started_at >= self.crank_max_s:
            self._end_crank("max_time")
        elif now - self._crank_keepalive_at >= self.crank_keepalive_timeout_s:
            self._end_crank("keepalive_timeout")

    async def _crank_watch(self) -> None:
        while self._crank_started_at is not None:
            self.crank_tick()
            await asyncio.sleep(0.02)

    def _end_crank(self, reason: str) -> None:
        """Drop the starter relay and record why. Idempotent; the first reason wins."""
        if self._crank_started_at is None:
            return
        self.starter.set(False)  # first: nothing below may delay the relay
        elapsed = self._clock() - self._crank_started_at
        self._crank_started_at = None
        self._crank_ended_at = self._clock()
        if self._crank_backstop is not None:
            self._crank_backstop.cancel()
            self._crank_backstop = None
        self._state.cranking = False
        self._state.crank_end_reason = reason
        self._state.last_crank_s = round(elapsed, 3)
        # No engine-run sensor: an operator at the mower releases the button when
        # the engine catches, so "released" is taken as a start. Every other
        # ending leaves the engine state as it was before the crank.
        self._state.engine = (
            EngineState.RUNNING if reason == "released" else self._crank_engine_before
        )
        self._state.last_updated = datetime.now(UTC)
        self._notify("starter", "starter", cranking=False, reason=reason, crank_s=elapsed)
        logger.info("Starter released after %.2f s (%s)", elapsed, reason)

    async def stop_engine(self) -> dict[str, Any]:
        # Starter off and blade disengaged first, then mark engine off.
        self._end_crank("stop_engine")
        await self.engage_blade(False)
        self.state.engine = EngineState.OFF
        return self._ok(engine=self.state.engine.value)

    # ------------------------------ safing ------------------------------

    def _guarded(self, name: str, action: Callable[[], Any], failed: list[str]) -> bool:
        """Run one synchronous safing step; retry once; never raise."""
        for attempt in (1, 2):
            try:
                action()
                return True
            except Exception:
                logger.exception("Tractor safing: %s failed (attempt %d of 2)", name, attempt)
        failed.append(name)
        return False

    def _relays_off(self) -> list[str]:
        """Starter and blade/PTO relays off. Synchronous; returns the ones that failed.

        Each step is guarded on its own, so one dead GPIO never skips the other
        relay or the servo writes that follow.
        """
        failed: list[str] = []
        self.state.authorized = False
        # Crank bookkeeping only: its failure is covered by the relay write below.
        self._guarded("starter crank bookkeeping", lambda: self._end_crank("emergency_stop"), [])
        self._guarded("starter", lambda: self.starter.set(False), failed)
        if self._guarded("blade_pto", lambda: self.blade_pto.set(False), failed):
            self.state.blade_engaged = False
        return failed

    async def _servos_neutral(self) -> list[str]:
        """Both levers to neutral and the throttle to idle; returns the ones that failed.

        Writes straight to the bus (not through ``set_levers``, which refuses
        while latched). Each write has its own timeout and one retry.
        """
        failed: list[str] = []
        for name, actuator in (
            ("left_lever", self.left_lever),
            ("right_lever", self.right_lever),
            ("throttle", self.throttle),
        ):
            for attempt in (1, 2):
                try:
                    await asyncio.wait_for(
                        self._apply_servo(actuator, 0.0, name), self.safing_write_timeout_s
                    )
                    break
                except Exception:
                    logger.exception(
                        "Tractor safing: %s to neutral failed (attempt %d of 2)", name, attempt
                    )
            else:
                failed.append(name)
        return failed

    async def _run_to_completion(self, coro: Any) -> Any:
        """Run ``coro`` in its own task and wait for it, whatever happens to the caller.

        A stop raised from inside a mission or the AI loop cancels that very
        task (``latch_estop`` halts autonomy), and the cancellation lands on its
        next ``await``. The safing therefore runs in a task of its own; the
        caller's cancellation is held until it has finished and then re-raised.
        """
        task = asyncio.get_running_loop().create_task(coro)
        self._safing_tasks.add(task)  # strong reference: the caller may be destroyed
        task.add_done_callback(self._safing_tasks.discard)
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
            except Exception:
                break  # the task's own failure; re-raised by result() below
        if cancelled:
            raise asyncio.CancelledError
        return task.result()

    async def emergency_stop(self, source: str = "operator") -> dict[str, Any]:
        """Disengage the blade and center/idle the drive; leave the engine running.

        Order: in-memory latch (which also halts autonomy), relays off -- all
        before the first ``await`` -- then the servo writes in their own task,
        then wait for the latch to be on disk. Every actuator is guarded on its
        own and retried once. ``status`` is ``emergency_stop`` when all were
        confirmed and ``partial`` (with ``failed``) when one was not; state is
        only marked safe for the actuators that were.

        Sets the shared latch itself, so callers that reach the tractor
        directly (watchdog timeout, navigation) latch the same one state.
        """
        latch_estop(source)  # before the first await
        self.state.last_updated = datetime.now(UTC)
        failed = self._relays_off()
        return await self._run_to_completion(self._finish_emergency_stop(source, failed))

    async def _finish_emergency_stop(self, source: str, failed: list[str]) -> dict[str, Any]:
        failed = failed + await self._servos_neutral()
        self.state.interlock_reason = "emergency_stop"
        self._notify(
            "emergency_stop",
            source,
            left=self.state.left_lever,
            right=self.state.right_lever,
            throttle=self.state.throttle,
            blade=self.state.blade_engaged,
        )
        await latch_durable()  # after the actuators: the commit must not delay them
        if failed:
            logger.error("Tractor EMERGENCY STOP NOT CONFIRMED for: %s", ", ".join(failed))
            return {"status": "partial", "failed": failed, "engine": self.state.engine.value}
        logger.warning("Tractor EMERGENCY STOP: blade off, levers neutral, throttle idle")
        return {"status": "emergency_stop", "failed": [], "engine": self.state.engine.value}

    async def park(self) -> list[str]:
        """Safe outputs for a graceful shutdown: same writes as a stop, no latch.

        The PCA9685 holds its last pulse and the relays their last level when
        this process exits, so a deploy must leave them neutral/off -- without
        latching, so it does not need an operator clear afterwards.
        """
        failed = self._relays_off()
        failed += await self._run_to_completion(self._servos_neutral())
        if failed:
            logger.error("Tractor park NOT CONFIRMED for: %s", ", ".join(failed))
        return failed

    async def clear_emergency(self) -> dict[str, Any]:
        unlatch_estop()
        self.state.interlock_reason = None
        return self._ok()

    async def apply(self, command: TractorCommand, source: str = "operator") -> dict[str, Any]:
        """Apply a full command, honoring interlocks (rejections are collected)."""
        results: dict[str, Any] = {}
        results["throttle"] = await self.set_throttle(command.throttle, source=source)
        results["levers"] = await self.set_levers(
            command.left_lever, command.right_lever, source=source
        )
        # Blade last: a reverse+blade-on command surfaces as a visible
        # "rejected" here rather than engaging then immediately auto-dropping.
        results["blade"] = await self.engage_blade(command.blade_engaged, source=source)
        return {"status": "applied", "results": results, "moving": self.state.moving}

    def get_state(self) -> TractorState:
        return self.state.model_copy()


_tractor_service: TractorControlService | None = None


def get_tractor_service() -> TractorControlService:
    global _tractor_service
    if _tractor_service is None:
        _tractor_service = TractorControlService()
    return _tractor_service
