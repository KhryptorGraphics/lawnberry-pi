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
- **Authorisation gates motion**: a lever command off neutral, a throttle
  command above idle, blade-on and the starter are refused until the operator
  authorises. The safe direction (levers to neutral, throttle to idle, blade
  off, starter release, revoke, E-stop) never needs it. An E-stop revokes it and
  clearing the stop does not restore it; ``revoke_and_stop`` also neutralises
  the levers.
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
import math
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
    GateState,
    TiltStatus,
    TractorCommand,
    TractorInterlock,
    TractorState,
)
from ..safety.estop_handler import (
    estop_active,
    halt_autonomy,
    latch_durable,
    latch_estop,
    run_to_completion,
    unlatch_estop,
)
from ..safety.tractor_safety_monitor import unmonitored_tilt
from .tractor_gates import (
    ALL_COMMANDS,
    NOT_AUTHORIZED,
    PLATFORM_DISABLED,
    STOP_NOT_CONFIRMED,
    build_gates,
)

__all__ = [
    "ALL_COMMANDS",
    "NOT_AUTHORIZED",
    "PLATFORM_DISABLED",
    "THROTTLE_IDLE_EPS",
    "TractorControlService",
    "get_tractor_service",
]

logger = logging.getLogger(__name__)

NON_FINITE = "command is not a finite number"
STOP_REQUESTED = "a stop was requested"
SERVOS = ("left_lever", "right_lever", "throttle")
# Throttle at or below this is idle (1 % of travel). Tune on the machine.
THROTTLE_IDLE_EPS = 0.01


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
        # A release sooner than this is a tap, not a start: the engine mark is
        # left as it was. Tune on the machine.
        self.crank_min_s = float(starter_cfg.get("min_crank_s", 0.5))
        # Longest one safing PWM write may take before it counts as failed, so a
        # hung I2C bus cannot hold up the other channels. Tune on the machine.
        self.safing_write_timeout_s = float(cfg.get("safing_write_timeout_s", 0.5))
        # A stop that was not confirmed is re-asserted this often, for this long.
        self.stop_retry_interval_s = float(cfg.get("stop_retry_interval_s", 1.0))
        self.stop_retry_max_s = float(cfg.get("stop_retry_max_s", 120.0))
        # A park (shutdown) waits this long for a slow neutral to land.
        self.park_drain_s = float(cfg.get("park_drain_s", 2.0))
        self._safing_tasks: set[asyncio.Task] = set()
        # Counts every loss of authorisation, so a write that straddles a
        # revoke-then-authorise still sees that it was revoked.
        self._revoke_epoch = 0
        # Counts every stop: a command that straddles one must not win.
        self._stop_epoch = 0
        self._stops_running = 0
        self._unconfirmed: set[str] = set()  # outputs a stop could not confirm safe
        self._retry_task: asyncio.Task | None = None
        self._safe_us = {name: getattr(self, name).command(0.0) for name in SERVOS}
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
        self._state = TractorState(
            enabled=self.enabled,
            min_crank_s=self.crank_min_s,
            max_crank_s=self.crank_max_s,
            keepalive_timeout_s=self.crank_keepalive_timeout_s,
            rest_s=self.crank_rest_s,
        )
        # Set by main.py (config/limits.yaml) and by the safety monitor when it
        # starts. Without a provider, tilt is reported unavailable.
        self.tilt_limit_deg: float | None = None
        self.tilt_provider: Callable[[], TiltStatus] | None = None
        self._served_view: Any = None  # interlock states + tilt last returned by get_state()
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
        rest_left = round(self._rest_remaining(), 3)
        if self._crank_started_at is not None or rest_left != self._state.rest_remaining_s:
            self._touch()  # the two clocks above are state too
        self._state.rest_remaining_s = rest_left
        return self._state

    def _touch(self) -> None:
        self._state.last_updated = datetime.now(UTC)

    def _rest_remaining(self) -> float:
        if self._crank_started_at is not None or self._crank_ended_at is None:
            return 0.0
        return max(0.0, self.crank_rest_s - (self._clock() - self._crank_ended_at))

    # ------------------------- stop bookkeeping -------------------------

    @property
    def stop_unconfirmed(self) -> bool:
        """True while a stop has not been confirmed for every output it wrote."""
        return bool(self._unconfirmed)

    @property
    def stop_pending(self) -> bool:
        """A stop is running or unconfirmed: no motion command is accepted."""
        return self._stops_running > 0 or bool(self._unconfirmed)

    def _begin_stop(self) -> None:
        """A stop was requested. Synchronous: call before the first ``await``.

        From here neutral/idle is the only pulse the writer will put on the
        three channels (a queued motion pulse is superseded), and a command
        already in flight sees the new epoch and re-asserts neutral.
        """
        self._stops_running += 1
        self._stop_epoch += 1
        hold = getattr(self._pca9685, "hold", None)  # a test double has no write queue
        for name, us in self._safe_us.items() if hold else ():
            hold(getattr(self, name).cal.channel, us)

    def _end_stop(self, failed: list[str]) -> None:
        self._stops_running -= 1
        self._unconfirmed.update(failed)
        if failed:
            self._touch()
            try:
                if self._retry_task is None or self._retry_task.done():
                    self._retry_task = asyncio.get_running_loop().create_task(self._retry_stop())
            except RuntimeError:  # no loop: the next stop request retries
                pass
        self._confirmed()

    def _confirmed(self, name: str | None = None) -> None:
        """``name`` was written safe (by anyone); drop the holds once no stop is pending."""
        if name in self._unconfirmed:
            self._unconfirmed.discard(name)
            self._touch()
            if not self._unconfirmed:
                logger.warning("Tractor stop CONFIRMED: every output a stop wrote is safe")
        if not self.stop_pending and hasattr(self._pca9685, "release"):
            self._pca9685.release()

    async def _retry_stop(self) -> None:
        """Keep re-asserting an unconfirmed stop until it lands; bounded."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.stop_retry_max_s
        while self._unconfirmed and loop.time() < deadline:
            await asyncio.sleep(self.stop_retry_interval_s)
            names = sorted(self._unconfirmed)
            if not names:
                break
            logger.error("Tractor stop still NOT CONFIRMED for: %s; retrying", ", ".join(names))
            if "starter" in names and self._guarded("starter", lambda: self.starter.set(False), []):
                self._confirmed("starter")
            if "blade_pto" in names:
                self._blade_off([])
            await self._servos_neutral(tuple(n for n in names if n in SERVOS))
        if self._unconfirmed:
            logger.error(
                "Tractor stop NOT CONFIRMED after %.0f s of retries for: %s. Motion stays "
                "refused; stop the mower at the machine.",
                self.stop_retry_max_s,
                ", ".join(sorted(self._unconfirmed)),
            )

    def _blade_off(self, failed: list[str]) -> None:
        if self._guarded("blade_pto", lambda: self.blade_pto.set(False), failed):
            self.state.blade_engaged = False
            self._confirmed("blade_pto")

    # ----------------------------- interlocks -----------------------------

    def tilt_status(self) -> TiltStatus:
        """Tilt as the safety monitor sees it; unavailable when it is not reading."""
        if self.tilt_provider is not None:
            try:
                return self.tilt_provider()
            except Exception:
                logger.exception("tilt provider failed")
        return unmonitored_tilt(self.tilt_limit_deg)

    def _gates(self) -> list[tuple[TractorInterlock, str]]:
        """Every gate on a command, evaluated now, with the refusal it produces.

        The rules live in ``tractor_gates.build_gates``; ``_blocker`` (which
        refuses commands) and ``get_state().interlocks`` both read this list.
        """
        return build_gates(self)

    def _blocker(self, command: str, *, safe: bool = False) -> tuple[TractorInterlock, str] | None:
        """The first unmet gate that blocks ``command`` at this service, with its refusal.

        ``safe`` marks a command in the safe direction (levers to neutral,
        throttle to idle): no gate refuses those, latched or not, so neutral
        can always be sent again after a stop that was only partly confirmed.
        """
        if safe:
            return None
        for item, refusal in self._gates():
            if item.id == "platform_enabled":  # route-level; see _gates
                continue
            if item.state is GateState.UNMET and command in item.blocks:
                return item, refusal
        return None

    def platform_blocker(self) -> str | None:
        """Why the routes refuse commands on this platform; None when they do not."""
        item = self._gates()[0][0]
        return None if item.met else item.detail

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

    def authorize(self) -> dict[str, Any]:
        """Authorise motion. Refused while the E-stop is latched or a stop interlock is active."""
        blocker = self._blocker("authorize")
        if blocker is not None:
            return self._reject(blocker[1])
        self.state.authorized = True
        return self._ok(authorized=True)

    def _deauthorize(self, why: str | None = None) -> None:
        """Drop the authorisation; with ``why``, also park whatever is driving, synchronously."""
        self.state.authorized = False
        self._revoke_epoch += 1
        self._touch()
        if why is not None and _tractor_service is self:
            halt_autonomy(why)

    def revoke(self, why: str = "revoked") -> None:
        self._deauthorize(why)
        self._end_crank("revoked")

    async def safe_stop(self, source: str = "operator") -> list[str]:
        """PTO off, both levers neutral, throttle idle; returns what was not confirmed.

        The end state of every stop-like path that is not an E-stop: no latch,
        and the authorisation is left as it is. The PTO relay drops before the
        first ``await``; the servo writes go straight to the bus in their own
        task, which also finishes when the caller is cancelled. A write that
        was not confirmed in time stays queued and is retried in the background
        (``stop_unconfirmed``); no motion command is accepted until it lands.
        """
        self._begin_stop()
        failed: list[str] = []
        self._blade_off(failed)
        return await self._run_to_completion(self._finish_stop("safe stop", source, failed))

    async def _finish_stop(self, what: str, source: str | None, failed: list[str]) -> list[str]:
        """The servo half of a stop, in its own task: writes, bookkeeping, log."""
        servos = list(SERVOS)
        try:
            servos = await self._servos_neutral()
        finally:
            failed = failed + servos
            self._end_stop(failed)
        self._touch()  # after the last write, so neutral levers carry a newer stamp
        if source is not None:
            self._notify(
                what.lower().replace(" ", "_"),
                source,
                left=self.state.left_lever,
                right=self.state.right_lever,
                throttle=self.state.throttle,
                blade=self.state.blade_engaged,
            )
        if failed:
            logger.error("Tractor %s NOT CONFIRMED for: %s", what, ", ".join(failed))
        return failed

    async def revoke_and_stop(self, source: str = "operator", why: str = "revoked") -> list[str]:
        """Revoke, then the safe stop; returns the actuators not confirmed.

        Authorisation gates motion, so a mower that loses it must not keep
        driving, cutting or revving on the last command. ``why`` is recorded as
        the reason whatever was driving got paused.
        """
        self.revoke(why)
        return await self.safe_stop(source)

    def _reject(self, reason: str) -> dict[str, Any]:
        self.state.interlock_reason = reason
        self.state.last_updated = datetime.now(UTC)
        logger.info("Tractor command rejected: %s", reason)
        return {"status": "rejected", "reason": reason}

    def _ok(self, **extra: Any) -> dict[str, Any]:
        self.state.interlock_reason = None
        self.state.last_updated = datetime.now(UTC)
        return {"status": "ok", **extra}

    async def _send_pwm(self, channel: int, us: int) -> int | None:
        """Send a single-channel PWM command via the PCA9685 I2C driver.

        Hardware-absent (SIM_MODE / board not wired) degrades to a no-op
        inside the driver itself, so the commanded state is still tracked and
        SIM/tests stay deterministic. A write failure on hardware that was
        previously confirmed present is deliberately NOT caught here: it
        propagates to the caller (interlocks, ``emergency_stop``) so a real
        mid-mission transport fault is visible instead of a false "ok".
        """
        return await self._pca9685.set_pwm_us(channel, us)

    async def _apply_servo(self, actuator: ServoActuator, value: float, field: str) -> None:
        us = actuator.command(value)
        written = await self._send_pwm(actuator.cal.channel, us)
        if written is None:  # a bus that does not say: what was asked
            written = us
        if written == self._safe_us[field]:
            # Neutral landed -- ours, or the one a stop put in this pulse's place.
            actuator.command(0.0)
            self._confirmed(field)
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
        if not (math.isfinite(left) and math.isfinite(right)):
            return self._reject(NON_FINITE)  # NaN would clamp to full travel
        # A lever inside the neutral band is commanded to exactly neutral.
        left = 0.0 if abs(left) <= LEVER_NEUTRAL_EPS else left
        right = 0.0 if abs(right) <= LEVER_NEUTRAL_EPS else right
        neutral = left == 0.0 and right == 0.0
        blocker = self._blocker("levers", safe=neutral)
        if blocker is not None:
            return self._reject(blocker[1])
        epoch = self._epoch()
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
        # The PWM writes yield on hardware; an E-stop or a revoke that landed
        # meanwhile must win, so re-assert neutral after our own last write.
        # (A revoke followed by an authorise inside the write still counts.)
        if not neutral and (stopped := self._stopped_since(epoch)):
            await self._apply_servo(self.left_lever, 0.0, "left_lever")
            await self._apply_servo(self.right_lever, 0.0, "right_lever")
            return self._reject(stopped)
        self._notify("levers", source, left=self.state.left_lever, right=self.state.right_lever)
        return self._ok(
            left_lever=self.state.left_lever,
            right_lever=self.state.right_lever,
            moving=self.state.moving,
        )

    async def _set_one_lever(self, field: str, value: float, source: str) -> dict[str, Any]:
        """One lever. Neutral for ONE lever is the safe direction whatever the other
        is doing, so it is written in every gate state (a stop that failed on both
        levers must not leave each waiting for the other)."""
        if math.isfinite(value) and abs(value) <= LEVER_NEUTRAL_EPS:
            failed = await self._servos_neutral((field,))
            if failed:  # the neutral stays queued; the E-stop holds and retries it
                if estop_active():
                    self._begin_stop()
                    self._end_stop(failed)
                else:
                    await self.emergency_stop(f"neutral_not_confirmed:{source}")
                return {"status": "partial", "failed": failed, "reason": STOP_NOT_CONFIRMED}
            st = self.state
            self._notify("levers", source, left=st.left_lever, right=st.right_lever)
            return self._ok(left_lever=st.left_lever, right_lever=st.right_lever, moving=st.moving)
        st = self.state
        pair = (value, st.right_lever) if field == "left_lever" else (st.left_lever, value)
        return await self.set_levers(*pair, source=source)

    async def set_left_lever(self, value: float, source: str = "operator") -> dict[str, Any]:
        return await self._set_one_lever("left_lever", value, source)

    async def set_right_lever(self, value: float, source: str = "operator") -> dict[str, Any]:
        return await self._set_one_lever("right_lever", value, source)

    def _epoch(self) -> tuple[int, int]:
        return self._revoke_epoch, self._stop_epoch

    def _stopped_since(self, epoch: tuple[int, int]) -> str | None:
        """The refusal if an E-stop, a revoke or any stop landed since ``epoch`` was read."""
        if self.state.emergency_stop_active:
            return "emergency stop active"
        if not self.state.authorized or self._revoke_epoch != epoch[0]:
            return NOT_AUTHORIZED
        if self._stop_epoch != epoch[1]:
            return STOP_REQUESTED
        return None

    async def set_throttle(self, value: float, source: str = "operator") -> dict[str, Any]:
        if not math.isfinite(value):
            return self._reject(NON_FINITE)
        idle = value <= THROTTLE_IDLE_EPS
        value = 0.0 if idle else value  # negative or tiny: exactly idle
        blocker = self._blocker("throttle", safe=idle)
        if blocker is not None:
            return self._reject(blocker[1])
        epoch = self._epoch()
        await self._apply_servo(self.throttle, value, "throttle")
        if not idle and (stopped := self._stopped_since(epoch)):  # idle wins
            await self._apply_servo(self.throttle, 0.0, "throttle")
            return self._reject(stopped)
        self._notify("throttle", source, throttle=self.state.throttle)
        return self._ok(throttle=self.state.throttle)

    async def engage_blade(self, on: bool, source: str = "operator") -> dict[str, Any]:
        if on:  # off is the safe direction: never gated
            blocker = self._blocker("blade_on")
            if blocker is not None:
                return self._reject(blocker[1])
        self.blade_pto.set(on)
        self.state.blade_engaged = bool(on)
        if not on:
            self._confirmed("blade_pto")
        self._notify("blade", source, blade=self.state.blade_engaged)
        return self._ok(blade_engaged=self.state.blade_engaged)

    # ------------------------- press-and-hold starter -------------------------

    def _crank_blocker(self) -> tuple[str, str] | None:
        """(end reason, message) for the first interlock that forbids cranking."""
        blocker = self._blocker("starter")
        if blocker is None:
            return None
        item, refusal = blocker
        return ("emergency_stop" if item.id == "estop_clear" else "interlock"), refusal

    def _crank_reply(self) -> dict[str, Any]:
        st = self.state
        return {
            "cranking": st.cranking,
            "crank_id": st.crank_id,
            "crank_elapsed_s": st.crank_elapsed_s,
            "crank_end_reason": st.crank_end_reason,
            "engine": st.engine.value,
            "engine_state": st.engine_state.value,
            "engine_run_sensor": False,
            "min_crank_s": self.crank_min_s,
            "max_crank_s": self.crank_max_s,
            "keepalive_timeout_s": self.crank_keepalive_timeout_s,
            "rest_s": self.crank_rest_s,
            "rest_remaining_s": st.rest_remaining_s,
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
        """Release the starter. Safe direction: always accepted.

        A release before ``min_crank_s`` is recorded as ``too_short``.
        """
        self._end_crank(reason)
        self.starter.set(False)
        self._confirmed("starter")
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
        if reason == "released" and elapsed < self.crank_min_s:
            reason = "too_short"  # a tap cannot have started the engine
        self._crank_started_at = None
        self._crank_ended_at = self._clock()
        if self._crank_backstop is not None:
            self._crank_backstop.cancel()
            self._crank_backstop = None
        self._state.cranking = False
        self._state.crank_end_reason = reason
        self._state.last_crank_s = round(elapsed, 3)
        # No engine-run sensor: an operator at the mower releases the button when
        # the engine catches, so a release after a real crank is ASSUMED to be a
        # start (TractorState.engine_state says "assumed_running"). Every other
        # ending leaves the engine state as it was before the crank.
        self._state.engine = (
            EngineState.RUNNING if reason == "released" else self._crank_engine_before
        )
        self._state.last_updated = datetime.now(UTC)
        self._notify("starter", "starter", cranking=False, reason=reason, crank_s=elapsed)
        logger.info("Starter released after %.2f s (%s)", elapsed, reason)

    async def stop_engine(self) -> dict[str, Any]:
        # Starter off first, then the safe stop (PTO off, levers neutral,
        # throttle idle), then mark the engine off.
        self._end_crank("stop_engine")
        failed = await self.safe_stop("stop_engine")
        self.state.engine = EngineState.OFF
        reply = {
            "engine": self.state.engine.value,
            "engine_state": self.state.engine_state.value,
            "engine_kill_output": False,
            "detail": (
                "No engine-kill output is fitted: only the software engine mark was set "
                "to off. Stop the engine at the mower."
            ),
        }
        if failed:  # never "ok" for a stop that was not confirmed
            self._touch()
            return {"status": "partial", "failed": failed, **reply}
        return self._ok(**reply)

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

    def _relays_off(self, crank_end_reason: str = "emergency_stop") -> list[str]:
        """Starter and blade/PTO relays off. Synchronous; returns the ones that failed.

        Each step is guarded on its own, so one dead GPIO never skips the other
        relay or the servo writes that follow.
        """
        failed: list[str] = []
        self._deauthorize("shutdown" if crank_end_reason == "shutdown" else None)
        # Crank bookkeeping only: its failure is covered by the relay write below.
        self._guarded("starter crank bookkeeping", lambda: self._end_crank(crank_end_reason), [])
        if self._guarded("starter", lambda: self.starter.set(False), failed):
            self._confirmed("starter")
        self._blade_off(failed)
        return failed

    async def _servos_neutral(self, names: tuple[str, ...] = SERVOS) -> list[str]:
        """Both levers to neutral and the throttle to idle; returns the ones not confirmed.

        Writes straight to the bus (not through ``set_levers``, which refuses
        while latched). All are queued at once and waited for together, each
        with its own timeout, so one hung write costs one timeout, not three.
        """
        done = await asyncio.gather(*(self._neutral(name) for name in names))
        return [name for name, ok in zip(names, done, strict=True) if not ok]

    async def _neutral(self, name: str) -> bool:
        """One channel to its safe pulse, confirmed within the timeout.

        The write is shielded: on a timeout the caller is told "not confirmed"
        but the neutral stays queued and lands when the bus recovers (a second
        attempt would only wait on the same queued write). A write that FAILED
        is retried once.
        """
        for attempt in (1, 2):
            write = asyncio.ensure_future(self._apply_servo(getattr(self, name), 0.0, name))
            self._safing_tasks.add(write)
            write.add_done_callback(self._safing_done)
            try:
                await asyncio.wait_for(asyncio.shield(write), self.safing_write_timeout_s)
                return True
            except TimeoutError:
                logger.error(
                    "Tractor safing: %s to neutral not confirmed in %.1f s (still queued)",
                    name,
                    self.safing_write_timeout_s,
                )
                return False
            except Exception:
                logger.exception(
                    "Tractor safing: %s to neutral failed (attempt %d of 2)", name, attempt
                )
        return False

    def _safing_done(self, task: asyncio.Task) -> None:
        self._safing_tasks.discard(task)
        if not task.cancelled():
            task.exception()  # retrieved: it was logged by the stop that waited for it

    async def _run_to_completion(self, coro: Any) -> Any:
        """Run ``coro`` in its own task and wait for it, whatever happens to the caller."""
        return await run_to_completion(coro)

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
        self._begin_stop()
        self.state.last_updated = datetime.now(UTC)
        failed = self._relays_off()
        return await self._run_to_completion(self._finish_emergency_stop(source, failed))

    async def _finish_emergency_stop(self, source: str, failed: list[str]) -> dict[str, Any]:
        self.state.interlock_reason = "emergency_stop"
        failed = await self._finish_stop("EMERGENCY STOP", source, failed)
        await latch_durable()  # after the actuators: the commit must not delay them
        if failed:
            return {"status": "partial", "failed": failed, "engine": self.state.engine.value}
        logger.warning("Tractor EMERGENCY STOP: blade off, levers neutral, throttle idle")
        return {"status": "emergency_stop", "failed": [], "engine": self.state.engine.value}

    async def park(self) -> list[str]:
        """Safe outputs for a graceful shutdown: same writes as a stop, no latch.

        The PCA9685 holds its last pulse and the relays their last level when
        this process exits, so a deploy must leave them neutral/off -- without
        latching, so it does not need an operator clear afterwards.
        """
        self._begin_stop()
        failed = self._relays_off("shutdown")
        return await self._run_to_completion(self._finish_park(failed))

    async def _finish_park(self, failed: list[str]) -> list[str]:
        failed = await self._finish_stop("park", None, failed)
        # The process is about to exit and the chip keeps its last pulse: give a
        # slow (not hung) bus a bounded time to take the queued neutral.
        deadline = asyncio.get_running_loop().time() + self.park_drain_s
        while self._unconfirmed and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.02)
        return [name for name in failed if name in self._unconfirmed]

    async def clear_emergency(self) -> dict[str, Any]:
        unlatch_estop()
        self._deauthorize()  # a clear never restores the authorisation
        self.state.interlock_reason = None
        return self._ok()

    async def apply(self, command: TractorCommand, source: str = "operator") -> dict[str, Any]:
        """Apply a full command, honoring interlocks (rejections are collected)."""
        results: dict[str, Any] = {}
        epoch = self._stop_epoch
        results["throttle"] = await self.set_throttle(command.throttle, source=source)
        # A stop that landed meanwhile outranks the rest of this command.
        neutral = max(abs(command.left_lever), abs(command.right_lever)) <= LEVER_NEUTRAL_EPS
        if self._stop_epoch != epoch and not neutral:
            results["levers"] = self._reject(STOP_REQUESTED)
        else:
            results["levers"] = await self.set_levers(
                command.left_lever, command.right_lever, source=source
            )
        # Blade last: a reverse+blade-on command surfaces as a visible
        # "rejected" here rather than engaging then immediately auto-dropping.
        if self._stop_epoch != epoch and command.blade_engaged:
            results["blade"] = self._reject(STOP_REQUESTED)
        else:
            results["blade"] = await self.engage_blade(command.blade_engaged, source=source)
        return {"status": "applied", "results": results, "moving": self.state.moving}

    def get_state(self) -> TractorState:
        """A snapshot, with the interlock list and the tilt view filled in."""
        tilt = self.tilt_status()
        interlocks = [item for item, _ in self._gates()]
        # These change without any call into this service (a tilt, a reading
        # that stopped arriving): that is a state change too.
        view = ([(i.id, i.state, i.detail) for i in interlocks], tilt.model_dump(exclude={"age_s"}))
        if view != self._served_view:
            self._served_view = view
            self._touch()
        return self.state.model_copy(
            update={
                "interlocks": interlocks,
                "tilt": tilt,
                "tilt_protection_active": tilt.tilt_protection_active,
            }
        )


_tractor_service: TractorControlService | None = None


def get_tractor_service() -> TractorControlService:
    global _tractor_service
    if _tractor_service is None:
        _tractor_service = TractorControlService()
    return _tractor_service
