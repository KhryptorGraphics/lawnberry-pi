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
    clear_blockers,
    estop_active,
    latch_durable,
    latch_estop,
    unlatch_estop,
)

logger = logging.getLogger(__name__)

# Command names used in TractorInterlock.blocks.
ALL_COMMANDS = ["levers", "throttle", "blade_on", "starter", "authorize", "clear_emergency"]
PLATFORM_DISABLED = "Tractor platform is disabled in config/tractor.yaml (enabled: false)"
NOT_AUTHORIZED = "motors not authorized"
TILT_NOT_READING = "tilt sensor not reading — tilt protection inactive"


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

    # ----------------------------- interlocks -----------------------------

    def tilt_status(self) -> TiltStatus:
        """Tilt as the safety monitor sees it; unavailable when it is not reading."""
        if self.tilt_provider is not None:
            try:
                return self.tilt_provider()
            except Exception:
                logger.exception("tilt provider failed")
        return TiltStatus(limit_deg=self.tilt_limit_deg, detail=TILT_NOT_READING)

    def _gates(self) -> list[tuple[TractorInterlock, str]]:
        """Every gate on a command, evaluated now, with the refusal it produces.

        The ONE place the rules live: ``_blocker`` (which refuses commands) and
        ``get_state().interlocks`` (which the dashboard shows) both read this
        list. List order is the order refusals are reported in.
        """
        st = self._state
        tilt = self.tilt_status()
        tilt_tripped = "tilt_detected" in clear_blockers()
        rest_left = self._rest_remaining()
        levers_neutral = (
            abs(st.left_lever) <= LEVER_NEUTRAL_EPS and abs(st.right_lever) <= LEVER_NEUTRAL_EPS
        )

        def gate(
            gid: str,
            label: str,
            met: bool,
            blocks: list[str],
            ok: str,
            refusal: str,
            *,
            active: bool = True,
            inactive: str = "switched off in config/tractor.yaml",
            unmet_detail: str | None = None,
        ) -> tuple[TractorInterlock, str]:
            state = (GateState.MET if met else GateState.UNMET) if active else GateState.INACTIVE
            detail = {
                GateState.MET: ok,
                GateState.UNMET: unmet_detail or refusal,
                GateState.INACTIVE: inactive,
            }[state]
            item = TractorInterlock(
                id=gid,
                label=label,
                state=state,
                met=state is GateState.MET,
                blocks=blocks if active else [],
                detail=detail,
            )
            return item, refusal

        return [
            # Enforced by the routes (require_tractor_enabled), not by this
            # service: direct callers such as a mission are not gated by it.
            gate(
                "platform_enabled",
                "Platform enabled",
                self.enabled,
                ALL_COMMANDS,
                "enabled in config/tractor.yaml",
                PLATFORM_DISABLED,
            ),
            gate(
                "estop_clear",
                "E-stop clear",
                not estop_active(),
                ["levers", "throttle", "blade_on", "starter"],
                "no emergency stop is latched",
                "emergency stop active",
            ),
            gate(
                "authorized",
                "Authorised",
                st.authorized,
                # Motion only: levers to neutral and throttle to idle are the
                # safe direction and are never refused by this gate (_blocker).
                ["levers", "throttle", "blade_on", "starter"],
                "authorised: levers, throttle, blade-on and the starter are allowed",
                NOT_AUTHORIZED,
            ),
            gate(
                "blade_off",
                "Blade off",
                not st.blade_engaged,
                ["starter"],
                "blade/PTO is off",
                "blade/PTO must be disengaged to start",
                active=self.require_blade_off_to_start,
            ),
            gate(
                "levers_neutral",
                "Levers neutral",
                levers_neutral,
                ["starter"],
                "both drive levers are neutral",
                "drive levers must be neutral to start",
                active=self.require_levers_neutral_to_start,
            ),
            gate(
                "crank_rest",
                "Starter rested",
                rest_left <= 0,
                ["starter"],
                "the starter may be cranked",
                f"starter resting ({rest_left:.1f} s left)",
            ),
            gate(
                "engine_running",
                "Engine marked running",
                st.engine_running,
                ["blade_on"],
                "marked running (assumed: there is no engine-run sensor)",
                "engine must be running to engage blade",
                active=self.require_engine_running_for_blade,
            ),
            gate(
                "not_reversing",
                "Not reversing",
                not st.reversing,
                ["blade_on"],
                "not in reverse",
                "cannot engage blade while in reverse",
                active=self.disengage_blade_in_reverse,
            ),
            # A tilt trips the shared E-stop (which is what refuses commands)
            # and holds the clear; the same set clear_emergency_stop() reads.
            gate(
                "tilt",
                "Tilt within limit",
                not tilt_tripped,
                ["clear_emergency"],
                f"within the {tilt.limit_deg:g}° limit"
                if tilt.limit_deg is not None
                else "within the limit",
                "tilt_detected",
                active=tilt_tripped or tilt.tilt_protection_active,
                inactive=TILT_NOT_READING,
                unmet_detail="tilt limit exceeded: the E-stop is latched and cannot be cleared",
            ),
        ]

    def _blocker(self, command: str, *, safe: bool = False) -> tuple[TractorInterlock, str] | None:
        """The first unmet gate that blocks ``command`` at this service, with its refusal.

        ``safe`` marks a command in the safe direction (levers to neutral,
        throttle to idle): authorisation gates motion, so it does not block those.
        """
        for item, refusal in self._gates():
            if item.id == "platform_enabled":  # route-level; see _gates
                continue
            if safe and item.id == "authorized":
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

    def authorize(self) -> None:
        self.state.authorized = True
        self._touch()

    def revoke(self) -> None:
        self.state.authorized = False
        self._touch()
        self._end_crank("revoked")

    async def revoke_and_stop(self, source: str = "operator") -> list[str]:
        """Revoke, then both levers to neutral; returns the levers not confirmed.

        Authorisation gates motion, so a mower that loses it must not keep
        driving on the last lever command. Throttle and blade are left alone.
        """
        self.revoke()
        failed = await self._run_to_completion(self._servos_neutral(("left_lever", "right_lever")))
        self._touch()
        self._notify("levers", source, left=self.state.left_lever, right=self.state.right_lever)
        if failed:
            logger.error("Tractor revoke: neutral NOT CONFIRMED for: %s", ", ".join(failed))
        return failed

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
        neutral = abs(left) <= LEVER_NEUTRAL_EPS and abs(right) <= LEVER_NEUTRAL_EPS
        blocker = self._blocker("levers", safe=neutral)
        if blocker is not None:
            return self._reject(blocker[1])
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
        if not neutral and not self.state.authorized:  # revoked mid-write: neutral wins
            await self._apply_servo(self.left_lever, 0.0, "left_lever")
            await self._apply_servo(self.right_lever, 0.0, "right_lever")
            return self._reject(NOT_AUTHORIZED)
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
        idle = value <= 0.0
        blocker = self._blocker("throttle", safe=idle)
        if blocker is not None:
            return self._reject(blocker[1])
        await self._apply_servo(self.throttle, value, "throttle")
        if self.state.emergency_stop_active:  # E-stop landed mid-write: idle wins
            await self._apply_servo(self.throttle, 0.0, "throttle")
            return self._reject("emergency stop active")
        if not idle and not self.state.authorized:  # revoked mid-write: idle wins
            await self._apply_servo(self.throttle, 0.0, "throttle")
            return self._reject(NOT_AUTHORIZED)
        self._notify("throttle", source, throttle=self.state.throttle)
        return self._ok(throttle=self.state.throttle)

    async def engage_blade(self, on: bool, source: str = "operator") -> dict[str, Any]:
        if on:  # off is the safe direction: never gated
            blocker = self._blocker("blade_on")
            if blocker is not None:
                return self._reject(blocker[1])
        self.blade_pto.set(on)
        self.state.blade_engaged = bool(on)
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
        # Starter off and blade disengaged first, then mark engine off.
        self._end_crank("stop_engine")
        await self.engage_blade(False)
        self.state.engine = EngineState.OFF
        return self._ok(
            engine=self.state.engine.value,
            engine_state=self.state.engine_state.value,
            engine_kill_output=False,
            detail=(
                "No engine-kill output is fitted: only the software engine mark was set "
                "to off. Stop the engine at the mower."
            ),
        )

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
        self.state.authorized = False
        self._touch()
        # Crank bookkeeping only: its failure is covered by the relay write below.
        self._guarded("starter crank bookkeeping", lambda: self._end_crank(crank_end_reason), [])
        self._guarded("starter", lambda: self.starter.set(False), failed)
        if self._guarded("blade_pto", lambda: self.blade_pto.set(False), failed):
            self.state.blade_engaged = False
        return failed

    async def _servos_neutral(
        self, names: tuple[str, ...] = ("left_lever", "right_lever", "throttle")
    ) -> list[str]:
        """Both levers to neutral and the throttle to idle; returns the ones that failed.

        Writes straight to the bus (not through ``set_levers``, which refuses
        while latched). Each write has its own timeout and one retry.
        """
        failed: list[str] = []
        for name in names:
            actuator: ServoActuator = getattr(self, name)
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
        self._touch()  # after the last write, so neutral levers carry a newer stamp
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
        failed = self._relays_off("shutdown")
        failed += await self._run_to_completion(self._servos_neutral())
        self._touch()  # after the last write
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
