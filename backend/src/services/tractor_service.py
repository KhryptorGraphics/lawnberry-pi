"""Zero-turn mower actuation service (Toro TimeCutter, twin-lever hydrostatic drive).

Coordinates the mower's actuators through a PCA9685 I2C PWM driver (left/right
drive-lever + throttle servos) and one GPIO relay (blade PTO), enforcing the standard
interlocks:

- **No starter, no crank** (owner rulings R4/R19): software cannot crank the engine. A
  person starts it with the key; ``engine_running`` is inferred from the INA3221 charging
  voltage once ``engine_running_voltage`` is calibrated, and the ``engine_running`` gate
  refuses blade-on and missions until then.
- **Authorisation gates motion**: a lever command off neutral, a throttle command above
  idle and blade-on are refused until the operator authorises. The safe direction (levers
  to neutral, throttle to idle, blade off, revoke, E-stop) never needs it. An E-stop
  revokes it and clearing the stop does not restore it; ``revoke_and_stop`` also
  neutralises the levers.
- **Blade/PTO**: engages only with the engine running and not in reverse;
  commanding both levers back into reverse auto-disengages the blade (Reverse
  Operation System). Reverse is deliberately both levers back together -- a
  single lever back is a routine pivot turn, not reverse.
- **Hand-engaged blade**: stays on only while the person's commands (or the page's "still
  here", ``hold_blade``) keep coming; when they stop it goes off with the levers and the
  throttle. A mission's blade follows the mission.
- **Peer loss** (``interlocks.stop_on_peer_loss``, owner ruling R36): losing the other
  controller's heartbeat revokes the authorisation and stops the mower (``stop_for_peer_loss``).
- **E-stop**: the blade relay drops first, then both levers to neutral and the throttle
  to idle -- the engine keeps running (nothing can stop it from software). The
  latch is the shared one in ``safety.estop_handler``; this service holds no
  E-stop state of its own. The servo writes run in their own task, so a stop
  raised by the very task the latch cancels (a mission, the AI loop) still
  completes.
- **Actuation self-check** (``tractor_supervision``): reads the PCA9685 back every
  ``actuation_supervision.interval_ms``; only a clean check feeds the watchdog's actuation
  heartbeat, and a failed one is reported by the ``actuation_verified`` gate. A board that
  reads back its power-on state (a brown-out) is set up again with the E-stop latched (R11).
- **Obstacle limiter** (``attach_motion_limiter``): a limited source's command is capped at
  the lever chokepoint, and a hold also stands down a command already in force
  (``hold_command_in_force``, R9). A person's commands are limited only with
  ``apply_to_manual: true``.
- **Shutdown**: ``park()`` writes the same safe outputs without latching; the
  PCA9685 holds its last pulse, so a stopping process must leave it neutral.

Only SIM_MODE simulates. On the mower an output that cannot be opened or written is a fault:
authorise is refused naming it, and a stop that could not write it is not confirmed.
"""

from __future__ import annotations

import asyncio
import logging
import math
import secrets
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from ..core.config_loader import ConfigFileError, read_local_limits
from ..core.simulation import is_simulation_mode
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
    levers_neutral_or_estop,
    unlatch_estop,
)
from ..safety.obstacle_stop import MANUAL_SOURCES, limit_pair
from ..safety.tractor_safety_monitor import unmonitored_tilt
from .controller_link_config import link_settings, load_controllers_config
from .tractor_attestation import TractorAttestationMixin
from .tractor_config import (
    ServoSettings,
    TractorConfigError,
    load_tractor_config,
    uncalibrated_message,
    validate_tractor_config,
)
from .tractor_gates import (
    ALL_COMMANDS,
    NOT_AUTHORIZED,
    PLATFORM_DISABLED,
    STOP_NOT_CONFIRMED,
    build_gates,
)
from .tractor_stop import SERVOS, TractorStopMixin
from .tractor_supervision import TractorSupervisionMixin
from .tractor_wiring import UnassignedRelay, i2c_bus_fault, make_relay

__all__ = [
    "ALL_COMMANDS",
    "TractorConfigError",
    "NOT_AUTHORIZED",
    "PLATFORM_DISABLED",
    "THROTTLE_IDLE_EPS",
    "TractorControlService",
    "get_tractor_service",
]

logger = logging.getLogger(__name__)

NON_FINITE = "command is not a finite number"
STOP_REQUESTED = "a stop was requested"
# The label of the writes that stand down a command in force (hold_command_in_force).
MOTION_HOLD_SOURCE = "motion_hold"
# Throttle at or below this is idle (1 % of travel). Tune on the machine.
THROTTLE_IDLE_EPS = 0.01


def _navigation_mode() -> Any:
    """The navigation mode now; None while no navigation service exists."""
    from .navigation_service import NavigationService  # lazy: it imports this module

    nav = NavigationService._instance
    return None if nav is None else nav.navigation_state.navigation_mode


def _servo_cal(s: ServoSettings) -> ServoCalibration:
    return ServoCalibration(
        channel=s.channel,
        us_min=s.us_min,
        us_center=s.us_center,
        us_max=s.us_max,
        bidirectional=s.bidirectional,
    )


class TractorControlService(TractorStopMixin, TractorSupervisionMixin, TractorAttestationMixin):
    """Actuation + interlock coordinator for the zero-turn mower.

    The stop / neutral machinery is in ``tractor_stop.TractorStopMixin`` and the actuation
    self-check in ``tractor_supervision.TractorSupervisionMixin``; the state they work on is
    set up here. There is no starter and no crank (owner rulings R4/R19): the engine is
    started by a person with the key, and ``engine_running`` is inferred from the charging
    voltage, never commanded.

    Every accepted actuation notifies an optional ``on_change`` callback
    (see ``_notify``) so the W1 capture service can log ``commands.jsonl``
    without polling; the emergency-stop path logs its safing values once,
    after the servos.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        """Raises ``TractorConfigError`` (every problem listed) for an invalid config;
        ``get_tractor_service`` turns that into a disabled service (``misconfigured``)."""
        cfg = config if config is not None else load_tractor_config()
        s = self.settings = validate_tractor_config(cfg)
        # Why the file was refused (set only by ``misconfigured_service``).
        self.misconfigured: str | None = None
        self._pca9685 = PCA9685Driver(dict(s.pca9685))
        # The servo board's bus (config/tractor.yaml pca9685.bus); checked in initialize().
        self.servo_bus = int(s.pca9685.get("bus", 1))
        # Why the servo board cannot be reached over I2C (the bus is not enabled on this
        # computer, or nothing answers at its address on it); None when it can, and in simulation.
        self.i2c_fault: str | None = None

        # PCA9685 channels are 0-indexed.
        self.left_lever = ServoActuator("left_lever", _servo_cal(s.left_lever))
        self.throttle = ServoActuator("throttle", _servo_cal(s.throttle))
        self.right_lever = ServoActuator("right_lever", _servo_cal(s.right_lever))

        # No default pins: an unassigned relay never opens a GPIO (tractor_wiring). There is
        # no starter relay (R4/R19): software cannot crank the engine.
        self.blade_pto = make_relay(
            "blade_pto", {"gpio": s.blade_pto.gpio, "active_high": s.blade_pto.active_high}
        )
        # R23/R14: energise to run, so a dropped pin or a dead process stops the engine.
        self.engine_kill = make_relay(
            "engine_kill", {"gpio": s.engine_kill.gpio, "active_high": s.engine_kill.active_high}
        )
        relays = (self.blade_pto, self.engine_kill)
        self.unassigned_relays = {r.name: r for r in relays if isinstance(r, UnassignedRelay)}
        self._gpio_relays = [r for r in relays if isinstance(r, RelayActuator)]
        # Enforced on a real machine only: simulation drives no GPIO at all.
        self.not_wired = {n: r.fault for n, r in self.unassigned_relays.items() if not r.simulated}
        # Why "neutral" may be a command to drive: nobody measured the pulses at the mower.
        self.calibration_fault = None if is_simulation_mode() else uncalibrated_message(s)
        # Peer failsafe (R36): why losing the other controller could not be noticed. A simulated
        # backend has a simulated peer.
        self.stop_on_peer_loss = s.stop_on_peer_loss
        self.peer_link_fault = (
            link_settings(load_controllers_config()).fault
            if s.stop_on_peer_loss and not is_simulation_mode()
            else None
        )
        # Why its link allows no motion now (attach_peer_link).
        self._peer_refusal: Callable[[], str | None] | None = None
        # Why nothing would end this process if it hung (attach_outputs_guard).
        self._guard_refusal: Callable[[], str | None] | None = None
        # The platform is not enabled while a relay it would drive has no pin, a servo no
        # measured pulses or the peer failsafe no heartbeat.
        self.configured_enabled = s.enabled
        self.enabled = self.configured_enabled and not (
            self.not_wired or self.calibration_fault or self.peer_link_fault
        )
        for relay in self._gpio_relays:
            relay.required = self.enabled
        # Longest one safing PWM write may take before it counts as failed, so a
        # hung I2C bus cannot hold up the other channels. Tune on the machine.
        self.safing_write_timeout_s = s.safing_write_timeout_s
        # A stop that was not confirmed is re-asserted this often, for this long.
        self.stop_retry_interval_s = s.stop_retry_interval_s
        self.stop_retry_max_s = s.stop_retry_max_s
        # A park (shutdown) waits this long for a slow neutral to land.
        self.park_drain_s = s.park_drain_s
        self._safing_tasks: set[asyncio.Task] = set()
        # Command deadman (config/tractor.yaml command_deadman): a lever or throttle
        # command off neutral is in force for its hold only, then back to neutral/idle.
        self.default_hold_s = s.default_hold_s
        self.max_hold_s = s.max_hold_s
        self._lever_deadline: float | None = None  # time.monotonic()
        self._throttle_deadline: float | None = None
        # The same for a blade a person engaged: off unless their commands keep coming.
        self._blade_deadline: float | None = None
        self._blade_hold_s = 0.0  # the hold last given to it (for the reason)
        self._blade_engagement: int | None = None  # names one hand engagement (hold_blade)
        self._blade_mode: Any = None  # the navigation mode it was engaged in
        self._deadman_task: asyncio.Task | None = None
        self._deadman_wake: asyncio.Event | None = None
        # Hooks the navigation / obstacle layers attach (see attach_blade_permit,
        # attach_motion_limiter).
        self._blade_permits: list[tuple[str, Callable[[], str | None]]] = []
        self.motion_limiter: Any = None
        # The source of the lever command in force and of the blade-on in force (None when
        # nothing is): what hold_command_in_force asks the limiter about.
        self._lever_source: str | None = None
        self._blade_source: str | None = None
        # Counts every loss of authorisation, so a write that straddles a
        # revoke-then-authorise still sees that it was revoked.
        self._revoke_epoch = 0
        # Counts every stop: a command that straddles one must not win.
        self._stop_epoch = 0
        self._stops_running = 0
        # Every accepted lever command is counted, and a pivot, an arc or a
        # forward/reverse flip is stamped: the heading estimator only samples the
        # levers, so a turn between two samples is reported here (no behaviour change).
        self.lever_command_seq = 0
        self.non_straight_seq = 0  # lever_command_seq of the last non-straight command
        self.last_non_straight_command_at: float | None = None  # time.monotonic()
        self._last_straight: str | None = None  # "forward" | "reverse"
        self._unconfirmed: set[str] = set()  # outputs a stop could not confirm safe
        self._retry_task: asyncio.Task | None = None
        self._safe_us = {name: getattr(self, name).command(0.0) for name in SERVOS}
        self._clock: Callable[[], float] = time.monotonic  # injectable for tests

        # R4/R19: the engine-running signal (INA3221 charging voltage) is uncalibrated until
        # the owner measures it; main.py sets the threshold from config/limits.yaml.
        self.engine_running_voltage: float | None = None
        self.engine_running_sustain_s: float = 0.0
        self._engine_above_since: float | None = None
        self._engine_judged_at: float | None = None
        self.require_engine_running_for_blade = s.require_engine_running_for_blade
        self.disengage_blade_in_reverse = s.disengage_blade_in_reverse
        # Operator attestation (R17): off until the lifespan arms it (tractor_attestation).
        self._init_attestation()

        # Safe initial state: both levers neutral, blade off, engine unknown (no crank, no
        # engine-run switch: the mark follows the charging voltage once it is calibrated).
        self._state = TractorState(enabled=self.enabled)
        # Set by main.py (config/limits.yaml) and by the safety monitor when it
        # starts. Without a provider, tilt is reported unavailable.
        self.tilt_limit_deg: float | None = None
        self.tilt_provider: Callable[[], TiltStatus] | None = None
        self._served_view: Any = None  # interlock states + tilt last returned by get_state()
        # Capture-stream hook; called on_change(kind, values, source) after every
        # accepted actuation. None when nothing subscribed.
        self.on_change: Callable[[str, dict[str, Any], str], None] | None = None
        # When the last of those was accepted (time.monotonic()) and from whom; None until then.
        self.last_command: tuple[float, str] | None = None
        # Why blade-on stays refused after an E-stop clear the tilt monitor could
        # not vouch for (see clear_emergency); None while nothing holds it.
        self.blade_hold: str | None = None
        # Actuation self-check (tractor_supervision): its clean cycle is the watchdog's
        # actuation heartbeat; required once started.
        self.supervise_interval_s = s.supervise_interval_s
        self.supervision_required = False
        self._heartbeat: Callable[[], None] | None = None
        self._supervise_task: asyncio.Task | None = None
        self._supervision_fault: str | None = None
        self.initialized = False

    @property
    def state(self) -> TractorState:
        """Live state; ``emergency_stop_active`` is a view of the shared latch."""
        self._state.emergency_stop_active = estop_active()
        return self._state

    def _touch(self) -> None:
        self._state.last_updated = datetime.now(UTC)

    # ----------------------------- interlocks -----------------------------

    @property
    def engine_signal_uncalibrated(self) -> bool:
        """True while ``engine_running_voltage`` is unset: the engine mark cannot be judged."""
        return self.engine_running_voltage is None

    def note_charging_voltage(self, voltage: float | None) -> None:
        """Judge the engine from the INA3221 charging voltage (R4/R19).

        At or above ``engine_running_voltage`` for ``engine_running_sustain_s`` the mark turns
        running; below it, off. None: no fresh reading, so the engine is unknown, which is never
        running. No threshold (null) means no judgement: the state keeps the last mark and
        ``engine_detail`` says the signal is not calibrated.
        """
        st = self._state
        st.engine_voltage_v = None if voltage is None else round(float(voltage), 2)
        if self.engine_running_voltage is None:
            st.engine_detail = "engine-running signal not calibrated"
            return
        if voltage is None:
            self._engine_above_since = None
            st.engine_detail = "engine state unknown: no fresh charging-voltage reading"
            if st.engine is EngineState.RUNNING:
                st.engine = EngineState.OFF
                self._touch()
            return
        now = self._clock()
        self._engine_judged_at = now
        running = float(voltage) >= self.engine_running_voltage
        if not running:
            self._engine_above_since = None
            if st.engine is EngineState.RUNNING:
                st.engine = EngineState.OFF
                st.engine_detail = (
                    f"charging voltage {float(voltage):.1f} V is below "
                    f"{self.engine_running_voltage:.1f} V"
                )
                self._touch()
            return
        if self._engine_above_since is None:
            self._engine_above_since = now
        if st.engine is EngineState.RUNNING:
            return
        if now - self._engine_above_since >= self.engine_running_sustain_s:
            st.engine = EngineState.RUNNING
            st.engine_detail = (
                f"charging voltage {float(voltage):.1f} V held at or above "
                f"{self.engine_running_voltage:.1f} V"
            )
            self._touch()

    def engine_evidence_age_s(self) -> float | None:
        """Seconds since a fresh charging voltage last judged the engine; None: never judged."""
        at = self._engine_judged_at
        return None if at is None else self._clock() - at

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
        """Stamp the command and fire the capture hook. Logging must never break actuation."""
        self.last_command = (time.monotonic(), source)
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
        # The bus first (a clearer cause than the driver's OSError); then a board that does not
        # answer on a bus that exists. A test double for the driver has no reason to give.
        self.i2c_fault = i2c_bus_fault(self.servo_bus) or getattr(
            self._pca9685, "unavailable_reason", None
        )
        if self.i2c_fault:
            logger.error("Tractor servo board unreachable: %s", self.i2c_fault)
        # Park everything safely: relays off, levers centered, throttle idle. An output that is
        # not there is an unconfirmed stop, not a crash: motion and authorise stay refused, the
        # gates name it, and the stop is retried.
        for relay in self._gpio_relays:
            relay.required = True
        failed: list[str] = []
        self._begin_stop()
        try:
            # Energise-to-run: a process that crashed while asserting it left the engine kill
            # relay closed, so park it open (the engine may then be started by hand).
            self._engine_kill_off(failed)
            self._blade_off(failed)
            if self.i2c_fault:
                failed += SERVOS
            else:
                for name in SERVOS:
                    await self._apply_servo(getattr(self, name), 0.0, name)
        finally:
            self._end_stop(failed)
        self.initialized = True

    # ------------------------------ relay pins ------------------------------

    def check_relays(self) -> str | None:
        """Read every relay pin back (opening it if need be); the pins that fail, else None."""
        return "; ".join(f for r in self._gpio_relays if (f := r.verify())) or None

    @property
    def relays_simulated(self) -> bool:
        return any(r.simulated for r in self._gpio_relays)

    @property
    def relay_fault(self) -> str | None:
        """The relay pins that failed when they were last used (the ``relay_pins`` gate)."""
        return "; ".join(r.fault for r in self._gpio_relays if r.fault) or None

    def _engine_kill_off(self, failed: list[str]) -> None:
        if self._guarded("engine_kill", lambda: self.engine_kill.set(False), failed):
            self._confirmed("engine_kill")

    # ------------------------------ peer failsafe ------------------------------

    def attach_outputs_guard(self, refusal: Callable[[], str | None]) -> None:
        """``refusal()`` says why the outputs guard does not protect this backend, else None."""
        self._guard_refusal = refusal

    def attach_peer_link(self, refusal: Callable[[], str | None]) -> None:
        """``refusal()`` says why the other controller's heartbeat allows no motion, else None."""
        self._peer_refusal = refusal

    def peer_link_refusal(self) -> str | None:
        """Why the peer failsafe refuses motion now (the ``peer_link`` gate); None when off."""
        if not self.stop_on_peer_loss:
            return None
        if self._peer_refusal is None:
            return "the controller link has not been started"
        return self._peer_refusal()

    async def stop_for_peer_loss(self) -> list[str]:
        """The other controller is lost: revoke, then engine-kill relay and blade off, levers
        neutral, throttle idle (D3; the engine is shut off on a controller fault, D5).

        Returns the outputs not confirmed. No E-stop is latched: the ``peer_link`` gate refuses
        authorise until the link is back and a person re-arms it.
        """
        logger.critical("The other controller is lost: revoking the authorisation and stopping")
        self.revoke("peer_lost")
        return await self._engine_off_and_stop("peer_failsafe")

    async def _engine_off_and_stop(self, source: str) -> list[str]:
        failed: list[str] = []
        self._begin_stop()
        self._engine_kill_off(failed)
        self._end_stop(failed)
        return failed + await self.safe_stop(source)

    # ----------------------------- helpers -------------------------------

    def authorize(self) -> dict[str, Any]:
        """Authorise motion. Refused while the E-stop is latched, a stop interlock is active, or
        an output cannot be driven (the relay pins are read back first)."""
        if self.enabled:
            self.check_relays()
        blocker = self._blocker("authorize")
        if blocker is not None:
            return self._reject(blocker[1])
        self.state.authorized = True
        self.state.blade_dropped_reason = None
        return self._ok(authorized=True)

    def _deauthorize(self, why: str | None = None) -> None:
        """Drop the authorisation; with ``why``, also park whatever is driving, synchronously.

        Every operator attestation goes with it (R17): an E-stop, a revoke and a clear all
        pass here."""
        self.state.authorized = False
        self._revoke_epoch += 1
        self.void_attestation("emergency stop" if estop_active() else (why or "deauthorised"))
        self._touch()
        if why is not None and _tractor_service is self:
            halt_autonomy(why)

    def revoke(self, why: str = "revoked") -> None:
        self._deauthorize(why)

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

        SIM_MODE is a no-op inside the driver, so the commanded state is still
        tracked. A board that is missing on the mower raises here (the driver
        would accept the pulse and write nothing), and a failed write is
        deliberately NOT caught: it propagates to the caller (interlocks,
        ``emergency_stop``) so a fault is visible instead of a false "ok".
        """
        if self.i2c_fault:
            raise RuntimeError(f"servo board: {self.i2c_fault}")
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
        self,
        left: float,
        right: float,
        source: str = "operator",
        duration_ms: int | None = None,
    ) -> dict[str, Any]:
        """Command both drive levers together, for a bounded hold.

        The single chokepoint for lever commands: ``set_left_lever``,
        ``set_right_lever`` and ``apply()`` all funnel through here, so the
        e-stop guard, the command deadman and the reverse-entry blade
        auto-disengage exist in exactly one place instead of being duplicated
        per entry point.

        A command off neutral stays in force for ``duration_ms`` (clamped to
        ``command_deadman.max_hold_ms``; default ``default_hold_ms``): unless it
        is refreshed, the deadman returns both levers to neutral (``hold_ms`` in
        the reply says how long it holds).
        """
        if not (math.isfinite(left) and math.isfinite(right)):
            return self._reject(NON_FINITE)  # NaN would clamp to full travel
        # A lever inside the neutral band is commanded to exactly neutral.
        left = 0.0 if abs(left) <= LEVER_NEUTRAL_EPS else left
        right = 0.0 if abs(right) <= LEVER_NEUTRAL_EPS else right
        limit = self._assess_limit(source)
        limited = False
        if limit is not None:
            held = limit[0] <= 0.0
            # A hold is levers neutral, reverse included, and the blade off (obstacle STOP).
            capped = (0.0, 0.0) if held else limit_pair(left, right, limit[0])
            limited = capped != (left, right)
            left, right = (0.0 if abs(v) <= LEVER_NEUTRAL_EPS else v for v in capped)
            if held and self.state.blade_engaged:
                logger.warning("Motion held for %s (%s): blade off", source, limit[1])
                await self._drop_blade(source)
        neutral = left == 0.0 and right == 0.0
        blocker = self._blocker("levers", safe=neutral)
        if blocker is not None:
            return self._reject(blocker[1])
        epoch = self._epoch()
        hold_s = self._hold_s(duration_ms)
        self._note_lever_command(left, right)  # at acceptance: the servos move from here on
        self._lever_source = None if neutral else source  # whose command is in force
        # Reverse Operation System: if this command would put both levers back
        # (reverse) while the blade is engaged, drop the blade first -- before
        # moving the levers. A single lever going negative is a pivot turn,
        # not reverse; see TractorState.reversing.
        would_reverse = left < -LEVER_NEUTRAL_EPS and right < -LEVER_NEUTRAL_EPS
        if would_reverse and self.state.blade_engaged and self.disengage_blade_in_reverse:
            logger.info("ROS: disengaging blade before entering reverse")
            if not await self._drop_blade(source):
                return self._reject("blade not confirmed off: reverse refused")
        if neutral:
            self._lever_deadline = None
            self._operator_seen(source, self.max_hold_s)
        else:
            # Armed BEFORE the writes: if the second write fails the first lever
            # may already have moved, and the deadman must still bring it back.
            self._arm_deadman("levers", hold_s, source)
        await self._apply_servo(self.left_lever, left, "left_lever")
        await self._apply_servo(self.right_lever, right, "right_lever")
        # The PWM writes yield on hardware; an E-stop or a revoke that landed
        # meanwhile must win, so re-assert neutral after our own last write.
        # (A revoke followed by an authorise inside the write still counts.)
        if not neutral and (stopped := self._stopped_since(epoch)):
            self._lever_deadline = None
            await self._apply_servo(self.left_lever, 0.0, "left_lever")
            await self._apply_servo(self.right_lever, 0.0, "right_lever")
            return self._reject(stopped)
        self._notify("levers", source, left=self.state.left_lever, right=self.state.right_lever)
        extra: dict[str, Any] = {}
        if limit is not None:
            extra = {
                "limited": limited,
                "speed_cap_mps": limit[2],
                "limit_reason": limit[1] if limited else None,
            }
        reply = self._ok(
            left_lever=self.state.left_lever,
            right_lever=self.state.right_lever,
            moving=self.state.moving,
            hold_ms=None if neutral else round(hold_s * 1000),
            **extra,
        )
        if limit is not None and limit[0] <= 0.0:
            # Held: the state says why the levers stay at neutral, as for a stand-down (R9).
            self.state.interlock_reason = f"motion held: {limit[1] or 'motion held'}"
        return reply

    def _note_lever_command(self, left: float, right: float) -> None:
        """Count an accepted lever command and stamp it when it is not a straight line."""
        from ..nav.heading_estimator import STRAIGHT, HeadingConfig, Motion, classify_levers

        self.lever_command_seq += 1
        motion = classify_levers(left, right, HeadingConfig())
        flipped = motion in STRAIGHT and self._last_straight not in (None, motion.value)
        if motion in STRAIGHT:
            self._last_straight = motion.value
        if flipped or motion in (Motion.PIVOT, Motion.ARC, Motion.UNKNOWN):
            self.non_straight_seq = self.lever_command_seq
            self.last_non_straight_command_at = time.monotonic()

    async def _set_one_lever(
        self, field: str, value: float, source: str, duration_ms: int | None
    ) -> dict[str, Any]:
        """One lever. Neutral for ONE lever is the safe direction whatever the other
        is doing, so it is written in every gate state (a stop that failed on both
        levers must not leave each waiting for the other)."""
        if math.isfinite(value) and abs(value) <= LEVER_NEUTRAL_EPS:
            st = self.state  # one lever to neutral with the other still driving is a pivot
            pair = (0.0, st.right_lever) if field == "left_lever" else (st.left_lever, 0.0)
            self._note_lever_command(*pair)
            if pair == (0.0, 0.0):
                self._lever_deadline = None  # nothing left for the deadman to return
            failed = await self._servos_neutral((field,))
            if failed:  # the neutral stays queued; the E-stop holds and retries it
                await self._hold_unconfirmed(failed, f"neutral_not_confirmed:{source}")
                return {"status": "partial", "failed": failed, "reason": STOP_NOT_CONFIRMED}
            self._operator_seen(source, self.max_hold_s)
            st = self.state
            self._notify("levers", source, left=st.left_lever, right=st.right_lever)
            return self._ok(left_lever=st.left_lever, right_lever=st.right_lever, moving=st.moving)
        st = self.state
        pair = (value, st.right_lever) if field == "left_lever" else (st.left_lever, value)
        return await self.set_levers(*pair, source=source, duration_ms=duration_ms)

    async def set_left_lever(
        self, value: float, source: str = "operator", duration_ms: int | None = None
    ) -> dict[str, Any]:
        return await self._set_one_lever("left_lever", value, source, duration_ms)

    async def set_right_lever(
        self, value: float, source: str = "operator", duration_ms: int | None = None
    ) -> dict[str, Any]:
        return await self._set_one_lever("right_lever", value, source, duration_ms)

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

    async def set_throttle(
        self, value: float, source: str = "operator", duration_ms: int | None = None
    ) -> dict[str, Any]:
        """Command the throttle for a bounded hold (see ``set_levers``), then back to idle."""
        if not math.isfinite(value):
            return self._reject(NON_FINITE)
        idle = value <= THROTTLE_IDLE_EPS
        value = 0.0 if idle else value  # negative or tiny: exactly idle
        blocker = self._blocker("throttle", safe=idle)
        if blocker is not None:
            return self._reject(blocker[1])
        epoch = self._epoch()
        hold_s = self._hold_s(duration_ms)
        if idle:
            self._throttle_deadline = None
            self._operator_seen(source, self.max_hold_s)
        else:
            self._arm_deadman("throttle", hold_s, source)
        await self._apply_servo(self.throttle, value, "throttle")
        if not idle and (stopped := self._stopped_since(epoch)):  # idle wins
            self._throttle_deadline = None
            await self._apply_servo(self.throttle, 0.0, "throttle")
            return self._reject(stopped)
        self._notify("throttle", source, throttle=self.state.throttle)
        return self._ok(
            throttle=self.state.throttle, hold_ms=None if idle else round(hold_s * 1000)
        )

    # ----------------------------- command deadman -----------------------------

    def _hold_s(self, duration_ms: int | None) -> float:
        """Effective hold of a command: its ``duration_ms`` clamped to the maximum."""
        if duration_ms is None or duration_ms <= 0:
            return self.default_hold_s
        return min(duration_ms / 1000.0, self.max_hold_s)

    def _arm_deadman(self, which: str, hold_s: float, source: str) -> None:
        deadline = time.monotonic() + hold_s
        if which == "levers":
            self._lever_deadline = deadline
        elif which == "throttle":
            self._throttle_deadline = deadline
        if self._holds_blade(source):  # the same instant, so blade and levers go together
            self._blade_deadline, self._blade_hold_s = deadline, hold_s
        if not self.deadman_armed:
            return
        if self._deadman_task is None or self._deadman_task.done():
            self._deadman_wake = asyncio.Event()
            self._deadman_task = asyncio.get_running_loop().create_task(self._deadman_loop())
        elif self._deadman_wake is not None:
            self._deadman_wake.set()  # an earlier deadline may just have been armed

    def _holds_blade(self, source: str) -> bool:
        """Whether a command from ``source`` keeps the blade on: a person's, for a blade a person
        engaged, in the navigation mode it was engaged in."""
        return (
            source in MANUAL_SOURCES
            and self.state.blade_engaged
            and self._blade_source in MANUAL_SOURCES
            and _navigation_mode() == self._blade_mode
        )

    def _operator_seen(self, source: str, hold_s: float) -> None:
        """An accepted command that needs no hold of its own (neutral, idle, blade-on)."""
        self._arm_deadman("blade", hold_s, source)

    def _disarm_deadman(self) -> None:
        """A stop writes neutral/idle/blade-off itself: nothing is left for the deadman."""
        self._lever_deadline = None
        self._throttle_deadline = None
        self._blade_deadline = None

    def _holds(self) -> list[float]:
        holds = (self._lever_deadline, self._throttle_deadline, self._blade_deadline)
        return [d for d in holds if d is not None]

    @property
    def deadman_armed(self) -> bool:
        return bool(self._holds())

    async def _deadman_loop(self) -> None:
        """Sleep until the earliest hold runs out, then return it to neutral / idle / off."""
        try:
            while holds := self._holds():
                wait = min(holds) - time.monotonic()
                if wait > 0:
                    wake = self._deadman_wake
                    assert wake is not None
                    wake.clear()
                    try:
                        await asyncio.wait_for(wake.wait(), timeout=wait)
                    except TimeoutError:
                        pass
                    continue
                await self._expire_due()
        except asyncio.CancelledError:
            raise
        except Exception:
            # A dead deadman is a silent hazard: fail safe instead.
            logger.exception("Command deadman crashed -> emergency stop")
            await self.emergency_stop("deadman")

    async def _expire_due(self) -> None:
        """Return whatever ran past its hold to neutral / idle / off; escalate if it will not
        go. The blade first: it needs no bus."""
        now = time.monotonic()
        names: tuple[str, ...] = ()
        if self._lever_deadline is not None and now >= self._lever_deadline:
            self._lever_deadline = None  # act once, then escalate rather than retry
            names += ("left_lever", "right_lever")
            self._note_lever_command(0.0, 0.0)
            logger.warning("Command deadman: lever command expired -> neutral")
        if self._throttle_deadline is not None and now >= self._throttle_deadline:
            self._throttle_deadline = None
            names += ("throttle",)
            logger.warning("Command deadman: throttle command expired -> idle")
        if self._blade_deadline is not None and now >= self._blade_deadline:
            await self._operator_gone()
        if not names:
            return
        failed = await self._servos_neutral(names)
        st = self.state
        if "throttle" in names:
            self._notify("throttle", "deadman", throttle=st.throttle)
        if "left_lever" in names:
            self._notify("levers", "deadman", left=st.left_lever, right=st.right_lever)
        self._touch()
        if failed:  # the neutral stays queued; the E-stop holds and retries it
            logger.critical("Command deadman could not neutralise %s -> emergency stop", failed)
            await self._hold_unconfirmed(failed, "deadman:" + ",".join(failed))

    async def _operator_gone(self) -> None:
        """Nothing from the person who engaged the blade for its hold: blade off.

        An attestation they gave and nothing has used yet goes too: a client that comes back
        repeating its last blade-on must not engage it again.
        """
        self._blade_deadline = None
        if not self.state.blade_engaged:
            return
        why = f"no command from the operator for {self._blade_hold_s:.1f} s"
        logger.warning("Command deadman: %s -> blade off", why)
        self.state.blade_dropped_reason = why
        if self._attestation_pending is not None:
            self._attestation_pending = None
            self._attestation_void_reason = why
        await self._drop_blade("deadman")

    async def _drop_blade(self, source: str) -> bool:
        """Blade off now. False when the relay did not confirm it: the E-stop is then latched
        and keeps retrying."""
        failed: list[str] = []
        self._blade_off(failed)
        if not failed:
            self._blade_source = self._blade_deadline = None
        self._notify("blade", source, blade=self.state.blade_engaged)
        if failed:
            await self._hold_unconfirmed(failed, f"blade_off_not_confirmed:{source}")
        return not failed

    async def _hold_unconfirmed(self, failed: list[str], reason: str) -> None:
        """Outputs that did not take their safe value: latch the E-stop, which retries them."""
        if estop_active():
            self._begin_stop()
            self._end_stop(failed)
        else:
            await self.emergency_stop(reason)

    async def engage_blade(
        self, on: bool, source: str = "operator", duration_ms: int | None = None
    ) -> dict[str, Any]:
        """Blade on or off. Off is the safe direction: never gated.

        A blade a person engages stays on for ``duration_ms`` (default and maximum
        ``command_deadman.max_hold_ms``) after their last command, whichever it was. The reply's
        ``engagement`` names it for ``hold_blade``.
        """
        if not on:
            if await self._drop_blade(source):
                return self._ok(blade_engaged=False)
            return {"status": "partial", "failed": ["blade_pto"], "reason": STOP_NOT_CONFIRMED}
        blocker = self._blocker("blade_on")
        if blocker is not None and blocker[0].id == "blade_permit":
            # Refuse AND drop, for every source (NAV-05): an operator's repeated ON
            # must not undo the stand-down an autonomous run made.
            return await self._refuse_blade(blocker[1], source)
        if blocker is not None:
            return self._reject(blocker[1])
        if (hold := self._motion_hold(source)) is not None:
            # Refuse AND drop: an obstacle can appear while the blade already turns.
            return await self._refuse_blade(f"motion held: {hold}", source)
        engaging = not self.state.blade_engaged
        try:
            self.blade_pto.set(True)
        except Exception as exc:  # it may have engaged all the same: take it back
            logger.error("Blade-on failed: %s", exc)
            await self._drop_blade(source)
            return self._reject(f"blade not engaged: {exc}")
        self.state.blade_engaged = True
        self.state.blade_dropped_reason = None
        by_hand = source in MANUAL_SOURCES
        if engaging or not by_hand or self._blade_source not in MANUAL_SOURCES:
            self._blade_engagement = secrets.randbits(32) if by_hand else None
            self._blade_mode = _navigation_mode() if by_hand else None
        self._blade_source = source  # whose blade-on is in force
        if engaging:  # R17: a new engagement takes the attestation given for it
            self._take_attestation_for_blade(source)
        self._notify("blade", source, blade=True)
        if not by_hand:
            self._blade_deadline = None  # it follows the run that engaged it
            return self._ok(blade_engaged=True)
        self._operator_seen(source, self._hold_s(duration_ms) if duration_ms else self.max_hold_s)
        return self._ok(blade_engaged=True, engagement=self._blade_engagement)

    def hold_blade(self, engagement: int) -> dict[str, Any]:
        """The page that engaged the blade is still there: it stays on ``max_hold_ms`` more.

        It never switches the blade on, and is refused once the engagement it names is over (a
        stop, a lapse, a run that took the blade over) or the navigation mode changed.
        """
        if engagement != self._blade_engagement or not self._holds_blade("operator"):
            return {"status": "rejected", "reason": "this blade engagement is over"}
        self._operator_seen("operator", self.max_hold_s)
        return {"status": "ok", "blade_engaged": True, "engagement": engagement}

    async def _refuse_blade(self, reason: str, source: str) -> dict[str, Any]:
        """Reject a blade-on request and make sure the blade is off."""
        if self.state.blade_engaged:
            await self._drop_blade(source)
        return self._reject(reason)

    # ------------------- hooks for navigation / obstacle layers -------------------

    def attach_blade_permit(self, name: str, permit: Callable[[], str | None]) -> None:
        """Add a standing reason the PTO must stay off: ``permit()`` is why, else ``None``.

        Read before every blade ON from EVERY source, a person's included (NAV-05), as the
        ``blade_permit`` gate (shown in the interlock list).
        The navigation gate's permit is ``None`` unless an autonomous run owns the
        machine and its gate holds. A permit that raises forbids the blade.
        Attaching a name that is already attached replaces it.
        """
        self._blade_permits = [(n, p) for n, p in self._blade_permits if n != name]
        self._blade_permits.append((name, permit))

    def detach_blade_permit(self, name: str) -> None:
        """Remove the permit attached under ``name`` (a stopped navigation must not veto)."""
        self._blade_permits = [(n, p) for n, p in self._blade_permits if n != name]

    def blade_permit_refusal(self) -> str | None:
        """Why an attached permit forbids the PTO now (the ``blade_permit`` gate), else None."""
        for name, permit in self._blade_permits:
            try:
                reason = permit()
            except Exception as exc:
                logger.exception("Blade permit %s failed: forbidding the PTO", name)
                return f"permit {name} failed: {exc!r}"
            if reason:
                return f"{name}: {reason}"
        return None

    def attach_motion_limiter(self, limiter: Any) -> None:
        """Install the speed cap applied at the lever chokepoint (``set_levers``).

        ``limiter.applies_to(source) -> bool`` says whether a command source is
        limited; it is asked for every source, and its answer decides. The obstacle guard
        claims every autonomous source, and the manual ones (``MANUAL_SOURCES``, a person at
        the controls) only with ``apply_to_manual`` (config/limits.yaml, shipped false).
        ``limiter.assess()`` returns an object with ``lever_cap`` (0..1
        forward lever cap; 0 is a hold), ``speed_cap_mps`` and ``reasons``. A
        limited source's forward demand is scaled to the cap with the curve kept (reverse
        is not); a cap of 0 is a hold: levers neutral, reverse included, the blade
        dropped, and blade-on refused for that source.

        A limiter that raises is a hold for every source it limits, never a free pass. A
        manual source the limiter did not claim is never asked for an assessment, so a
        broken assessment never holds it; a limiter that cannot even say whether it limits
        a manual source does not hold it either: a person at the machine, or a bench test
        with the sensors disconnected, must still be able to move the levers. An autonomous
        source is held in both cases. The lifespan attaches the obstacle guard
        (``safety.obstacle_stop.get_obstacle_guard()``).

        The chokepoint holds a limited source's NEXT command; a command already in force is
        stood down by ``hold_command_in_force``, which the obstacle monitor's hold handler
        calls every cycle while the guard holds (ruling R9).
        """
        self.motion_limiter = limiter

    def detach_motion_limiter(self, limiter: Any) -> None:
        if self.motion_limiter is limiter:
            self.motion_limiter = None

    def _assess_limit(self, source: str) -> tuple[float, str | None, float | None] | None:
        """``(lever_cap, reason, speed_cap_mps)`` for ``source``; None when not limited."""
        limiter = self.motion_limiter
        if limiter is None:
            return None
        try:
            applies = bool(limiter.applies_to(source))
        except Exception as exc:
            if source in MANUAL_SOURCES:  # never hold a person on a limiter's fault
                logger.exception("Motion limiter failed: %s (a person) is not limited", source)
                return None
            logger.exception("Motion limiter failed: holding %s motion", source)
            return 0.0, f"motion limiter failed: {exc!r}", 0.0
        if not applies:
            return None
        try:
            a = limiter.assess()
            cap = float(a.lever_cap)
            if not math.isfinite(cap):
                raise ValueError(f"non-finite lever cap {a.lever_cap!r}")
        except Exception as exc:
            logger.exception("Motion limiter failed: holding %s motion", source)
            return 0.0, f"motion limiter failed: {exc!r}", 0.0
        reason = "; ".join(a.reasons) if a.reasons else None
        return max(0.0, min(1.0, cap)), reason, a.speed_cap_mps

    def _motion_hold(self, source: str) -> str | None:
        assessed = self._assess_limit(source)
        if assessed is None or assessed[0] > 0.0:
            return None
        return assessed[1] or "motion held"

    async def hold_command_in_force(self) -> str | None:
        """Stand down a command already in force that the motion limiter now holds (ruling R9).

        ``set_levers`` holds a limited source's NEXT command; one already in force would run
        on until its deadman returns it to neutral (up to ``command_deadman.max_hold_ms``). The
        obstacle monitor's hold handler (``NavigationService.hold_for_obstacle``) calls this
        every cycle while its guard holds. Levers off neutral, or a blade that turns, on a
        command from a source the limiter claims (every autonomous source; a person's,
        ``operator`` or ``teleop``, only with ``apply_to_manual: true``) are stood down the way
        the chokepoint holds a command: the blade off, then both levers to neutral (a neutral
        that does not land escalates to the E-stop, as every neutral does). The throttle is
        left as it is (the engine keeps running), the authorisation is kept and nothing
        latches: once the guard releases, the next command drives again. ``interlock_reason``
        names the hold. Returns the hold's reason when something was stood down, else None
        (nothing in force, or its source not held). Cheap when nothing is in force.
        """
        st = self.state
        driving = st.left_lever != 0.0 or st.right_lever != 0.0
        hold = None
        if driving and self._lever_source is not None:
            hold = self._motion_hold(self._lever_source)
        if hold is None and st.blade_engaged and self._blade_source is not None:
            hold = self._motion_hold(self._blade_source)
        if hold is None:
            return None
        logger.warning("Motion held (%s): standing down the command in force", hold)
        if st.blade_engaged:
            await self._drop_blade(MOTION_HOLD_SOURCE)
        if driving:
            await levers_neutral_or_estop(self, MOTION_HOLD_SOURCE)
        self.state.interlock_reason = f"motion held: {hold}"
        self._touch()
        return hold

    async def stop_engine(self) -> dict[str, Any]:
        # Kill relay off and PTO off first, then the safe stop (levers neutral, throttle
        # idle), then mark the engine off.
        failed = await self._engine_off_and_stop("stop_engine")
        self.state.engine = EngineState.OFF
        kill = not isinstance(self.engine_kill, UnassignedRelay)
        reply = {
            "engine": self.state.engine.value,
            "engine_state": self.state.engine_state.value,
            "engine_kill_output": kill,
            "detail": (
                f"The engine-kill relay was NOT dropped ({self.engine_kill.fault}). Stop the "
                "engine at the mower."
                if "engine_kill" in failed
                else "The engine-kill relay was dropped (it is energise-to-run)."
                if kill
                else "No engine-kill output is fitted: only the software engine mark was set "
                "to off. Stop the engine at the mower."
            ),
        }
        if failed:  # never "ok" for a stop that was not confirmed
            self._touch()
            return {"status": "partial", "failed": failed, **reply}
        return self._ok(**reply)

    async def clear_emergency(self) -> dict[str, Any]:
        """Release the E-stop; never while a stop is still driving the outputs (SEC-12).

        A clear never restores the authorisation. While the tilt monitor is attached
        but cannot vouch for the machine (no fresh valid reading, or a reading over
        the limit), the drive is freed for recovery but blade-on stays refused
        (``blade_hold``, the ``tilt_verified`` gate) until a clear made on a fresh
        level reading (SEC-06): a tilted machine never gets its blade path back
        on the strength of a reading that stopped arriving.
        """
        if self.stop_pending:
            return self._reject(STOP_NOT_CONFIRMED)
        unlatch_estop()
        self._deauthorize()  # a clear never restores the authorisation
        self.blade_hold = self._tilt_clear_veto()
        if self.blade_hold is not None:
            logger.warning("E-stop cleared; blade-on stays refused: %s", self.blade_hold)
            self.state.interlock_reason = self.blade_hold
            self._touch()
            return {"status": "ok", "cleared": ["emergency_stop"], "blade_hold": self.blade_hold}
        self.state.interlock_reason = None
        return self._ok(cleared=["emergency_stop"], blade_hold=None)

    def _tilt_clear_veto(self) -> str | None:
        """Why the tilt monitor cannot vouch for a level machine now; None when it can.

        No monitor attached (platform not armed, or stopped): no veto. Fails closed.
        """
        if self.tilt_provider is None:
            return None
        try:
            tilt = self.tilt_status()
            if not tilt.tilt_protection_active:
                return f"tilt reading unavailable ({tilt.detail or 'no fresh reading'})"
            limit = tilt.limit_deg
            if limit is not None and max(abs(tilt.roll_deg), abs(tilt.pitch_deg)) >= limit:
                return (
                    f"tilt reading over the limit (roll {tilt.roll_deg:.1f}, "
                    f"pitch {tilt.pitch_deg:.1f}, limit {limit:g} deg)"
                )
            return None
        except Exception as exc:
            logger.exception("tilt veto could not be evaluated")
            return f"tilt state cannot be read ({exc!r})"

    async def apply(self, command: TractorCommand, source: str = "operator") -> dict[str, Any]:
        """Apply a full command, honoring interlocks (rejections are collected)."""
        results: dict[str, Any] = {}
        epoch = self._stop_epoch
        hold = command.duration_ms
        results["throttle"] = await self.set_throttle(
            command.throttle, source=source, duration_ms=hold
        )
        # A stop that landed meanwhile outranks the rest of this command.
        neutral = max(abs(command.left_lever), abs(command.right_lever)) <= LEVER_NEUTRAL_EPS
        if self._stop_epoch != epoch and not neutral:
            results["levers"] = self._reject(STOP_REQUESTED)
        else:
            results["levers"] = await self.set_levers(
                command.left_lever, command.right_lever, source=source, duration_ms=hold
            )
        # Blade last: a reverse+blade-on command surfaces as a visible
        # "rejected" here rather than engaging then immediately auto-dropping.
        if self._stop_epoch != epoch and command.blade_engaged:
            results["blade"] = self._reject(STOP_REQUESTED)
        else:
            results["blade"] = await self.engage_blade(
                command.blade_engaged, source=source, duration_ms=round(1000 * self._hold_s(hold))
            )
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
        attestation = self.attestation_view()
        return self.state.model_copy(
            update={
                "interlocks": interlocks,
                "tilt": tilt,
                "tilt_protection_active": tilt.tilt_protection_active,
                "attested": attestation.valid,
                "attestation_expires_in_s": attestation.expires_in_s,
                "attestation_distance_m": attestation.distance_m,
                "attestation_in_use_by": attestation.in_use_by,
            }
        )


_tractor_service: TractorControlService | None = None


def misconfigured_service(reason: str) -> TractorControlService:
    """A disabled service that says which config file was refused and why (SF-11).

    Built from the defaults (no relay pin, no enable), so nothing a file that cannot
    be trusted names is ever driven; the E-stop route keeps answering and every
    command is refused with the reason until the file is fixed and the backend restarts.
    """
    svc = TractorControlService(config={})
    svc.misconfigured = reason
    return svc


def get_tractor_service() -> TractorControlService:
    global _tractor_service
    if _tractor_service is None:
        try:
            # This mower's size decides how near the fence it may come: a limits.local.yaml
            # that cannot be used holds the platform off, as a broken tractor.local.yaml does.
            read_local_limits()
            _tractor_service = TractorControlService()
        except TractorConfigError as exc:
            logger.critical("Tractor platform DISABLED: %s", exc)
            problems = "; ".join(exc.problems)
            _tractor_service = misconfigured_service(f"config/tractor.yaml was refused: {problems}")
        except ConfigFileError as exc:
            logger.critical("Tractor platform DISABLED: %s", exc)
            _tractor_service = misconfigured_service(str(exc))
    return _tractor_service
