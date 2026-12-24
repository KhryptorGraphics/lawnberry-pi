"""The gate / interlock rule list of the zero-turn mower actuation service.

Moved out of ``tractor_service.py`` unchanged (file-size limit). The ONE place
the rules live: ``TractorControlService._blocker`` (which refuses commands) and
``get_state().interlocks`` (which the dashboard shows) both read this list.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..models.tractor_control import GateState, TractorInterlock
from ..safety.estop_handler import clear_blockers, estop_active
from ..safety.tractor_safety_monitor import TILT_NOT_READING
from .tractor_config import uncalibrated_message

if TYPE_CHECKING:
    from .tractor_service import TractorControlService

# Command names used in TractorInterlock.blocks.
ALL_COMMANDS = ["levers", "throttle", "blade_on", "authorize", "clear_emergency"]
PLATFORM_DISABLED = "Tractor platform is disabled in config/tractor.yaml (enabled: false)"
NOT_AUTHORIZED = "motors not authorized"
STOP_NOT_CONFIRMED = "stop not confirmed"
# The command each relay's missing GPIO pin refuses (TractorControlService.not_wired).
RELAY_COMMANDS = {"blade_pto": "blade_on", "engine_kill": "engine_kill"}


def build_gates(svc: TractorControlService) -> list[tuple[TractorInterlock, str]]:
    """Every gate on a command, evaluated now, with the refusal it produces.

    List order is the order refusals are reported in.
    """
    st = svc._state
    tilt = svc.tilt_status()
    stops = clear_blockers()  # the same set clear_emergency_stop() reads
    # A fresh IMU reading is what "tilt protection active" means: tilt_status only reports
    # active with a reading younger than its stale limit, so this is also the gate's met state.
    imu_fresh = tilt.tilt_protection_active
    imu_monitored = svc.tilt_provider is not None
    tilt_tripped = "tilt_detected" in stops
    held = ["clear_emergency", "authorize"]  # refused under a stop-class interlock
    actuation_fault = svc.actuation_fault
    blade_refusal = svc.blade_permit_refusal()
    attestation = svc.attestation_view()
    not_wired = "; ".join(svc.not_wired.values())
    calibration_fault = svc.calibration_fault
    peer_fault = svc.peer_link_fault and f"second controller: {svc.peer_link_fault}"
    not_ready = "; ".join(f for f in (not_wired, calibration_fault, peer_fault) if f)
    relay_fault = svc.relay_fault
    peer_refusal = svc.peer_link_refusal()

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
            svc.enabled,
            ALL_COMMANDS,
            "enabled in config/tractor.yaml",
            f"Tractor platform is disabled: config/tractor.yaml was refused: {svc.misconfigured}"
            if svc.misconfigured
            else f"Tractor platform is not enabled: {not_ready}"
            if svc.configured_enabled and not_ready
            else PLATFORM_DISABLED,
        ),
        gate(
            "estop_clear",
            "E-stop clear",
            not estop_active(),
            ["levers", "throttle", "blade_on", "authorize"],
            "no emergency stop is latched",
            "emergency stop active",
            unmet_detail="emergency stop active: motion beyond neutral, throttle above idle, "
            "blade-on and authorise are refused (neutral, idle and blade-off are always "
            "accepted)",
        ),
        gate(
            "authorized",
            "Authorised",
            st.authorized,
            # "levers" / "throttle" here mean motion beyond neutral and
            # throttle above idle: the safe direction is never refused (_blocker).
            ["levers", "throttle", "blade_on"],
            "authorised: motion beyond neutral, throttle above idle and blade-on are allowed",
            NOT_AUTHORIZED,
            unmet_detail="not authorised: motion beyond neutral, throttle above idle and "
            "blade-on are refused (neutral, idle and blade-off are always accepted)",
        ),
        # A stop that is still running, or that could not confirm an output:
        # nothing may command motion until neutral has landed. The service
        # keeps re-asserting it in the background.
        gate(
            "stop_confirmed",
            "Last stop confirmed",
            not svc.stop_pending,
            ["levers", "throttle", "blade_on"],
            "no stop is waiting to be confirmed",
            STOP_NOT_CONFIRMED,
            unmet_detail="stop not confirmed for: "
            + (", ".join(sorted(svc._unconfirmed)) or "the stop that is running")
            + " -- neutral is being re-asserted; motion and blade-on are refused",
        ),
        # R4/R19: no starter, and no engine-run switch either. The signal is the INA3221
        # charging voltage, whose threshold is null until it is measured on the mower; until
        # then the gate blocks (a blade over an engine nobody can tell is running is not safe).
        gate(
            "engine_running",
            "Engine running",
            st.engine_running,
            ["blade_on"],
            "the charging voltage says the engine is running",
            "engine-running signal not calibrated (engine_running_voltage in config/limits.yaml)"
            if svc.engine_signal_uncalibrated
            else "engine not running",
            active=svc.require_engine_running_for_blade,
            unmet_detail=(
                "the engine-running signal is not calibrated (engine_running_voltage in "
                "config/limits.yaml): blade-on and missions are refused until it is measured"
                if svc.engine_signal_uncalibrated
                else (st.engine_detail or "engine must be running to engage blade")
            ),
        ),
        gate(
            "not_reversing",
            "Not reversing",
            not st.reversing,
            ["blade_on"],
            "not in reverse",
            "cannot engage blade while in reverse",
            active=svc.disengage_blade_in_reverse,
        ),
        # A stop-class interlock trips the shared E-stop (which is what
        # refuses commands) and holds the clear and the authorise.
        gate(
            "tilt",
            "Tilt within limit",
            not tilt_tripped,
            held,
            f"within the {tilt.limit_deg:g}° limit"
            if tilt.limit_deg is not None
            else "within the limit",
            "tilt_detected",
            active=tilt_tripped or tilt.tilt_protection_active,
            inactive=tilt.detail or TILT_NOT_READING,
            unmet_detail="tilt limit exceeded: the E-stop is latched and cannot be cleared",
        ),
        # An IMU that stops reading is not a rollover (no E-stop, ruling R29), and it is not
        # nothing either: without it the blade is dropped, motion and throttle are revoked and
        # authorisation stops until it reads again (tractor_safety_monitor._imu_lost does the
        # revoke; this gate keeps every non-safe command refused until the reading returns).
        gate(
            "imu_reading",
            "IMU reading fresh",
            imu_fresh,
            ["blade_on", "levers", "throttle", "authorize"],
            "the IMU is reading",
            "imu_not_reading",
            active=imu_monitored or imu_fresh,
            inactive=tilt.detail or TILT_NOT_READING,
            unmet_detail="the IMU is not reading: blade-on, motion beyond neutral, throttle "
            "above idle and authorise are refused until a reading returns (neutral, idle and "
            "blade-off are always accepted)",
        ),
        # After an E-stop clear the tilt monitor could not vouch for (no fresh
        # reading, or a reading over the limit): the drive is free for recovery,
        # the blade is not, until a clear made on a fresh level reading.
        gate(
            "tilt_verified",
            "Tilt verified at the last clear",
            svc.blade_hold is None,
            ["blade_on"],
            "the last E-stop clear was made on a fresh level tilt reading",
            f"blade held off: {svc.blade_hold}",
            unmet_detail=f"blade held off since the E-stop clear: {svc.blade_hold}; clear "
            "again once the tilt sensor reads level",
        ),
        # The navigation layer's standing veto on the PTO (NAV-05): while an autonomous run's
        # obstacle gate holds, blade-on is refused from every source, a person's included,
        # and a turning PTO is dropped (engage_blade).
        gate(
            "blade_permit",
            "Blade permitted by navigation",
            blade_refusal is None,
            ["blade_on"],
            "no autonomous run holds the blade off",
            f"blade not permitted: {blade_refusal}",
            active=bool(svc._blade_permits),
            inactive="no navigation permit is attached",
        ),
        # Owner ruling R17 (D-05): a person states the area is clear before the blade engages
        # (tractor_attestation). One attestation, one blade engagement or one autonomous start;
        # the use that took it holds it while it lasts. Armed by the lifespan.
        gate(
            "attested",
            "Operator attestation",
            attestation.valid,
            ["blade_on"],
            attestation.detail,
            attestation.refusal,
            active=attestation.armed,
            inactive=attestation.detail,
            unmet_detail=attestation.detail,
        ),
        gate(
            "obstacle",
            "No obstacle stop",
            "obstacle_detected" not in stops,
            held,
            "no obstacle is holding a stop",
            "obstacle_detected",
            unmet_detail="obstacle detected: the E-stop is latched and cannot be cleared",
        ),
        gate(
            "interlock_state",
            "Stop interlocks readable",
            "interlock_state_unavailable" not in stops,
            held,
            "the stop interlocks can be read",
            "interlock_state_unavailable",
            unmet_detail="the stop interlocks cannot be read: the clear is refused",
        ),
        # The peer failsafe (owner ruling R36). The stop itself is
        # TractorControlService.stop_for_peer_loss; this keeps motion refused until the link is
        # back and a person re-armed it.
        gate(
            "peer_link",
            "Second controller's heartbeat",
            peer_refusal is None,
            ["levers", "throttle", "blade_on", "authorize"],
            "the second controller (the Alta) is heard; losing it stops the mower",
            f"second controller: {peer_refusal}",
            active=svc.stop_on_peer_loss,
            inactive="switched off in config/tractor.yaml (interlocks.stop_on_peer_loss: false), "
            "against the owner's ruling R36: losing the second controller (the Alta) does NOT stop "
            "the mower",
            unmet_detail=f"second controller (the Alta): {peer_refusal}; motion beyond neutral, "
            "throttle above idle, blade-on and authorise are refused",
        ),
        # Not wired / not reachable. Off, neutral and idle are still accepted.
        gate(
            "relay_pins",
            "Relay pins assigned and working",
            not svc.unassigned_relays and relay_fault is None,
            ["levers", "throttle", "blade_on", "authorize"]
            if relay_fault
            else [c for name, c in RELAY_COMMANDS.items() if name in svc.not_wired],
            "simulated: no GPIO is driven"
            if svc.relays_simulated
            else "the blade PTO and engine-kill relay pins read back as written",
            "; ".join(f for f in (relay_fault, not_wired) if f),
            active=bool(svc.not_wired or relay_fault) or not svc.unassigned_relays,
            inactive="; ".join(r.fault for r in svc.unassigned_relays.values())
            + " (simulation drives no GPIO, so the commands are accepted here; on the mower "
            "the platform will not enable)",
        ),
        gate(
            "calibrated",
            "Lever and throttle pulses measured",
            not svc.settings.uncalibrated,
            ["levers", "throttle", "authorize"],
            "the neutral, end and idle pulses were measured at the mower",
            calibration_fault or "",
            active=calibration_fault is not None or not svc.settings.uncalibrated,
            inactive=f"{uncalibrated_message(svc.settings)} (simulation moves no servo; on the "
            "mower the platform will not enable)",
        ),
        gate(
            "servo_bus",
            "Servo board bus present",
            svc.i2c_fault is None,
            ["levers", "throttle", "authorize"],
            f"I2C bus {svc.servo_bus} (config/tractor.yaml pca9685.bus)",
            f"{svc.i2c_fault}: the servo board on I2C bus {svc.servo_bus} "
            "(config/tractor.yaml pca9685.bus) cannot be reached, so authorise, lever and "
            "throttle commands are refused and a stop cannot be confirmed",
        ),
        # The actuation self-check (tractor_supervision): a servo board that reset or lost
        # its mode, a stuck writer, a failed write, a dead deadman or an unconfirmed stop.
        # The watchdog drives the stop; this refuses new motion while the fault lasts, and
        # for good once the self-check that was started is no longer running.
        gate(
            "actuation_verified",
            "Actuation self-check",
            actuation_fault is None,
            ["levers", "throttle", "blade_on", "authorize"],
            "the servo outputs read back as written",
            f"actuation fault: {actuation_fault}",
            active=svc.supervision_required or actuation_fault is not None,
            inactive="the actuation self-check has not been started",
            unmet_detail=f"actuation fault: {actuation_fault}; the watchdog stops the mower; "
            "motion beyond neutral, throttle above idle, blade-on and authorise are refused",
        ),
    ]
