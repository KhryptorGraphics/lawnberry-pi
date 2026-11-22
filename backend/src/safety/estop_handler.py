from __future__ import annotations

"""Emergency stop handler (T030).

Immediate, thread-safe revocation of motor authorization, plus the ONE
software E-stop latch. There is no hardware watchdog or physical E-stop on
this machine, so every stop entry point funnels through the functions below.

The latch itself is ``core.globals._safety_state["emergency_stop_active"]``
(the flag telemetry already reports). ``RobotState.navigation_mode`` and
``TractorState.emergency_stop_active`` are derived views of it, never
independent states.
"""

import logging  # noqa: E402

from ..core.globals import _safety_state  # noqa: E402
from .motor_authorization import MotorAuthorization  # noqa: E402

logger = logging.getLogger(__name__)


# Persistence store for the latch. None = the process-wide ``core.persistence``
# layer (resolved lazily); tests point this at a temporary database.
_latch_store = None


class EstopClearRefused(RuntimeError):
    """The latch may not be cleared while a stop-class interlock is still active."""


def estop_active() -> bool:
    """True while the shared E-stop latch is set."""
    return bool(_safety_state.get("emergency_stop_active", False))


def _store():
    if _latch_store is not None:
        return _latch_store
    from ..core.persistence import persistence

    return persistence


def _persist_latch(active: bool, reason: str | None) -> None:
    """Write the latch so a backend restart comes up in the same state.

    Called only on a state change, after the in-memory latch is already set:
    a database error is logged and must never stop a stop.
    """
    try:
        _store().save_estop_latch(active, reason)
    except Exception:
        logger.exception("E-stop: could not persist the latch (active=%s)", active)


def restore_latch() -> bool:
    """Re-latch at startup if the previous process ended latched."""
    try:
        saved = _store().load_estop_latch()
    except Exception:
        logger.exception("E-stop: could not read the persisted latch; starting clear")
        return False
    if saved and saved.get("active"):
        _safety_state["emergency_stop_active"] = False  # force the edge below
        latch_estop(f"restored after restart ({saved.get('reason') or 'unknown'})")
        return True
    return False


def _halt_autonomy() -> None:
    """Stop every loop that would command motion again once the latch clears.

    Synchronous on purpose (runs inside ``latch_estop``): a running mission is
    parked as ``paused`` and its task cancelled, the AI drive loop is cancelled.
    Neither restarts by itself; the operator must resume or start explicitly.
    """
    try:
        from ..services.mission_service import current_mission_service

        missions = current_mission_service()
        if missions is not None:
            missions.halt_for_estop()
    except Exception:
        logger.exception("E-stop: could not halt the running mission")
    try:
        from ..services.navigation_service import NavigationService

        nav = NavigationService._instance
        if nav is not None:
            nav.halt_for_estop()
    except Exception:
        logger.exception("E-stop: could not halt AI navigation")


def latch_estop(reason: str = "unknown") -> None:
    """Set the latch and its RobotState label. Synchronous, no actuation.

    Callers that stop hardware must call this BEFORE their first ``await`` so
    no command can slip in between the decision to stop and the latch.
    """
    was_active = estop_active()
    _safety_state["emergency_stop_active"] = True  # first: nothing may precede the latch
    _halt_autonomy()
    if not was_active:
        logger.warning("EMERGENCY STOP latched (reason=%s)", reason)
        _persist_latch(True, reason)
    try:  # the label is cosmetic; it must never abort the caller's safing sequence
        from ..core.robot_state_manager import get_robot_state_manager
        from ..models.robot_state import NavigationMode

        get_robot_state_manager().get_state().navigation_mode = NavigationMode.EMERGENCY_STOP
    except Exception:
        logger.exception("E-stop: could not set the RobotState label")


def unlatch_estop() -> None:
    """Clear the latch; the RobotState label drops back to IDLE.

    Unconditional. Operator-facing clears go through ``clear_emergency_stop``,
    which refuses while a stop-class interlock is still active.
    """
    was_active = estop_active()
    _safety_state["emergency_stop_active"] = False
    if was_active:
        _persist_latch(False, None)
    try:
        from ..core.robot_state_manager import get_robot_state_manager
        from ..models.robot_state import NavigationMode

        st = get_robot_state_manager().get_state()
        if st.navigation_mode == NavigationMode.EMERGENCY_STOP:
            st.navigation_mode = NavigationMode.IDLE
    except Exception:
        logger.exception("E-stop clear: could not reset the RobotState label")


async def trigger_emergency_stop(reason: str = "operator") -> None:
    """Latch, then safe the tractor actuators."""
    latch_estop(reason)
    try:
        from ..services.tractor_service import get_tractor_service

        # Runs regardless of tractor.enabled: off/neutral is the safe direction.
        await get_tractor_service().emergency_stop()
    except Exception:
        logger.exception("E-stop: tractor safing failed")


def clear_blockers() -> list[str]:
    """Stop-class interlocks that are still active (the clear is refused while any is)."""
    try:
        from .safety_triggers import get_safety_trigger_manager

        return get_safety_trigger_manager().active_stop_interlocks()
    except Exception:
        logger.exception("E-stop clear: could not read the interlocks; refusing the clear")
        return ["interlock_state_unavailable"]


async def clear_emergency_stop() -> None:
    """Explicit operator clear of the one latch (tractor stays de-authorized).

    Raises ``EstopClearRefused`` while a stop-class interlock is still active:
    its trigger is edge-based, so clearing under it would never re-latch.
    """
    blockers = clear_blockers()
    if blockers:
        raise EstopClearRefused(", ".join(blockers))
    unlatch_estop()
    try:
        from ..services.tractor_service import get_tractor_service

        await get_tractor_service().clear_emergency()
    except Exception:
        logger.exception("E-stop clear: tractor clear failed")


class EstopHandler:
    def __init__(self, auth: MotorAuthorization) -> None:
        self._auth = auth
        self._last_reason: str | None = None

    def trigger_estop(self, reason: str = "unknown") -> None:
        self._last_reason = reason
        # Immediate disable
        self._auth.revoke()

    @property
    def last_reason(self) -> str | None:
        return self._last_reason
