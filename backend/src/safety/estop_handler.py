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


def estop_active() -> bool:
    """True while the shared E-stop latch is set."""
    return bool(_safety_state.get("emergency_stop_active", False))


def latch_estop(reason: str = "unknown") -> None:
    """Set the latch and its RobotState label. Synchronous, no actuation.

    Callers that stop hardware must call this BEFORE their first ``await`` so
    no command can slip in between the decision to stop and the latch.
    """
    was_active = estop_active()
    _safety_state["emergency_stop_active"] = True  # first: nothing may precede the latch
    if not was_active:
        logger.warning("EMERGENCY STOP latched (reason=%s)", reason)
    try:  # the label is cosmetic; it must never abort the caller's safing sequence
        from ..core.robot_state_manager import get_robot_state_manager
        from ..models.robot_state import NavigationMode

        get_robot_state_manager().get_state().navigation_mode = NavigationMode.EMERGENCY_STOP
    except Exception:
        logger.exception("E-stop: could not set the RobotState label")


def unlatch_estop() -> None:
    """Clear the latch; the RobotState label drops back to IDLE."""
    _safety_state["emergency_stop_active"] = False
    try:
        from ..core.robot_state_manager import get_robot_state_manager
        from ..models.robot_state import NavigationMode

        st = get_robot_state_manager().get_state()
        if st.navigation_mode == NavigationMode.EMERGENCY_STOP:
            st.navigation_mode = NavigationMode.IDLE
    except Exception:
        logger.exception("E-stop clear: could not reset the RobotState label")


async def trigger_emergency_stop(reason: str = "operator") -> None:
    """Latch, then safe every platform. Each step is isolated from the others."""
    latch_estop(reason)
    try:
        from ..services.tractor_service import get_tractor_service

        # Runs regardless of tractor.enabled: off/neutral is the safe direction.
        await get_tractor_service().emergency_stop()
    except Exception:
        logger.exception("E-stop: tractor safing failed")
    try:
        from ..services.robohat_service import get_robohat_service

        robohat = get_robohat_service()
        if robohat and robohat.status.serial_connected:
            await robohat.emergency_stop()
    except Exception:
        logger.exception("E-stop: RoboHAT stop failed")


async def clear_emergency_stop() -> None:
    """Explicit operator clear of the one latch (tractor stays de-authorized)."""
    unlatch_estop()
    try:
        from ..services.tractor_service import get_tractor_service

        await get_tractor_service().clear_emergency()
    except Exception:
        logger.exception("E-stop clear: tractor clear failed")
    try:
        from ..services.robohat_service import get_robohat_service

        robohat = get_robohat_service()
        if robohat and robohat.status.serial_connected:
            await robohat.clear_emergency()
    except Exception:
        logger.exception("E-stop clear: RoboHAT clear failed")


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
