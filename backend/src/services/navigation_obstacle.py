"""The obstacle stop as NavigationService sees it: a speed cap and a hold (finish F26).

``safety/obstacle_stop.ObstacleGuard`` turns the ToF readings into a speed cap and a hold. Once
the lifespan attaches it (``attach_obstacle_guard``), every autonomous drive tick of a mission
leg and of the AI loop reads it: a hold stands the mower down (blade off, then levers neutral)
and the tick drives nothing; otherwise the forward demand is scaled down to the cap. A guard that
cannot answer is a hold. Without an attached guard (the unit-test rigs) nothing changes.

The tractor service's own chokepoint is the other half (the tractor package's hook); the
seams here are ``autonomy_active`` and ``blade_permit``. The obstacle monitor's hold handler
(``hold_for_obstacle``) stands an autonomous run down here and hands everything else to the
tractor (``hold_command_in_force``): a command already in force whose source the tractor's
limiter claims is stood down too, a person's only with ``apply_to_manual: true`` (ruling R9).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

#: Command-source labels of the autonomous drive loops (a mission leg, the AI loop, a return to
#: base, the drive helper they share). None is in ``safety.obstacle_stop.MANUAL_SOURCES``, so
#: the tractor's own chokepoint limiter (``attach_motion_limiter``) caps them as well as the
#: per-tick gate here.
MISSION_SOURCE = "mission"
AI_SOURCE = "ai"
HOME_SOURCE = "return_home"
NAVIGATION_SOURCE = "navigation"


@dataclass(frozen=True, slots=True)
class ObstacleGate:
    """One verdict: hold, the speed cap (m/s, None = no guard) and the lever cap (0..1)."""

    hold: bool
    cap_mps: float | None
    lever_cap: float | None
    reasons: tuple[str, ...] = ()


_NO_GUARD = ObstacleGate(False, None, None)


class ObstacleGateMixin:
    """attach_obstacle_guard, the per-tick gate, the stand-down and the monitor's hold handler."""

    obstacle_guard: Any = None
    _obstacle_stood_down = False

    def attach_obstacle_guard(self, guard: Any) -> None:
        """Install (or with ``None`` remove) the obstacle guard every autonomous tick reads."""
        self.obstacle_guard = guard
        self._obstacle_stood_down = False

    def autonomy_active(self) -> bool:
        """True while a loop that drives by itself exists: a mission leg loop, a caller leg
        (``drive_caller_leg``, the Thor plan follower) or the AI task.

        A navigation mode field is not a run: nothing that only set a mode counts.
        """
        return (
            bool(getattr(self, "_mission_driving", False))
            or bool(getattr(self, "_caller_leg_driving", False))
            or self.ai_driving()
        )

    def obstacle_gate(self) -> ObstacleGate:
        """The guard's verdict now; a guard that raises is a hold, never a free pass."""
        guard = self.obstacle_guard
        if guard is None:
            return _NO_GUARD
        try:
            a = guard.assess()
        except Exception as exc:
            logger.exception("Obstacle guard failed: holding autonomous motion")
            return ObstacleGate(True, 0.0, 0.0, (f"obstacle guard failed: {exc!r}",))
        return ObstacleGate(a.hold, a.speed_cap_mps, a.lever_cap, tuple(a.reasons))

    def blade_permit(self) -> str | None:
        """Why the PTO must be off now because of the obstacle stop, else None.

        Only while an autonomous run moves the machine: manual driving is the operator's own
        call. The seam for the tractor service's blade permit (finish F18).
        """
        if not self.autonomy_active():
            return None
        gate = self.obstacle_gate()
        if not gate.hold:
            return None
        return "obstacle stop holds: " + "; ".join(gate.reasons or ("no reason given",))

    async def _obstacle_stand_down(self, gate: ObstacleGate) -> None:
        """Blade off first, then levers neutral; an unconfirmed blade-off is escalated."""
        from .tractor_service import get_tractor_service

        if not self._obstacle_stood_down:
            logger.warning("Obstacle stop: holding (%s)", "; ".join(gate.reasons) or "hold")
        self._obstacle_stood_down = True
        tractor = get_tractor_service()
        if tractor.enabled and tractor.state.blade_engaged:
            result = await tractor.engage_blade(False, source=NAVIGATION_SOURCE)
            if not isinstance(result, dict) or result.get("status") != "ok":
                await self.safe_stop("obstacle_stop")
        await self._stop_platform()

    def _obstacle_released(self) -> None:
        if self._obstacle_stood_down:
            logger.info("Obstacle stop: released")
        self._obstacle_stood_down = False

    async def hold_for_obstacle(self, _assessment: Any = None) -> None:
        """The obstacle monitor's hold handler: stand down what the hold covers, at once.

        Called every monitor cycle while the guard says STOP; cheap when already stood down
        and nothing moves. An autonomous run is stood down here (blade off, then levers
        neutral). Without one, a command already in force is the tractor's to judge
        (``hold_command_in_force``): it is stood down only when the tractor's limiter claims
        its source, so a person's command (``operator``, ``teleop``) only with
        ``apply_to_manual: true`` (ruling R9); with the shipped ``false`` manual driving is
        left alone.
        """
        from .tractor_service import get_tractor_service

        tractor = get_tractor_service()
        if not self.autonomy_active():
            await tractor.hold_command_in_force()
            return
        state = getattr(tractor, "state", None)
        moving = bool(getattr(state, "moving", False) or getattr(state, "blade_engaged", False))
        if self._obstacle_stood_down and not moving:
            return
        await self._obstacle_stand_down(self.obstacle_gate())


def limit_speeds(left: float, right: float, cap: float | None) -> tuple[float, float]:
    """``(left, right)`` with the forward component scaled to ``cap`` (None: unchanged)."""
    if cap is None:
        return left, right
    from ..safety.obstacle_stop import limit_pair

    return limit_pair(left, right, cap)
