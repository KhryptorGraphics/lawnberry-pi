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

A person is told about a hold. ``obstacle_sensor_blocker`` refuses a start while a source has no
usable data (the run would only stand), never for an obstacle. ``obstacle_hold_report`` says why
a run stands and since when, for its status and ``jobs.progress``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ..models.mission import ObstacleHold

logger = logging.getLogger(__name__)

#: Command-source labels of the autonomous drive loops (a mission leg, the AI loop, a return to
#: base, the drive helper they share). None is in ``safety.obstacle_stop.MANUAL_SOURCES``, so
#: the tractor's own chokepoint limiter (``attach_motion_limiter``) caps them as well as the
#: per-tick gate here.
MISSION_SOURCE = "mission"
AI_SOURCE = "ai"
HOME_SOURCE = "return_home"
NAVIGATION_SOURCE = "navigation"


#: The "source" without data when the guard itself cannot be asked.
GUARD_FAILED = "obstacle_guard"


@dataclass(frozen=True, slots=True)
class ObstacleGate:
    """One verdict: hold, the speed cap (m/s, None = no guard) and the lever cap (0..1)."""

    hold: bool
    cap_mps: float | None
    lever_cap: float | None
    reasons: tuple[str, ...] = ()
    faults: tuple[str, ...] = ()  # sources without usable data: a sensor fault, not an obstacle
    obstacle_m: float | None = None  # the nearest obstacle that holds


_NO_GUARD = ObstacleGate(False, None, None)


def _sensor_fault(faults: tuple[str, ...]) -> tuple[str, str]:
    """What has no usable data, and what the person can do about it."""
    if GUARD_FAILED in faults:
        return "the obstacle stop could not be checked", "see the backend log"
    if "no_sources" in faults:
        return (
            "no distance sensor is in use",
            "take one out of obstacle_stop.ignored_sources in config/limits.yaml",
        )
    sides = " and ".join(name.removeprefix("tof_") for name in faults)
    if len(faults) == 1:
        return f"the {sides} distance sensor does not read", "check that it is fitted and wired"
    return f"the {sides} distance sensors do not read", "check that they are fitted and wired"


def _why_held(gate: ObstacleGate) -> tuple[str, str]:
    """``(cause, sentence)`` of a hold, as ``ObstacleHold`` names them. A silent sensor comes
    before an obstacle: it is the one that waits for a person."""
    if gate.faults:
        what, remedy = _sensor_fault(gate.faults)
        return "sensor", (
            f"{what[0].upper()}{what[1:]}, so the mower stands. It drives on by itself once "
            f"that is put right ({remedy})."
        )
    if gate.obstacle_m is not None:
        return "obstacle", (
            f"Obstacle {gate.obstacle_m:.2f} m ahead, so the mower waits. It drives on by "
            "itself when the way is clear."
        )
    return "clearing", (
        "The way is clear again. The mower drives on by itself once it has stayed clear for a "
        "moment."
    )


class ObstacleGateMixin:
    """attach_obstacle_guard, the per-tick gate, the stand-down and the monitor's hold handler."""

    obstacle_guard: Any = None
    _obstacle_stood_down = False
    _obstacle_held_since: datetime | None = None  # when the hold of the run now driving began

    def attach_obstacle_guard(self, guard: Any) -> None:
        """Install (or with ``None`` remove) the obstacle guard every autonomous tick reads."""
        self.obstacle_guard = guard
        self._forget_obstacle_hold()

    def _forget_obstacle_hold(self) -> None:
        """A run has ended (or the guard changed): the next hold is a new one."""
        self._obstacle_stood_down = False
        self._obstacle_held_since = None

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
            gate = ObstacleGate(
                a.hold,
                a.speed_cap_mps,
                a.lever_cap,
                tuple(a.reasons),
                tuple(a.faults),
                a.obstacle_m,
            )
        except Exception as exc:
            logger.exception("Obstacle guard failed: holding autonomous motion")
            why = (f"obstacle guard failed: {exc!r}",)
            gate = ObstacleGate(True, 0.0, 0.0, why, (GUARD_FAILED,))
        if not gate.hold:
            self._obstacle_held_since = None
        elif self._obstacle_held_since is None and self.autonomy_active():
            self._obstacle_held_since = datetime.now(UTC)
        return gate

    def obstacle_sensor_blocker(self) -> str | None:
        """Why nothing may start to drive by itself: an obstacle source the configuration
        requires has no usable data, so the run would only stand. None otherwise: an obstacle
        in front refuses nothing, the mower waits and goes on.
        """
        faults = self.obstacle_gate().faults
        if not faults:
            return None
        what, remedy = _sensor_fault(faults)
        return f"{what} ({remedy})"

    def obstacle_hold_report(self) -> ObstacleHold | None:
        """Why the run that drives now stands because of the obstacle stop; None when it does not.

        Read from the guard as it is now, so it is gone as soon as the guard releases.
        """
        if self.returning_home():  # before the leg flags: its legs are caller legs
            run = "return_home"
        elif getattr(self, "_mission_driving", False):
            run = "mission"
        elif self.ai_driving():
            run = "ai"
        elif getattr(self, "_caller_leg_driving", False):
            run = "thor_plan"
        else:
            return None
        gate = self.obstacle_gate()
        if not gate.hold:
            return None
        cause, detail = _why_held(gate)
        return ObstacleHold(
            run=run,
            cause=cause,
            detail=detail,
            distance_m=gate.obstacle_m if cause == "obstacle" else None,
            sensors=[name for name in gate.faults if name.startswith("tof_")],
            since=self._obstacle_held_since or datetime.now(UTC),
        )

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
