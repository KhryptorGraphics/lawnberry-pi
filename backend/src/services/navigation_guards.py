"""What stands against moving the mower by itself, and the one way a drive loop's commands go out.

Every mover uses this: a mission leg (a taught path is a mission), a leg of no mission (the
return to base, the Thor's plan) and the AI loop. Each asks ``run_blocker`` before it starts and
on every tick, held ones too, or it would drive on when a wait for a fix or an obstacle is over;
and each sends its commands with ``drive``. A blocker ends the run: blade off, levers neutral,
throttle idle, the engine left alone, and only a person starts it again.

Not here, because they have rules of their own: the wait for a fix (``navigation_fix.py``), the
obstacle that holds the mower and lets it go on (``navigation_obstacle.py``), the fence, which
latches the E-stop (``_geofence_breach``), the E-stop and a lost authorisation, which end every
run at once, and the operator's attestation, which a start takes.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from ..models.mission import MissionReason
from ..models.safety_interlock import InterlockState, InterlockType, SafetyInterlock
from ..nav.motion_watch import MotionWatch
from ..safety import safety_triggers
from ..safety.live_triggers import ENGINE_EVIDENCE_MAX_AGE_S


class RunBlocker(NamedTuple):
    reason: MissionReason
    why: str  # for the operator; no full stop
    advice: str  # what to do about it


class DriveGuardMixin:
    """``run_blocker`` and ``drive`` for NavigationService."""

    _watch: MotionWatch | None = None  # of the leg or the AI run that drives now

    def run_blocker(self) -> RunBlocker | None:
        """Why the mower may not start or go on by itself; None when it may."""
        return self._engine_lost() or self._interlock_active()

    def _engine_lost(self) -> RunBlocker | None:
        """The engine is off, or nothing says any more that it runs.

        The mark alone is not enough: the loop that judges it can die and leave it standing, so
        its evidence must be fresh as well.
        """
        from .tractor_service import get_tractor_service

        tractor = get_tractor_service()
        if not tractor.enabled:
            return None
        advice = "Look at the mower and start the engine if it is off, then resume."
        age = tractor.engine_evidence_age_s()  # None: never judged (no threshold is set)
        if age is not None and age > ENGINE_EVIDENCE_MAX_AGE_S:
            why = (
                "nobody can tell whether the engine still runs: no charging voltage was read "
                f"for {age:.0f} s"
            )
            return RunBlocker(MissionReason.ENGINE_NOT_RUNNING, why, advice)
        why = self.engine_blocker()
        if why is None:
            return None
        volts = tractor.state.engine_voltage_v
        if volts is not None:
            why += f"; the charging voltage is {volts:.1f} V"
        return RunBlocker(MissionReason.ENGINE_NOT_RUNNING, why, advice)

    @staticmethod
    def _interlock_active() -> RunBlocker | None:
        """The first active safety interlock (constitution, principle IX: a safety fault ends the
        job and needs a person).

        Tilt and an obstacle at the stop line latch the E-stop themselves, which is faster and
        harder; they get here only if that latch failed.
        """
        for interlock in safety_triggers.get_safety_trigger_manager().list_active():
            if interlock.state is InterlockState.ACTIVE:
                return _interlock_blocker(interlock)
        return None

    async def drive(self, command: Any, source: str) -> RunBlocker | None:
        """Send one command of a drive loop to the tractor.

        Returns why the run must end now (nothing was sent, or the tractor refused it); None when
        the command is in force. ``source`` is never a manual one, so the tractor's obstacle
        limiter caps the command too.
        """
        from .tractor_service import get_tractor_service

        tractor = get_tractor_service()
        blocker = self.run_blocker() or self._stuck(tractor)
        if blocker is not None:
            return blocker
        reply = await tractor.apply(command, source=source)
        levers = reply.get("results", {}).get("levers", {})
        if levers.get("status") == "rejected":
            # Any gate of the tractor's own. The levers fall back to neutral by themselves;
            # without this the loop would go on asking, blade on.
            return RunBlocker(
                MissionReason.NOT_MOVING,
                f"the mower refuses to drive: {levers.get('reason')}",
                "Clear that first, then resume.",
            )
        self._refresh_heading(self._clock())  # a commanded pivot ends a held heading now
        return None

    def _stuck(self, tractor: Any) -> RunBlocker | None:
        """Told to move and does not, from the levers in force since the last command."""
        state = self.navigation_state
        if not tractor.enabled or self._position_at is None or self._heading_at is None:
            return None
        if self._watch is None:
            self._watch = MotionWatch(self.max_speed)
        why = self._watch.update(
            tractor.state.left_lever,
            tractor.state.right_lever,
            state.current_position,
            self._position_at,
            self._position_accuracy,
            state.heading,
            self._heading_at,
        )
        if why is None:
            return None
        return RunBlocker(
            MissionReason.NOT_MOVING,
            why,
            "It may be stuck, its wheels may be spinning or its drive may be released. Look at it "
            "and free it, then resume.",
        )


def _interlock_blocker(interlock: SafetyInterlock) -> RunBlocker:
    value = interlock.trigger_value
    if interlock.interlock_type is InterlockType.LOW_BATTERY:
        # A falling 12 V supply takes the servos and this controller with it.
        why = "the battery is low" + ("" if value is None else f" ({value:.1f} V)")
        advice = "Find out why the engine does not charge it, then resume."
        return RunBlocker(MissionReason.LOW_BATTERY, why, advice)
    if interlock.interlock_type is InterlockType.HIGH_TEMPERATURE:
        why = "the temperature is too high" + ("" if value is None else f" ({value:.0f} °C)")
        return RunBlocker(MissionReason.INTERLOCK, why, "Let it cool down, then resume.")
    why = f"a safety interlock is active: {interlock.description or interlock.interlock_type}"
    return RunBlocker(MissionReason.INTERLOCK, why, "Clear it, then resume.")
