"""The return to base (ruling R7): the way to the Home saved on the map, driven leg by leg.

The methods run on NavigationService. Only a person starts a return (``POST
/navigation/return``): the end of a mission, a low battery and the weather stop or refuse a
mission and leave the mower where it is.
"""

import asyncio
import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

from ..models import NavigationMode, PathStatus, Position, Waypoint
from ..nav.fence_limits import COVERAGE_SPEED_MPS
from ..nav.home_route import HomeError, HomeNotSaved, plan_home_route
from ..nav.zone_coverage import load_zone_rings
from .navigation_obstacle import HOME_SOURCE

logger = logging.getLogger(__name__)

STOPPED = "stopped by the operator"


class ReturnHomeMixin:
    """return_home / stop_return_home / return_home_report for NavigationService."""

    _home_task: asyncio.Task | None = None  # drives the return
    return_home_stop_reason: str | None = None  # why the last return ended early
    _home_ended_at: datetime | None = None
    _home_leg = 0  # the leg being driven, from 1, of ``_home_legs``
    _home_legs = 0
    _home_halts = 0  # stops so far: a return stopped while it is planned must not start

    async def return_home(self) -> None:
        """Plan the way to the Home saved on the map and start driving it (ruling R7).

        The route (``nav/home_route.py``) stays inside the saved boundary and goes round the
        exclusion zones. Every leg is driven by ``drive_caller_leg``: the leg loop a mission
        leg runs in, with every gate on. Before a leg and on every tick: the tractor's
        authorisation and the engine; before it: the straight leg inside the saved boundary
        and clear of every exclusion zone (with the margin at its speed); on every tick: an
        RTK fix and a heading that are fresh enough (a hold at neutral, then the stop after
        the grace), the saved boundary as the fence (a breach latches the E-stop) and the
        obstacle guard (a hold at neutral). Every lever command goes through the tractor's
        chokepoint: the E-stop latch, the tilt and the actuation gates and the obstacle
        limiter. The blade is switched off before the first leg and stays off.

        Raises ``MissionRefused`` (the reason and what to do) before anything moves: no usable
        Home, no way there, and whatever refuses a mission start, except the weather (rain
        forbids mowing, not going home). A return a gate ends on the way stops at neutral with
        its reason in ``return_home_stop_reason`` and never resumes by itself.
        """
        from ..models.mission import MissionReason

        refusal = self._home_refusal()
        if refusal:
            raise refusal
        asked = self._home_halts
        legs = await self._plan_home()
        # Planning ran off the event loop: check everything again, and from here to the
        # task there is no await, so nothing can change in between.
        refusal = self._home_refusal()
        if refusal is None and self._home_halts != asked:
            refusal = self._home_refused(MissionReason.OPERATOR, "it was stopped while planning")
        if refusal:
            raise refusal
        # The start check of a mission, on the whole route from here: every leg inside the
        # saved boundary and off every exclusion zone.
        outside = self.mission_path_blocker(SimpleNamespace(waypoints=legs))
        if outside:
            raise self._home_refused(MissionReason.GEOFENCE, outside)
        # Last, as for a mission: an attestation lapses unused after 60 s (R17).
        unattested = self.attestation_blocker()
        if unattested:
            raise self._home_refused(MissionReason.ATTESTATION_REQUIRED, unattested)

        self.navigation_state.planned_path = [
            Waypoint(
                position=Position(latitude=leg.lat, longitude=leg.lon),
                target_speed=COVERAGE_SPEED_MPS,
            )
            for leg in legs
        ]
        self.navigation_state.current_waypoint_index = 0
        self.navigation_state.navigation_mode = NavigationMode.RETURN_HOME
        self.navigation_state.path_status = PathStatus.EXECUTING
        self.return_home_stop_reason = self._home_ended_at = None
        self._home_leg, self._home_legs = 1, len(legs)
        self._reset_fix_gate()
        self._home_task = asyncio.create_task(self._drive_home(legs))
        # One attestation covers the whole return, however many legs it has.
        self.claim_attestation("caller_leg", self.returning_home, source=HOME_SOURCE)
        logger.info("Returning to Home (%d leg(s))", len(legs))

    @staticmethod
    def _home_refused(reason: Any, detail: str) -> Exception:
        from .mission_service import MissionRefused

        logger.error("Return to base refused: %s", detail)
        return MissionRefused(reason, f"Cannot return to base: {detail}.")

    def _home_refusal(self) -> Exception | None:
        """Why a return to base may not start now, whatever its route; None when it may."""
        from ..models.mission import MissionReason
        from ..safety.estop_handler import estop_active
        from .mission_service import current_mission_service

        if estop_active():
            return self._home_refused(MissionReason.ESTOP, "emergency stop active - clear it first")
        missions = current_mission_service()
        if (
            self.autonomy_active()
            or self.returning_home()
            or (missions is not None and missions.driver() is not None)
        ):
            return self._home_refused(
                MissionReason.ANOTHER_MISSION_ACTIVE,
                "a mission, the AI loop or a return to base is driving - stop it first",
            )
        unauthorized = self.authorization_blocker()
        if unauthorized:
            return self._home_refused(MissionReason.NOT_AUTHORIZED, unauthorized)
        blocker = self.run_blocker()  # the engine, the battery, the interlocks
        if blocker:
            return self._home_refused(blocker.reason, blocker.why)
        silent = self.obstacle_sensor_blocker()  # an obstacle itself is no refusal
        if silent:
            return self._home_refused(MissionReason.OBSTACLE_SENSOR_UNAVAILABLE, silent)
        missing = self.fix_blocker()  # also expires a stale fix
        return self._home_refused(*missing) if missing else None

    async def _plan_home(self) -> list[Any]:
        """The legs from here to Home: blade off, at the speed a coverage plan is driven at.

        Planned in a thread: a boundary of many corners takes long enough to hold up the
        safety checks that share the event loop.
        """
        from ..models.mission import MissionReason, MissionWaypoint

        here = self.navigation_state.current_position

        def plan() -> list[tuple[float, float]]:
            boundaries, exclusions = load_zone_rings()
            return plan_home_route(
                (here.latitude, here.longitude),
                boundaries,
                exclusions,
                self.fence,
                COVERAGE_SPEED_MPS,
            )

        try:
            route = await asyncio.to_thread(plan)
        except HomeNotSaved as exc:
            raise self._home_refused(MissionReason.INVALID_STATE, str(exc)) from exc
        except HomeError as exc:
            raise self._home_refused(MissionReason.GEOFENCE, str(exc)) from exc
        except Exception as exc:
            logger.exception("Planning the way home failed")
            raise self._home_refused(
                MissionReason.GEOFENCE, f"the saved map cannot be used ({exc})"
            ) from exc
        percent = round(COVERAGE_SPEED_MPS / self.max_speed * 100)
        return [MissionWaypoint(lat=lat, lon=lon, speed=percent) for lat, lon in route]

    def returning_home(self) -> bool:
        """True while the return-to-base drive task is alive."""
        return self._home_task is not None and not self._home_task.done()

    def return_home_report(self) -> dict[str, Any]:
        """The running or last return to base, for the operator.

        ``state``: ``none`` | ``returning`` | ``arrived`` | ``stopped`` (``detail`` says why).
        """
        if self.return_home_stop_reason is not None:
            state, detail = "stopped", self.return_home_stop_reason
        elif self._home_ended_at is not None:
            state, detail = "arrived", "Home is reached. The mower has stopped, blade off."
        elif self.returning_home():
            state = "returning"
            detail = f"Driving to Home, blade off: leg {self._home_leg} of {self._home_legs}."
        else:
            state, detail = "none", None
        ended = self._home_ended_at
        return {
            "state": state,
            "detail": detail,
            "leg": self._home_leg,
            "legs": self._home_legs,
            "ended_at": None if ended is None else ended.isoformat(),
        }

    def blade_permit(self) -> str | None:
        """Why the PTO must be off now: a return to base (R7), or the obstacle stop."""
        if self.returning_home():
            return "a return to base drives with the blade off"
        return super().blade_permit()

    async def _drive_home(self, legs: list[Any]) -> None:
        """The return-to-base task: each leg through ``drive_caller_leg``, in order.

        A refused leg or a leg a gate ended ends the return with the reason. However the task
        ends (Home, a refusal, a gate, a stop, a cancel, an error) it leaves the outputs safe,
        as a mission task does: levers neutral, blade off, throttle idle.
        """
        from ..safety.estop_handler import estop_active, latch_reason

        try:
            await self.safe_stop(HOME_SOURCE)  # a blade engaged by hand goes off first
            for index, leg in enumerate(legs):
                self.navigation_state.current_waypoint_index = index
                self._home_leg = index + 1
                ended = await self.drive_caller_leg(
                    leg, self._still_returning, blade_allowed=False, source=HOME_SOURCE
                )
                if ended is None and not self._leg_arrived:  # this return's own gate
                    ended = f"emergency stop ({latch_reason()})" if estop_active() else STOPPED
                if ended is not None:
                    self._end_return_home(ended)
                    return
            self.navigation_state.current_waypoint_index = len(legs)
            self.navigation_state.path_status = PathStatus.COMPLETED
            self.navigation_state.navigation_mode = NavigationMode.IDLE
            self._home_ended_at = datetime.now(UTC)
            logger.info("Return to base: Home is reached")
        except Exception as exc:
            logger.exception("Return to base failed")
            self._end_return_home(f"an error stopped it ({exc})")
        finally:
            await self.safe_stop(HOME_SOURCE)

    def _still_returning(self) -> bool:
        """The return's own gate, polled at the top of every leg tick."""
        from ..safety.estop_handler import estop_active

        mode = self.navigation_state.navigation_mode
        return mode == NavigationMode.RETURN_HOME and not estop_active()

    def _end_return_home(self, why: str) -> None:
        """Record why the return ended early; the path is interrupted and the mode idle."""
        self.return_home_stop_reason = why
        self._home_ended_at = datetime.now(UTC)
        self.navigation_state.path_status = PathStatus.INTERRUPTED
        if self.navigation_state.navigation_mode == NavigationMode.RETURN_HOME:
            self.navigation_state.navigation_mode = NavigationMode.IDLE
        logger.warning("Return to base stopped: %s", why)

    async def stop_return_home(self) -> None:
        """End a return to base now: its task is cancelled and runs its safe stop. One that is
        still being planned does not start."""
        self._home_halts += 1
        task = self._home_task
        if task is None or task.done():
            return
        self._end_return_home(STOPPED)
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass

    def halt_for_estop(self) -> None:
        """Cancel the AI drive loop and a return to base; called synchronously from the E-stop
        latch and when the tractor's authorisation goes (``halt_autonomy``). Neither restarts
        by itself: return to base and AI navigation must be started again explicitly.
        """
        super().halt_for_estop()
        self._home_halts += 1
        task = self._home_task
        if task is None or task.done():
            return
        from ..safety.estop_handler import estop_active, latch_reason

        why = (
            f"emergency stop ({latch_reason() or 'unknown'})"
            if estop_active()
            else "the tractor's authorisation was revoked"
        )
        self._end_return_home(why)
        task.cancel()
