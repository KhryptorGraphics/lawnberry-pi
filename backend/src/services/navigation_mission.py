"""Driving a mission's waypoints: the path check, the waypoint loop, the lever commands.

Moved unchanged out of ``navigation_service.py``; the methods run on NavigationService.
"""

import asyncio
import logging
import math
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from ..core.simulation import is_simulation_mode
from ..models import (
    NavigationMode,
    PathStatus,
    Position,
    Waypoint,
)
from ..models.mission import MissionReason
from ..nav.motion_watch import MotionWatch
from ..nav.path_follower import PathFollower
from ..safety.estop_handler import (
    levers_neutral_or_estop,
    run_to_completion,
    trigger_emergency_stop,
)
from .navigation_guards import RunBlocker
from .navigation_obstacle import MISSION_SOURCE, NAVIGATION_SOURCE, limit_speeds
from .navigation_support import EngineNotRunning

logger = logging.getLogger(__name__)

# Heading sources that stay valid through a turn on the spot (nav/heading_estimator.py).
PIVOT_HEADINGS = ("imu_fused", "imu_absolute")


_NO_ROOM_TO_TURN = RunBlocker(
    MissionReason.GEOFENCE,
    "the mower has lost its line beside the fence and has no room there to turn on the spot",
    "Drive it at least two metres inwards by hand, then resume.",
)


class MissionDriveMixin:
    """execute_mission / go_to_waypoint / set_speed for NavigationService."""

    _caller_leg_driving = False  # a drive_caller_leg leg is running (autonomy_active)
    _leg_arrived = False  # the last go_to_waypoint leg reached its waypoint (not a gate)
    # Why the last leg ended early, for the operator. None: it arrived, or the caller ended it.
    _leg_end_reason: str | None = None

    def attestation_blocker(self, continue_use: str | None = None) -> str | None:
        """Why autonomy may not start now for lack of the operator's attestation (R17); None
        when it may. Like the authorisation: the operator attests, autonomy only checks and
        takes it (``claim_attestation``). ``continue_use``: see the tractor's own method.
        """
        from .tractor_service import get_tractor_service

        tractor = get_tractor_service()
        return tractor.attestation_blocker(continue_use) if tractor.enabled else None

    def claim_attestation(self, use: str, alive: Callable[[], bool], **kw: Any) -> None:
        """A start takes the operator's attestation; ``alive`` says how long its run lasts."""
        from .tractor_service import get_tractor_service

        tractor = get_tractor_service()
        if tractor.enabled:
            tractor.claim_attestation(use, alive, **kw)

    def load_containment(self):
        """The saved boundary and exclusion zones as this run's per-tick fence.

        Read once per run (a mission start or resume, an AI start): a map edited while
        the mower drives applies from the next run. Raises when there is no usable
        boundary or the map cannot be read: nothing drives unchecked.
        """
        from ..models import LatLng
        from ..nav.geofence_validator import Containment
        from ..nav.zone_coverage import load_zone_rings

        boundaries, exclusions = (
            [[LatLng(latitude=lat, longitude=lng) for lat, lng in ring] for ring in rings]
            for rings in load_zone_rings()
        )
        return Containment(boundaries, exclusions, limits=self.fence)

    def _leg_speed(self, waypoint: Any) -> float:
        """Ground speed (m/s) a leg to ``waypoint`` is driven at: its speed percentage."""
        speed = getattr(waypoint, "speed", None)
        if not isinstance(speed, int):
            return self.cruise_speed
        return max(0.1, min(self.max_speed, speed / 100.0 * self.max_speed))

    def _commanded_ground_speed(self) -> float:
        """Ground speed (m/s) the levers command now: their signed mean, so a pivot is 0.

        An unreadable lever state is taken as full speed: the larger margin.
        """
        from .tractor_service import get_tractor_service

        try:
            state = get_tractor_service().state
            return abs(state.left_lever + state.right_lever) / 2.0 * self.max_speed
        except Exception:
            return self.max_speed

    async def _geofence_breach(self) -> bool:
        """One drive tick of containment: latch the E-stop on a breach. True when latched.

        At the current (RTK, fresh: the fix gate ran first) position the machine must be
        inside the saved boundary and clear of every exclusion zone, and must stay so until
        it would have stopped from the speed the levers command (``Containment``). A breach
        is not a soft pause: the shared
        E-stop latches (levers neutral, blade off, throttle idle), which parks the
        mission with reason ``geofence``. The latch cancels the calling task, so the
        stop runs in its own task and the cancellation is re-raised after it.

        ponytail: with no fence loaded there is no check. ``MissionService`` refuses a
        mission without a boundary and ``start_ai_navigation`` refuses AI mode, so only a
        caller that bypasses both (``go_to_waypoint`` / ``_ai_inference_loop`` directly,
        as older unit tests do) gets here unfenced. Make this a latch when they have a map.
        """
        fence = self._containment
        if fence is None:
            return False
        try:
            here, pose = self._position_now(), self._fence_pose()
            why = (
                "at an unknown position"
                if here is None
                else fence.breach(*here, self._commanded_ground_speed(), pose)
            )
        except Exception as exc:
            why = f"where the boundary could not be checked ({exc})"
        if why is None:
            return False
        logger.critical("Geofence: the mower is %s; latching the emergency stop.", why)
        await run_to_completion(trigger_emergency_stop(f"geofence: the mower is {why}"))
        return True

    async def _blade_off_if_held(self, held_since: float | None) -> float | None:
        """Disengage the blade once a neutral hold has lasted ``hold_blade_off_s``.

        Returns the hold start still to watch (None once the blade has been dropped).
        Nothing re-engages it here: the waypoint rule does, once the mower has been
        moving again for ``blade_reengage_delay_s`` (``_blade_now``).
        """
        if held_since is None or self._clock() - held_since < self.hold_blade_off_s:
            return held_since
        from .tractor_service import get_tractor_service

        tractor = get_tractor_service()
        if tractor.enabled and tractor.state.blade_engaged:
            logger.warning(
                "Holding neutral for over %.1f s: disengaging the blade.", self.hold_blade_off_s
            )
            await tractor.engage_blade(False, source=NAVIGATION_SOURCE)
        return None

    def _blade_now(self, tractor: Any, wanted: bool) -> bool:
        """Whether this drive tick commands the blade on.

        A blade that is already on stays on (a short hold does not cycle the clutch).
        One that is off is switched on only after ``blade_reengage_delay_s`` of lever
        motion the tractor accepted, so never in the tick the mower starts to move.
        """
        now = self._clock()
        if not tractor.state.moving:
            self._moving_since = None
        elif self._moving_since is None:
            self._moving_since = now
        if not wanted:
            return False
        if tractor.state.blade_engaged:
            return True
        since = self._moving_since
        return since is not None and now - since >= self.blade_reengage_delay_s

    async def _end_leg(self, mission_id: str | None, blocker: RunBlocker) -> None:
        """End the leg for good: pause its mission, then blade off, levers neutral, throttle
        idle. Only a person resumes it."""
        from .mission_service import get_mission_service

        logger.error("Mission: %s; pausing.", blocker.why)
        self._leg_end_reason = blocker.why
        if mission_id:
            get_mission_service().pause_for(
                mission_id, blocker.reason, f"Paused: {blocker.why}. {blocker.advice}"
            )
        await self.safe_stop(str(blocker.reason))

    def mission_path_blocker(self, mission: "Mission", index: int = 0) -> str | None:  # noqa: F821
        """Why a mission may not be driven from waypoint ``index`` on; None when it may.

        Used for a start (index 0) and a resume (the saved index). The mower
        can be anywhere (it was stopped, perhaps moved by hand), so the straight
        leg from where it is now to waypoint ``index``, and every leg after it,
        is checked against the operator's saved boundary and exclusion zones,
        each with the containment margin the drive loop enforces every tick at
        that leg's speed, before anything moves. Anything that prevents the check
        is itself a reason to refuse: never drive unchecked.
        """
        if not mission.waypoints:
            return None  # nothing to drive
        if not 0 <= index < len(mission.waypoints):
            return "the saved waypoint index is outside the mission"
        self._expire_fix()
        here = self.navigation_state.current_position
        if here is None:
            return "the mower's position is unknown"
        try:
            from ..models import LatLng
            from ..nav.geofence_validator import first_blocked_leg
            from ..nav.zone_coverage import load_zone_rings

            boundaries, exclusions = (
                [[LatLng(latitude=lat, longitude=lng) for lat, lng in ring] for ring in rings]
                for rings in load_zone_rings()
            )
            if not boundaries:
                return (
                    "no mowing boundary is saved, so the transit back to the path cannot be checked"
                )
            points = [LatLng(latitude=here.latitude, longitude=here.longitude)] + [
                LatLng(latitude=wp.lat, longitude=wp.lon) for wp in mission.waypoints[index:]
            ]
            if self.fence.follows_line:
                return self._outline_path_blocker(points, mission.waypoints, index)
            margins = [
                self.fence.margin_at(self._leg_speed(wp)) for wp in mission.waypoints[index:]
            ]
            found = first_blocked_leg(boundaries, exclusions, points, margins)
            if found is None:
                return None
            leg, blocker = found
            if leg == 0:
                return blocker
            return blocker.replace(
                "the transit to the saved waypoint",
                f"the leg from waypoint {index + leg} to {index + leg + 1}",
            )
        except Exception as exc:
            logger.exception("Mission boundary check failed")
            return f"the boundary check could not be run ({exc})"

    async def execute_mission(
        self,
        mission: "Mission",  # noqa: F821
        start_index: int = 0,
        blade_off_until_start: bool = False,
    ):
        """Execute a mission by navigating to each waypoint.

        ``start_index`` continues a paused mission at its saved waypoint.
        ``blade_off_until_start`` keeps the blade off for the leg that brings
        the mower back to that waypoint; from there on the waypoints decide.
        """
        from .mission_service import get_mission_service

        mission_service = get_mission_service()

        # Refuse before any state mutation. The mission service makes the same
        # check before it answers the operator; this one covers direct callers.
        engine = self.engine_blocker()
        if engine:
            raise EngineNotRunning(f"Cannot start mission: {engine}")

        try:
            self._containment = self.load_containment()
        except Exception as exc:
            # MissionService has just checked the same map (mission_path_blocker) and
            # refuses a mission without a boundary; only a direct caller arrives here.
            self._containment = None
            logger.error("Mission %s runs with NO per-tick fence: %s", mission.id, exc)
        logger.info(f"Starting mission execution: {mission.id} - {mission.name}")
        self.navigation_state.navigation_mode = NavigationMode.AUTO
        self.navigation_state.path_status = PathStatus.EXECUTING

        # Convert MissionWaypoints to Navigation Waypoints
        self.navigation_state.planned_path = [
            Waypoint(
                position=Position(latitude=wp.lat, longitude=wp.lon),
                target_speed=(wp.speed / 100.0 * self.max_speed),
            )
            for wp in mission.waypoints
        ]

        start_index = max(0, min(int(start_index), len(mission.waypoints) - 1))
        self.navigation_state.current_waypoint_index = start_index
        self.navigation_state.operation_start_time = datetime.now(UTC)

        self._mission_driving = True
        self._reset_fix_gate()
        try:
            await self._drive_waypoints(
                mission, mission_service, start_index, blade_off_until_start
            )
        finally:
            self._mission_driving = False
            self._forget_obstacle_hold()

    async def _drive_waypoints(
        self,
        mission: "Mission",  # noqa: F821
        mission_service: Any,
        start_index: int,
        blade_off_until_start: bool,
    ) -> None:
        """The waypoint loop of ``execute_mission``; this loop owns the waypoint index."""
        follower: PathFollower | None = None
        followed_from = 0
        while self.navigation_state.current_waypoint_index < len(
            self.navigation_state.planned_path
        ):
            status = mission_service.mission_statuses.get(mission.id)
            if not status or status.status != "running":
                logger.warning(
                    f"Mission {mission.id} interrupted. Status: {status.status if status else 'N/A'}"  # noqa: E501
                )
                self.navigation_state.path_status = PathStatus.INTERRUPTED
                self.navigation_state.navigation_mode = NavigationMode.IDLE
                return

            index = self.navigation_state.current_waypoint_index
            if follower is None:
                follower, followed_from = self._follow(mission.waypoints[index:]), index
            if follower is not None:
                follower.leg = index - followed_from + 1
            await self.go_to_waypoint(
                mission.waypoints[index],
                blade_allowed=not (blade_off_until_start and index == start_index),
                mission_id=mission.id,
                follower=follower,
            )

            # The go_to_waypoint method is blocking until the waypoint is reached or interrupted.
            # The loop will then proceed to the next waypoint.
            # We add a small sleep to prevent a tight loop if go_to_waypoint returns immediately.
            await asyncio.sleep(0.1)

        if self.navigation_state.navigation_mode == NavigationMode.AUTO:
            self.navigation_state.path_status = PathStatus.COMPLETED
            self.navigation_state.navigation_mode = NavigationMode.IDLE
            logger.info(f"Mission {mission.id} completed.")

    async def drive_caller_leg(
        self,
        waypoint: "MissionWaypoint",  # noqa: F821
        should_continue: Callable[[], bool],
        *,
        blade_allowed: bool = True,
        source: str = "caller_leg",
        run_alive: Callable[[], bool] | None = None,
    ) -> str | None:
        """Drive one leg that belongs to no mission (the Thor plan follower, a return to base),
        every gate on.

        Returns why the leg was refused before anything moved, or why a gate ended it on the
        way. None: it arrived (``_leg_arrived``), or ``should_continue`` ended it. Refused while
        a mission or the AI loop drives, without
        authorisation or a running engine, without a usable saved boundary, or when the
        straight leg from here leaves it or crosses an exclusion zone (the mission start check,
        with the per-tick margin at the leg's speed), and without the operator's attestation
        (R17). While the leg runs it counts as an autonomous run (``autonomy_active``: the
        obstacle monitor and the blade permit see it) and the saved boundary is its per-tick
        fence (a breach latches the E-stop), exactly as for a mission leg; ``should_continue``
        is polled at the top of every tick.

        The first leg of a run takes the attestation; ``run_alive`` says how long the caller's
        run lasts (the follower: until it stands down), and the legs that follow while it is
        true go on under it. Without ``run_alive`` the run is this one leg.
        """
        from types import SimpleNamespace

        if self.autonomy_active():
            return "a mission or the AI loop is driving"
        unauthorized = self.authorization_blocker()
        if unauthorized:
            return unauthorized
        standing = self.run_blocker()  # the engine, the battery, the interlocks
        if standing:
            return standing.why
        try:
            fence = self.load_containment()
        except Exception as exc:
            return f"the mowing boundary cannot be used: {exc}"
        blocker = self.mission_path_blocker(SimpleNamespace(waypoints=[waypoint]))
        if blocker is not None:
            return blocker
        blocker = self.attestation_blocker(continue_use="caller_leg")
        if blocker is not None:
            return blocker
        previous = self._containment
        self._containment = fence
        self.claim_attestation(
            "caller_leg",
            run_alive or (lambda: self._caller_leg_driving),
            continue_use=True,
            source=source,
        )
        self._caller_leg_driving = True
        try:
            await self.go_to_waypoint(
                waypoint, blade_allowed, should_continue=should_continue, source=source
            )
        finally:
            self._caller_leg_driving = False
            self._containment = previous
            self._forget_obstacle_hold()
        return self._leg_end_reason

    async def go_to_waypoint(
        self,
        waypoint: "MissionWaypoint",  # noqa: F821
        blade_allowed: bool = True,
        mission_id: str | None = None,
        *,
        should_continue: Callable[[], bool] | None = None,
        source: str = MISSION_SOURCE,
        follower: PathFollower | None = None,
    ):
        """Navigate to a single waypoint and block until arrival.

        ``blade_allowed=False`` is a transit leg: the blade stays off whatever
        the waypoint says. ``mission_id`` is the mission this leg belongs to;
        it is never looked up by waypoint id (clients reuse those).

        ``should_continue`` is the caller's gate for a leg that belongs to no mission
        (``drive_caller_leg``): polled at the top of every tick, before anything is
        commanded; the first False soft-stops the platform and returns without arriving.
        Such a leg never reads the mission service and never moves the path's waypoint
        index. ``source`` labels the tractor commands: never a manual source, so the tractor's
        chokepoint limiter caps every leg (a mission's as well as a caller's). ``follower``
        holds the whole path this waypoint is on; without one the leg is a path of its own.
        """
        from ..models.tractor_control import TractorCommand
        from .mission_service import get_mission_service
        from .tractor_service import get_tractor_service

        caller_leg = should_continue is not None
        self._leg_arrived = False
        self._leg_end_reason = None
        if caller_leg and mission_id is not None:
            raise ValueError("a caller-gated leg belongs to no mission")
        mission_service = None if caller_leg else get_mission_service()
        tractor = get_tractor_service()

        target_pos = Position(latitude=waypoint.lat, longitude=waypoint.lon)
        logger.info(f"Navigating to waypoint: {target_pos.latitude}, {target_pos.longitude}")

        # The blade/PTO is driven per tick below through tractor.apply()'s
        # blade_engaged field; there is no other blade actuator.
        holding = False
        held_since: float | None = None
        pivoting = False
        self._watch = MotionWatch(self.max_speed)
        while True:
            if caller_leg and not should_continue():
                logger.info("Waypoint navigation halted by the caller's gate.")
                await self._stop_platform()
                return

            # Check for interruptions (pause/abort)
            if mission_id:
                status = mission_service.mission_statuses.get(mission_id)
                if not status or status.status != "running":
                    logger.info("Waypoint navigation interrupted.")
                    await self._stop_platform()
                    return

            unauthorized = self.authorization_blocker()
            if unauthorized:
                # Revoked mid-mission: neutral levers, and the mission is paused
                # so that authorising again does not restart the motion.
                logger.warning("Tractor authorisation lost; pausing waypoint navigation.")
                self._leg_end_reason = unauthorized
                await self._stop_platform()
                if mission_id:
                    mission_service.pause_unauthorized(mission_id)
                return

            blocker = self.run_blocker()
            if blocker:
                await self._end_leg(mission_id, blocker)
                return

            # No position or no heading (never seen, or stale): never drive on,
            # and never wait unbounded. The PCA9685 holds its last pulse, so
            # neutral goes out on the first tick; the mission drives again only
            # after the hold-off, and once the time lost adds up to the grace it
            # is safe-stopped and paused -- it does not resume by itself.
            may_drive, pause = self._fix_gate()
            if pause:
                logger.error("Mission: no fix for %.1f s.", self._grace_for(pause[0]))
                advice = "Resume when it is available again."
                await self._end_leg(mission_id, RunBlocker(*pause, advice))
                return
            if not may_drive:
                if not holding:
                    holding, held_since = True, self._clock()
                    logger.warning("Mission: no usable position/heading; holding neutral.")
                    await self._stop_platform()
                held_since = await self._blade_off_if_held(held_since)
                await asyncio.sleep(0.1)
                continue
            holding = False
            if await self._geofence_breach():
                self._leg_end_reason = "the mower left its boundary: emergency stop"
                return
            # The obstacle stop (an attached guard): a hold drives nothing this tick, blade
            # off and levers neutral; otherwise the forward speed is capped below.
            obstacle = self.obstacle_gate()
            if obstacle.hold:
                await self._obstacle_stand_down(obstacle)
                await asyncio.sleep(0.1)
                continue
            self._obstacle_released()

            if follower is None:
                follower = self._follow([waypoint])
            look = None
            if follower is not None:
                here = self._position_now()
                look = follower.look(*here, self._leg_speed(waypoint), self.waypoint_tolerance)
                distance_to_target, arrived = look.to_stop_m, look.passed
            else:
                distance_to_target = self.path_planner.calculate_distance(
                    self.navigation_state.current_position, target_pos
                )
                arrived = distance_to_target <= self.waypoint_tolerance

            if arrived:
                logger.info(f"Waypoint reached: {waypoint.lat}, {waypoint.lon}")
                self._leg_arrived = True
                if look is None or look.stop or caller_leg:
                    await self._stop_platform()  # Stop at waypoint
                if caller_leg:
                    pass  # a leg of no mission: the path's index is not its to move
                elif self.navigation_state.advance_waypoint():
                    logger.info(
                        f"Advanced to next waypoint index: {self.navigation_state.current_waypoint_index}"  # noqa: E501
                    )
                else:
                    logger.info("Final waypoint in path reached.")
                break

            # Calculate heading and apply motor commands
            heading_to_target = (
                look.steer_deg
                if look is not None
                else self.path_planner.calculate_bearing(
                    self.navigation_state.current_position, target_pos
                )
            )

            current_heading = self.navigation_state.heading

            heading_error = (heading_to_target - current_heading + 180) % 360 - 180

            # Proportional controller for turning
            turn_effort = max(
                -1.0, min(1.0, heading_error / 45.0)
            )  # Normalize error to [-1, 1] over a 90 degree arc
            if look is not None:
                turn_effort = follower.effort(
                    look, current_heading, heading_error, self._leg_speed(waypoint), self._clock()
                )

            # A large heading change (a row end, the start of a transit): turn on the
            # spot before driving on, so the turn needs no room towards the fence.
            pivoting = self.fence.turn == "pivot" and abs(heading_error) > (
                self.pivot_exit_deg if pivoting else self.pivot_enter_deg
            )
            if pivoting and not self._heading_survives_a_pivot():
                await self._pause_for_turn(mission_id)
                return
            if pivoting and look is not None and not self._room_to_turn():
                await self._end_leg(mission_id, _NO_ROOM_TO_TURN)
                return

            # Set speed (scale by waypoint speed preference when provided), slowing
            # towards the waypoint so the lagging wheels do not carry the mower past it.
            base_speed = self._leg_speed(waypoint)
            forward_speed = min(
                base_speed,
                max(self.approach_min_speed, distance_to_target / self.approach_slowdown_s),
            )
            if abs(heading_error) > 30:
                forward_speed *= 0.5  # Slow down for sharp turns

            # Same differential math for every platform: a zero-turn mower's
            # twin drive levers and a differential-drive mower's wheel motors
            # both just take independent left/right speed commands -- reuse it
            # rather than inventing per-platform control math.
            # ponytail: proportional heading-error control, not pure pursuit
            # (this codebase has no wheelbase/steering-angle config that would
            # make curvature math meaningful); revisit if field testing on
            # either platform shows oscillation.
            # heading_error > 0 means the bearing is clockwise of the heading, so the
            # mower must turn RIGHT: the LEFT lever pulls ahead (a right turn slows the
            # right side, as ActionPrediction.to_motor_commands does). The opposite
            # sign would turn away from the target and spin the mower in place.
            left_speed = forward_speed * (1 + turn_effort)
            right_speed = forward_speed * (1 - turn_effort)
            if pivoting:
                # Counter-rotate: no ground speed. Proportional, so the lagging wheels
                # settle on the bearing; never under 0.1 lever (a real lever's dead band).
                lever = max(
                    0.1, min(self.pivot_lever, abs(heading_error) / 90.0 * self.pivot_lever)
                )
                left_speed = math.copysign(lever * self.max_speed, heading_error)
                right_speed = -left_speed

            # Clamp speeds
            left_speed = max(-self.max_speed, min(self.max_speed, left_speed))
            right_speed = max(-self.max_speed, min(self.max_speed, right_speed))
            left_speed, right_speed = limit_speeds(left_speed, right_speed, obstacle.cap_mps)

            if tractor.enabled:
                # TractorCommand's ge=/le= fields reject out-of-range values
                # instead of clamping, so normalize onto the lever range and
                # clamp here before construction.
                left_lever = max(-1.0, min(1.0, left_speed / self.max_speed))
                right_lever = max(-1.0, min(1.0, right_speed / self.max_speed))
                cmd = TractorCommand(
                    left_lever=left_lever,
                    right_lever=right_lever,
                    throttle=self.tractor_engine_throttle,
                    blade_engaged=self._blade_now(
                        tractor, bool(waypoint.blade_on) and blade_allowed
                    ),
                )
                try:
                    blocker = await self.drive(cmd, source)
                except Exception as e:
                    logger.error(f"Failed to apply tractor command: {e}")
                    self._leg_end_reason = f"a drive command failed ({e}): emergency stop"
                    try:
                        await tractor.emergency_stop()
                    except Exception:
                        pass
                    return
                if blocker:
                    await self._end_leg(mission_id, blocker)
                    return

                # Simulation of movement
                await asyncio.sleep(0.2)  # Control loop at 5Hz
                continue

            try:
                await self.set_speed(left_speed, right_speed)
            except Exception as e:
                logger.error(f"Failed to set motor speed: {e}")
                self._leg_end_reason = f"a drive command failed ({e})"
                try:
                    await self.set_speed(0.0, 0.0)
                except Exception:
                    pass
                return

            # Simulation of movement
            await asyncio.sleep(0.2)  # Control loop at 5Hz

    def _heading_survives_a_pivot(self) -> bool:
        """True when the heading in use stays valid through a turn on the spot.

        The IMU sources do. A GPS course is the direction of TRAVEL: a pivot ends it, and
        an arc would end it too while needing the larger arc inset the plan was not made
        with. A service that was never fed (the older test rigs) is not judged.
        """
        return not self._fed or self.navigation_state.heading_source in PIVOT_HEADINGS

    async def _pause_for_turn(self, mission_id: str | None) -> None:
        """A turn on the spot is needed and the heading would not survive it: stop, pause."""
        from ..models.mission import MissionReason

        why = (
            "the next leg needs a turn on the spot and the heading in use "
            f"({self.navigation_state.heading_source or 'none'}) would not survive it: drive "
            "straight, turn and drive straight again by hand so an IMU heading is learned"
        )
        blocker = RunBlocker(MissionReason.HEADING_UNAVAILABLE, why, "Then resume.")
        await self._end_leg(mission_id, blocker)

    async def set_speed(self, left_speed: float, right_speed: float) -> None:
        """Drive helper: left/right ground speeds onto the tractor's twin drive levers.

        The tractor is the only drive platform. With it disabled
        (``config/tractor.yaml`` ``enabled: false``) there is no drive output:
        in SIM_MODE the commanded speed is tracked for the UI, on hardware the
        call raises instead of pretending to move.

        A speed that is not a finite number is refused: the levers go to neutral and the call
        raises, so a mission leg ends as on any failed drive command. It is never clamped:
        ``min(max_speed, nan)`` is full speed.
        """
        from .tractor_service import get_tractor_service

        if not (math.isfinite(left_speed) and math.isfinite(right_speed)):
            await self.set_speed(0.0, 0.0)
            raise ValueError(f"non-finite speed demand ({left_speed}, {right_speed}) refused")

        # Clamp inputs for safety
        ls = max(-self.max_speed, min(self.max_speed, float(left_speed)))
        rs = max(-self.max_speed, min(self.max_speed, float(right_speed)))

        # Update desired velocity estimate (magnitude)
        try:
            self.navigation_state.target_velocity = float(max(abs(ls), abs(rs)))
        except Exception:
            self.navigation_state.target_velocity = None

        tractor = get_tractor_service()
        if tractor.enabled:

            def _normalize(v: float) -> float:
                if self.max_speed <= 0:
                    return 0.0
                return max(-1.0, min(1.0, v / self.max_speed))

            if not (ls or rs):
                # A neutral that is refused or fails is never swallowed.
                await levers_neutral_or_estop(tractor, NAVIGATION_SOURCE)
                return
            # Autonomous (missions and the AI loop): the chokepoint limiter caps it.
            result = await tractor.set_levers(
                _normalize(ls), _normalize(rs), source=NAVIGATION_SOURCE
            )
            if result.get("status") != "ok":  # the caller must see a refused motion command
                raise RuntimeError(f"Lever command not accepted: {result.get('reason')}")
            self._refresh_heading(self._clock())
            return

        if is_simulation_mode():
            # Roughly reflect commanded speed in reported velocity for UI
            try:
                self.navigation_state.velocity = float((abs(ls) + abs(rs)) / 2.0)
            except Exception:
                pass
            return

        raise RuntimeError("No drive platform enabled (config/tractor.yaml enabled: false)")

    async def _stop_platform(self) -> None:
        """Soft stop: zero ground speed without revoking tractor authorization.

        Use at *expected* stop points (waypoint reached, mission interrupted/
        paused). Unlike ``emergency_stop()``, this never revokes authorization
        or blade state and needs no operator ``clear_emergency()`` afterward —
        reserve the hard stop for an actual command failure.
        """

        await self.set_speed(0.0, 0.0)  # tractor: neutral levers, escalated if not confirmed
