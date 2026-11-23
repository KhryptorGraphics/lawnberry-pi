"""Driving a mission's waypoints: the path check, the waypoint loop, the lever commands.

Moved unchanged out of ``navigation_service.py``; the methods run on NavigationService.
"""

import asyncio
import logging
import os
from datetime import UTC, datetime
from typing import Any

from ..models import (
    NavigationMode,
    PathStatus,
    Position,
    Waypoint,
)
from ..safety.estop_handler import (
    levers_neutral_or_estop,
    run_to_completion,
    trigger_emergency_stop,
)
from .navigation_support import EngineNotRunning

logger = logging.getLogger(__name__)


class MissionDriveMixin:
    """execute_mission / go_to_waypoint / set_speed for NavigationService."""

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
        return Containment(boundaries, exclusions, self.geofence_margin_m)

    async def _geofence_breach(self) -> bool:
        """One drive tick of containment: latch the E-stop on a breach. True when latched.

        The current (RTK, fresh: the fix gate ran first) position must be inside the
        saved boundary less ``geofence_margin_m`` and outside every exclusion zone. A
        breach is not a soft pause: the shared E-stop latches (levers neutral, blade off,
        throttle idle), which parks the mission with reason ``geofence``. The latch
        cancels the calling task, so the stop runs in its own task and the cancellation
        is re-raised after it.

        ponytail: with no fence loaded there is no check. ``MissionService`` refuses a
        mission without a boundary and ``start_ai_navigation`` refuses AI mode, so only a
        caller that bypasses both (``go_to_waypoint`` / ``_ai_inference_loop`` directly,
        as older unit tests do) gets here unfenced. Make this a latch when they have a map.
        """
        fence, here = self._containment, self.navigation_state.current_position
        if fence is None:
            return False
        try:
            why = (
                "at an unknown position"
                if here is None
                else fence.breach(here.latitude, here.longitude)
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
        Nothing re-engages it here: the mission's own waypoint rule does, with motion.
        """
        if held_since is None or self._clock() - held_since < self.hold_blade_off_s:
            return held_since
        from .tractor_service import get_tractor_service

        tractor = get_tractor_service()
        if tractor.enabled and tractor.state.blade_engaged:
            logger.warning(
                "Holding neutral for over %.1f s: disengaging the blade.", self.hold_blade_off_s
            )
            await tractor.engage_blade(False, source="navigation")
        return None

    def mission_path_blocker(self, mission: "Mission", index: int = 0) -> str | None:  # noqa: F821
        """Why a mission may not be driven from waypoint ``index`` on; None when it may.

        Used for a start (index 0) and a resume (the saved index). The mower
        can be anywhere (it was stopped, perhaps moved by hand), so the straight
        leg from where it is now to waypoint ``index``, and every leg after it,
        is checked against the operator's saved boundary (less the containment
        margin the drive loop enforces every tick) and exclusion zones before
        anything moves. Anything that prevents the check is itself a reason to
        refuse: never drive unchecked.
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
            from ..nav.geofence_validator import transit_blocker
            from ..nav.zone_coverage import load_zone_rings

            boundaries, exclusions = (
                [[LatLng(latitude=lat, longitude=lng) for lat, lng in ring] for ring in rings]
                for rings in load_zone_rings()
            )
            if not boundaries:
                return (
                    "no mowing boundary is saved, so the transit back to the path cannot be checked"
                )
            # ponytail: transit_blocker rebuilds the zone polygons per leg; build
            # them once if a mission's waypoint count ever makes a start slow.
            points = [LatLng(latitude=here.latitude, longitude=here.longitude)] + [
                LatLng(latitude=wp.lat, longitude=wp.lon) for wp in mission.waypoints[index:]
            ]
            for leg, (start, end) in enumerate(zip(points, points[1:], strict=False)):
                blocker = transit_blocker(
                    boundaries, exclusions, start, end, self.geofence_margin_m
                )
                if blocker is None:
                    continue
                if leg == 0:
                    return blocker
                return blocker.replace(
                    "the transit to the saved waypoint",
                    f"the leg from waypoint {index + leg} to {index + leg + 1}",
                )
            return None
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

    async def _drive_waypoints(
        self,
        mission: "Mission",  # noqa: F821
        mission_service: Any,
        start_index: int,
        blade_off_until_start: bool,
    ) -> None:
        """The waypoint loop of ``execute_mission``; this loop owns the waypoint index."""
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
            await self.go_to_waypoint(
                mission.waypoints[index],
                blade_allowed=not (blade_off_until_start and index == start_index),
                mission_id=mission.id,
            )

            # The go_to_waypoint method is blocking until the waypoint is reached or interrupted.
            # The loop will then proceed to the next waypoint.
            # We add a small sleep to prevent a tight loop if go_to_waypoint returns immediately.
            await asyncio.sleep(0.1)

        if self.navigation_state.navigation_mode == NavigationMode.AUTO:
            self.navigation_state.path_status = PathStatus.COMPLETED
            self.navigation_state.navigation_mode = NavigationMode.IDLE
            logger.info(f"Mission {mission.id} completed.")

    async def go_to_waypoint(
        self,
        waypoint: "MissionWaypoint",  # noqa: F821
        blade_allowed: bool = True,
        mission_id: str | None = None,
    ):
        """Navigate to a single waypoint and block until arrival.

        ``blade_allowed=False`` is a transit leg: the blade stays off whatever
        the waypoint says. ``mission_id`` is the mission this leg belongs to;
        it is never looked up by waypoint id (clients reuse those).
        """
        from ..models.tractor_control import TractorCommand
        from .mission_service import get_mission_service
        from .tractor_service import get_tractor_service

        mission_service = get_mission_service()
        tractor = get_tractor_service()

        target_pos = Position(latitude=waypoint.lat, longitude=waypoint.lon)
        logger.info(f"Navigating to waypoint: {target_pos.latitude}, {target_pos.longitude}")

        # The blade/PTO is driven per tick below through tractor.apply()'s
        # blade_engaged field; there is no other blade actuator.
        holding = False
        held_since: float | None = None
        while True:
            # Check for interruptions (pause/abort)
            if mission_id:
                status = mission_service.mission_statuses.get(mission_id)
                if not status or status.status != "running":
                    logger.info("Waypoint navigation interrupted.")
                    await self._stop_platform()
                    return

            if self.authorization_blocker():
                # Revoked mid-mission: neutral levers, and the mission is paused
                # so that authorising again does not restart the motion.
                logger.warning("Tractor authorisation lost; pausing waypoint navigation.")
                await self._stop_platform()
                if mission_id:
                    mission_service.pause_unauthorized(mission_id)
                return

            # No position or no heading (never seen, or stale): never drive on,
            # and never wait unbounded. The PCA9685 holds its last pulse, so
            # neutral goes out on the first tick; the mission drives again only
            # after the hold-off, and once the time lost adds up to the grace it
            # is safe-stopped and paused -- it does not resume by itself.
            may_drive, pause = self._fix_gate()
            if pause:
                logger.error(
                    "Mission: %s for %.1f s; pausing.", pause[1], self._grace_for(pause[0])
                )
                if mission_id:
                    mission_service.pause_for(
                        mission_id,
                        pause[0],
                        f"Paused: {pause[1]}. Resume when it is available again.",
                    )
                await self.safe_stop("sensor_loss")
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
                return

            distance_to_target = self.path_planner.calculate_distance(
                self.navigation_state.current_position, target_pos
            )

            if distance_to_target <= self.waypoint_tolerance:
                logger.info(f"Waypoint reached: {waypoint.lat}, {waypoint.lon}")
                await self._stop_platform()  # Stop at waypoint
                if self.navigation_state.advance_waypoint():
                    logger.info(
                        f"Advanced to next waypoint index: {self.navigation_state.current_waypoint_index}"  # noqa: E501
                    )
                else:
                    logger.info("Final waypoint in path reached.")
                break

            # Calculate heading and apply motor commands
            heading_to_target = self.path_planner.calculate_bearing(
                self.navigation_state.current_position, target_pos
            )

            current_heading = self.navigation_state.heading

            heading_error = (heading_to_target - current_heading + 180) % 360 - 180

            # Proportional controller for turning
            turn_effort = max(
                -1.0, min(1.0, heading_error / 45.0)
            )  # Normalize error to [-1, 1] over a 90 degree arc

            # Set speed (scale by waypoint speed preference when provided)
            base_speed = self.cruise_speed
            try:
                if hasattr(waypoint, "speed") and isinstance(waypoint.speed, int):
                    base_speed = max(
                        0.1, min(self.max_speed, (waypoint.speed / 100.0) * self.max_speed)
                    )
            except Exception:
                base_speed = self.cruise_speed

            forward_speed = base_speed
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

            # Clamp speeds
            left_speed = max(-self.max_speed, min(self.max_speed, left_speed))
            right_speed = max(-self.max_speed, min(self.max_speed, right_speed))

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
                    blade_engaged=bool(waypoint.blade_on) and blade_allowed,
                )
                try:
                    await tractor.apply(cmd)
                except Exception as e:
                    logger.error(f"Failed to apply tractor command: {e}")
                    try:
                        await tractor.emergency_stop()
                    except Exception:
                        pass
                    return
                self._refresh_heading(self._clock())  # a commanded pivot ends a held heading now

                # Simulation of movement
                await asyncio.sleep(0.2)  # Control loop at 5Hz
                continue

            try:
                await self.set_speed(left_speed, right_speed)
            except Exception as e:
                logger.error(f"Failed to set motor speed: {e}")
                try:
                    await self.set_speed(0.0, 0.0)
                except Exception:
                    pass
                return

            # Simulation of movement
            await asyncio.sleep(0.2)  # Control loop at 5Hz

    async def set_speed(self, left_speed: float, right_speed: float) -> None:
        """Drive helper: left/right ground speeds onto the tractor's twin drive levers.

        The tractor is the only drive platform. With it disabled
        (``config/tractor.yaml`` ``enabled: false``) there is no drive output:
        in SIM_MODE the commanded speed is tracked for the UI, on hardware the
        call raises instead of pretending to move.
        """
        from .tractor_service import get_tractor_service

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
                await levers_neutral_or_estop(tractor, "navigation")
                return
            result = await tractor.set_levers(_normalize(ls), _normalize(rs))
            if result.get("status") != "ok":  # the caller must see a refused motion command
                raise RuntimeError(f"Lever command not accepted: {result.get('reason')}")
            self._refresh_heading(self._clock())
            return

        if os.getenv("SIM_MODE", "0") == "1":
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
