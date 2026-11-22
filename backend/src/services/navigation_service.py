"""
NavigationService for LawnBerry Pi v2
Path planning, navigation, and sensor fusion with safety constraints
"""

import asyncio
import logging
import math
import os
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, Optional

import yaml

from ..models import (
    NavigationMode,
    NavigationState,
    Obstacle,
    PathStatus,
    Position,
    SensorData,
    Waypoint,
)
from ..nav.location_features import CoverageMap
from ..nav.path_planner import PathPlanner
from ..safety.estop_handler import levers_neutral_or_estop

logger = logging.getLogger(__name__)


## Path planning moved to backend.src.nav.path_planner.PathPlanner


def _load_limits() -> dict[str, Any]:
    """``config/limits.yaml`` as a dict; {} when it is missing or unreadable (defaults apply)."""
    path = os.path.join(os.getenv("LAWNBERRY_CONFIG_DIR", "config"), "limits.yaml")
    try:
        with open(path) as fh:
            return yaml.safe_load(fh) or {}
    except FileNotFoundError:
        return {}
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Could not read %s: %s; using the default fix limits", path, exc)
        return {}


class ObstacleDetector:
    """Obstacle detection and avoidance"""

    def __init__(self, safety_distance: float = 1.0):
        self.safety_distance = safety_distance
        self.detected_obstacles: list[Obstacle] = []

    def update_obstacles_from_sensors(self, sensor_data: SensorData) -> list[Obstacle]:
        """Update obstacle list from sensor data"""
        obstacles = []
        obstacle_id_counter = 0

        # ToF sensor obstacles
        if sensor_data.tof_left and sensor_data.tof_left.distance:
            if sensor_data.tof_left.distance < 1000:  # Less than 1 meter
                obstacles.append(
                    Obstacle(
                        id=f"tof_left_{obstacle_id_counter}",
                        position=Position(latitude=0, longitude=0),  # Relative position
                        confidence=0.8,
                        obstacle_type="static",
                        detection_source="tof",
                    )
                )
                obstacle_id_counter += 1

        if sensor_data.tof_right and sensor_data.tof_right.distance:
            if sensor_data.tof_right.distance < 1000:  # Less than 1 meter
                obstacles.append(
                    Obstacle(
                        id=f"tof_right_{obstacle_id_counter}",
                        position=Position(latitude=0, longitude=0),  # Relative position
                        confidence=0.8,
                        obstacle_type="static",
                        detection_source="tof",
                    )
                )
                obstacle_id_counter += 1

        self.detected_obstacles = obstacles
        return obstacles

    def is_path_clear(self, current_pos: Position, target_pos: Position) -> bool:
        """Check if path to target is clear of obstacles"""
        # Simple obstacle checking - would be more sophisticated in real implementation
        for obstacle in self.detected_obstacles:
            if obstacle.confidence > 0.5:
                # Check if obstacle is near the path
                return False
        return True


class DeadReckoningSystem:
    """Dead reckoning navigation fallback"""

    def __init__(self):
        self.last_gps_position: Position | None = None
        self.last_gps_time: datetime | None = None
        self.estimated_position: Position | None = None
        self.drift_estimate: float = 0.0
        self.active = False

    def update_gps_reference(self, gps_position: Position):
        """Update GPS reference for dead reckoning"""
        self.last_gps_position = gps_position
        self.last_gps_time = datetime.now(UTC)
        self.estimated_position = gps_position
        self.active = False
        self.drift_estimate = 0.0

    def estimate_position(self, heading: float, distance_traveled: float) -> Position | None:
        """Estimate current position using dead reckoning"""
        if not self.last_gps_position:
            # Initialize a local frame at origin if no GPS reference exists yet.
            # This enables dead-reckoning operation even before first GPS fix.
            self.last_gps_position = Position(latitude=0.0, longitude=0.0, accuracy=10.0)
            self.last_gps_time = datetime.now(UTC)
            self.estimated_position = self.last_gps_position

        self.active = True

        # Simple dead reckoning calculation
        lat_offset = distance_traveled * math.cos(math.radians(heading)) / 111000
        lon_offset = distance_traveled * math.sin(math.radians(heading)) / (111000 * 0.7)

        self.estimated_position = Position(
            latitude=self.last_gps_position.latitude + lat_offset,
            longitude=self.last_gps_position.longitude + lon_offset,
            accuracy=max(3.0, distance_traveled * 0.1),  # Increasing uncertainty
        )

        # Update drift estimate
        time_since_gps = (datetime.now(UTC) - self.last_gps_time).total_seconds()
        self.drift_estimate = min(distance_traveled * 0.05, time_since_gps * 0.1)

        return self.estimated_position


class EngineNotRunning(RuntimeError):
    """A mission was asked to drive while the engine is not marked running."""


class NavigationService:
    """Main navigation service with sensor fusion and path planning"""

    def __init__(self, weather=None):
        self.navigation_state = NavigationState()
        self.path_planner = PathPlanner()
        self.obstacle_detector = ObstacleDetector()
        self.dead_reckoning = DeadReckoningSystem()
        # Optional weather service with get_current() and get_planning_advice()
        self.weather = weather

        # Navigation parameters
        self.max_speed = 0.8  # m/s
        self.cruise_speed = 0.5  # m/s
        self.waypoint_tolerance = 0.5  # meters
        self.obstacle_avoidance_distance = 1.0  # meters
        # Tractor: steady engine RPM held during autonomous mowing (not driven
        # by this controller). ponytail: bench/field value, tune on hardware.
        self.tractor_engine_throttle = 0.75

        # State tracking
        self.total_distance = 0.0
        self.last_position: Position | None = None

        # Autonomous AI inference loop state
        self._ai_task: asyncio.Task | None = None
        self._coverage: CoverageMap | None = None
        self._ai_datum: tuple[float, float] | None = None
        self._ai_loop_hz = 5.0  # inference cadence (Hz)
        # True while execute_mission owns the waypoint index, so the sensor-fed
        # _update_path_execution does not advance it a second time.
        self._mission_driving = False
        # Fix freshness (config/limits.yaml). A heading / position whose last
        # real sample is older than its limit is MISSING, everywhere.
        limits = _load_limits()
        self.heading_max_age_s = float(limits.get("heading_max_age_s", 1.0))
        self.position_max_age_s = float(limits.get("position_max_age_s", 2.0))
        # A mission holds neutral while the fix is missing; once the time lost
        # inside the last fix_loss_window_s adds up to sensor_loss_grace_s it
        # safe-stops and pauses. After any loss it drives again only when the
        # fix has been continuously good for fix_holdoff_s.
        self.sensor_loss_grace_s = float(limits.get("sensor_loss_grace_s", 2.0))
        self.fix_holdoff_s = float(limits.get("fix_holdoff_s", 3.0))
        self.fix_loss_window_s = float(limits.get("fix_loss_window_s", 30.0))
        self._clock: Callable[[], float] = time.monotonic  # injectable for tests
        self._fed = False  # update_navigation_state has run at least once
        self._heading_at: float | None = None  # clock time of the last real sample
        self._position_at: float | None = None
        self._imu_stamp: datetime | None = None  # the samples' own timestamps
        self._gps_stamp: datetime | None = None
        self._reset_fix_gate()

    _instance: Optional["NavigationService"] = None

    @classmethod
    def get_instance(cls, weather=None) -> "NavigationService":
        if cls._instance is None:
            cls._instance = NavigationService(weather=weather)
        return cls._instance

    async def initialize(self) -> bool:
        """Initialize navigation service"""
        logger.info("Initializing navigation service")
        self.navigation_state.navigation_mode = NavigationMode.IDLE
        return True

    def engine_blocker(self) -> str | None:
        """Why a mission may not drive now because of the engine; None when it may.

        The starter is press-and-hold with a person at the mower (owner
        decision D6), so a mission never cranks the engine.
        """
        from .tractor_service import get_tractor_service

        tractor = get_tractor_service()
        if tractor.enabled and not tractor.state.engine_running:
            return "the engine is not running (crank it with the press-and-hold starter first)"
        return None

    def authorization_blocker(self) -> str | None:
        """Why autonomy may not drive now for lack of authorisation; None when it may.

        Authorisation is the operator's act: autonomy checks it and never sets it.
        """
        from .tractor_service import get_tractor_service

        tractor = get_tractor_service()
        if tractor.enabled and not tractor.state.authorized:
            return "the tractor is not authorised (authorise it on the Tractor page first)"
        return None

    def _expire_fix(self) -> None:
        """Set a heading / position that is older than its limit to None.

        Called wherever either is read to gate or report, so a loss shows even
        when the feed itself has died and nothing calls ``update_navigation_state``.
        """
        now = self._clock()
        for field, stamp, limit in (
            ("heading", self._heading_at, self.heading_max_age_s),
            ("current_position", self._position_at, self.position_max_age_s),
        ):
            if getattr(self.navigation_state, field) is None:
                continue
            if stamp is None:
                # ponytail: a value nobody fed (assigned straight onto the state,
                # which only the test rigs do) is trusted on a service that was
                # NEVER fed. Drop this branch when the rigs use a sensor feed.
                if not self._fed:
                    continue
            elif now - stamp <= limit:
                continue
            logger.warning("Navigation: %s is stale (limit %.1f s); now unknown", field, limit)
            setattr(self.navigation_state, field, None)

    def _reset_fix_gate(self) -> None:
        self._loss: deque[tuple[float, float]] = deque()  # (when, seconds lost)
        self._lost_at: float | None = None  # the previous tick, if the fix was missing
        self._good_since: float | None = None  # set by the first good tick after a loss
        self._last_missing: tuple[Any, str] | None = None

    def _fix_gate(self) -> tuple[bool, tuple["MissionReason", str] | None]:  # noqa: F821
        """One drive-loop tick: (may drive now, why the mission must pause now or None).

        Hysteresis, so a fix that flaps faster than the grace neither drives in
        between nor waits for ever: every loss restarts the hold-off, and the
        time lost inside the sliding window adds up towards the pause.
        """
        now = self._clock()
        missing = self.fix_blocker()
        if self._lost_at is not None:
            self._loss.append((now, now - self._lost_at))
        self._lost_at = now if missing else None
        while self._loss and now - self._loss[0][0] > self.fix_loss_window_s:
            self._loss.popleft()
        if missing:
            self._last_missing = missing
            self._good_since = None
        elif self._last_missing is not None and self._good_since is None:
            self._good_since = now
        if sum(lost for _, lost in self._loss) >= self.sensor_loss_grace_s:
            return False, self._last_missing
        if missing:
            return False, None
        if self._good_since is not None and now - self._good_since < self.fix_holdoff_s:
            return False, None
        return True, None

    def fix_blocker(self) -> tuple["MissionReason", str] | None:  # noqa: F821
        """Why a mission may not drive for lack of a position or a heading; None when it may.

        Missing means never seen OR older than its limit (``_expire_fix``).
        """
        from ..models.mission import MissionReason

        self._expire_fix()
        if self.navigation_state.current_position is None:
            return MissionReason.POSITION_UNAVAILABLE, "the mower's position is unknown"
        if self.navigation_state.heading is None:
            return MissionReason.HEADING_UNAVAILABLE, "the mower's heading is unknown"
        return None

    def ai_driving(self) -> bool:
        """True while the AI drive loop task is alive."""
        return self._ai_task is not None and not self._ai_task.done()

    async def safe_stop(self, source: str = "navigation") -> None:
        """Levers neutral, PTO off, throttle idle: the end state of every stop-like path.

        No latch and no revoke. A write that could not be confirmed is
        escalated to the E-stop, which retries it and latches. Runs in its own
        task: a caller cancelled again while it waits (abort after pause, in a
        task's ``finally``) is re-raised only after the stop AND its escalation.
        """
        from ..safety.estop_handler import run_to_completion

        await run_to_completion(self._safe_stop(source))

    async def _safe_stop(self, source: str) -> None:
        from ..safety.estop_handler import estop_active, trigger_emergency_stop
        from .tractor_service import get_tractor_service

        self.navigation_state.target_velocity = 0.0
        tractor = get_tractor_service()
        if not tractor.enabled and os.getenv("SIM_MODE", "0") == "1":
            self.navigation_state.velocity = 0.0  # SIM reflects the commanded speed
        if not (tractor.enabled or tractor.initialized):
            return  # outputs never brought up: nothing to write (as the shutdown park)
        failed = await tractor.safe_stop(source)
        if failed and not estop_active():
            await trigger_emergency_stop(f"safe_stop_not_confirmed:{source}")

    def mission_path_blocker(self, mission: "Mission", index: int = 0) -> str | None:  # noqa: F821
        """Why a mission may not be driven from waypoint ``index`` on; None when it may.

        Used for a start (index 0) and a resume (the saved index). The mower
        can be anywhere (it was stopped, perhaps moved by hand), so the straight
        leg from where it is now to waypoint ``index``, and every leg after it,
        is checked against the operator's saved boundary and exclusion zones
        before anything moves. Anything that prevents the check is itself a
        reason to refuse: never drive unchecked.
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
                blocker = transit_blocker(boundaries, exclusions, start, end)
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
                logger.error("Mission: %s for %.1f s; pausing.", pause[1], self.sensor_loss_grace_s)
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
                    holding = True
                    logger.warning("Mission: no usable position/heading; holding neutral.")
                    await self._stop_platform()
                await asyncio.sleep(0.1)
                continue
            holding = False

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
            left_speed = forward_speed * (1 - turn_effort)
            right_speed = forward_speed * (1 + turn_effort)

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

    async def update_navigation_state(self, sensor_data: SensorData) -> NavigationState:
        """Update navigation state with sensor fusion"""

        self._fed = True
        now = self._clock()

        # Position: a real GPS fix only (never an estimate)
        current_position = await self._update_position(sensor_data)
        if current_position:
            self.navigation_state.current_position = current_position
            self._position_at = now - max(0.0, sensor_data.gps.age_s or 0.0)

        # Heading from the IMU -- only a sample that is new: one whose own
        # timestamp has not advanced is the previous reading handed out again.
        imu = sensor_data.imu
        if imu and imu.yaw is not None and self._newer("_imu_stamp", imu.timestamp):
            self.navigation_state.heading = imu.yaw
            self._heading_at = now - max(0.0, imu.age_s or 0.0)

        self._expire_fix()  # whatever was not refreshed in time is now unknown

        # Update obstacles
        obstacles = self.obstacle_detector.update_obstacles_from_sensors(sensor_data)
        self.navigation_state.obstacle_map = obstacles

        # Check if obstacle avoidance is needed
        self.navigation_state.obstacle_avoidance_active = len(obstacles) > 0

        # Update path execution if in auto mode
        if self.navigation_state.navigation_mode == NavigationMode.AUTO:
            await self._update_path_execution()

        # Update distance tracking
        if self.last_position and current_position:
            distance_increment = self.path_planner.calculate_distance(
                self.last_position, current_position
            )
            self.navigation_state.distance_traveled += distance_increment
            self.total_distance += distance_increment

        self.last_position = current_position
        self.navigation_state.timestamp = datetime.now(UTC)

        return self.navigation_state

    def _newer(self, attr: str, stamp: datetime) -> bool:
        """True (and remembered) when a sample's own timestamp has advanced."""
        last = getattr(self, attr)
        if last is not None and stamp <= last:
            return False
        setattr(self, attr, stamp)
        return True

    async def _update_position(self, sensor_data: SensorData) -> Position | None:
        """The position from a NEW GPS fix, else None.

        There is no fallback: the dead-reckoned "position" this used to return
        without GPS was a placeholder 0.1 m step per call, not a measurement,
        and it satisfied the fix requirement of a mission.
        """
        gps = sensor_data.gps
        if not (
            gps and gps.latitude and gps.longitude and self._newer("_gps_stamp", gps.timestamp)
        ):
            return None
        gps_position = Position(
            latitude=gps.latitude,
            longitude=gps.longitude,
            altitude=gps.altitude,
            accuracy=gps.accuracy,
        )
        self.dead_reckoning.update_gps_reference(gps_position)
        self.navigation_state.dead_reckoning_active = False
        self.navigation_state.last_gps_fix = datetime.now(UTC)
        return gps_position

    async def _update_path_execution(self):
        """Update path execution for autonomous navigation"""
        if not self.navigation_state.planned_path:
            return

        if self._mission_driving:
            return  # execute_mission advances the index; twice would skip a waypoint

        current_waypoint = self.navigation_state.get_current_waypoint()
        if not current_waypoint or not self.navigation_state.current_position:
            return

        # Check if we've reached the current waypoint
        distance_to_waypoint = self.path_planner.calculate_distance(
            self.navigation_state.current_position, current_waypoint.position
        )

        if distance_to_waypoint <= self.waypoint_tolerance:
            # Advance to next waypoint
            if self.navigation_state.advance_waypoint():
                logger.info(f"Advanced to waypoint {self.navigation_state.current_waypoint_index}")
            else:
                # Reached end of path
                self.navigation_state.path_status = PathStatus.COMPLETED
                self.navigation_state.navigation_mode = NavigationMode.IDLE
                logger.info("Path execution completed")

        # Update target velocity based on conditions
        if self.navigation_state.obstacle_avoidance_active:
            self.navigation_state.target_velocity = 0.0  # Stop for obstacles
        else:
            self.navigation_state.target_velocity = (
                current_waypoint.target_speed or self.cruise_speed
            )

    async def plan_path(
        self, boundaries: list[Position], cutting_pattern: str = "parallel"
    ) -> bool:
        """Plan a mowing path for the given boundaries"""
        logger.info(
            f"Planning {cutting_pattern} path for area with {len(boundaries)} boundary points"
        )

        if cutting_pattern == "parallel":
            waypoints = self.path_planner.generate_parallel_lines_path(boundaries)
        else:
            logger.warning(f"Unsupported cutting pattern: {cutting_pattern}")
            return False

        if waypoints:
            self.navigation_state.planned_path = waypoints
            self.navigation_state.current_waypoint_index = 0
            self.navigation_state.path_status = PathStatus.PLANNED
            self.navigation_state.path_confidence = 0.9

            # Calculate estimated area and time
            self._calculate_path_estimates()

            logger.info(f"Path planned with {len(waypoints)} waypoints")
            return True

        return False

    def _calculate_path_estimates(self):
        """Calculate estimated completion time and area coverage"""
        if not self.navigation_state.planned_path:
            return

        total_distance = 0.0
        for i in range(1, len(self.navigation_state.planned_path)):
            total_distance += self.path_planner.calculate_distance(
                self.navigation_state.planned_path[i - 1].position,
                self.navigation_state.planned_path[i].position,
            )

        # Estimate completion time
        estimated_time_seconds = total_distance / self.cruise_speed
        self.navigation_state.estimated_completion_time = datetime.now(UTC) + timedelta(
            seconds=estimated_time_seconds
        )

    async def start_autonomous_navigation(self) -> bool:
        """Start autonomous navigation"""
        if (
            self.navigation_state.path_status != PathStatus.PLANNED
            or not self.navigation_state.planned_path
        ):
            logger.error("Cannot start navigation: no planned path")
            return False

        self._expire_fix()
        if not self.navigation_state.current_position:
            logger.error("Cannot start navigation: no current position")
            return False

        # Weather gating if service is available
        try:
            if self.weather is not None:
                pos = self.navigation_state.current_position
                latitude = getattr(pos, "latitude", None)
                longitude = getattr(pos, "longitude", None)

                current = None
                if hasattr(self.weather, "get_current_async"):
                    current = await self.weather.get_current_async(
                        latitude=latitude,
                        longitude=longitude,
                    )
                elif hasattr(self.weather, "get_current"):
                    maybe = self.weather.get_current(
                        latitude=latitude,
                        longitude=longitude,
                    )
                    if asyncio.iscoroutine(maybe):
                        current = await maybe
                    else:
                        current = maybe

                advice = self.weather.get_planning_advice(current)
                if advice and advice.get("advice") == "avoid":
                    logger.warning("Navigation start blocked by weather: %s", advice)
                    return False
        except Exception as e:
            # Fail-open to avoid hard-blocking in case of weather service errors
            logger.warning("Weather check failed, proceeding: %s", e)

        self.navigation_state.navigation_mode = NavigationMode.AUTO
        self.navigation_state.path_status = PathStatus.EXECUTING
        self.navigation_state.operation_start_time = datetime.now(UTC)

        logger.info("Started autonomous navigation")
        return True

    async def stop_navigation(self) -> bool:
        """Stop navigation and return to idle"""
        self.navigation_state.navigation_mode = NavigationMode.IDLE
        self.navigation_state.target_velocity = 0.0

        if self.navigation_state.path_status == PathStatus.EXECUTING:
            self.navigation_state.path_status = PathStatus.INTERRUPTED

        # Actively command a stop to the controller for safety
        try:
            await self.set_speed(0.0, 0.0)
        except Exception:
            pass

        logger.info("Navigation stopped")
        return True

    async def start_ai_navigation(self) -> bool:
        """Start AI-controlled autonomous navigation.

        Enables the AI inference service to control steering, throttle,
        and blade based on VLA model predictions.

        Returns:
            True if AI mode started successfully.
        """
        from ..safety.estop_handler import estop_active
        from .ai_inference_service import get_ai_inference_service

        if estop_active():
            logger.error("Refusing AI navigation: emergency stop active")
            return False
        unauthorized = self.authorization_blocker()
        if unauthorized:
            logger.error("Refusing AI navigation: %s", unauthorized)
            return False
        from .mission_service import current_mission_service

        missions = current_mission_service()
        driver = missions.driver() if missions is not None else None
        if driver is not None or self.ai_driving():  # only one thing may drive
            logger.error("Refusing AI navigation: %s is already driving", driver or "the AI loop")
            return False

        ai_service = get_ai_inference_service()

        # Initialize AI service if needed
        if not ai_service.initialized:
            await ai_service.initialize()
            await ai_service.start()

        # Safety: never drive real motors from placeholder/simulated inference.
        # On hardware, require a real VLA model to be loaded before autonomy.
        sim_mode = os.getenv("SIM_MODE", "0") != "0"
        if not sim_mode and not getattr(ai_service, "_model_loaded", False):
            logger.error(
                "Refusing AI navigation: no VLA model loaded (would drive motors "
                "from placeholder inference). Deploy a model first."
            )
            return False

        # Enable AI control
        success = await ai_service.enable()
        if not success:
            logger.error("Failed to enable AI inference service")
            return False

        self.navigation_state.navigation_mode = NavigationMode.AI
        self.navigation_state.target_velocity = 0.6  # Default AI velocity
        self.navigation_state.operation_start_time = datetime.now(UTC)

        # Establish the local frame (yard datum) and a fresh coverage map for
        # this run, then start the inference loop.
        self._ai_datum = self._select_ai_datum()
        self._coverage = CoverageMap(self._ai_datum)
        self._ai_task = asyncio.create_task(self._ai_inference_loop())

        logger.info("Started AI-controlled navigation (datum=%s)", self._ai_datum)
        return True

    def _select_ai_datum(self) -> tuple[float, float]:
        """Local-frame origin: home position, else geofence origin, else current
        position. Must match the training datum (config/training.yaml yard_datum)
        for the location features to be in the same frame."""
        hp = self.navigation_state.home_position
        if hp is not None:
            return (hp.latitude, hp.longitude)
        boundaries = self.navigation_state.safety_boundaries
        if boundaries and boundaries[0]:
            return (boundaries[0][0].latitude, boundaries[0][0].longitude)
        cp = self.navigation_state.current_position
        if cp is not None:
            return (cp.latitude, cp.longitude)
        return (0.0, 0.0)

    async def _ai_inference_loop(self) -> None:
        """Drive autonomous mowing from the VLA model.

        Each tick: build a live multi-modal frame, run inference with the current
        location features + causal coverage snapshot, apply the prediction, then
        (causally, after applying) mark the just-mowed cell. Every iteration is
        gated by the existing safety checks in ``apply_ai_prediction`` and stops
        on E-stop / mode change.
        """
        from .ai_inference_service import get_ai_inference_service
        from .perimeter_recorder import get_perimeter_recorder

        ai_service = get_ai_inference_service()
        recorder = get_perimeter_recorder()
        interval = 1.0 / max(self._ai_loop_hz, 0.1)
        logger.info("AI inference loop started at %.1f Hz", self._ai_loop_hz)

        try:
            while self.navigation_state.navigation_mode == NavigationMode.AI:
                loop_start = time.perf_counter()
                try:
                    if self.authorization_blocker():  # also on ticks with no frame
                        await self._stop_platform()
                        self.halt_for_estop()
                        continue
                    frame = await recorder.capture_frame()
                    if frame is not None:
                        snapshot = self._coverage.snapshot() if self._coverage is not None else None
                        prediction = await ai_service.infer(
                            frame, coverage_grid=snapshot, datum=self._ai_datum
                        )
                        applied = await self.apply_ai_prediction(prediction)
                        # Causally record coverage only after the action is applied,
                        # when the blade is cutting and we have a usable RTK fix.
                        if (
                            applied
                            and self._coverage is not None
                            and prediction.blade
                            and frame.gps is not None
                            and frame.gps.latitude != 0.0
                            and frame.gps.longitude != 0.0
                        ):
                            self._coverage.mark(frame.gps.latitude, frame.gps.longitude)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # never let one bad tick kill the loop
                    logger.warning("AI inference tick failed: %s", exc)

                elapsed = time.perf_counter() - loop_start
                await asyncio.sleep(max(0.0, interval - elapsed))
        except asyncio.CancelledError:
            logger.info("AI inference loop cancelled")
            raise
        finally:
            # However the loop ends: levers neutral, PTO off, throttle idle.
            await self.safe_stop("ai_loop")

    def halt_for_estop(self) -> None:
        """Cancel the AI drive loop; called synchronously from the E-stop latch.

        Without this the loop keeps calling ``apply_ai_prediction`` (rejected
        while latched) and would move the levers again the moment the latch is
        cleared. AI navigation must be started again explicitly.
        """
        if self.navigation_state.navigation_mode in (NavigationMode.AI, NavigationMode.AI_ASSISTED):
            self.navigation_state.navigation_mode = NavigationMode.MANUAL
            self.navigation_state.target_velocity = 0.0
        if self._ai_task is not None and not self._ai_task.done():
            self._ai_task.cancel()

    async def stop_ai_navigation(self) -> bool:
        """Stop AI-controlled navigation and return to manual.

        Returns:
            True if AI mode stopped successfully.
        """
        from .ai_inference_service import get_ai_inference_service

        # Flip mode first so the loop's while-condition exits, then cancel it.
        self.navigation_state.navigation_mode = NavigationMode.MANUAL
        self.navigation_state.target_velocity = 0.0

        if self._ai_task is not None:
            self._ai_task.cancel()
            try:
                await self._ai_task
            except (asyncio.CancelledError, Exception):
                pass
            self._ai_task = None
        self._coverage = None
        self._ai_datum = None

        ai_service = get_ai_inference_service()
        await ai_service.disable()

        await self.safe_stop("ai_stop")  # levers neutral, PTO off, throttle idle

        logger.info("Stopped AI navigation, returning to manual mode")
        return True

    async def apply_ai_prediction(self, prediction: "ActionPrediction") -> bool:  # noqa: F821
        """Apply an AI action prediction to motor control.

        Called by the AI inference loop to execute predicted actions.
        Respects safety overrides and confidence thresholds.

        Args:
            prediction: ActionPrediction from VLA model.

        Returns:
            True if prediction was applied successfully.
        """
        if self.navigation_state.navigation_mode not in (
            NavigationMode.AI,
            NavigationMode.AI_ASSISTED,
        ):
            return False

        if self.authorization_blocker():
            # Revoked while the loop is live: neutral levers and leave AI mode,
            # so that authorising again does not restart the motion.
            logger.warning("Tractor authorisation lost - stopping AI navigation")
            await self._stop_platform()
            self.halt_for_estop()
            return False

        # Check confidence threshold
        if prediction.confidence < 0.5:
            logger.warning(f"AI prediction confidence too low: {prediction.confidence:.2f}")
            return False

        from .tractor_service import get_tractor_service

        tractor = get_tractor_service()

        # Check for safety override
        if prediction.safety_override:
            logger.warning("AI prediction has safety override - stopping")
            await tractor.emergency_stop()
            return True

        if tractor.enabled:
            # Zero-turn mower: twin drive levers + blade PTO. Interlocks (engine
            # running, authorized) in the service gate actual motion.
            cmd = prediction.to_tractor_command()
            scale = self.navigation_state.target_velocity
            # TractorCommand's ge=/le= fields reject out-of-range values instead
            # of clamping, and assignment isn't re-validated, so clamp by hand.
            cmd.left_lever = max(-1.0, min(1.0, cmd.left_lever * scale))
            cmd.right_lever = max(-1.0, min(1.0, cmd.right_lever * scale))
            await tractor.apply(cmd)
            return True

        # Differential-drive path: convert prediction to left/right motor speeds.
        motor_commands = prediction.to_motor_commands()
        scale = self.navigation_state.target_velocity
        left_speed = motor_commands["left_speed"] * scale
        right_speed = motor_commands["right_speed"] * scale

        await self.set_speed(left_speed, right_speed)

        return True

    async def emergency_stop(self) -> bool:
        """Emergency stop navigation"""
        self.navigation_state.navigation_mode = NavigationMode.EMERGENCY_STOP
        self.navigation_state.target_velocity = 0.0
        self.navigation_state.path_status = PathStatus.INTERRUPTED

        # Latch the one shared E-stop; it safes the tractor.
        from ..safety.estop_handler import trigger_emergency_stop

        await trigger_emergency_stop("navigation")

        logger.critical("Emergency stop activated")
        return True

    async def return_home(self) -> bool:
        """Navigate back to home position"""
        if not self.navigation_state.home_position:
            logger.error("No home position set")
            return False

        # Plan path (with avoidance and boundary constraints if available)
        self._expire_fix()
        if self.navigation_state.current_position:
            boundaries = None
            if self.navigation_state.safety_boundaries:
                # Use the outer boundary (first polygon) if provided
                boundaries = self.navigation_state.safety_boundaries[0]
            obstacles = (
                self.navigation_state.no_go_zones if self.navigation_state.no_go_zones else None
            )

            waypoints = self.path_planner.return_to_base(
                current=self.navigation_state.current_position,
                home=self.navigation_state.home_position,
                boundary=boundaries,
                obstacles=obstacles,
            )

            self.navigation_state.planned_path = waypoints
            self.navigation_state.current_waypoint_index = 0
            self.navigation_state.navigation_mode = NavigationMode.RETURN_HOME
            self.navigation_state.path_status = PathStatus.EXECUTING

            logger.info("Returning to home position")
            return True

        return False

    def set_home_position(self, position: Position):
        """Set the home/docking position"""
        self.navigation_state.home_position = position
        logger.info(f"Home position set to {position.latitude}, {position.longitude}")

    def set_safety_boundaries(self, boundaries: list[list[Position]]):
        """Set safety boundaries that must not be crossed"""
        self.navigation_state.safety_boundaries = boundaries
        logger.info(f"Set {len(boundaries)} safety boundaries")

    def add_no_go_zone(self, zone: list[Position]):
        """Add a no-go zone to avoid"""
        self.navigation_state.no_go_zones.append(zone)
        logger.info("Added no-go zone")

    async def get_navigation_status(self) -> dict[str, Any]:
        """Get current navigation status"""
        self._expire_fix()  # a stale heading / position is reported as None
        now = self._clock()
        return {
            "heading_age_s": None if self._heading_at is None else round(now - self._heading_at, 2),
            "position_age_s": None
            if self._position_at is None
            else round(now - self._position_at, 2),
            "mode": self.navigation_state.navigation_mode,
            "path_status": self.navigation_state.path_status,
            "current_position": self.navigation_state.current_position,
            "heading": self.navigation_state.heading,
            "velocity": self.navigation_state.velocity,
            "target_velocity": self.navigation_state.target_velocity,
            "waypoints_total": len(self.navigation_state.planned_path),
            "waypoints_completed": self.navigation_state.current_waypoint_index,
            "distance_traveled": self.navigation_state.distance_traveled,
            "obstacles_detected": len(self.navigation_state.obstacle_map),
            "dead_reckoning_active": self.navigation_state.dead_reckoning_active,
            "path_confidence": self.navigation_state.path_confidence,
        }
