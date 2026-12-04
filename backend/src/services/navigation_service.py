"""
NavigationService for LawnBerry Pi v2
Path planning, navigation, and sensor fusion with safety constraints
"""

import asyncio
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, Optional

from ..core.simulation import is_simulation_mode
from ..models import (
    NavigationMode,
    NavigationState,
    PathStatus,
    Position,
    SensorData,
)
from ..nav.fence_limits import FenceLimits
from ..nav.fix_limits import FixLimitsCache, rtk_max_correction_age_s
from ..nav.heading_estimator import (
    HeadingConfig,
    HeadingEstimate,
    HeadingEstimator,
)
from ..nav.location_features import CoverageMap
from ..nav.path_planner import PathPlanner
from .navigation_ai import AiDriveMixin
from .navigation_feed import SensorFeedMixin
from .navigation_fix import FixGateMixin
from .navigation_mission import MissionDriveMixin
from .navigation_obstacle import ObstacleGateMixin
from .navigation_support import (
    DeadReckoningSystem,
    EngineNotRunning,
    ObstacleDetector,
    _load_limits,
)

logger = logging.getLogger(__name__)

# The service is one class assembled from cohesive parts, each under the 800-line limit:
#   navigation_support.py  limits file, ObstacleDetector, DeadReckoningSystem, EngineNotRunning
#   navigation_fix.py      FixGateMixin: fix expiry, loss gate, heading
#   navigation_mission.py  MissionDriveMixin: path check, waypoint loop, lever commands
#   navigation_ai.py       AiDriveMixin: the AI drive loop
#   navigation_feed.py     SensorFeedMixin: the fixed-rate sensor feed
#   navigation_obstacle.py ObstacleGateMixin: the obstacle stop's cap and hold
__all__ = [
    "DeadReckoningSystem",
    "EngineNotRunning",
    "NavigationService",
    "ObstacleDetector",
    "_load_limits",
]


class NavigationService(
    FixGateMixin, MissionDriveMixin, AiDriveMixin, SensorFeedMixin, ObstacleGateMixin
):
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
        self.waypoint_tolerance = 0.5  # meters; set from the fence limits below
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
        # A reported accuracy worse than this is too degraded to drive on, and a lost or
        # degraded position is held at neutral for sensor_loss_grace_s before the pause.
        # A saved, enabled GPS policy overrides both (nav/fix_limits.py).
        # Neither can exceed nav/fix_limits.MAX_ACCURACY_CAP_M.
        self.position_max_accuracy_m = float(limits.get("position_max_accuracy_m", 2.0))
        # Autonomous motion (missions and the AI loop) needs an RTK FIXED position. The
        # only relaxation is rtk_float; DGPS, single, none and unknown are a MISSING
        # position whatever accuracy they report (review 4: a single-point fix reporting
        # 0.9 m finished a mission 3.9 m off). Anything else in the file means rtk_fixed.
        min_fix = str(limits.get("autonomy_min_fix", "rtk_fixed")).strip().lower()
        self.autonomy_min_fix = min_fix if min_fix in ("rtk_fixed", "rtk_float") else "rtk_fixed"
        # Per-tick containment: the position must stay this far inside the saved boundary
        # and off every exclusion zone, plus the distance covered in geofence_reaction_s
        # at the commanded speed (nav/fence_limits.py: one helper for every fence check).
        self.fence = FenceLimits.from_limits(limits)
        self.geofence_margin_m = self.fence.margin_m
        self.waypoint_tolerance = self.fence.arrival_radius_m
        # A large heading change (a row end) is a pivot on the spot when coverage_turn is
        # "pivot": entered above pivot_enter_deg, left below pivot_exit_deg, the levers at
        # most +-pivot_lever. Every leg slows towards its waypoint: the commanded speed is
        # at most distance / approach_slowdown_s, never under approach_min_speed_mps.
        # All UNVERIFIED on the mower (docs/heading-and-fix-rules.md).
        self.pivot_enter_deg = float(limits.get("pivot_enter_deg", 25.0))
        self.pivot_exit_deg = float(limits.get("pivot_exit_deg", 6.0))
        self.pivot_lever = float(limits.get("pivot_lever", 0.3))
        self.approach_slowdown_s = float(limits.get("approach_slowdown_s", 6.0))
        self.approach_min_speed = float(limits.get("approach_min_speed_mps", 0.1))
        # A heading more uncertain (1-sigma) than this is a missing heading.
        self.heading_max_uncertainty_deg = float(limits.get("heading_max_uncertainty_deg", 8.0))
        # Levers held neutral for a lost fix this long: the blade is disengaged too. Longer
        # than the shortest hold there is (fix_holdoff_s after any blip), so a blip does
        # not cycle the PTO clutch. A blade that is off comes back only after this much
        # accepted lever motion: never in the tick the mower starts to move.
        self.hold_blade_off_s = float(limits.get("hold_blade_off_s", 6.0))
        self.blade_reengage_delay_s = float(limits.get("blade_reengage_delay_s", 1.0))
        self._moving_since: float | None = None
        self._position_rtk: str | None = None  # rtk_status of the last fix
        # An RTK fix whose corrections are KNOWN to be older than this is a missing position
        # (fix_blocker). A reading that does not report the age is judged as before.
        self.rtk_max_correction_age_s = rtk_max_correction_age_s(limits)
        self._position_correction_age: float | None = None  # of the last fix's corrections
        self._containment = None  # nav.geofence_validator.Containment of the current run
        self._turn_seq_seen: int | None = None  # tractor.non_straight_seq at the last look
        self._ai_hold_since: float | None = None
        # AI loop: ticks that apply no fresh prediction (no frame, failed inference, low
        # confidence) command neutral; a run of them this long ends AI mode, blade off.
        self.ai_no_prediction_stop_s = float(limits.get("ai_no_prediction_stop_s", 2.0))
        self._ai_idle_since: float | None = None
        # The AI run's speed scale, set when it starts. Not ``target_velocity``: every neutral
        # (a hold, a low-confidence tick) goes through set_speed(0, 0), which reports 0 there,
        # and the run would then drive at 0 for the rest of its life.
        self._ai_velocity: float | None = None
        self._unusable_predictions = 0  # consecutive AI ticks with a non-finite model output
        self.ai_stop_reason: str | None = None  # why the AI loop last ended by itself
        self.nav_feed_hz = float(limits.get("nav_feed_hz", 5.0))
        self._fix_limits_cache = FixLimitsCache()
        self._position_accuracy: float | None = None  # as reported with the last fix
        self._clock: Callable[[], float] = time.monotonic  # injectable for tests
        self._fed = False  # update_navigation_state has run at least once
        self._heading_at: float | None = None  # clock time the heading was last valid
        self._position_at: float | None = None
        self._imu_stamp: datetime | None = None  # the samples' own timestamps
        self._gps_stamp: datetime | None = None
        # The only source of ``navigation_state.heading``: GPS course and the IMU's yaw,
        # joined by nav/heading_estimator.py. Built from config/limits.yaml ``heading_*`` keys.
        self._heading = HeadingEstimator(HeadingConfig.from_limits(limits))
        self._heading_est: HeadingEstimate = self._heading.estimate(0.0)
        self._ai_holding = False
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
        if not tractor.enabled and is_simulation_mode():
            self.navigation_state.velocity = 0.0  # SIM reflects the commanded speed
        if not (tractor.enabled or tractor.initialized):
            return  # outputs never brought up: nothing to write (as the shutdown park)
        failed = await tractor.safe_stop(source)
        if failed and not estop_active():
            await trigger_emergency_stop(f"safe_stop_not_confirmed:{source}")

    async def update_navigation_state(self, sensor_data: SensorData) -> NavigationState:
        """Update navigation state with sensor fusion"""

        self._fed = True
        now = self._clock()
        self._note_levers(now)

        # Position: a real GPS fix only (never an estimate). The fix type is taken from
        # EVERY fresh sample: one without coordinates (GGA quality 0) is the receiver
        # saying it has no position, and the last fix does not outlive that by its age limit.
        gps = sensor_data.gps
        fresh = gps is not None and self._newer("_gps_stamp", gps.timestamp)
        current_position = self._update_position(gps) if fresh else None
        if fresh and current_position is None:
            self._position_rtk = gps.rtk_status
            self._position_correction_age = gps.correction_age_s
            self._position_accuracy = None
            self.navigation_state.current_position = None
        if current_position:
            fix_at = now - max(0.0, gps.age_s or 0.0)
            self.navigation_state.current_position = current_position
            self._position_at = fix_at
            self._position_accuracy = gps.accuracy
            self._position_rtk = gps.rtk_status
            self._position_correction_age = gps.correction_age_s
            self._heading.add_fix(fix_at, gps.latitude, gps.longitude, gps.accuracy, gps.rtk_status)

        # IMU: only a sample that is new -- one whose own timestamp has not advanced
        # is the previous reading handed out again. The heading is the estimator's.
        imu = sensor_data.imu
        if (
            imu
            and (imu.yaw is not None or imu.yaw_relative is not None)
            and self._newer("_imu_stamp", imu.timestamp)
        ):
            self._heading.add_imu(
                now - max(0.0, imu.age_s or 0.0), imu.yaw, imu.yaw_relative, imu.heading_reference
            )
        self._refresh_heading(now)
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

    def _update_position(self, gps: Any) -> Position | None:
        """The position a NEW GPS sample carries, else None (no coordinates: no fix).

        There is no fallback: the dead-reckoned "position" this used to return
        without GPS was a placeholder 0.1 m step per call, not a measurement,
        and it satisfied the fix requirement of a mission.
        """
        if not (gps.latitude and gps.longitude):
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
        """Plan the way back to the home position. False without a home or a position.

        Raises ``MissionRefused`` (HTTP 409, ``position_unavailable`` /
        ``heading_unavailable``) when the fix gate every mission start passes would refuse:
        a path planned from a single-point or float fix is planned from the wrong place.
        """
        if not self.navigation_state.home_position:
            logger.error("No home position set")
            return False

        blocker = self.fix_blocker()  # also expires a stale fix
        if blocker is not None:
            from .mission_service import MissionRefused

            reason, detail = blocker
            raise MissionRefused(reason, f"Cannot return to base: {detail}.")

        # Plan path (with avoidance and boundary constraints if available)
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
            **self.heading_report(),
            "position_accuracy_m": self._position_accuracy,
            "position_rtk_status": self._position_rtk,
            "position_correction_age_s": self._position_correction_age,
            "autonomy_min_fix": self.autonomy_min_fix,
            "geofence_margin_m": self.geofence_margin_m,
            "geofence_reaction_s": self.fence.reaction_s,
            "ai_stop_reason": self.ai_stop_reason,
            "fix_limits": self.fix_limits().__dict__,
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
