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
from ..nav.fix_limits import CorrectionAgeLimit, FixLimitsCache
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
from .navigation_obstacle import HOME_SOURCE, ObstacleGateMixin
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

    @property
    def rtk_max_correction_age_s(self) -> float:
        """RTK corrections known to be older than this are a missing position (``fix_blocker``):
        ``config/limits.yaml``, read again when it changes (``CorrectionAgeLimit``)."""
        return self._correction_age_limit.get()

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
        # The return-to-base drive task (return_home), and why the last return ended early.
        self._home_task: asyncio.Task | None = None
        self.return_home_stop_reason: str | None = None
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
        # An RTK fix whose corrections are KNOWN to be older than ``rtk_max_correction_age_s``
        # is a missing position (fix_blocker); an edited limit applies without a restart.
        self._correction_age_limit = CorrectionAgeLimit()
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
        # The newest frame the AI loop could not give to the model, and why (None: it could),
        # with a count per reason (``AiDriveMixin._ai_input_missing``).
        self.ai_input_missing: str | None = None
        self.ai_input_skips: dict[str, int] = {}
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

        A person starts the engine with the key (R4/R19: no starter output), so a mission
        never cranks it; the mark is inferred from the charging voltage.
        """
        from .tractor_service import get_tractor_service

        tractor = get_tractor_service()
        if tractor.enabled and not tractor.state.engine_running:
            return "the engine is not running (start it with the key first)"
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
        """Plan the way back to the home position and start driving it (ruling R7).

        False without a home position. Every planned leg is driven by ``drive_caller_leg``:
        the leg loop a mission leg runs in, with every gate on. Before a leg and on every tick:
        the tractor's authorisation; before it: the engine marked running and the straight leg
        inside the saved boundary and clear of every exclusion zone (with the margin at its
        speed); on every tick: an RTK fix and a heading that are fresh enough (a hold at
        neutral, then the stop after the grace), the saved boundary as the fence (a breach
        latches the E-stop) and the obstacle guard (a hold at neutral). Every lever command
        goes through the tractor's chokepoint: the E-stop latch, the tilt and the actuation
        gates and the obstacle limiter. The blade stays off: a return is a transit.

        Raises ``MissionRefused`` (HTTP 409, the reason and what to do) when a gate refuses
        before anything moves: the E-stop latched, a mission, the AI loop or a return already
        driving, no RTK fix or heading (``position_unavailable`` / ``heading_unavailable``),
        not authorised, the engine not running, or a leg the boundary check refuses (no saved
        boundary to check it against included). A return a gate ends on the way stops at
        neutral with its reason in ``return_home_stop_reason`` (the navigation status) and
        never resumes by itself.
        """
        if not self.navigation_state.home_position:
            logger.error("No home position set")
            return False
        from types import SimpleNamespace

        from ..models.mission import MissionReason
        from ..safety.estop_handler import estop_active
        from .mission_service import MissionRefused

        def refused(reason: str, detail: str) -> MissionRefused:
            logger.error("Return to base refused: %s", detail)
            return MissionRefused(reason, f"Cannot return to base: {detail}.")

        if estop_active():
            raise refused(MissionReason.ESTOP, "emergency stop active - clear it first")
        if self.autonomy_active() or self.returning_home():
            raise refused(
                MissionReason.ANOTHER_MISSION_ACTIVE,
                "a mission, the AI loop or a return to base is driving - stop it first",
            )
        blocker = self.fix_blocker()  # also expires a stale fix
        if blocker is not None:
            raise refused(*blocker)
        unauthorized = self.authorization_blocker()
        if unauthorized:
            raise refused(MissionReason.NOT_AUTHORIZED, unauthorized)
        engine = self.engine_blocker()
        if engine:
            raise refused(MissionReason.ENGINE_NOT_RUNNING, engine)
        here = self.navigation_state.current_position
        if here is None:
            return False

        # Plan path (with avoidance and boundary constraints if available)
        boundaries = None
        if self.navigation_state.safety_boundaries:
            # Use the outer boundary (first polygon) if provided
            boundaries = self.navigation_state.safety_boundaries[0]
        obstacles = self.navigation_state.no_go_zones if self.navigation_state.no_go_zones else None
        waypoints = self.path_planner.return_to_base(
            current=here,
            home=self.navigation_state.home_position,
            boundary=boundaries,
            obstacles=obstacles,
        )
        legs = [self._home_leg(waypoint) for waypoint in waypoints]
        # The start check of a mission, on the whole route from here: every leg inside the
        # saved boundary and off every exclusion zone, before anything moves.
        outside = self.mission_path_blocker(SimpleNamespace(waypoints=legs))
        if outside:
            raise refused(MissionReason.GEOFENCE, outside)

        self.navigation_state.planned_path = waypoints
        self.navigation_state.current_waypoint_index = 0
        self.navigation_state.navigation_mode = NavigationMode.RETURN_HOME
        self.navigation_state.path_status = PathStatus.EXECUTING
        self.return_home_stop_reason = None
        self._home_task = asyncio.create_task(self._drive_home(legs))
        logger.info("Returning to home position (%d leg(s))", len(legs))
        return True

    def returning_home(self) -> bool:
        """True while the return-to-base drive task is alive."""
        return self._home_task is not None and not self._home_task.done()

    def _home_leg(self, waypoint: Any) -> Any:
        """A planned return waypoint as a leg ``drive_caller_leg`` drives: blade off, its speed."""
        from ..models.mission import MissionWaypoint

        speed = waypoint.target_speed or self.cruise_speed
        percent = round(max(0.0, min(1.0, speed / self.max_speed)) * 100)
        return MissionWaypoint(
            lat=waypoint.position.latitude,
            lon=waypoint.position.longitude,
            blade_on=False,
            speed=percent,
        )

    async def _drive_home(self, legs: list[Any]) -> None:
        """The return-to-base task: each leg through ``drive_caller_leg``, in order.

        A refused leg or a leg a gate ended ends the return with the reason. However the task
        ends (home, a refusal, a gate, a stop, a cancel) it leaves the outputs safe, as a
        mission task does: levers neutral, blade off, throttle idle.
        """
        try:
            for index, leg in enumerate(legs):
                self.navigation_state.current_waypoint_index = index
                refused = await self.drive_caller_leg(
                    leg, self._still_returning, blade_allowed=False, source=HOME_SOURCE
                )
                if refused is not None:
                    self._end_return_home(f"the leg to waypoint {index + 1} was refused: {refused}")
                    return
                if not self._leg_arrived:
                    self._end_return_home(self._home_leg_ended(index))
                    return
            self.navigation_state.current_waypoint_index = len(legs)
            self.navigation_state.path_status = PathStatus.COMPLETED
            self.navigation_state.navigation_mode = NavigationMode.IDLE
            logger.info("Return to base: the home position is reached")
        finally:
            await self.safe_stop(HOME_SOURCE)

    def _still_returning(self) -> bool:
        """The return's own gate, polled at the top of every leg tick."""
        from ..safety.estop_handler import estop_active

        mode = self.navigation_state.navigation_mode
        return mode == NavigationMode.RETURN_HOME and not estop_active()

    def _home_leg_ended(self, index: int) -> str:
        """Why a return leg ended before its waypoint: the gate that ended it."""
        from ..safety.estop_handler import estop_active, latch_reason

        if estop_active():
            return f"emergency stop ({latch_reason() or 'unknown'})"
        if self.navigation_state.navigation_mode != NavigationMode.RETURN_HOME:
            return "stopped by the operator"
        for why in (self.authorization_blocker(), self.engine_blocker()):
            if why:
                return why
        missing = self.fix_blocker()
        if missing:
            return missing[1]
        return f"the leg to waypoint {index + 1} ended before reaching it (see the log)"

    def _end_return_home(self, why: str) -> None:
        """Record why the return ended early; the path is interrupted and the mode idle."""
        self.return_home_stop_reason = why
        self.navigation_state.path_status = PathStatus.INTERRUPTED
        if self.navigation_state.navigation_mode == NavigationMode.RETURN_HOME:
            self.navigation_state.navigation_mode = NavigationMode.IDLE
        logger.warning("Return to base stopped: %s", why)

    async def stop_return_home(self, why: str = "stopped by the operator") -> None:
        """End a return to base now: its task is cancelled and runs its safe stop."""
        task = self._home_task
        if task is None or task.done():
            return
        self._end_return_home(why)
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
            "ai_start_refusal": self.ai_start_refusal,
            "ai_input_missing": self.ai_input_missing,
            "ai_input_skips": dict(self.ai_input_skips),
            "returning_home": self.returning_home(),
            "return_home_stop_reason": self.return_home_stop_reason,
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
