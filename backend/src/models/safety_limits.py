"""Pydantic models for config/limits.yaml: safety limits, including stopping-distance and obstacle-
stop limits.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

# ``limits.yaml`` sets how far the mower may travel before it must stop, how old a reading may
# be and when a tilt cuts the blade, so every value in it is validated the same strict way
# (audit SAF-08):
#
# * finite: PyYAML turns ``.nan``/``.inf`` into floats, and a NaN threshold never fires
#   (``x > nan`` is false) or fires for ever, silently, depending on the comparison;
# * inside a physically sensible range: a bound far beyond anything the hardware can do (a 24 h
#   watchdog, a 1000 m/s^2 deceleration) is a typo or an attempt to switch a protection off;
# * unknown keys are errors, at every level: a misspelt key must not silently run the default;
# * flags are real booleans (``validated: "no"`` must not coerce).
#
# The navigation keys (fix ages, fence margin, heading estimator, ...) are read by the services
# themselves (``nav/fence_limits.load_limits``) with their own defaults; here they are optional
# and only validated, so there is still one default per key. ``None`` means "not set".

logger = logging.getLogger(__name__)

#: Keys of the deleted ultrasonic array (owner decision D4) that a limits.yaml written for the old
#: platform still carries: dropped with a warning, so such a file keeps loading. Every other
#: unknown key is an error.
RETIRED_KEYS = frozenset({"ultrasonic_obstacle_distance_cm", "ultrasonic_enabled"})

#: A source name the obstacle guard knows: a ToF side (the ultrasonic array is deleted, D4).
_SOURCE_NAME = re.compile(r"^(tof_left|tof_right)$")


def _opt(gt: float | None = None, ge: float | None = None, le: float | None = None, **kw):
    """An optional, finite navigation key with its physical range."""
    return Field(default=None, gt=gt, ge=ge, le=le, **kw)


class StoppingDistanceLimits(BaseModel):
    """Stopping-distance model parameters (``limits.yaml`` ``obstacle_stop``; WP-P4-02).

    **EVERY DEFAULT BELOW IS UNVALIDATED.** They are conservative engineering guesses chosen
    so the stop path exists and fails safe; none is a measurement. They change only from the
    measured stopping distance at several speeds and slopes (audit M-43) with a reviewer's
    signature, and ``validated`` is set to true by that same change. See
    ``backend/src/safety/stopping_distance.py`` for the formula.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    validated: StrictBool = Field(
        default=False, description="True only with M-43 data and sign-off"
    )
    full_lever_speed_mps: float = Field(
        default=0.8,
        ge=0.1,
        le=10.0,
        description="Ground speed at full lever (== NavigationService.max_speed)",
    )
    reaction_latency_s: float = Field(
        default=0.3,
        ge=0,
        le=60.0,
        description="Compute + command issue; sensor age is added dynamically",
    )
    actuation_latency_s: float = Field(
        default=0.5,
        ge=0,
        le=120.0,
        description="Command issued until levers are neutral (acceptance s.2)",
    )
    deceleration_mps2: float = Field(
        default=0.5,
        gt=0,
        le=10.0,
        description="Deceleration once neutral; worst case (downhill, wet)",
    )
    sensor_uncertainty_m: float = Field(
        default=0.10, ge=0, le=10.0, description="Range error + mount offset"
    )
    margin_m: float = Field(
        default=0.20, ge=0, le=10.0, description="Safety allowance on top of the above"
    )
    slow_zone_m: float = Field(
        default=0.30, ge=0, le=10.0, description="Taper band beyond the stop distance"
    )
    min_motion_speed_mps: float = Field(
        default=0.10,
        ge=0,
        le=10.0,
        description="Below this the machine is held, not allowed to creep",
    )
    detection_range_m: float = Field(
        default=1.0,
        gt=0,
        le=10.0,
        description="Reach beyond which a sensor proves nothing about clearance",
    )

    @model_validator(mode="after")
    def _min_speed_within_full_speed(self) -> StoppingDistanceLimits:
        if self.min_motion_speed_mps > self.full_lever_speed_mps:
            raise ValueError("min_motion_speed_mps must not exceed full_lever_speed_mps")
        return self


class ObstacleStopLimits(StoppingDistanceLimits):
    """Stopping-distance model plus the obstacle-guard policy (``limits.yaml`` obstacle_stop)."""

    max_reading_age_s: float = Field(
        default=1.0,
        gt=0,
        le=10.0,
        description="A range reading older than this is unusable (fail closed)",
    )
    clear_dwell_s: float = Field(
        default=2.0,
        ge=0,
        le=60.0,
        description="Clear for this long before a hold is released (0 disables the hysteresis)",
    )
    frozen_reading_count: int = Field(
        default=50,
        ge=10,
        le=100_000,
        description=(
            "A ToF source that reports the identical in-range distance in this many consecutive "
            "fresh readings is treated as frozen (unknown), not as a steady scene"
        ),
    )
    apply_to_manual: StrictBool = Field(
        default=False,
        description="Also limit commands labelled 'operator'/'teleop' (default: autonomy only)",
    )
    ignored_sources: list[str] = Field(
        default_factory=list,
        description="Sources dropped from the required set; removes a safety input (CRITICAL log)",
    )

    @field_validator("ignored_sources")
    @classmethod
    def _known_source_names(cls, names: list[str]) -> list[str]:
        for name in names:
            if not isinstance(name, str) or not _SOURCE_NAME.match(name):
                raise ValueError(
                    f"ignored_sources entry {name!r} is not a source: use tof_left or tof_right "
                    "(a typo here would silently ignore nothing)"
                )
        return names


class SafetyLimits(BaseModel):
    """Defines constitutional safety thresholds and timeouts (FR-004), strictly validated."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    estop_latency_ms: int = Field(default=100, ge=1, description="Max E-stop response time")
    tilt_threshold_degrees: float = Field(
        default=30.0,
        gt=0,
        le=60.0,
        description="Roll or pitch at or beyond this cuts the blade (a bound above 60 never fires)",
    )
    tilt_cutoff_latency_ms: int = Field(default=200, ge=1)
    battery_low_voltage: float = Field(default=12.0, gt=0, le=60.0)
    battery_critical_voltage: float = Field(default=11.5, gt=0, le=60.0)
    # A critical reading must last this long before the trigger latches (R13): a crank's sag is
    # not a flat battery. 0 means "latch on the first reading".
    battery_sustain_s: float = Field(default=10.0, ge=0, le=600.0)
    # R4/R19: the engine mark is the charging voltage, never a command. Both null until the
    # owner measures them with the engine running; null refuses blade-on and missions.
    engine_running_voltage: float | None = Field(default=None, ge=0, le=60.0)
    engine_running_sustain_s: float | None = Field(default=None, ge=0, le=600.0)
    motor_current_max_amps: float = Field(default=5.0, gt=0, le=100.0)
    watchdog_timeout_ms: int = Field(
        default=600,
        ge=1,
        le=10_000,
        description="Silence of a required heartbeat before the stop (longer is no watchdog)",
    )
    outputs_guard_timeout_ms: int = Field(
        default=500,
        ge=200,
        le=600,
        description="Silence of the event loop before the outputs guard ends the backend. "
        "R25 leaves 700 ms from a fault to the safe pulses, 100 ms of it for writing them",
    )
    geofence_buffer_meters: float = Field(default=0.5, ge=0, le=50.0)
    high_temperature_celsius: float = Field(default=80.0, gt=-40.0, le=150.0)
    tof_obstacle_distance_meters: float = Field(
        default=0.2, gt=0, le=2.0, description="ToF static stop line (the sensor reaches ~2 m)"
    )
    # A mission that loses heading or position holds neutral this long, then
    # safe-stops and pauses. It never resumes by itself.
    sensor_loss_grace_s: float = Field(default=2.0, ge=0.0, le=10.0)
    obstacle_stop: ObstacleStopLimits = Field(default_factory=ObstacleStopLimits)
    # Owner ruling R17 (decision brief D-05): the clear distance N, in metres, the operator
    # attests before the blade engages or an autonomous run starts. None (null) until the owner
    # gives N: no attestation can be given, so both stay refused (services/tractor_attestation).
    attestation_clear_distance_m: float | None = _opt(gt=0, le=100.0)

    # ---- navigation keys: validated here, defaulted where they are read --------------------
    heading_max_age_s: float | None = _opt(gt=0, le=10.0)
    position_max_age_s: float | None = _opt(gt=0, le=10.0)
    fix_holdoff_s: float | None = _opt(ge=0, le=60.0)
    fix_loss_window_s: float | None = _opt(gt=0, le=600.0)
    # nav/fix_limits.MAX_ACCURACY_CAP_M: a looser value is capped in code anyway.
    position_max_accuracy_m: float | None = _opt(gt=0, le=2.0)
    autonomy_min_fix: Literal["rtk_fixed", "rtk_float"] | None = None
    # An RTK fix whose corrections are known to be older than this is no RTK fix.
    rtk_max_correction_age_s: float | None = _opt(gt=0, le=120.0)
    geofence_margin_m: float | None = _opt(ge=0, le=10.0)
    geofence_reaction_s: float | None = _opt(ge=0, le=10.0)
    # nav/mower_outline.MowerOutline. The lower bounds are the deck: an outline smaller than
    # the 60 inch cut would let the machine stand outside the fence.
    mower_cutting_width_m: float | None = _opt(ge=0.5, le=2.0)
    mower_width_m: float | None = _opt(ge=1.52, le=3.0)
    mower_length_m: float | None = _opt(ge=1.5, le=4.0)
    mower_front_m: float | None = _opt(ge=1.0, le=4.0)
    mower_track_m: float | None = _opt(ge=0.5, le=2.0)
    # Only both together are a measurement (null, null: not measured).
    antenna_ahead_m: float | None = _opt(ge=-2.0, le=3.0)
    antenna_right_m: float | None = _opt(ge=-1.5, le=1.5)
    # The fence holds for errors this large. At 0 the machine's true outline is all it keeps.
    geofence_heading_error_deg: float | None = _opt(ge=1.0, le=30.0)
    geofence_position_error_m: float | None = _opt(ge=0.02, le=1.0)
    coverage_tracking_error_m: float | None = _opt(ge=0.0, le=2.0)
    coverage_cross_track_m: float | None = _opt(ge=0, le=0.5)
    coverage_turn: Literal["pivot", "arc"] | None = None
    coverage_turn_overshoot_m: float | None = _opt(ge=0, le=5.0)
    coverage_turn_overshoot_arc_m: float | None = _opt(ge=0, le=5.0)
    waypoint_tolerance_m: float | None = _opt(gt=0, le=5.0)
    pivot_enter_deg: float | None = _opt(gt=0, le=180.0)
    pivot_exit_deg: float | None = _opt(ge=0, le=180.0)
    pivot_lever: float | None = _opt(gt=0, le=1.0)
    approach_slowdown_s: float | None = _opt(gt=0, le=60.0)
    approach_min_speed_mps: float | None = _opt(ge=0, le=2.0)
    hold_blade_off_s: float | None = _opt(ge=0, le=60.0)
    blade_reengage_delay_s: float | None = _opt(ge=0, le=30.0)
    ai_no_prediction_stop_s: float | None = _opt(gt=0, le=30.0)
    heading_max_uncertainty_deg: float | None = _opt(gt=0, le=45.0)
    nav_feed_hz: float | None = _opt(gt=0, le=50.0)
    # Heading estimator (nav/heading_estimator.HeadingConfig, ``heading_<field>``).
    heading_lever_deadband: float | None = _opt(ge=0, le=0.5)
    heading_straight_ratio: float | None = _opt(gt=0, le=1.0)
    heading_course_max_error_deg: float | None = _opt(gt=0, le=45.0)
    heading_course_min_baseline_m: float | None = _opt(gt=0, le=50.0)
    heading_course_max_baseline_m: float | None = _opt(gt=0, le=100.0)
    heading_course_min_speed_mps: float | None = _opt(ge=0, le=5.0)
    heading_course_speed_window_s: float | None = _opt(gt=0, le=30.0)
    heading_course_window_s: float | None = _opt(gt=0, le=300.0)
    heading_course_settle_s: float | None = _opt(ge=0, le=30.0)
    heading_course_straight_tol_ratio: float | None = _opt(gt=0, le=0.5)
    heading_course_max_step_mps: float | None = _opt(gt=0, le=20.0)
    heading_course_gap_s: float | None = _opt(gt=0, le=60.0)
    heading_course_hold_s: float | None = _opt(ge=0, le=300.0)
    heading_fixed_accuracy_floor_m: float | None = _opt(gt=0, le=1.0)
    heading_course_allow_float: StrictBool | None = None
    heading_float_accuracy_floor_m: float | None = _opt(gt=0, le=5.0)
    heading_course_allow_reverse: StrictBool | None = None
    heading_course_min_progress_ratio: float | None = _opt(ge=0, le=1.0)
    heading_imu_gap_s: float | None = _opt(gt=0, le=60.0)
    heading_imu_max_rate_dps: float | None = _opt(gt=0, le=2000.0)
    heading_imu_absolute_sigma_deg: float | None = _opt(gt=0, le=45.0)
    heading_imu_drift_deg_per_min: float | None = _opt(ge=0, le=60.0)
    heading_yaw_sign: Literal[-1, 0, 1] | None = None
    heading_pair_max_dt_s: float | None = _opt(gt=0, le=10.0)
    heading_sign_min_turn_deg: float | None = _opt(gt=0, le=180.0)
    heading_sign_max_turn_deg: float | None = _opt(gt=0, le=180.0)
    heading_offset_min_samples: int | None = _opt(ge=1, le=1000)
    heading_offset_window_s: float | None = _opt(gt=0, le=3600.0)
    heading_offset_max_age_s: float | None = _opt(gt=0, le=3600.0)
    heading_offset_disagree_deg: float | None = _opt(gt=0, le=180.0)
    heading_offset_reject_limit: int | None = _opt(ge=1, le=1000)

    @model_validator(mode="before")
    @classmethod
    def _drop_retired_keys(cls, data: Any) -> Any:
        if isinstance(data, dict) and RETIRED_KEYS & data.keys():
            retired = sorted(RETIRED_KEYS & data.keys())
            logger.warning("limits.yaml: ignoring %s (the ultrasonic array is removed)", retired)
            data = {k: v for k, v in data.items() if k not in RETIRED_KEYS}
        return data

    @field_validator("estop_latency_ms")
    @classmethod
    def validate_estop_latency(cls, v: int):
        if v > 100:
            raise ValueError("estop_latency_ms must be ≤ 100 (constitutional)")
        return v

    @field_validator("tilt_cutoff_latency_ms")
    @classmethod
    def validate_tilt_cutoff_latency(cls, v: int):
        if v > 200:
            raise ValueError("tilt_cutoff_latency_ms must be ≤ 200 (constitutional)")
        return v

    @field_validator("battery_critical_voltage")
    @classmethod
    def critical_below_low(cls, v: float, info):
        low = info.data.get("battery_low_voltage", 12.0)
        if v >= low:
            raise ValueError("battery_critical_voltage must be < battery_low_voltage")
        return v

    @model_validator(mode="after")
    def _detection_range_exceeds_the_static_floor(self) -> SafetyLimits:
        floor_m = self.tof_obstacle_distance_meters
        if not math.isfinite(floor_m) or self.obstacle_stop.detection_range_m <= floor_m:
            raise ValueError(
                "obstacle_stop.detection_range_m must exceed tof_obstacle_distance_meters "
                f"({floor_m:.2f} m): a sensor cannot prove clearance at less than its own stop line"
            )
        return self
