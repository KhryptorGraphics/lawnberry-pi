"""The heading estimator on its own: scripted GPS tracks and IMU samples, a fake clock.

Nothing here has been driven on a mower. The tracks are geometry, not recordings.
"""

import math

import pytest

from backend.src.nav.heading_estimator import (
    HeadingConfig,
    HeadingEstimator,
    Motion,
    angle_diff,
    circular_mean,
    classify_levers,
    wrap180,
)

LAT0, LON0 = 40.0, -75.0
M_PER_DEG = math.pi / 180.0 * 6_371_000.0
FIXED = "RTK_FIXED"


class Rig:
    """A mower on a flat yard: moves, turns, and feeds the estimator at 5 Hz."""

    def __init__(self, cfg: HeadingConfig | None = None, rel_sign: int = 1, rel_zero: float = 0.0):
        self.est = HeadingEstimator(cfg or HeadingConfig())
        self.t = 100.0
        self.n = self.e = 0.0
        self.heading = 0.0  # true, compass, clockwise positive
        self.rel_sign, self.rel_zero = rel_sign, rel_zero  # what the IMU makes of it
        self.imu = True
        self.reference = "power_on"
        self.accuracy, self.quality = 0.02, FIXED

    def rel_yaw(self) -> float:
        return ((self.rel_sign * self.heading + self.rel_zero) + 180.0) % 360.0 - 180.0

    def tick(self, motion: Motion, speed: float = 0.0, dt: float = 0.2) -> None:
        self.t += dt
        self.est.note_motion(self.t, motion)
        rad = math.radians(self.heading)
        sign = -1.0 if motion == Motion.REVERSE else 1.0
        self.n += sign * speed * dt * math.cos(rad)
        self.e += sign * speed * dt * math.sin(rad)
        if self.imu:
            self.est.add_imu(self.t, None, self.rel_yaw(), self.reference)
        self.est.add_fix(
            self.t,
            LAT0 + self.n / M_PER_DEG,
            LON0 + self.e / (M_PER_DEG * math.cos(math.radians(LAT0))),
            self.accuracy,
            self.quality,
        )

    def drive(self, seconds: float, speed: float = 0.5, motion: Motion = Motion.FORWARD) -> None:
        for _ in range(round(seconds / 0.2)):
            self.tick(motion, speed)

    def stop(self, seconds: float) -> None:
        for _ in range(round(seconds / 0.2)):
            self.tick(Motion.STOPPED)

    def pivot(self, degrees: float, seconds: float = 2.0) -> None:
        steps = round(seconds / 0.2)
        for _ in range(steps):
            self.heading = (self.heading + degrees / steps) % 360.0
            self.tick(Motion.PIVOT)

    def ask(self, max_age: float = 1.0):
        return self.est.estimate(self.t, max_age)


# ------------------------------------------------------------------ angles


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [(359.0, 1.0, 2.0), (1.0, 359.0, 2.0), (0.0, 180.0, 180.0), (350.0, 10.0, 20.0), (90, 90, 0)],
)
def test_angle_diff_is_correct_across_the_seam(a, b, expected):
    assert angle_diff(a, b) == pytest.approx(expected)


def test_wrap180_and_the_circular_mean_cross_the_seam():
    assert wrap180(190.0) == pytest.approx(-170.0)
    assert wrap180(-180.0) == pytest.approx(-180.0)
    mean, spread = circular_mean([359.0, 1.0], [1.0, 1.0])
    assert angle_diff(mean, 0.0) < 1e-6 and spread < 2.0  # not 180


@pytest.mark.parametrize(
    ("left", "right", "motion"),
    [
        (0.0, 0.0, Motion.STOPPED),
        (0.04, -0.03, Motion.STOPPED),
        (0.5, 0.5, Motion.FORWARD),
        (0.5, 0.45, Motion.FORWARD),
        (-0.5, -0.5, Motion.REVERSE),
        (0.5, 0.3, Motion.ARC),
        (-0.5, -0.3, Motion.ARC),
        (0.5, -0.5, Motion.PIVOT),
        (0.0, 0.8, Motion.PIVOT),  # one lever neutral: a pivot about that wheel
        (None, 0.5, Motion.UNKNOWN),
        (float("nan"), 0.5, Motion.UNKNOWN),
    ],
)
def test_lever_classification(left, right, motion):
    assert classify_levers(left, right, HeadingConfig()) is motion


def test_config_overrides_come_from_limits_keys_and_bad_values_keep_the_default():
    cfg = HeadingConfig.from_limits(
        {"heading_course_min_baseline_m": 2.0, "heading_yaw_sign": -1, "heading_imu_gap_s": "x"}
    )
    assert cfg.course_min_baseline_m == 2.0 and cfg.yaw_sign == -1
    assert cfg.imu_gap_s == HeadingConfig().imu_gap_s


# --------------------------------------------------------------- GPS course


def test_nothing_known_says_what_to_do():
    est = HeadingEstimator().estimate(0.0)
    assert not est.valid and est.source == "none"
    assert "Drive the mower forward" in est.reason


@pytest.mark.parametrize("true_heading", [90.0, 0.0, 359.0, 1.0, 180.0, 225.0])
def test_a_straight_rtk_track_gives_its_course(true_heading):
    rig = Rig()
    rig.heading = true_heading
    rig.drive(4.0)
    est = rig.ask()
    assert est.source == "gps_course" and est.valid
    assert angle_diff(est.heading_deg, true_heading) < 2.0
    assert 0.0 <= est.heading_deg < 360.0
    assert est.uncertainty_deg < 5.0


def test_a_short_track_is_not_a_heading_yet():
    rig = Rig()
    rig.heading = 45.0
    rig.drive(1.4)  # settling takes 1 s, then about 0.2 m of baseline: under the 0.5 m minimum
    est = rig.ask()
    assert not est.valid and "straight ahead" in est.reason


def test_float_rtk_needs_a_longer_baseline_and_dgps_or_single_never_qualify():
    rig = Rig(HeadingConfig(course_allow_float=True))  # float is refused unless allowed
    rig.quality, rig.accuracy = "RTK_FLOAT", 0.25
    rig.drive(8.0)  # 3.5 m of baseline, but float is never trusted under 0.5 m: 5.7 m needed
    assert not rig.ask().valid
    rig.drive(6.0)
    assert rig.ask().valid

    for quality in ("DGPS", "GPS_FIX", None):
        poor = Rig()
        poor.quality, poor.accuracy = quality, 1.0
        poor.drive(30.0)
        est = poor.ask()
        assert not est.valid and "not RTK" in est.reason


def test_a_claimed_accuracy_beyond_the_baseline_limit_is_refused_with_the_arithmetic():
    rig = Rig()
    rig.accuracy = 2.0  # RTK status, but the receiver says 2 m: 23 m of travel needed
    rig.drive(30.0)
    est = rig.ask()
    assert not est.valid and "would need" in est.reason


def test_too_slow_is_not_a_course():
    rig = Rig()
    rig.drive(60.0, speed=0.05)  # 3 m of travel, but under the 0.15 m/s floor
    est = rig.ask()
    assert not est.valid and "too slowly" in est.reason


def test_reversing_flips_the_course_by_180_degrees():
    rig = Rig(HeadingConfig(course_allow_reverse=True))  # off by default
    rig.heading = 30.0
    rig.drive(4.0, motion=Motion.REVERSE)  # the mower travels towards 210, facing 30
    est = rig.ask()
    assert est.valid and angle_diff(est.heading_deg, 30.0) < 2.0


def test_a_course_holds_after_stopping_then_expires():
    rig = Rig()
    rig.heading = 120.0
    rig.drive(4.0)
    rig.stop(5.0)
    est = rig.ask()
    assert est.valid and est.source == "gps_course" and est.age_s == pytest.approx(5.0, abs=0.3)
    rig.stop(6.0)  # 11 s since the last refresh: over the 10 s hold
    est = rig.ask()
    assert not est.valid and "old" in est.reason


@pytest.mark.parametrize("turn", [Motion.PIVOT, Motion.ARC, Motion.UNKNOWN])
def test_a_commanded_turn_invalidates_a_held_course_at_once(turn):
    rig = Rig()
    rig.drive(4.0)
    rig.stop(1.0)
    assert rig.ask().valid
    rig.tick(turn)
    est = rig.ask()
    assert not est.valid and "turned" in est.reason
    rig.stop(2.0)  # standing still afterwards does not bring it back
    assert not rig.ask().valid


def test_without_an_imu_a_new_straight_run_after_a_turn_restores_it():
    rig = Rig()
    rig.drive(4.0)
    rig.pivot(90.0)
    assert not rig.ask().valid
    rig.drive(4.0)
    est = rig.ask()
    assert est.valid and angle_diff(est.heading_deg, 90.0) < 2.0


def test_unknown_levers_never_give_a_course():
    rig = Rig()
    rig.drive(10.0, motion=Motion.UNKNOWN)
    est = rig.ask()
    assert not est.valid and "lever state is unknown" in est.reason


def test_a_position_jump_restarts_the_track_instead_of_bending_the_course():
    rig = Rig()
    rig.heading = 90.0
    rig.drive(4.0)
    rig.n += 40.0  # an RTK re-fix: 40 m in one step
    rig.drive(0.2)
    est = rig.ask()
    assert angle_diff(est.heading_deg, 90.0) < 2.0  # still the old course, not 0


def test_a_drive_with_a_corner_is_not_a_straight_track():
    rig = Rig()
    rig.drive(4.0)
    rig.heading = 90.0  # a corner taken while the levers still read straight
    rig.drive(0.2)
    est = rig.ask()
    # the old course is held; the bent track must not have produced a new one near 45
    assert angle_diff(est.heading_deg, 0.0) < 2.0


# ------------------------------------------------------------- IMU fusion


def test_a_known_sign_and_one_straight_run_survive_pivots_and_standstill():
    rig = Rig(HeadingConfig(yaw_sign=1), rel_sign=1, rel_zero=-40.0)
    rig.heading = 350.0
    rig.drive(6.0)
    est = rig.ask()
    assert est.source == "imu_fused" and angle_diff(est.heading_deg, 350.0) < 2.0
    rig.pivot(40.0)  # through the 0/360 seam
    est = rig.ask()
    assert est.source == "imu_fused" and angle_diff(est.heading_deg, 30.0) < 2.0
    rig.stop(30.0)
    assert angle_diff(rig.ask().heading_deg, 30.0) < 2.0  # still known at a standstill


def test_a_counter_clockwise_imu_with_the_sign_configured():
    rig = Rig(HeadingConfig(yaw_sign=-1), rel_sign=-1, rel_zero=10.0)
    rig.heading = 100.0
    rig.drive(6.0)
    rig.pivot(-70.0)
    est = rig.ask()
    assert est.source == "imu_fused" and angle_diff(est.heading_deg, 30.0) < 2.0


def test_the_wrong_sign_never_steers_it_is_not_used_until_learned():
    rig = Rig(rel_sign=-1)  # this IMU yaw runs counter-clockwise; the sign is unknown
    rig.drive(4.0)
    assert rig.ask().source == "gps_course"  # the IMU is not trusted yet
    rig.pivot(10.0)
    est = rig.ask()
    assert not est.valid  # a pivot with no trusted IMU: no heading, not a wrong one
    assert "turn direction" in est.reason


def test_the_sign_is_learned_from_two_straight_runs_either_side_of_a_turn():
    for rel_sign in (1, -1):
        rig = Rig(rel_sign=rel_sign, rel_zero=25.0)
        rig.heading = 20.0
        rig.drive(4.0)
        rig.pivot(70.0)
        rig.drive(4.0)
        est = rig.ask()
        assert est.source == "imu_fused", rel_sign
        assert angle_diff(est.heading_deg, 90.0) < 3.0
        rig.pivot(-50.0)
        est = rig.ask()
        assert est.source == "imu_fused" and angle_diff(est.heading_deg, 40.0) < 3.0
        assert rig.est.snapshot()["yaw_sign"] == rel_sign


def test_a_turn_too_small_to_decide_the_sign_does_not_decide_it():
    rig = Rig(rel_sign=-1)
    rig.drive(4.0)
    rig.pivot(10.0)
    rig.drive(4.0)
    assert rig.est.snapshot()["yaw_sign"] is None


def test_the_offset_expires_without_a_course_refresh():
    rig = Rig(HeadingConfig(yaw_sign=1, offset_max_age_s=60.0))
    rig.drive(6.0)
    assert rig.ask().source == "imu_fused"
    rig.pivot(20.0)
    rig.stop(50.0)
    assert rig.ask().source == "imu_fused"
    rig.stop(20.0)
    est = rig.ask()
    assert not est.valid and "IMU offset" in est.reason


def test_the_offset_uncertainty_grows_with_its_age():
    rig = Rig(HeadingConfig(yaw_sign=1))
    rig.drive(6.0)
    young = rig.ask().uncertainty_deg
    rig.stop(40.0)
    assert rig.ask().uncertainty_deg > young + 1.0
    assert rig.ask().uncertainty_deg >= 4.0  # 40 s at the pessimistic 6 deg/min


def test_an_imu_that_goes_silent_may_have_restarted_and_loses_the_offset():
    rig = Rig(HeadingConfig(yaw_sign=1))
    rig.drive(6.0)
    rig.imu = False
    rig.stop(3.0)  # 3 s without a sample: over the 2 s gap
    rig.imu = True
    rig.rel_zero += 77.0  # it came back with a different zero
    rig.stop(1.0)
    assert rig.ask().source == "gps_course"  # never the fused heading: only the held course
    rig.stop(10.0)
    est = rig.ask()
    assert not est.valid and "restarted" in est.reason
    rig.drive(6.0)  # a straight run teaches it again
    est = rig.ask()
    assert est.source == "imu_fused" and angle_diff(est.heading_deg, 0.0) < 2.0


def test_a_reference_change_drops_the_offset():
    rig = Rig(HeadingConfig(yaw_sign=1))
    rig.drive(4.0)
    rig.reference = "magnetic_unverified"
    rig.stop(0.4)
    assert rig.ask().source == "gps_course"  # the held course, never the fused heading
    rig.stop(10.0)
    est = rig.ask()
    assert not est.valid and "reference changed" in est.reason


def test_an_imu_yaw_jump_faster_than_a_mower_can_turn_drops_the_offset():
    rig = Rig(HeadingConfig(yaw_sign=1))
    rig.drive(4.0)
    rig.rel_zero += 120.0  # 120 degrees in one 0.2 s tick: 600 deg/s
    rig.stop(0.2)
    assert rig.ask().source == "gps_course"
    rig.stop(10.0)
    est = rig.ask()
    assert not est.valid and "jumped" in est.reason


def test_an_imu_that_slips_quietly_is_caught_by_the_course_check():
    rig = Rig(HeadingConfig(yaw_sign=1))
    rig.drive(6.0)
    assert rig.ask().source == "imu_fused"
    rig.rel_zero += 40.0  # slow enough not to look like a reset
    rig.drive(2.0)  # the straight track keeps disagreeing with the fused heading
    est = rig.ask()
    # the offset was dropped on the third disagreement; the track then gives a course
    assert est.source in ("gps_course", "imu_fused")
    assert angle_diff(est.heading_deg, 0.0) < 3.0


def test_imu_samples_that_stop_make_the_fused_heading_unavailable():
    rig = Rig(HeadingConfig(yaw_sign=1))
    rig.drive(4.0)
    rig.imu = False
    rig.stop(1.4)  # 1.4 s with no sample, under the 2 s restart gap
    est = rig.ask()
    assert est.source != "imu_fused"


def test_an_absolute_yaw_is_a_heading_and_goes_stale():
    est = HeadingEstimator()
    est.add_imu(10.0, 359.5, None, None)
    out = est.estimate(10.2)
    assert out.source == "imu_absolute" and out.heading_deg == pytest.approx(359.5)
    assert not est.estimate(11.5).valid  # older than the 1 s limit
    assert not est.estimate(10.2, max_input_age_s=0.1).valid  # the limit is the caller's


def test_a_relative_yaw_alone_is_never_a_heading():
    est = HeadingEstimator()
    est.add_imu(10.0, None, 123.0, "power_on")
    out = est.estimate(10.1)
    assert not out.valid and "Drive the mower forward" in out.reason


# ------------------------------------------------- review 4: float, stuck, taps, drift


def test_rtk_float_gives_no_course_by_default_and_says_so():
    rig = Rig()
    rig.quality, rig.accuracy = "RTK_FLOAT", 0.05  # whatever accuracy float claims
    rig.drive(30.0)
    est = rig.ask()
    assert not est.valid and "float" in est.reason.lower()


def test_rtk_float_when_allowed_is_never_trusted_below_half_a_metre():
    cfg = HeadingConfig(course_allow_float=True)
    assert cfg.float_accuracy_floor_m == 0.5
    rig = Rig(cfg)
    rig.quality, rig.accuracy = "RTK_FLOAT", 0.05
    rig.drive(10.0)  # 4.5 m of baseline; 0.5 m at 5 degrees needs 5.7 m
    assert not rig.ask().valid
    rig.drive(4.0)
    assert rig.ask().valid
    assert HeadingConfig.from_limits({"heading_course_allow_float": True}).course_allow_float
    assert not HeadingConfig.from_limits({"heading_course_allow_float": "no"}).course_allow_float


def test_a_stuck_mower_whose_fix_wanders_never_yields_a_course():
    """Levers forward at 0.8 m/s commanded, wheels spinning: the fix creeps 1.6 m in 10 s."""
    est = HeadingEstimator()
    t = 100.0
    for i in range(60):
        t += 0.2
        est.note_motion(t, Motion.FORWARD, 0.8)
        east = 0.16 * 0.2 * i  # a slow, straight creep: every geometric test passes
        est.add_fix(t, LAT0, LON0 + east / (M_PER_DEG * math.cos(math.radians(LAT0))), 0.02, FIXED)
    answer = est.estimate(t)
    assert not answer.valid and "not moving as commanded" in answer.reason
    # The same track at the commanded speed is a course.
    est, t = HeadingEstimator(), 100.0
    for i in range(30):
        t += 0.2
        est.note_motion(t, Motion.FORWARD, 0.8)
        east = 0.8 * 0.2 * i
        est.add_fix(t, LAT0, LON0 + east / (M_PER_DEG * math.cos(math.radians(LAT0))), 0.02, FIXED)
    assert est.estimate(t).valid


def test_reverse_is_not_a_course_source_unless_configured():
    rig = Rig()
    rig.heading = 30.0
    rig.drive(6.0, motion=Motion.REVERSE)
    est = rig.ask()
    assert not est.valid and "revers" in est.reason


def test_a_turn_event_between_two_ticks_ends_a_held_course():
    rig = Rig()
    rig.imu = False
    rig.drive(4.0)
    rig.stop(1.0)
    assert rig.ask().valid
    rig.est.note_turn(rig.t)  # a pivot tap no tick saw: every tick still reads "stopped"
    rig.stop(0.2)
    est = rig.ask()
    assert not est.valid and "turned" in est.reason


def test_a_turn_event_while_driving_makes_the_track_settle_again():
    """A tap between two looks, levers forward again: the track restarts AND settles."""
    rig = Rig()
    rig.imu = False
    rig.drive(4.0)
    rig.est.note_turn(rig.t)
    rig.heading = 40.0
    rig.drive(0.6)  # inside course_settle_s: the machine is still finishing the turn
    assert rig.est.snapshot()["track_points"] == 0
    assert not rig.ask().valid
    rig.drive(4.0)  # straight on the new heading: a fresh course, not a chord across the turn
    est = rig.ask()
    assert est.valid and angle_diff(est.heading_deg, 40.0) < 3.0


def test_overlapping_chords_do_not_shrink_the_offset_uncertainty():
    """Every fix of one straight run re-measures the same chord: not independent samples."""
    rig = Rig(HeadingConfig(yaw_sign=1))
    rig.drive(5.0)  # the first chord is 0.5 m: about 3 degrees at 0.03 m
    first = rig.ask()
    assert first.source == "imu_fused"
    best_single = min(o[2] for o in rig.est._offs)
    assert first.uncertainty_deg >= best_single - 1e-9  # never better than its best chord


def test_three_fixes_of_one_chord_are_not_three_offset_samples():
    """offset_min_samples means that much more TRAVEL, not three looks at one chord."""
    rig = Rig(HeadingConfig(yaw_sign=1))
    while rig.ask().source != "gps_course":
        rig.drive(0.2)
        assert rig.t < 110.0
    rig.drive(0.6)  # three more fixes, 0.6 s on: the same chord, barely longer
    assert rig.est.snapshot()["offset_deg"] is None
    rig.drive(2.0)  # samples a second apart: now there are three
    assert rig.ask().source == "imu_fused"


def test_the_offset_expires_after_a_minute_standing_or_driving():
    """Review 5: the gyro drifts while parked too, so standing time counts like driving."""
    rig = Rig(HeadingConfig(yaw_sign=1))
    assert rig.est.cfg.offset_max_age_s == 60.0
    assert rig.est.cfg.imu_drift_deg_per_min == 6.0
    rig.drive(6.0)
    rig.stop(30.0)
    rig.accuracy = 1.2  # RTK fixed but too poor for a course: no refresh from here on
    rig.drive(20.0)
    assert rig.ask().source == "imu_fused"  # 50 s since the last course
    rig.drive(15.0)
    est = rig.ask()
    assert not est.valid and "without a GPS course" in est.reason


def test_the_estimate_carries_the_age_of_its_newest_sample():
    rig = Rig(HeadingConfig(yaw_sign=1))
    rig.drive(6.0)
    assert rig.ask().sample_age_s == pytest.approx(0.0, abs=1e-6)
    assert rig.est.estimate(rig.t + 0.6).sample_age_s == pytest.approx(0.6)
