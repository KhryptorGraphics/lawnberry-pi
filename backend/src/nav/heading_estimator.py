"""True (north-referenced) heading from GPS course and the IMU's relative yaw.

Pure and synchronous: no I/O, no clock of its own. The caller passes the time of
every sample and the ``now`` of every question, so a test can drive it with a fake
clock and a scripted sensor feed. See ``docs/heading-and-fix-rules.md`` for the
reasoning behind every threshold. NOTHING HERE HAS BEEN DRIVEN ON A MOWER.

Sources, best first:

``imu_absolute``  the IMU reports a north-referenced yaw (``ImuReading.yaw``).
``imu_fused``     the IMU's relative yaw (zero at power-up) plus an offset learned from
                  GPS course while the mower drove straight. Survives pivots and
                  standstill; the offset ages and expires.
``gps_course``    the direction of travel of an RTK-quality fix track. Only while the
                  mower drives straight and fast enough for position noise not to
                  dominate, then for a short hold after it stops if it has not turned.

The commanded lever state decides what a track means: a zero-turn mower can pivot on
the spot and drive backwards, where course over ground is 180 degrees from heading. An
unknown lever state means no GPS course; it is never guessed.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, fields
from enum import StrEnum
from typing import Any

EARTH_R_M = 6_371_000.0


class Motion(StrEnum):
    """What the drive levers are commanding."""

    STOPPED = "stopped"
    FORWARD = "forward"  # both levers ahead and close to equal: a straight line
    REVERSE = "reverse"  # both levers back and close to equal
    ARC = "arc"  # same sign but unequal: driving while turning
    PIVOT = "pivot"  # opposite signs, or one lever neutral: turning on the spot
    UNKNOWN = "unknown"  # the lever state could not be read


STRAIGHT = (Motion.FORWARD, Motion.REVERSE)
TURNING = (Motion.ARC, Motion.PIVOT, Motion.UNKNOWN)
_WHY_NOT_STRAIGHT = {
    Motion.STOPPED: "the mower is stopped",
    Motion.REVERSE: "the mower is reversing (reverse is not used for a GPS course)",
    Motion.ARC: "the mower is turning",
    Motion.PIVOT: "the mower is pivoting",
    Motion.UNKNOWN: "the drive lever state is unknown",
}


@dataclass(frozen=True)
class HeadingConfig:
    """Thresholds; each is a ``heading_<name>`` key in ``config/limits.yaml``."""

    # --- lever classification
    lever_deadband: float = 0.05  # |lever| at or below this is neutral
    straight_ratio: float = 0.85  # min/max of two same-sign levers still counted straight
    # --- GPS course
    course_max_error_deg: float = 5.0  # 1-sigma heading error the baseline must buy
    course_min_baseline_m: float = 0.5  # never shorter, however good the fix claims to be
    course_max_baseline_m: float = 10.0  # needing more straight travel than this: refuse
    course_min_speed_mps: float = 0.15  # position-derived speed over course_speed_window_s
    course_speed_window_s: float = 1.0
    course_window_s: float = 20.0  # the track kept for the chord
    course_settle_s: float = 1.0  # after any lever change the mower is still accelerating/turning
    course_straight_tol_ratio: float = 0.025  # allowed sagitta / chord (about 11 degrees of turn)
    course_max_step_mps: float = 3.0  # an implied speed above this is a position jump: restart
    course_gap_s: float = 2.0  # no fix for this long: restart the track
    course_hold_s: float = 10.0  # a course stays usable this long after the last refresh
    fixed_accuracy_floor_m: float = 0.03  # RTK fixed never claimed better than this
    # RTK float gives no course unless allowed: its error wanders by decimetres over tens
    # of seconds, which a chord cannot tell from motion (review 4, sim4_estimator.py).
    course_allow_float: bool = False
    float_accuracy_floor_m: float = 0.5  # when allowed, never claimed better than this
    course_allow_reverse: bool = False  # only commanded FORWARD motion yields a course
    # The chord must be at least this share of the distance the levers commanded over the
    # same time: a stuck or stalled mower whose fix creeps is not a course.
    course_min_progress_ratio: float = 0.5
    # --- IMU
    imu_gap_s: float = 2.0  # no IMU sample for this long: it may have restarted
    imu_max_rate_dps: float = 180.0  # a faster implied yaw rate is a reset, not a turn
    imu_absolute_sigma_deg: float = 2.0
    # Gyro drift assumed in the reported uncertainty: the pessimistic end of the 1-6 deg/min
    # range (UNVERIFIED on the mower). At 1 a parked IMU drifting 6 was 24 degrees off while
    # 4.1 was reported (review 5, r4b_drift.py).
    imu_drift_deg_per_min: float = 6.0
    yaw_sign: int = 0  # +1 yaw grows clockwise, -1 counter-clockwise, 0 learn it
    pair_max_dt_s: float = 0.7  # GPS course and IMU sample closer than this are paired
    sign_min_turn_deg: float = 30.0  # turn between two course anchors that can decide the sign
    sign_max_turn_deg: float = 150.0  # near 180 the direction of a turn is ambiguous
    offset_min_samples: int = 3
    offset_window_s: float = 60.0
    # Without a course refresh the offset expires, standing or driving alike: the gyro
    # drifts while parked too. 1-6 deg/min is 1-6 degrees at 60 s, 5-30 at the old 300 s.
    offset_max_age_s: float = 60.0
    offset_disagree_deg: float = 20.0  # a course this far from the fused heading is an outlier
    offset_reject_limit: int = 3  # this many in a row: the IMU is wrong, drop the offset

    @classmethod
    def from_limits(cls, limits: dict[str, Any]) -> HeadingConfig:
        """Defaults overridden by any ``heading_<field>`` key present in ``limits``."""
        values: dict[str, Any] = {}
        for f in fields(cls):
            raw = limits.get(f"heading_{f.name}")
            if raw is None:
                continue
            if f.name in ("course_allow_float", "course_allow_reverse"):
                if isinstance(raw, bool):  # only a real YAML true/false; a string keeps the default
                    values[f.name] = raw
                continue
            try:
                values[f.name] = (
                    int(raw) if f.name in ("yaw_sign", "offset_min_samples") else float(raw)
                )
            except (TypeError, ValueError):
                continue  # a bad value keeps the default
        return cls(**values)


@dataclass(frozen=True)
class HeadingEstimate:
    """The answer: a heading or the plain reason there is none."""

    heading_deg: float | None  # [0, 360), north-referenced, clockwise positive
    uncertainty_deg: float | None  # 1-sigma
    source: str  # gps_course | imu_fused | imu_absolute | none
    age_s: float | None  # seconds since a measurement last anchored it
    reason: str | None  # why there is no heading (None when there is one)
    # Age of the newest sample the heading rests on (the IMU sample for the IMU sources;
    # 0 for a held GPS course, which is re-checked against the levers at every question).
    sample_age_s: float = 0.0

    @property
    def valid(self) -> bool:
        return self.heading_deg is not None


def wrap180(angle: float) -> float:
    """Degrees onto [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def angle_diff(a: float, b: float) -> float:
    """Smallest absolute difference between two headings, in [0, 180]."""
    return abs(wrap180(a - b))


def norm360(angle: float) -> float:
    return angle % 360.0


def circular_mean(angles: list[float], weights: list[float]) -> tuple[float, float]:
    """(weighted mean angle in [0, 360), weighted circular standard deviation in degrees)."""
    s = sum(w * math.sin(math.radians(a)) for a, w in zip(angles, weights, strict=True))
    c = sum(w * math.cos(math.radians(a)) for a, w in zip(angles, weights, strict=True))
    total = sum(weights)
    r = min(1.0, math.hypot(s, c) / total) if total > 0 else 0.0
    spread = math.degrees(math.sqrt(-2.0 * math.log(max(r, 1e-12)))) if r < 1.0 else 0.0
    return norm360(math.degrees(math.atan2(s, c))), spread


def classify_levers(left: float | None, right: float | None, cfg: HeadingConfig) -> Motion:
    """The motion two normalised lever values (-1..1) command."""
    try:
        if left is None or right is None or not (math.isfinite(left) and math.isfinite(right)):
            return Motion.UNKNOWN
    except TypeError:
        return Motion.UNKNOWN
    la, ra = abs(left), abs(right)
    if la <= cfg.lever_deadband and ra <= cfg.lever_deadband:
        return Motion.STOPPED
    if left * right < 0 or la <= cfg.lever_deadband or ra <= cfg.lever_deadband:
        return Motion.PIVOT
    if min(la, ra) / max(la, ra) < cfg.straight_ratio:
        return Motion.ARC
    return Motion.FORWARD if left > 0 else Motion.REVERSE


_SAMPLE_SPACING_S = 1.0  # course/IMU pairs closer than this are one measurement
_COMPASS_CHECK_DEG = 1.0  # a compass is only checked against a course this certain (1-sigma)
_COMPASS_LEARN = 0.3  # share of each new check: one a second
_STEADY_DEG = 3.0  # the IMU's yaw stays inside this on a straight stretch


@dataclass
class _Pt:
    t: float
    e: float  # metres east of the track origin
    n: float  # metres north of the track origin
    acc: float  # effective 1-sigma horizontal accuracy, metres
    quality: str
    cmd_m: float = 0.0  # distance the levers have commanded since the motion began
    yaw: float | None = None  # what a north-referenced IMU said at that time
    rel: float | None = None  # and the IMU's relative yaw

    def turned_from(self, other: _Pt) -> bool:
        return any(
            a is not None and b is not None and angle_diff(a, b) > _STEADY_DEG
            for a, b in ((self.yaw, other.yaw), (self.rel, other.rel))
        )


@dataclass
class _Course:
    heading: float
    sigma: float
    t: float
    baseline: float


class HeadingEstimator:
    """Feed it motion, fixes and IMU samples; ask it for the heading."""

    def __init__(self, cfg: HeadingConfig | None = None) -> None:
        self.cfg = cfg or HeadingConfig()
        self._motion = Motion.UNKNOWN
        self._motion_since = -math.inf
        self._noted_at: float | None = None  # time of the previous note_motion
        self._cmd_speed: float | None = None  # commanded ground speed, m/s (None: not told)
        self._cmd_m = 0.0  # commanded distance, integrated over the current motion
        self._turn_at: float | None = None  # last time a turning/unknown motion was commanded
        self._seg: deque[_Pt] = deque()
        self._origin: tuple[float, float] | None = None
        self._direction = Motion.FORWARD
        self._course: _Course | None = None
        self._course_reason = "no GPS track yet"
        # IMU
        self._abs: tuple[float, float] | None = None  # (t, yaw)
        self._compass_off: float | None = None  # degrees, clockwise positive
        self._rel: tuple[float, float] | None = None  # (t, yaw_relative)
        self._ref: str | None = None
        self._sign = self.cfg.yaw_sign if self.cfg.yaw_sign in (-1, 1) else 0
        self._pairs: deque[tuple[float, float, float]] = deque(maxlen=30)  # (course, yaw_rel, t)
        self._offs: deque[tuple[float, float, float]] = deque(maxlen=40)  # (t, offset, sigma)
        self._offset: tuple[float, float, float] | None = None  # (deg, sigma, refreshed_at)
        self._rejects = 0
        self._imu_note: str | None = None  # why the offset was dropped, for the reason text

    # ------------------------------------------------------------------ inputs

    def note_motion(self, now: float, motion: Motion, speed_mps: float | None = None) -> None:
        """What the levers command now. Any change restarts the GPS track.

        ``speed_mps`` is the ground speed the levers ask for; with it a track must also
        cover its share of the commanded distance (``course_min_progress_ratio``).
        """
        if self._noted_at is not None and now > self._noted_at:
            dt = now - self._noted_at
            if self._cmd_speed is not None:
                self._cmd_m += abs(self._cmd_speed) * dt
        self._noted_at, self._cmd_speed = now, speed_mps
        if motion != self._motion:
            self._motion, self._motion_since = motion, now
            self._seg.clear()
            self._cmd_m = 0.0
        if motion in TURNING:
            self._turn_at = now

    def note_turn(self, now: float) -> None:
        """A turn was commanded since the last look, whatever the levers read now.

        The lever state is only sampled; a pivot tap between two samples is reported by
        the tractor service as an event (review 4, sim7_tap.py). It ends a held course
        and restarts the track, exactly as a sampled turn does: the machine settles
        (``course_settle_s``) before a new track begins.
        """
        self._turn_at = self._motion_since = now
        self._seg.clear()

    def add_imu(
        self, t: float, yaw: float | None, yaw_relative: float | None, reference: str | None
    ) -> None:
        """One new IMU sample taken at time ``t``."""
        if yaw is not None and math.isfinite(yaw):
            self._abs = (t, norm360(yaw))
        if yaw_relative is None or not math.isfinite(yaw_relative):
            return
        prev = self._rel
        if prev is not None:
            dt = max(t - prev[0], 0.02)
            if t - prev[0] > self.cfg.imu_gap_s:
                self._drop_offset("the IMU went silent and may have restarted")
            elif reference != self._ref:
                self._drop_offset("the IMU's yaw reference changed")
            elif angle_diff(yaw_relative, prev[1]) / dt > self.cfg.imu_max_rate_dps:
                self._drop_offset("the IMU's yaw jumped (a restart?)")
        self._rel, self._ref = (t, yaw_relative), reference

    def add_fix(
        self, t: float, lat: float, lon: float, accuracy: float | None, rtk_status: str | None
    ) -> None:
        """One new GPS fix taken at time ``t``."""
        cfg = self.cfg
        floor = {"RTK_FIXED": cfg.fixed_accuracy_floor_m, "RTK_FLOAT": cfg.float_accuracy_floor_m}
        if rtk_status not in floor:
            self._seg.clear()
            self._course_reason = (
                f"GPS is not RTK ({rtk_status or 'fix type unknown'}): too noisy for a course"
            )
            return
        if rtk_status == "RTK_FLOAT" and not cfg.course_allow_float:
            self._seg.clear()
            self._course_reason = (
                "GPS is RTK float, not fixed: its error wanders too much for a course"
            )
            return
        if self._motion not in STRAIGHT or (
            self._motion == Motion.REVERSE and not cfg.course_allow_reverse
        ):
            self._course_reason = _WHY_NOT_STRAIGHT[self._motion]
            return
        if t < self._motion_since + cfg.course_settle_s:
            self._course_reason = "the mower is still settling after a lever change"
            return
        acc = max(accuracy if accuracy is not None else 0.0, floor[rtk_status])
        if self._seg and (
            self._seg[-1].quality != rtk_status or t - self._seg[-1].t > cfg.course_gap_s
        ):
            self._seg.clear()
        if not self._seg:
            self._origin, self._direction = (lat, lon), self._motion
        assert self._origin is not None
        e, n = self._to_local(lat, lon)
        if self._seg:
            last = self._seg[-1]
            step = math.hypot(e - last.e, n - last.n)
            if step / max(t - last.t, 1e-3) > cfg.course_max_step_mps:
                self._seg.clear()  # a position jump, not motion
                self._origin = (lat, lon)
                e = n = 0.0
        yaw, rel = (
            None if said is None or abs(t - said[0]) > cfg.pair_max_dt_s else said[1]
            for said in (self._abs, self._rel)
        )
        self._seg.append(_Pt(t, e, n, acc, rtk_status, self._cmd_m, yaw, rel))
        while self._seg and t - self._seg[0].t > cfg.course_window_s:
            self._seg.popleft()
        # The track begins after the last turn the IMU felt. In a bend an antenna that is not
        # above the turning point does not travel the way the mower faces.
        while any(p.turned_from(self._seg[-1]) for p in self._seg):
            self._seg.popleft()
        self._fit()

    # ----------------------------------------------------------------- the track

    def _to_local(self, lat: float, lon: float) -> tuple[float, float]:
        assert self._origin is not None
        lat0, lon0 = self._origin
        k = math.pi / 180.0 * EARTH_R_M
        return (lon - lon0) * k * math.cos(math.radians(lat0)), (lat - lat0) * k

    def _fit(self) -> None:
        cfg, seg = self.cfg, self._seg
        p0, p1 = seg[0], seg[-1]
        baseline = math.hypot(p1.e - p0.e, p1.n - p0.n)
        acc = max(p.acc for p in seg)
        need = max(
            cfg.course_min_baseline_m, acc / math.tan(math.radians(cfg.course_max_error_deg))
        )
        if need > cfg.course_max_baseline_m:
            self._course_reason = (
                f"GPS accuracy {acc:.2f} m would need {need:.0f} m of straight travel for a "
                f"{cfg.course_max_error_deg:.0f} degree course "
                f"(limit {cfg.course_max_baseline_m:.0f} m)"
            )
            return
        if baseline < need:
            self._course_reason = f"drive straight ahead {need - baseline:.1f} m more"
            return
        commanded = p1.cmd_m - p0.cmd_m
        if self._cmd_speed is not None and baseline < cfg.course_min_progress_ratio * commanded:
            self._course_reason = (
                f"the mower is not moving as commanded ({baseline:.1f} m covered of "
                f"{commanded:.1f} m asked): stuck, or the wheels are slipping"
            )
            return
        ref = next((p for p in reversed(seg) if p1.t - p.t >= cfg.course_speed_window_s), p0)
        span = p1.t - ref.t
        if span <= 0 or math.hypot(p1.e - ref.e, p1.n - ref.n) / span < cfg.course_min_speed_mps:
            self._course_reason = "the mower is moving too slowly for a GPS course"
            return
        tol = cfg.course_straight_tol_ratio * baseline + 3.0 * acc / math.sqrt(2.0)
        de, dn = p1.e - p0.e, p1.n - p0.n
        if any(abs(dn * (p.e - p0.e) - de * (p.n - p0.n)) / baseline > tol for p in seg):
            self._course_reason = "the GPS track is not a straight line"
            return
        course = math.degrees(math.atan2(de, dn))
        if self._direction == Motion.REVERSE:
            course += 180.0  # backing up: the heading is opposite to the course over ground
        sigma = math.degrees(math.atan2(acc, baseline))
        self._course = _Course(norm360(course), sigma, p1.t, baseline)
        self._course_reason = ""
        yaws = [p.yaw for p in seg if p.yaw is not None]
        if len(yaws) == len(seg) and sigma <= _COMPASS_CHECK_DEG:
            mean, _ = circular_mean(yaws, [1.0] * len(yaws))
            wrong = wrap180(mean - course)
            if self._compass_off is None:
                self._compass_off = wrong
            else:
                self._compass_off += _COMPASS_LEARN * (wrong - self._compass_off)
        self._learn(p1.t, self._course.heading, sigma)

    # ------------------------------------------------------------------ the IMU

    def _drop_offset(self, why: str) -> None:
        self._offset, self._rejects, self._imu_note = None, 0, why
        self._offs.clear()
        self._pairs.clear()

    def _learn(self, t: float, course: float, sigma: float) -> None:
        """Pair a fresh GPS course with the IMU's relative yaw: learn the sign, then the offset."""
        cfg = self.cfg
        if self._rel is None or abs(t - self._rel[0]) > cfg.pair_max_dt_s:
            return
        rel = self._rel[1]
        if self._sign:
            self._add_offset(t, course, rel, sigma)
            return
        for c0, r0, _ in self._pairs:
            dr, dc = wrap180(rel - r0), wrap180(course - c0)
            if not cfg.sign_min_turn_deg <= abs(dr) <= cfg.sign_max_turn_deg:
                continue
            if abs(abs(dc) - abs(dr)) <= max(15.0, 0.25 * abs(dr)):
                self._sign = 1 if dr * dc > 0 else -1
                self._offs.clear()
                for c, r, pt in [*self._pairs, (course, rel, t)]:
                    self._add_offset(pt, c, r, sigma)
                return
        if not self._pairs or t - self._pairs[-1][2] >= _SAMPLE_SPACING_S:
            self._pairs.append((course, rel, t))

    def _add_offset(self, t: float, course: float, rel: float, sigma: float) -> None:
        cfg = self.cfg
        sample = norm360(course - self._sign * rel)
        if self._offset is not None and angle_diff(sample, self._offset[0]) > max(
            cfg.offset_disagree_deg, 3.0 * sigma
        ):
            self._rejects += 1
            if self._rejects >= cfg.offset_reject_limit:
                self._drop_offset("the IMU turned differently from what GPS measured")
            return
        self._rejects = 0
        # Successive fixes of one straight run re-measure nearly the same chord. One
        # sample a second, so offset_min_samples means that much more travel, not three
        # looks at one chord.
        if self._offs and 0.0 <= t - self._offs[-1][0] < _SAMPLE_SPACING_S:
            return
        self._offs.append((t, sample, max(sigma, 0.5)))
        while self._offs and t - self._offs[0][0] > cfg.offset_window_s:
            self._offs.popleft()
        if len(self._offs) < cfg.offset_min_samples:
            return
        angles = [o[1] for o in self._offs]
        weights = [1.0 / (o[2] ** 2) for o in self._offs]
        mean, spread = circular_mean(angles, weights)
        # Every fix of a straight run re-measures the SAME chord from the same first
        # point: the samples are not independent, so their number buys nothing. The
        # offset is never claimed better than its best single chord, nor than the spread.
        sigma_off = max(min(o[2] for o in self._offs), spread)
        self._offset = (mean, sigma_off, t)
        self._imu_note = None

    # ---------------------------------------------------------------- the answer

    def estimate(self, now: float, max_input_age_s: float = 1.0) -> HeadingEstimate:
        """The heading at ``now``. ``max_input_age_s``: how old an IMU sample may be."""
        cfg = self.cfg
        if self._abs is not None and now - self._abs[0] <= max_input_age_s:
            t, yaw = self._abs
            return HeadingEstimate(
                yaw, cfg.imu_absolute_sigma_deg, "imu_absolute", now - t, None, now - t
            )
        fused_note = self._fused_blocker(now, max_input_age_s)
        if fused_note is None:
            assert self._offset is not None and self._rel is not None
            off, sigma_off, refreshed = self._offset
            age = now - refreshed
            sigma = math.hypot(sigma_off, cfg.imu_drift_deg_per_min * age / 60.0)
            heading = norm360(off + self._sign * self._rel[1])
            return HeadingEstimate(heading, sigma, "imu_fused", age, None, now - self._rel[0])
        c = self._course
        if c is not None:
            age = now - c.t
            if self._turn_at is not None and self._turn_at >= c.t:
                course_note = "the mower turned since its heading was last measured"
            elif age > cfg.course_hold_s:
                course_note = f"the last GPS course is {age:.0f} s old"
            else:
                return HeadingEstimate(c.heading, c.sigma, "gps_course", age, None)
        else:
            course_note = self._course_reason
        return HeadingEstimate(None, None, "none", None, self._reason(fused_note, course_note))

    def compass_error(self) -> float:
        """How far a north-referenced IMU heading was off the direction of travel on the last
        straight stretch, clockwise positive; 0 while none was driven.

        A compass on a mower sits beside an engine: nothing else tells that it is wrong.
        """
        return self._compass_off or 0.0

    def _fused_blocker(self, now: float, max_input_age_s: float) -> str | None:
        """Why the IMU cannot give a heading now: None when it can, "" when it has no yaw."""
        if self._rel is None:
            return ""  # no IMU yaw at all: nothing to say about it
        if now - self._rel[0] > max_input_age_s:
            return f"the IMU samples stopped {now - self._rel[0]:.1f} s ago"
        if self._sign == 0:
            return (
                "the IMU's turn direction is not confirmed yet: drive straight a few metres, "
                f"turn at least {self.cfg.sign_min_turn_deg:.0f} degrees, then drive straight again"
            )
        if self._offset is None:
            return self._imu_note or "the IMU has no GPS reference yet"
        age = now - self._offset[2]
        if age > self.cfg.offset_max_age_s:
            return f"the IMU offset has gone {age:.0f} s without a GPS course to check it against"
        return None

    @staticmethod
    def _reason(fused_note: str, course_note: str) -> str:
        what = (
            "Drive the mower forward a few metres in a straight line by hand; "
            "GPS then gives its direction of travel."
        )
        notes = "; ".join(n for n in (course_note, fused_note) if n)
        return f"No heading: {notes}. {what}" if notes else f"No heading. {what}"

    def snapshot(self) -> dict[str, Any]:
        """Internals for the diagnostics: sign, offset, track length."""
        return {
            "yaw_sign": self._sign or None,
            "offset_deg": None if self._offset is None else round(self._offset[0], 2),
            "track_points": len(self._seg),
            "motion": str(self._motion),
        }
