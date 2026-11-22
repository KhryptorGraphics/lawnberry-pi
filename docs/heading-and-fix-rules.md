# Heading and fix rules

**Status: simulation only. None of this has been driven on the mower.** Every threshold
below is a reasoned starting value, not a measurement. Expect to retune them on the first
supervised drives, and change `config/limits.yaml` and this page together.

Code: `backend/src/nav/heading_estimator.py` (pure, no I/O), `backend/src/nav/fix_limits.py`,
`backend/src/services/navigation_fix.py` (the gate), `backend/src/services/navigation_feed.py`
(the sensor feed). Tests: `tests/unit/test_heading_estimator.py`, `test_nav_heading_feed.py`,
`test_nav_closed_loop.py`, `test_fix_loss.py`.

## Why this exists

The BNO085 driver publishes `yaw_relative` (zero at power-up, `heading_reference:
"power_on"`), not a compass heading (`docs/imu-bno085.md`). Steering by it would steer by
an arbitrary angle. Navigation therefore takes its heading **only** from the heading
estimator, which answers either a north-referenced heading or a plain reason why there is
none. There is no automatic calibration drive: the mower never moves to find its heading.

## How a heading is obtained

Sources, best first. The `heading_source` field names the one in use.

| source | what it is | when it is valid |
|---|---|---|
| `imu_absolute` | `ImuReading.yaw`, which the driver sets only for a verified north-referenced yaw. The BNO085 driver never sets it today; simulation and tests do. | while samples are younger than `heading_max_age_s` |
| `imu_fused` | `yaw_relative` plus an offset learned from GPS course | once the offset is learned; through pivots and standstill; until the offset expires or is dropped |
| `gps_course` | direction of travel of the RTK fix track | while driving straight, and for `heading_course_hold_s` after stopping if no turn was commanded |
| `none` | no heading; `heading_reason` says why and what to do | |

### GPS course

Course comes from **successive RTK positions**, not from the receiver. `GpsReading` has
`heading` and `speed` fields, but the NMEA feed path does not fill them (only the gpsd
fallback does), so the estimator derives both from the fix track. The driver was not
changed.

A track yields a course only when all of these hold:

1. **Fix quality is RTK.** `RTK_FIXED` or `RTK_FLOAT`. DGPS, single and unknown are
   rejected outright: their metre-level noise would need tens of metres of baseline.
2. **The levers command a straight line** (`forward` or `reverse`). The commanded lever
   state is read from the tractor service on every tick, whoever commanded it. `pivot`,
   `arc`, `stopped` and `unknown` (state unreadable) never produce a course. Any change of
   lever state restarts the track.
3. **The baseline is long enough for the fix quality**: `accuracy / tan(max_error)`,
   never under the minimum, refused above the maximum.
4. **The mower is moving fast enough** and the track **is straight**.

In reverse, course over ground is 180° from heading, so the estimator adds 180°. The
direction comes from the commanded levers, never from the track.

### IMU fusion

Each fresh GPS course is paired with the IMU `yaw_relative` sample nearest in time.
`offset = course - sign * yaw_relative`. The offset is a weighted **circular** mean of the
samples in the window (correct across 0/360). A sample far from the current offset is an
outlier and is rejected; several in a row mean the IMU is wrong and the offset is dropped.

The direction the IMU's yaw turns on this mount is unverified, so `heading_yaw_sign: 0`
learns it: two straight runs either side of a 30–150° turn must show the same turn in GPS
course and IMU yaw. Until then `imu_fused` is not used. Set it to `1` or `-1` once it has
been checked on the mower.

The offset is dropped when the IMU may have restarted: samples stop for `heading_imu_gap_s`,
the reference string changes, or the yaw jumps faster than a mower can turn. It ages (the
reported uncertainty grows with assumed gyro drift) and expires without a course refresh.

### Without an IMU

Heading is known only while driving straight and for `heading_course_hold_s` after
stopping. A commanded pivot or arc invalidates it at once. A mission that has to turn will
therefore hold neutral and pause with `heading_unavailable`: it does not guess. In
practice missions need the IMU.

## Thresholds

All in `config/limits.yaml`. Estimator keys are `heading_<name>`.

### Levers

| key | value | why |
|---|---|---|
| `heading_lever_deadband` | 0.05 | A lever within 5% of neutral is treated as neutral. |
| `heading_straight_ratio` | 0.85 | The mission controller's lever ratio is `(1 - e) / (1 + e)`; 0.85 means it is correcting less than about 3.6° of heading error. More than that is an arc, and an arc's chord is not the heading. |

### GPS course

| key | value | why |
|---|---|---|
| `heading_course_max_error_deg` | 5.0 | 1-sigma error the baseline must buy. One ninth of the controller's 45° proportional band; about 9 cm of cross-track per metre. |
| `heading_course_min_baseline_m` | 0.5 | RTK fixed at the 3 cm floor would need only 0.34 m. Half a metre guards against an optimistic accuracy report. |
| `heading_course_max_baseline_m` | 10.0 | Needing more straight travel than this means the fix is too poor (accuracy worse than about 0.87 m): refuse and say so. |
| `heading_fixed_accuracy_floor_m` | 0.03 | Reported accuracy is never trusted below this for RTK fixed. |
| `heading_float_accuracy_floor_m` | 0.20 | Same for RTK float. Gives a baseline of at least 2.3 m: float needs a longer run. |
| `heading_course_min_speed_mps` | 0.15 | Below this, position noise between fixes is a large part of the motion. |
| `heading_course_speed_window_s` | 1.0 | Speed is measured over this window, not between two fixes. |
| `heading_course_settle_s` | 1.0 | After a lever change the machine is still accelerating or finishing a turn. |
| `heading_course_straight_tol_ratio` | 0.025 | Largest sag of the track from its chord, as a fraction of the chord. About 11° of total turn; an allowance of 3 sigma of position noise is added. |
| `heading_course_max_step_mps` | 3.0 | Two fixes implying more than this are a position jump, not motion: restart the track. |
| `heading_course_gap_s` | 2.0 | No fix for this long: restart the track. Equal to `position_max_age_s`. |
| `heading_course_window_s` | 20.0 | Fixes older than this leave the track. |
| `heading_course_hold_s` | 10.0 | A stopped mower keeps its heading unless something turns it. A commanded turn ends the hold at once; an uncommanded one (pushed, rolling) cannot be seen without an IMU, so the hold is short. |

### IMU

| key | value | why |
|---|---|---|
| `heading_imu_gap_s` | 2.0 | Silence this long may be a restart, which re-zeroes `yaw_relative`. |
| `heading_imu_max_rate_dps` | 180.0 | Assumed upper bound of a zero-turn pivot. Faster is a reset, not a turn. |
| `heading_imu_absolute_sigma_deg` | 2.0 | Uncertainty reported for `imu_absolute`. |
| `heading_imu_drift_deg_per_min` | 1.0 | Assumed gyro drift; widens the reported uncertainty with offset age. |
| `heading_yaw_sign` | 0 | 0 = learn the IMU's turn direction from GPS. |
| `heading_pair_max_dt_s` | 0.7 | A course and an IMU sample further apart are not paired. Several periods of the 5 Hz feed. |
| `heading_sign_min_turn_deg` / `max` | 30 / 150 | A smaller turn is within noise; near 180° the direction is ambiguous. |
| `heading_offset_min_samples` | 3 | One pair is not an offset. |
| `heading_offset_window_s` | 60.0 | Samples older than this leave the mean. |
| `heading_offset_max_age_s` | 300.0 | At the assumed 1°/min drift, five minutes without a straight run is 5°: the course error limit. |
| `heading_offset_disagree_deg` | 20.0 | A course this far from the fused heading is an outlier. |
| `heading_offset_reject_limit` | 3 | This many outliers in a row drop the offset. |

### The fix gate

| key | value | meaning |
|---|---|---|
| `heading_max_age_s` | 1.0 | A heading not confirmed for this long is missing. |
| `position_max_age_s` | 2.0 | Likewise a GPS fix. |
| `position_max_accuracy_m` | 5.0 | A fix reporting worse accuracy is missing. Overridden by a saved GPS policy. |
| `sensor_loss_grace_s` | 2.0 | Lost time (added up over the window) before the mission pauses. For the position, overridden by a saved GPS policy. |
| `fix_holdoff_s` | 3.0 | After a loss the fix must stay good this long before motion resumes. |
| `fix_loss_window_s` | 30.0 | Sliding window for the lost time (at least three times the grace in force). |
| `nav_feed_hz` | 5.0 | Rate of the navigation sensor feed. |

## GPS policy precedence

One place decides the position limits: `NavigationService.fix_limits()`
(`backend/src/nav/fix_limits.py`).

1. A **saved and enabled** GPS policy (Settings > GPS policy, `gps_policy_v2.json`) sets the
   accuracy limit (`max_accuracy_m`) and how long a lost or degraded position is held at
   neutral before the pause (`max_fix_age_s`).
2. Otherwise `config/limits.yaml`: `position_max_accuracy_m` and `sensor_loss_grace_s`.

An unsaved default policy and a disabled policy do not count. The policy never changes
`position_max_age_s`, `heading_max_age_s`, `fix_holdoff_s` or the heading grace. The file
is read at most once a second. `get_navigation_status()` reports the limits in force and
their source (`fix_limits.source`: `policy` or `config`).

Note that the policy's own default for `max_fix_age_s` is 10 s: saving a policy without
changing it lengthens the position hold from 2 s to 10 s. The levers are neutral for the
whole hold.

`GPSDegradationMonitor` still exists and still only changes the `navigation_mode` status
label. The mission gate does not depend on it.

## What a mission and AI mode do

- **Start and resume** are refused at once with HTTP 409, `reason: heading_unavailable` or
  `position_unavailable`. The detail carries the estimator's reason and what to do.
- **While driving**, a missing heading or position means neutral levers on that tick.
  When the lost time reaches the grace the mission safe-stops and pauses with the same
  reason. It never resumes by itself: resume is the operator's act, and it is refused
  while the fix is still missing.
- **AI mode** uses the same gate. It is refused without a fix. A loss holds neutral; a
  loss that reaches the grace ends AI mode. A direct `apply_ai_prediction` without a fix
  is not applied. Stops are never gated.

## What the operator sees and does

Every position block (`GET /api/v2/dashboard/telemetry` `position`, the WebSocket telemetry
snapshot and `telemetry.navigation`) carries `rtk_status`, `fix_state`, `satellites`,
`hdop`, `accuracy`, `age_s`, `stale`, and `heading`, `heading_source`,
`heading_uncertainty_deg`, `heading_age_s`, `heading_reason`. A lost or stale fix is not
refilled from the last good one.

| the operator sees | do this |
|---|---|
| `No heading: ... Drive the mower forward a few metres in a straight line by hand` | Drive straight forward by hand: about 0.5 m on RTK fixed, 2.5 m or more on float. Without an IMU, start the mission within 10 s of stopping. |
| `drive straight ahead N m more` | Keep going straight. |
| `the IMU's turn direction is not confirmed yet` | Drive straight, turn at least 30°, drive straight again. Or set `heading_yaw_sign` once it has been checked. |
| `GPS is not RTK` | Wait for RTK fixed or float; check the NTRIP corrections. |
| `GPS accuracy ... would need N m of straight travel` | The fix is too poor for a course. Wait for a better one. |
| `the mower turned since its heading was last measured` | Drive straight forward again. |
| `the IMU went silent` / `yaw jumped` / `reference changed` | The offset was dropped. Drive straight forward again. |
| mission paused, `heading_unavailable` / `position_unavailable` | Fix the cause above, then press resume. |

## The sensor feed

`NavigationService.start_sensor_feed` reads GPS and IMU at `nav_feed_hz` and feeds
`update_navigation_state`. The WebSocket hub starts it with its telemetry loop and stops it
with that loop. A telemetry client that sets the telemetry cadence to 1 Hz no longer slows
navigation to its 1.0 s heading limit. The telemetry loop still feeds navigation too (it
carries the obstacle sensors); a sample seen twice is ignored.

## Not done, not verified

- Nothing has been driven. Sign conventions, the hold time, the pivot rate bound and the
  drift figure are assumptions.
- The steering sign in `go_to_waypoint` was corrected in this work (a target clockwise of
  the heading now speeds up the left lever). The closed-loop simulation converges with
  it; the mower has not confirmed it.
- RMC course and speed are not used because the feed does not expose them.
