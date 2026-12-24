# Heading and fix rules

**Status: simulation only. None of this has been driven on the mower.** Every threshold
below is a reasoned starting value, not a measurement. Expect to retune them on the first
supervised drives, and change `config/limits.yaml` and this page together.

Code: `backend/src/nav/heading_estimator.py` (pure, no I/O), `backend/src/nav/fix_limits.py`,
`backend/src/services/navigation_fix.py` (the gate), `backend/src/services/navigation_feed.py`
(the sensor feed). Tests: `tests/unit/test_heading_estimator.py`, `test_nav_heading_feed.py`,
`test_nav_closed_loop.py`, `test_fix_loss.py`, `test_nav_sim_scenarios.py` (review 4's
closed-loop plant: noise, lever lag, IMU latency, drift, non-RTK fixes, the fence in the
mission and the AI loop, a mower stuck on RTK float, a taught path started by the planning
route), `test_nav_safety_gates.py`.

## Why this exists

The IMU on this mower (the Sense HAT on the Libre Alta, `docs/imu-on-the-alta.md`) gives
only `yaw_relative`, counted from where its filter last started, not a compass heading.
Steering by it would steer by an arbitrary angle. Navigation therefore takes its heading
**only** from the heading estimator, which answers either a north-referenced heading or a
plain reason why there is none. There is no automatic calibration drive: the mower never
moves to find its heading.

## How a heading is obtained

Sources, best first. The `heading_source` field names the one in use.

| source | what it is | when it is valid |
|---|---|---|
| `imu_absolute` | `ImuReading.yaw`, which the driver sets only for a verified north-referenced yaw. No IMU transport sets it today; simulation and tests do. | while samples are younger than `heading_max_age_s` |
| `imu_fused` | `yaw_relative` plus an offset learned from GPS course | once the offset is learned; through pivots and standstill; until the offset expires or is dropped |
| `gps_course` | direction of travel of the RTK fix track | while driving straight, and for `heading_course_hold_s` after stopping if no turn was commanded |
| `none` | no heading; `heading_reason` says why and what to do | |

### GPS course

Course comes from **successive RTK positions**, not from the receiver. `GpsReading` has
`heading` and `speed` fields; the NMEA feed fills `speed` (from RMC) but not `heading`
(only the gpsd fallback does), and the estimator uses neither: it derives course and
speed from the fix track.

A track yields a course only when all of these hold:

1. **Fix quality is RTK fixed.** DGPS, single and unknown are rejected outright: their
   metre-level noise would need tens of metres of baseline. **RTK float is refused by
   default** (`heading_course_allow_float: false`). Float error is not white noise: it
   wanders by decimetres over tens of seconds, which a chord cannot tell from motion.
   Review 4 (`sim4_estimator.py`) measured 17–42% of float runs more than 10° off while
   the estimator reported about 5°, and a stuck mower with 1 m of float wander produced a
   "valid" course up to 179° off. When allowed, float is never trusted below 0.5 m.
2. **The levers command straight FORWARD motion.** The commanded lever state is read
   from the tractor service on every tick, whoever commanded it. `pivot`, `arc`,
   `stopped`, `reverse` and `unknown` (state unreadable) never produce a course. Any
   change of lever state restarts the track. Reverse can be allowed
   (`heading_course_allow_reverse`); the estimator then adds 180°, taking the direction
   from the commanded levers, never from the track.
3. **The baseline is long enough for the fix quality**: `accuracy / tan(max_error)`,
   never under the minimum, refused above the maximum.
4. **The mower is moving as commanded.** The chord must cover at least
   `heading_course_min_progress_ratio` of the distance the levers asked for over the same
   time (lever × `max_speed`, 0.8 m/s, uncalibrated). A stuck or stalled mower whose fix
   creeps is refused with "not moving as commanded".
5. **The mower is moving fast enough** and the track **is straight**.

#### A turn between two looks

The lever state is only sampled (at the feed rate and after each navigation command).
Three pivot taps between two samples (0.44 s in all) left a 40° error marked valid
(`sim7_tap.py`). The tractor service therefore counts every lever command it accepts
(`lever_command_seq`) and stamps each pivot, arc and forward/reverse flip
(`non_straight_seq`, `last_non_straight_command_at`, monotonic), at acceptance and before
the servo writes. Navigation compares the counter at every look; a change ends a held
course and restarts the track, whatever the levers read now. The counter is compared, not
the timestamp, so a test clock and the real clock cannot disagree. The fields are on the
service object, not in `TractorState`. The tractor classifies with the default lever
thresholds; change `heading_straight_ratio` and it will differ slightly from navigation's.

Every accepted lever command is counted, including ONE lever set to neutral while the other
still drives (a pivot about the stopped wheel). That command does not pass through
`set_levers`, and was not counted at first: both levers forward, right to neutral, right
forward again was an unseen turn. A turn reported this way also restarts
`heading_course_settle_s`, like a sampled one, so the new track does not begin while the
machine is still finishing the turn.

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
the reference string changes, or the yaw jumps faster than a mower can turn. The reference
names each restart of the Sense HAT's yaw (from the Alta, `alta_<boot id>_<epoch>`): after a
short stall its yaw comes back from a new zero well within `heading_imu_gap_s`, and as a jump
no faster than a turn, so neither of the other two checks would see it. It ages (the
reported uncertainty grows with the assumed gyro drift, `heading_imu_drift_deg_per_min`,
6°/min) and expires after `heading_offset_max_age_s` (60 s) without a course refresh,
standing or driving alike. Review 4 (`sim6_drift.py`) ran 1–6°/min of gyro drift: at 300 s
that is 5–30° of heading error and 5–32 m of cross-track; at 60 s it is 1–6°. Review 5
(`r4b_drift.py`, `r4c_parked_start.py`) found that the gyro drifts while parked too: with
the old 1°/min assumption and a separate driving-time expiry, an IMU parked four minutes
at 6°/min was 24° off while 4.1° was reported, and a mission started on it. A mower parked
for more than a minute therefore needs a short straight run by hand before a mission
starts; a mission that drives straight on RTK fixed refreshes the offset about every
second and never reaches the expiry.

Every fix of one straight run re-measures the same chord from the same first point, so
those samples are not independent. The offset's uncertainty is never reported better than
its best single chord, nor than the spread of the samples (it used to shrink with their
number). For the same reason the offset takes at most one sample a second:
`heading_offset_min_samples` (3) used to be met by three successive fixes, 0.4 s of one
chord; it now takes about 2 s more of the same straight run after the first course. While
the offset is being learned the heading is the GPS course itself.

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
| `heading_course_allow_float` | false | RTK float gives no course: see above. |
| `heading_float_accuracy_floor_m` | 0.5 | Only when float is allowed. Gives a baseline of at least 5.7 m. Was 0.20, which the float error measured in review 4 did not support. |
| `heading_course_allow_reverse` | false | Only forward motion yields a course. |
| `heading_course_min_progress_ratio` | 0.5 | The chord must be at least half the distance the levers commanded. Lower it if the real mower is much slower than lever × 0.8 m/s. |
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
| `heading_imu_drift_deg_per_min` | 6.0 | Assumed gyro drift; widens the reported uncertainty with offset age. The pessimistic end of the measured 1–6°/min: at 1, a parked IMU drifting 6 was reported four times better than it was. |
| `heading_yaw_sign` | 0 | 0 = learn the IMU's turn direction from GPS. |
| `heading_pair_max_dt_s` | 0.7 | A course and an IMU sample further apart are not paired. Several periods of the 5 Hz feed. |
| `heading_sign_min_turn_deg` / `max` | 30 / 150 | A smaller turn is within noise; near 180° the direction is ambiguous. |
| `heading_offset_min_samples` | 3 | One pair is not an offset. |
| `heading_offset_window_s` | 60.0 | Samples older than this leave the mean. |
| `heading_offset_max_age_s` | 60.0 | Without a course refresh the offset expires, standing or driving. 1–6°/min of drift is 1–6° here (5–30° at the old 300 s). The old `heading_offset_max_age_moving_s` is gone: standing time counts the same. |
| `heading_offset_disagree_deg` | 20.0 | A course this far from the fused heading is an outlier. |
| `heading_offset_reject_limit` | 3 | This many outliers in a row drop the offset. |

### The fix gate

| key | value | meaning |
|---|---|---|
| `heading_max_age_s` | 1.0 | A heading whose newest sample is older than this is missing. The age is the sample's own (the IMU sample for the IMU sources), not the time of the tick that read it: stamping the tick let a sample live about 2 s. |
| `heading_max_uncertainty_deg` | 8.0 | A heading more uncertain (1-sigma) than this is missing: levers neutral, pause after the heading grace. 8° is 14 cm of cross-track per metre; a course is accepted at 5°. |
| `position_max_age_s` | 2.0 | Likewise a GPS fix. |
| `autonomy_min_fix` | `rtk_fixed` | The fix type a mission and AI mode need. `rtk_float` is the only relaxation. Anything else (DGPS, single, none, unknown) is a missing position whatever accuracy it reports. |
| `rtk_max_correction_age_s` | 30.0 | An RTK fix whose corrections are older than this is a missing position. An RTK fix (fixed, or float where allowed) that reports no correction age is missing too: "correction age unknown" (R12). |
| `position_max_accuracy_m` | 2.0 | A fix reporting worse accuracy is missing. Overridden by a saved GPS policy. Capped at 2.0 m in code for both. |
| `geofence_margin_m` | 0.5 | What the outline of a mower that stands still keeps from the saved boundary and from every exclusion zone. The machine's size comes on top (`mower_*_m`, `antenna_ahead_m`, `antenna_right_m`, [`coverage-and-fence.md`](coverage-and-fence.md)). |
| `geofence_heading_error_deg` | 5.0 | With the antenna measured the fence is checked with the machine's outline at its heading, and holds for a heading this wrong. A heading less certain than this is then missing, and so is a compass more than twice this off the direction of travel. |
| `geofence_position_error_m` | 0.05 | Likewise for the position. |
| `geofence_reaction_s` | 1.0 | ASSUMED time from the stop command to standstill. The margin in force is the machine's reach plus `geofence_margin_m` plus the distance covered in this time at the commanded ground speed. |
| `hold_blade_off_s` | 6.0 | A neutral hold this long also disengages the blade. Longer than the shortest hold there is (`fix_holdoff_s`, 3 s, after any blip). |
| `blade_reengage_delay_s` | 1.0 | A blade that is off comes back only after this much accepted lever motion. |
| `ai_no_prediction_stop_s` | 2.0 | AI loop: ticks without a fresh prediction command neutral; a run of them this long ends AI mode. |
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

The policy can only tighten the gate. It never admits a fix that is not RTK
(`autonomy_min_fix`), and `max_accuracy_m` cannot exceed 2.0 m: a save above it is
rejected (422), a file saved before the cap is read as 2.0 m, and `fix_limits()` caps
whatever either source says. The old upper bound of 50 m switched the gate off on a
machine with blades. The policy's description text says both.

An unsaved default policy and a disabled policy do not count. The policy never changes
`position_max_age_s`, `heading_max_age_s`, `fix_holdoff_s` or the heading grace. The file
is read at most once a second. `get_navigation_status()` reports the limits in force and
their source (`fix_limits.source`: `policy` or `config`).

Note that the policy's own default for `max_fix_age_s` is 10 s: saving a policy without
changing it lengthens the position hold from 2 s to 10 s (up to 120 s). The levers are
neutral for the whole hold, and after `hold_blade_off_s` (6 s) the blade is disengaged
too. Every loss, however short, holds the levers for at least `fix_holdoff_s` (3 s): with
the old 3 s blade limit a 0.2 s blip dropped the blade at +3.1 s and engaged it again in
the tick the levers moved (review 5, `r1c_timeline.py`). Six seconds keeps the PTO clutch
on through a blip. Nothing re-engages the blade during the hold; once driving again the
waypoint rule does, after `blade_reengage_delay_s` (1 s) of accepted lever motion, never
in the tick the mower moves off.

A GGA with quality 0 (no coordinates) is the receiver saying it has no position. The fix
type is taken from every fresh sample, so such a sample makes the position missing at
once: it used to leave the last RTK-fixed position standing for its 2 s age limit, and a
mission drove 1.9 s (0.86 m) on it (review 5, `r1f_nmea_nofix.py`).

### Reported accuracy

HDOP is a unitless multiplier, not metres. The NMEA feed used to report `max(0.2, hdop)`
as the accuracy of a non-RTK fix, which made a single-point fix look like 0.6–0.9 m.
`GpsReading.accuracy` is now `None` unless there is a real estimate, and
`accuracy_source` says what the figure is: `gst` (the receiver's own GST sentence),
`assumed_rtk` (0.03 m fixed / 0.20 m float: typical values, not measurements) or
`unknown`. Position payloads carry `accuracy_source`; an unknown accuracy is `null`,
never 0, and the WebSocket hub no longer tops it (or `rtk_status`) up from the last fix.
The simulated sources follow the same rule: the SIM GPS driver reports RTK fixed at the
feed's assumed 0.03 m (`assumed_rtk`) and a non-RTK fix as `null` (`unknown`), and the
SIM debug position (`POST /api/v2/debug/gps/inject`) reports an injection without an
accuracy as `null`, not 5 m. The mission planner shows an unknown accuracy as "unknown",
never "0 m", and draws no accuracy circle for it.

`GPSDegradationMonitor` still exists and still only changes the `navigation_mode` status
label. The mission gate does not depend on it.

## The fence, every tick

`mission_path_blocker` checks the planned legs at a start and a resume. While driving,
both the mission loop and the AI loop check the current RTK position on every tick
(`nav/geofence_validator.Containment`): it must be inside the saved boundary and at least
the margin in force from its edge, and at least the same margin outside every exclusion
zone (review 5, `r2_fence.py`: a position 0.01 m outside a flower bed used to pass). A
breach latches the shared E-stop through the normal path
(`trigger_emergency_stop("geofence: ...")`): levers neutral, blade off, throttle idle,
mission paused with reason `geofence`. It is not a soft pause; the operator clears the
latch and moves the mower back inside before a resume is accepted.

- **The margin in force**, while the antenna's place on the mower is not measured, is how far the
  machine can reach past its antenna, plus `geofence_margin_m` (0.5 m), plus the distance covered
  in `geofence_reaction_s` (1.0 s, ASSUMED) at the ground speed the levers command: 3.2 m
  standing or pivoting, 3.6 m at the coverage speed of 0.4 m/s and 4.0 m at the full 0.8 m/s.
  With a fixed 0.5 m and 1–1.5 s of lever lag the stopped antenna ended up to 0.55 m past the
  line (review 5, `r2b_breach.py`). One helper (`nav/fence_limits.FenceLimits`) gives every check
  the same figure.
- **With the antenna measured** the position is that of the point the mower turns about, carried on
  between two fixes with the learned speed (`nav/pose_tracker.py`), and the check is made with the
  machine's outline at its heading until it would have stopped, or with the whole circle it sweeps
  while it turns on the spot (`nav/outline_fence.py`). The outline keeps `geofence_margin_m`.
  [`coverage-and-fence.md`](coverage-and-fence.md) has the figures and how to measure.
- The start and resume checks use the margin at each leg's own speed, so an accepted
  mission is not one the loop will latch on. A leg, a waypoint or a parked mower within it
  is refused (409 `geofence`), the detail naming the boundary or the exclusion zone.
- Not measured, the margin holds for every heading (a circle round the antenna). Measured, it
  holds for a heading up to `geofence_heading_error_deg` wrong. A compass that is off is seen on
  every straight stretch, where the direction of travel corrects it; one that breaks beside the
  fence stops the machine inside the line, with less than the 0.5 m left (simulated for 40 and 180
  degrees, `tests/unit/test_edge_laps.py`).
- The fence is read once per run. A map edited while the mower drives applies from the
  next start or resume.
- No saved boundary: a mission is refused at start, and AI mode is refused too.
  `go_to_waypoint`, `execute_mission` and `_ai_inference_loop` called directly, past
  those two entry points and without a map, run unfenced (an error is logged); only older
  unit tests do that.
- The fence sees only the **reported** position. A wrong heading drives the mower to the
  margin and stops it there. A position error that stays inside the fence is invisible to
  it: that case is caught by requiring RTK, not by the fence.

## Coverage missions from the map

`nav/coverage_planner.plan_zones` (used by `zone_coverage.mission_plan` and
the coverage preview) plans one path over the selected boundaries and mowing zones. Review 5
(`r3b_coverage_drive.py`) found plain rectangles latching the E-stop by themselves: the
row-end turns were arcs that swung the antenna 0.5 m past the pass line onto the margin,
and with lever lag the mower overran its waypoints.

- **Where it may turn.** Not measured, passes stay `FenceLimits.coverage_inset_m` inside the
  boundary and off every exclusion zone: the margin at coverage speed, plus the worst turn
  overshoot simulated for the turn in use (0.2 m with pivots, 0.7 m with arcs), plus room for the
  antenna's own swing in a turn. With the antenna measured rows end 0.2 m inside the circle of a
  turn, and laps along the edges cut the rest (`nav/lap_plan.py`).
- **Rows** lie along every straight edge that runs with them and evenly between, at most
  `MowerOutline.pass_spacing_m` apart. A plan longer than a mission holds is refused.
- **Steering.** With the antenna measured the mower follows the line between its waypoints and
  drives through every bend of less than `pivot_enter_deg` (`nav/path_follower.py`). Not measured,
  it heads for the next waypoint.
- **Turns.** `coverage_turn: pivot` (default): a heading change above `pivot_enter_deg`
  (25°) is made on the spot, the levers counter-rotating at most `pivot_lever` (0.3),
  until the error is under `pivot_exit_deg` (6°). No ground speed, so no room towards the
  fence is needed. A pivot needs an IMU heading (`imu_fused` / `imu_absolute`): a GPS
  course ends with the pivot, so on a GPS-only heading the mission stops and pauses
  `heading_unavailable` before the turn, saying so. Every leg slows towards its waypoint
  (at most distance / `approach_slowdown_s`, never under `approach_min_speed_mps`), and a
  waypoint counts as reached within 0.2 m with pivots (0.5 m with arcs).
- **Joins.** Passes are mowed in serpentine order. A join that would leave the mowable
  region (the boundary less the inset, less every exclusion zone grown by it) is routed
  inside it round the obstacle (`nav/coverage_route.TransitRouter`, a shortest path whose
  corners keep the arrival radius clear), with the blade off. So is the way to the first
  pass and every join longer than two pass spacings. A flower bed, an L-shaped lawn and
  two lawns joined by grass are one mission.
- **What is left out.** A part the mower cannot get to without leaving that region (two lawns that
  do not touch, a lawn split by a bed) is left out and named, in the preview and in the answer to
  the start, with the share of the mowable area the plan does mow. A plan that mows nothing is
  refused.
- Closed-loop simulations on `tests/unit/nav_rig5.py` (lever lag 0–1.5 s) complete these
  plans without a latch, and every corner of the machine stays more than `geofence_margin_m`
  inside the boundary and off a bed (`tests/unit/test_coverage_mission.py`,
  `tests/unit/test_mower_outline_fence.py`, `tests/unit/test_edge_laps.py`). They are simulations.

## What a mission and AI mode do

- **Start and resume** are refused at once with HTTP 409, `reason: heading_unavailable` or
  `position_unavailable`. The detail carries the estimator's reason and what to do.
- **While driving**, a missing heading or position means neutral levers on that tick.
  When the lost time reaches the grace the mission safe-stops and pauses with the same
  reason. It never resumes by itself: resume is the operator's act, and it is refused
  while the fix is still missing.
- **What else ends a run.** A mission, a taught path, the return to base, the AI loop and the
  Thor's plan ask the same guard before they start and on every tick
  (`backend/src/services/navigation_guards.py`). The engine is not running, or no charging
  voltage was read for 2 s; the battery is at or below 11.5 V for 10 s; another safety
  interlock is active (the air at the BME280 at 80 °C for 10 s, over again at 75 °C); the
  tractor refuses the drive command; the mower does not move or turn although it was told to
  for 4 s, up to 12 s when it creeps (`backend/src/nav/motion_watch.py`). Then: blade
  off, levers neutral, throttle idle, the engine left alone, and the reason for the operator,
  who alone starts it again. An obstacle hold and a short loss of the fix are waits, not ends;
  only the Thor's plan ends on any loss of the fix.
- **A taught path** (a planning job that carries `waypoints`, saved by Teach) is started by
  the planning job's start route as an ordinary mission: `AutonomyService.start(waypoints=...)`
  -> `MissionService.start_mission`. Every rule on this page applies to it unchanged, at the
  start and on every tick. A job whose waypoints are empty or malformed is refused; it is
  never mowed as zones instead.
- **AI mode** uses the same gate. It is refused without a fix. A loss holds neutral; a
  loss that reaches the grace ends AI mode. A direct `apply_ai_prediction` without a fix
  is not applied. Stops are never gated. A tick that applies no fresh prediction (no
  camera frame, a failed inference, low confidence) commands neutral: the PCA9685 holds
  its last pulse, and the loop used to leave the last lever command standing (review 5,
  `r1d_ai_noframe.py`: 15 s, 7.3 m, blade on). A run of such ticks lasting
  `ai_no_prediction_stop_s` (2 s) ends AI mode; `ai_stop_reason` in the navigation status
  says why.
- **Return to base** drives to Home (ruling R7). Home is the point saved on the map (Maps page),
  read when the return is asked for; there is no other copy of it. The route
  (`nav/home_route.py`) goes round the exclusion zones inside the saved boundary, at the speed
  and with the inset of a coverage plan; only its first and last leg may come as close to the
  edge as the margin in force at that speed. Each leg runs in the leg loop a mission leg runs
  in (`drive_caller_leg`). The blade is switched off before the first leg and cannot be
  switched on until the return has ended.
  - The start is refused (`status: rejected`, the reason and what to do) while the E-stop is
    latched (`estop`), while a mission, the AI loop or another return drives (409, or
    `another_mission_active`), without authorisation (`not_authorized`), without the engine
    marked running (`engine_not_running`), with the low-battery interlock in force
    (`low_battery`), while a required distance sensor does not read
    (`obstacle_sensor_unavailable`; a mission start is refused the same way, and the ToF
    pair is not fitted yet), without the RTK fix and heading a mission start needs
    (`position_unavailable` / `heading_unavailable`), without a Home on the map
    (`invalid_state`), when Home or the mower is outside the fence or closer to its edge than
    the margin, or when there is no way round (`geofence`), and without the operator's
    attestation (`attestation_required`; one covers the whole return). The weather advice does
    not refuse it: that is about mowing.
  - On the way, every tick has the fix gate (neutral, then the stop after the grace), the
    engine, the boundary fence (a breach latches the E-stop), the obstacle guard and the
    tractor's chokepoint (E-stop, tilt, actuation, the obstacle limiter). A gate that ends it,
    a revoke, an E-stop, Stop or Pause stops it at neutral. It never resumes by itself.
  - `GET /api/v2/navigation/status` answers `mode: return_home` while it drives, and
    `return_home` with the state (`returning`, `arrived`, `stopped`), the reason and the leg.
  - Only a person starts it (the *Return to Home* card on the Mission Planner page,
    `POST /api/v2/navigation/return`). The end of a mission leaves the mower at the last waypoint.
    The low-battery interlock and the weather advice only refuse the next start.

## What the operator sees and does

Every position block (`GET /api/v2/dashboard/telemetry` `position`, the WebSocket telemetry
snapshot and `telemetry.navigation`) carries `rtk_status`, `fix_state`, `satellites`,
`hdop`, `accuracy`, `age_s`, `stale`, and `heading`, `heading_source`,
`heading_uncertainty_deg`, `heading_age_s`, `heading_reason`. A lost or stale fix is not
refilled from the last good one.

| the operator sees | do this |
|---|---|
| `No heading: ... Drive the mower forward a few metres in a straight line by hand` | Drive straight forward by hand on RTK fixed: about 0.5 m after the first second gives a GPS course; keep going about 2 s more and the IMU offset is learned too. Without an IMU, start the mission within 10 s of stopping. |
| `drive straight ahead N m more` | Keep going straight. |
| `the IMU's turn direction is not confirmed yet` | Drive straight, turn at least 30°, drive straight again. Or set `heading_yaw_sign` once it has been checked. |
| `GPS is not RTK` / `GPS is RTK float, not fixed` | Wait for RTK fixed; check the NTRIP corrections. |
| `the GPS fix is ..., not RTK fixed: driving itself needs RTK` | The position gate. Wait for RTK fixed. |
| `not moving as commanded` | The mower is stuck or slipping, or far slower than the levers ask. |
| `heading is too uncertain` / `the IMU offset has gone N s without a GPS course` | Drive straight forward on RTK fixed again. |
| E-stop latched, mission paused `geofence` | The mower reached the boundary margin or an exclusion zone. Find out why (heading, map), move it back inside by hand, clear the E-stop, resume. |
| `GPS accuracy ... would need N m of straight travel` | The fix is too poor for a course. Wait for a better one. |
| `the mower turned since its heading was last measured` | Drive straight forward again. |
| `the IMU went silent` / `yaw jumped` / `reference changed` | The offset was dropped. Drive straight forward again. |
| mission paused, `heading_unavailable` / `position_unavailable` | Fix the cause above, then press resume. |
| mission paused, `the next leg needs a turn on the spot and the heading in use (gps_course) would not survive it` | The mission needs an IMU heading to pivot. Drive straight, turn, drive straight again by hand so the IMU offset is learned, then resume. |
| coverage start rejected, `Zone ... is too narrow to mow` | Draw a larger zone, or measure the antenna (`coverage-and-fence.md`). |
| preview or start says `There is no way for the mower to ...` (that part is left out) | Mow it as a separate job, or redraw the map so the parts connect with room to drive. |
| AI mode ended, `ai_stop_reason: no usable prediction for 2 s ...` | Check the camera and the model; start AI mode again. |
| `not_moving`: `the mower was told to drive but has not moved` | It is stuck, its wheels spin or its drive is released. Free it, then resume. |
| `not_moving`: `the mower refuses to drive: ...` | A gate of the tractor's own. Clear what it names (the Tractor page lists the gates), then resume. |
| `engine_not_running` on the way | Look at the mower. Start the engine with the key if it is off. If it runs, the power monitor or its battery lead does not read. |
| `low_battery` / `interlock` | Find out why the battery is not charged, or let it cool down. The reason carries the measured value. |
| start refused `obstacle_sensor_unavailable`, `the left and right distance sensors do not read` | Fit and wire the ToF pair (`docs/tof-commissioning.md`); none is fitted yet. |

## The sensor feed

`NavigationService.start_sensor_feed` reads GPS and IMU at `nav_feed_hz` and feeds
`update_navigation_state`. The WebSocket hub starts it with its telemetry loop and stops it
with that loop. The cadence a telemetry client sets (5 to 10 Hz since R1) does not set the
navigation rate, so a slow client cannot bring back the 1.0 s heading limit. The telemetry loop still feeds navigation too (it
carries the obstacle sensors); a sample seen twice is ignored.

## Not done, not verified

- Nothing has been driven. Sign conventions, the hold time, the pivot rate bound, the
  drift figure, `geofence_reaction_s`, the turn overshoots and the pivot settings are
  assumptions.
- The steering sign in `go_to_waypoint` was corrected in this work (a target clockwise of
  the heading now speeds up the left lever). The closed-loop simulation converges with
  it; the mower has not confirmed it.
- RMC course and speed are not used: the estimator takes both from the fix track.
- Review 4's simulations (noise, lag, drift, non-RTK fixes, the fence) are ported to
  `tests/unit/test_nav_sim_scenarios.py`. They are simulations: the plant's speed per lever,
  its lag and the drift rates are assumptions.
- An RTK-fixed position that is wrong but still inside the fence is not detected by
  anything here.
- The gpsd fallback's accuracy (`eph`) is passed through unlabelled (`accuracy_source`
  unset, shown as `unknown`); it yields no RTK status, so it cannot drive a mission.
