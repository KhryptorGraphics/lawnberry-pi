# Navigation fixes (review 5): progress

Worktree `lawnberry-pi-align`, branch `feat/project-alignment`, on top of abe7bee. SIM only;
nothing here has been driven. One line per item.

Status words: **done** (code + passing test that failed first) / **in progress** / **not started**.
"Failed first": the proving test was run against the code without the fix (a detached
worktree at abe7bee, the new test copied in, imports of new names guarded) and failed there.

| item | status | where | proving test |
|---|---|---|---|
| 1 coverage mission latches itself (turn + inset) | **done** | `navigation_mission.py` pivot on the spot above `pivot_enter_deg` (pause first when the heading would not survive a pivot), approach slowdown, arrival radius 0.2 m; `nav/fence_limits.py` `coverage_inset_m` (margin at coverage speed + turn overshoot: 1.1 m); `coverage_planner.plan_zones` | `test_coverage_mission.py::test_a_coverage_mission_of_a_plain_lawn_finishes_without_latching_itself[5-4-0.0/5-4-1.5/8-6-1.5]` (failed first: latched `geofence`; `[5-4-1.0]` passed at abe7bee too) |
| 2 AI loop keeps the last lever command | **done** | `navigation_ai.py` `_ai_no_fresh_prediction`, loop tick; `ai_no_prediction_stop_s` 2.0; `ai_stop_reason` in the nav status | `test_nav_review5.py::test_the_ai_loop_never_keeps_the_last_lever_command[low/raise/no_frame]` (failed first) |
| 3 GGA quality 0 keeps `RTK_FIXED` for 2 s | **done** | `navigation_service.py` `update_navigation_state` (fix type from every fresh sample; no coordinates = no position at once), `navigation_fix.py` reason text | `test_nav_review5.py::test_a_no_fix_gga_stops_the_mission_within_one_tick`, `::test_a_start_one_second_after_no_fix_is_refused` (failed first) |
| 4 fence margin: exclusions, stopping distance | **done** | `nav/fence_limits.py` (`geofence_reaction_s`, `margin_at`), `geofence_validator.Containment.breach` (speed-dependent margin, exclusions grown by it), `transit_blocker`, `navigation_mission._commanded_ground_speed` / `_leg_speed` | `test_fence_margin.py` (8 of 14 failed first, incl. `::test_a_wrong_heading_is_stopped_inside_the_boundary_despite_lever_lag[1.5-50/1.5-60]`, `::test_a_mission_whose_leg_skirts_a_bed_inside_the_margin_is_refused`); `test_nav_safety_gates.py::test_containment_is_the_boundary_less_the_margin_and_exclusions_plus_it` updated |
| 5 heading uncertainty while parked | **done** | `heading_estimator.py`: `imu_drift_deg_per_min` 6.0, one expiry `offset_max_age_s` 60 s standing or driving; shipped `config/limits.yaml` aligned (`heading_imu_drift_deg_per_min: 6.0`, `heading_offset_max_age_s: 60.0`, `heading_offset_max_age_moving_s` removed) | `test_nav_review5.py` parked cases (failed first); `test_shipped_limits.py` (3 tests load the shipped file; all failed first: 1.0 != 6.0, stray `heading_offset_max_age_moving_s`, `hold_blade_off_s` 3.0 != 6.0) |
| 6 coverage transits round exclusions / plain refusals | **done** | `nav/coverage_route.py` `TransitRouter` (shortest path inside the mowable region), `coverage_planner.plan_zones` (blade off on transits, `CoverageError` naming the zones), `zone_coverage.waypoints_from_map_config`; refusal surfaces through `AutonomyService.start` as `status: rejected` | `test_coverage_mission.py::test_a_lawn_with_a_flower_bed_is_planned_round_it_and_mowed`, `::test_a_small_lawn_with_a_bed_is_mowed_round_the_bed_with_lever_lag`, `::test_two_lawns_that_do_not_touch_are_refused_plainly`, `::test_a_lawn_too_narrow_for_the_inset_is_refused_plainly`, `::test_a_transit_router_goes_round_a_hole_and_says_when_there_is_no_way`, `::test_containment_and_planner_agree_on_the_bed_margin` (all failed first); `::test_an_l_shaped_lawn_is_one_mission_that_never_crosses_the_notch` (regression guard, passed at abe7bee) |
| 7 fix blip cycles the PTO | **done** | `navigation_service.py` `hold_blade_off_s` 6.0, `blade_reengage_delay_s` 1.0; `navigation_mission.py` `_blade_now` (mission and AI loop); shipped `config/limits.yaml` aligned (it set 3.0) | `test_nav_review5.py::test_a_fix_blip_does_not_cycle_the_pto`, `::test_after_a_long_hold_the_blade_waits_for_a_second_of_motion` (failed first); `test_shipped_limits.py::test_the_shipped_limits_keep_the_blade_fence_and_ai_fixes` (failed first) |
| 8 `return_to_base` during a mission | **done** | `autonomy_service.py` `return_to_base` raises HTTP 409 while `MissionService.driver()` is not None | `test_nav_review5.py::test_return_to_base_is_refused_while_a_mission_drives` (failed first) |
| 9 MissionPlannerView unknown accuracy as "0 m" | **done** | `MissionPlannerView.vue` `metres()` (null/''/text are unknown, never `Number(null)` = 0), toolbar readout "GPS accuracy: unknown / N.NN m", no accuracy circle for unknown | `frontend/tests/unit/MissionPlannerView.spec.ts` "GPS accuracy" (5 cases, failed first) |
| 10 teach review margin warning; TeachView under 800 lines | **done** | `nav/path_clearance.py` `closest_approach`; `teach_review.py` non-blocking `near_boundary` / `near_exclusion` for a path inside `path_start_margin_m()` (the start check's margin at the taught path's speed: 0.9 m); `TeachView.vue` 752 lines (was 808): recordings list moved to `components/teach/TeachRecordingList.vue` | `test_teach_geometry.py::test_a_path_inside_the_start_margin_is_saved_with_a_warning`, `::test_the_start_margin_is_the_one_the_mission_start_check_uses` (failed first); `teach.spec.ts` unchanged and passing |
| 09 found-not-fixed: debug position `accuracy_m or 5.0` | **done** | `api/navigation.py` keeps the injected accuracy (None stays None, 0.0 stays 0.0) | `test_unknown_accuracy.py::test_the_debug_position_reports_the_accuracy_it_was_given[None/0.0]` (failed first) |
| 09 found-not-fixed: SIM non-RTK 3.0 m labelled `unknown` | **done** | `gps_driver.py` SIM branch: non-RTK accuracy None, RTK fixed 0.03 m (the NMEA feed's `assumed_rtk`) | `test_unknown_accuracy.py::test_a_sim_fix_without_rtk_has_an_unknown_accuracy`, `::test_a_sim_rtk_fix_reports_the_same_assumption_as_the_nmea_feed` (failed first) |
| 09 found-not-fixed: `return_home` skips the fix gate | **done** | `navigation_service.return_home` raises `MissionRefused` on `fix_blocker()`; `AutonomyService.return_to_base` answers `status: rejected` with the reason | `test_nav_review5.py::test_return_to_base_is_refused_without_the_fix_a_mission_needs[single/float/nofix]` (failed first), `::test_return_to_base_is_accepted_with_rtk_fixed_and_a_heading` |
| 09 found-not-fixed: `websocket_hub.py` 1191 lines | **done** | split by responsibility: `websocket_hub.py` (connections, subscriptions, loops; 386), `websocket_telemetry.py` (snapshot + trust helpers; 481), `websocket_topics.py` (per-topic broadcasts; 375). Public names re-exported from `websocket_hub` | existing hub tests unchanged (listed below) |
| re-run every `temp/review5` script | **done** | `temp/review5/before/` (abe7bee) and `after/`; summary below | |
| affected backend tests, ruff, frontend | **done** | see Checks | |

## Probe scripts, before (abe7bee) and after

| script | before | after |
|---|---|---|
| r1_gate | nofix: levers neutral 1.90 s after the drop, 0.86 m driven | 0.10 s, 0.00 m (float/single unchanged: 0.10 s) |
| r1b_flap | single 0.2 s blip: 1 blade-off event | 0 (2 s blips: a continuous hold, blade dropped once, as designed) |
| r1c_timeline | blade dropped at +3.1 s, re-engaged the tick the levers moved | blade on through the blip |
| r1d_ai_noframe | low confidence 15 s: levers 0.6/0.6, blade on, 7.3 m | levers 0/0, blade off, 0.1 m, AI mode ended |
| r1e_return_home | "returning", mission ended `completed` at 19.6 m | HTTP 409 "mission ... is driving - stop it first" (the script exits on the exception) |
| r1f_nmea_nofix | (a) 1.90 s / 0.86 m; (b) start accepted on NO_FIX | (a) 0.10 s / 0.00 m; (b) refused "position is unknown (the GPS reports NO_FIX)" |
| r2_fence | 2.01 m and 2.4 m off a bed: no breach; bed lawn: leg crosses the bed; two lawns: leg leaves the boundary | exclusion margin enforced; bed lawn planned round the bed; two lawns: `CoverageError` "Zone 'b1' cannot be reached from zone 'b0' ... Mow it as a separate job" (script exits on it) |
| r2b_breach | tau 1.5-2.0: stopped 0.12-0.86 m OUTSIDE the boundary | stopped inside (n 6.8-9.9 with the boundary at 10) |
| r3b_coverage_drive | 16x12 and 30x20 latch at tau 1.5; worst excursion +0.10 m past the margin line | none latch; worst -0.57 m (30x20 runs out of the script's 2600 s, still running) |
| r4_counter | sound (9 cases) | unchanged |
| r4b_drift | 6 deg/min parked 240 s: 24.4 deg off, 4.1 reported | heading withdrawn after 60 s (`src=none`) |
| r4c_parked_start | 6 deg/min, 240 s: started, 0.69 m off line | refused `heading_unavailable` ("the IMU offset has gone 242 s without a GPS course") (script exits on it) |
| r4d_failed_stop | E-stop latched, heading withdrawn | unchanged |

## Checks

- `SIM_MODE=1 pytest` on every test file under `tests/` importing a touched module (99 files:
  nav, navigation services, autonomy, API navigation, GPS driver, limits readers, websocket
  hub, teach review/library/store, and every file importing `backend.src.main`): see the
  final report for the count.
- `ruff check` / `ruff format --check` on every touched Python file: clean.
- `frontend`: `npm run type-check` exit 0; `npx vitest run tests/unit/MissionPlannerView.spec.ts tests/unit/teach.spec.ts`: 27 passed.

## Decided differently from the brief

- Item 10's margin is the one the start check really applies to a taught path's legs
  (0.5 m + 1.0 s at 0.4 m/s = 0.9 m), not the bare 0.5 m: a path 0.6 m from the edge
  would pass a 0.5 m warning and still be refused at every start.
- Item 6: two lawns that do not touch are refused plainly (one job each), not driven
  across the gap: a transit outside the boundary is never driven.
- `test_nav_closed_loop.py::test_without_an_imu_a_mission_that_has_to_turn_pauses_and_does_not_guess`
  now expects the pause BEFORE the pivot (reason names the turn on the spot and the IMU);
  it used to begin an arc and pause once the course was lost.

## Found, not fixed

- `api/routers/coverage.py` (not in this task's files) plans the preview per zone with
  `plan_coverage`, which returns an empty path on a `CoverageError`: a zone split by a bed
  previews as an empty plan without the reason the mission start gives.
- The ESLint `vue/max-attributes-per-line` errors in `TeachView.vue` predate this work;
  the extracted `TeachRecordingList.vue` keeps the view's style. `npm run lint --fix`
  would reflow both.
- How far the deck reaches past the GPS antenna is not modelled by any fence check.

## Log

- 2026-11-23: read the docs, `harness.py`, the nav services. Baseline of all 13 scripts
  captured before any edit (r3b: 16x12 and 30x20 latch at tau 1.5; r1d 7.3 m; r1f 0.86 m).
- Items 3, 5, 2, 7, 8: 11 tests written first (all failed), then fixed.
- Items 1, 4, 6 code (fence limits, pivot turns, transit routing) written in the same session
  without tracker rows; audited 2026-12-04 and kept: their tests pass on it and fail on abe7bee.
- 2026-12-04: shipped limits aligned (item 5, and `hold_blade_off_s` which also undid item 7),
  item 9, item 10, the four 09 leftovers; every probe re-run before/after.
