# Navigation safety fixes (review 4): progress

Worktree `lawnberry-pi-align`, branch `feat/project-alignment`, on top of 309e2bc, all
uncommitted. SIM only; nothing here has been driven. One line per item; update after each.

Status words: **done** (code + passing test, audited) / **in progress** / **not started**.
"was present" = written by the agent that was cut off, audited here and left as it was.

| item | status | where | proving test |
|---|---|---|---|
| 1a RTK-fixed position gate, `autonomy_min_fix`, policy cap 2.0 m | **done** (was present) | `navigation_fix.py:132`, `nav/fix_limits.py:27`, `nav/gps_degradation.py` (limits + load cap), `routers/settings.py` text | `test_nav_sim_scenarios.py::test_a_non_rtk_fix_under_the_accuracy_limit_does_not_start`, `::test_a_fix_that_drops_to_single_point_pauses_instead_of_finishing_off_target`, `test_nav_safety_gates.py::test_a_non_rtk_fix_is_a_missing_position_whatever_accuracy_it_claims`, `test_gps_policy.py::test_the_accuracy_limit_cannot_be_saved_above_two_metres`, `::test_a_policy_saved_before_the_cap_loads_capped` |
| 1b NMEA accuracy None + `accuracy_source` | **done** (was present; consumers grepped, all cope with None) | `nmea_feed.py:162-167`, `models/sensor_data.py`, `websocket_hub.py` | `test_nmea_feed.py::test_a_non_rtk_fix_without_gst_has_no_accuracy_hdop_is_not_metres`, `::test_the_accuracy_says_where_it_came_from`, `test_nav_position_telemetry.py::test_a_fix_that_drops_from_rtk_shows_an_unknown_accuracy_not_the_last_one` |
| 1c per-tick containment, E-stop latch | **done** (was present; AI-loop latch test added, mutation-checked) | `navigation_mission.py:48`, `navigation_ai.py:204`, `nav/geofence_validator.py` `Containment` | `test_nav_sim_scenarios.py::test_a_position_that_jumps_outside_the_fence_latches_at_once`, `::test_a_wrong_heading_ends_in_a_latched_stop_inside_the_boundary`, `::test_driving_into_an_exclusion_zone_latches`, `::test_the_ai_loop_latches_at_the_fence_margin` (new) |
| 1d heading uncertainty limit 8 deg, moving offset expiry 60 s | **done** (was present) | `navigation_fix.py:198`, `heading_estimator.py:98` | `test_nav_safety_gates.py::test_a_heading_more_uncertain_than_the_limit_is_a_missing_heading`, `test_nav_sim_scenarios.py::test_a_drifting_imu_without_course_refresh_pauses_after_a_minute` |
| 2 float course refused, progress ratio, offset independence | **done** (was present; added: offset samples at least 1 s apart, `heading_estimator.py:424`) | `heading_estimator.py:78,83,424` | `test_heading_estimator.py::test_rtk_float_gives_no_course_by_default_and_says_so`, `::test_a_stuck_mower_whose_fix_wanders_never_yields_a_course`, `::test_overlapping_chords_do_not_shrink_the_offset_uncertainty`, `::test_three_fixes_of_one_chord_are_not_three_offset_samples` (new, failed first), `test_nav_sim_scenarios.py::test_a_stuck_mower_on_rtk_float_never_gets_a_course` (new, loop level, mutation-checked) |
| 3 heading age = sample time | **done** (was present) | `navigation_fix.py:216` | `test_nav_safety_gates.py::test_the_heading_ages_from_its_sample_not_from_the_tick_that_read_it` |
| 4 blade off after 3 s hold | **done** (was present; AI-loop test added, mutation-checked) | `navigation_mission.py:80` | `test_nav_sim_scenarios.py::test_the_blade_is_dropped_when_a_hold_lasts_and_returns_with_motion` (:502), `::test_the_ai_loop_drops_the_blade_on_a_long_hold_too` (:523, new) |
| 5 history recorder: no file read in `on_event` | **done** (was present) | `history_recorder.py:117` | `test_mission_listeners.py::test_the_recorder_listener_reads_no_file_on_the_event_loop`, `::test_a_listener_that_raises_or_awaits_never_reaches_the_mission`, `::test_a_stop_from_another_thread_is_not_held_up_by_listeners` |
| 6 pivot taps between ticks | **done** (hole found and fixed: one lever to neutral bypassed `set_levers` and was uncounted; a turn event now restarts the settle time) | `tractor_service.py:448`, `heading_estimator.py:261` | `test_nav_sim_scenarios.py::test_pivot_taps_between_two_sensor_ticks_invalidate_the_held_heading`, `test_nav_safety_gates.py::test_one_lever_to_neutral_and_back_is_a_recorded_turn` (new, failed first), `test_heading_estimator.py::test_a_turn_event_while_driving_makes_the_track_settle_again` (new, failed first) |
| 7 tests + docs | **done** | `docs/heading-and-fix-rules.md`, plan 06 section 14 (defaults table with reasons), plan 08 section 8.2 | closed-loop variants: `test_nav_sim_scenarios.py::test_six_targets_arrive_with_the_physics_plant`, `::test_it_arrives_with_gps_noise_lever_lag_and_imu_latency` |
| 8 taught paths start through the gated mission route | **done** | `autonomy_service.py:74`, `routers/planning.py:37,50,126-131`, `routers/maps.py:59`, `teach_store.py:178,211`, `frontend/src/views/TeachView.vue` (notice removed), `frontend/tests/e2e/teach.spec.ts:189` | `test_nav_sim_scenarios.py::test_a_taught_path_starts_through_the_planning_route_and_is_driven` (:561), `::test_every_mission_gate_refuses_a_taught_path_too` (:623, six gates), `::test_a_taught_path_with_a_leg_outside_the_boundary_is_refused` (:640), `::test_a_job_with_unusable_waypoints_is_refused_and_never_mows_its_zones` (:656), `::test_the_public_saves_raise_when_the_file_cannot_be_written` (:669); all failed first |
| full backend suite | **done** (final run, after the last code change): 1884 collected, 1815 passed, 69 skipped, 0 failed, 0 errors, exit 0 (`pytest tests --ignore=tests/hil --ignore=tests/soak`, SIM_MODE=1); evidence JSON restored and clean | | |
| ruff | **done**: `ruff check .` clean; `ruff format --check` clean on all 34 changed Python files (`workshop/isaac_sdg.py`, untouched, is the one file the whole-tree format check flags) | | |
| frontend | **done**: `npm run type-check` exit 0; `npm run test -- --run` 46 files, 565 tests passed. Playwright e2e not run (spec updated only) | | |

## Decided differently from the brief

- GPS policy `max_accuracy_m` above 2.0 is **rejected** on save (422), not silently clamped; capped on load and again in `fix_limits()`.
- Pivot taps: navigation compares the tractor's `non_straight_seq` counter, not `last_non_straight_command_at` (a test clock and `time.monotonic()` cannot be compared). Both are recorded. They are attributes of the service, not fields of `TractorState` (which is serialised to clients).
- A held `gps_course` has `sample_age_s = 0`: `heading_max_age_s` applies to the IMU sources, `heading_course_hold_s` (10 s) and the turn events to a held course.
- Offset expiry: a separate `heading_offset_max_age_moving_s: 60` (driving time); `heading_offset_max_age_s` stays 300 for standstill so a parked mower can still start.

## Carried over from the cut-off agent, not in the brief

- `coverage_planner.EDGE_INSET_M = 1.0` (`coverage_planner.py:130`): coverage passes stay 1 m inside the boundary and off every
  exclusion zone, so a generated mission passes the 0.5 m containment margin. Client-visible: a 1 m strip along the boundary is
  not mowed and a zone narrower than 2 m gets no path. `test_coverage_preview.py` expectation changed to match.
- Offset samples at least 1 s apart (added here): `imu_fused` arrives about 2 s later than before.

## Found, not fixed (outside the file ownership or the brief)

- `frontend/src/views/MissionPlannerView.vue:307,330`: `Number(null)` is 0, so an unknown accuracy can show as 0 m there.
- `backend/src/api/navigation.py:47,54`: the debug position uses `accuracy_m or 5.0`.
- `gps_driver.py` SIM branch: a simulated non-RTK fix reports 3.0 m with `accuracy_source: unknown`.
- Teach review checks a path against the boundary as drawn; the mission start uses the boundary less 0.5 m. A path taught within 0.5 m of the edge saves and is then refused at start (`geofence`).
- `websocket_hub.py` is 1191 lines (1182 at HEAD) and `TeachView.vue` 808 (817 at HEAD): over the 800-line rule; only the
  hub's position parts and the one notice were in scope.
- `NavigationService.return_home` plans a path and sets `RETURN_HOME` without the fix gate; nothing drives that mode today.
- Older unit tests still assign `navigation_state.heading/current_position` directly; `_expire_fix` and `fix_blocker` keep a `_fed` branch for them (a never-fed service skips the RTK-type test). Production always feeds.

## Log

- 2026-11-23: picked up after the cut-off. The 11 nav test files touched by the partial
  work passed (238 tests). Audited each item against the code before changing anything.
- Item 6: `_set_one_lever`'s neutral branch did not count the command (0.5/0.5 -> right to 0
  -> right to 0.5 was an unseen pivot). Fixed with one call. `note_turn` restarts
  `course_settle_s` too.
- Item 2: sigma fix was present. Added 1 s spacing of offset samples; 10 estimator tests
  drive 2 s longer for it.
- Item 1c: AI-loop latch test added. Item 2/7: loop-level stuck-on-float test added.
- Item 8: backend done test-first (12 tests). GitNexus: `_save_jobs` is HIGH risk (3 route
  callers); its behaviour is unchanged (now a wrapper over the public `save_jobs`).
- Found `tests/unit/test_coverage_preview.py::test_square_zone_path_rows_length_and_area`
  failing on the earlier 1 m coverage inset (15 rows, 18-20 expected); expectation updated to
  the inset rectangle (18 m x 8 m).
- Frontend notice removed after the taught-path test passed. Docs updated. Full suite green.
- Item 8 hardening: a path job (`waypoints` key, or `kind: taught_path` without one) never falls back to a coverage
  mow (two more failing cases first). Backend changed after the first full run, so the full suite is being re-run.
- Item 4: the AI loop's blade-off had no test; added `test_nav_sim_scenarios.py::test_the_ai_loop_drops_the_blade_on_a_long_hold_too`
  (fails when the `_blade_off_if_held` call in `_ai_may_drive` is removed).
- GitNexus has no index entry for `note_turn`, `_add_offset`, `AutonomyService.start` (UNKNOWN: stale index); callers by text
  search: `navigation_fix.py:188`, `heading_estimator.py:395,405`, `routers/planning.py` and `routers/autonomy.py`.
- Final full run green (1815 passed, 69 skipped). Ruff clean. Nothing committed.
