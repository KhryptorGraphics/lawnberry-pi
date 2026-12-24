# Field Validation Protocol - LawnBerry Pi Autonomous Mower

This document defines the procedures for validating the autonomous mowing system in real-world conditions.

## Overview

Field validation ensures the AI-powered mowing system operates safely and effectively on actual lawns before unsupervised deployment. All tests require a safety observer present.

## Pre-Validation Checklist

The preconditions of [`runbooks/field-trials.md`](runbooks/field-trials.md) apply. None of these tests
can be run on the mower today: the tractor platform is disabled (`config/tractor.yaml`), the ToF pair
is not fitted, the attestation distance and the engine-running voltage are not set, and no drive model
is deployed. Tests 1 to 5 are written for AI autonomous mode, which needs that model; the field
acceptance drives missions, in the order that page gives.

### Hardware Verification

| Check | Requirement | How to Verify |
|-------|-------------|---------------|
| Emergency Stop | Dashboard E-STOP reachable (there is no physical button, D3) | Press it, verify the mower stops |
| Battery Level | > 80% charge | Meter on the 12 V battery: the INA3221 is not fitted, so nothing reads it |
| GPS Fix | RTK Fixed or Float (autonomous runs are refused on Float: `autonomy_min_fix`) | `curl localhost:8081/api/v2/sensors/gps/status \| jq .last_reading.rtk_status` |
| All Sensors | Healthy status | `curl localhost:8081/api/v2/health` |
| Blade Guard | Installed and secure | Visual inspection |
| Wheels | Properly inflated, no damage | Visual inspection |

### Software Verification

```bash
# Run system health check
curl http://localhost:8081/api/v2/health

# Verify AI service ready ("model_loaded": true)
curl http://localhost:8081/api/v2/ai/health

# Check all sensors streaming
curl http://localhost:8081/api/v2/sensors/health
```

### Environmental Conditions

| Condition | Acceptable Range | Notes |
|-----------|-----------------|-------|
| Weather | Dry, no rain | Wet grass affects traction |
| Wind | < 20 mph | High wind affects GPS accuracy |
| Temperature | 40-95°F | Battery and motor limits |
| Visibility | Daylight preferred | Camera performance |
| Grass Height | 2-6 inches | Optimal cutting range |

## Test Lawn Configurations

### Configuration A: Simple Rectangular

```
+---------------------------+
|                           |
|     TEST AREA             |
|     20m x 15m             |
|     No obstacles          |
|                           |
+---------------------------+
```

**Purpose**: Baseline coverage efficiency test
**Success Criteria**:
- 97 % of the mowable area covered in a single pass (owner ruling R27)
- No boundary violations
- Consistent mowing pattern

### Configuration B: With Obstacles

```
+---------------------------+
|        [TREE]             |
|                           |
|    [ROCK]    TEST AREA    |
|              20m x 15m    |
|                  [BUSH]   |
+---------------------------+
```

**Purpose**: Obstacle avoidance validation
**Success Criteria**:
- All obstacles avoided (30cm+ clearance)
- Coverage around obstacles > 90%
- No collisions or near-misses

### Configuration C: Complex Boundary

```
    +-------+
    |       |
+---+       +---+
|               |
|   L-SHAPED    |
|   LAWN        |
+-------+       |
        |       |
        +-------+
```

**Purpose**: Complex boundary navigation
**Success Criteria**:
- Correct boundary following
- All corners covered
- No repeated missed areas

### Configuration D: Sloped Terrain

```
        TOP (10% grade)
       /               \
      /                 \
     /    SLOPED LAWN    \
    /      15m x 10m      \
   /                       \
  +-------------------------+
         BOTTOM
```

**Purpose**: Tilt safety and traction
**Success Criteria**:
- Stable operation up to 15° slope
- The tilt cutoff is `tilt_threshold_degrees` (30°, `config/limits.yaml`); never drive onto a slope to test it
- No wheel slip or loss of control

## Test Procedures

### Test 1: Manual Override Verification

**Duration**: 5 minutes
**Observer**: Required

1. Start system in manual mode
2. Enable AI autonomous mode via API (the answer's `message` says why when it refuses):
   ```bash
   curl -X POST http://localhost:8081/api/v2/ai/enable
   ```
3. While mowing, trigger the software E-stop from the web interface (there is no physical E-stop)
4. **Expected**: Immediate full stop within 0.5 seconds
5. Clear the E-stop, verify system requires manual restart
6. Test web interface stop button
7. Test API emergency stop:
   ```bash
   curl -X POST http://localhost:8081/api/v2/control/emergency-stop
   ```

**Pass Criteria**: All stop methods halt mower within 1 second

### Test 2: Obstacle Avoidance

**Duration**: 15 minutes
**Observer**: Required

1. Place test obstacles in lawn:
   - 1x large obstacle (person-sized cardboard)
   - 1x small obstacle (bucket)
   - 1x moving obstacle (push across path)
2. Start AI autonomous mode
3. Observe mower approach each obstacle
4. Record stopping distance and avoidance behavior

**Pass Criteria**:
- Stops or avoids all static obstacles at 30cm+
- Stops for moving obstacles within 50cm
- No contact with any obstacle
- Resumes operation after obstacle removed

### Test 3: Boundary Compliance

**Duration**: 20 minutes
**Observer**: Required

1. Define geofence boundary via web interface
2. Start AI autonomous mode
3. Let mower operate for full test duration
4. Monitor for boundary violations

**Pass Criteria**:
- Zero boundary violations
- Turns occur within boundary with 50cm+ margin
- GPS loss triggers safe stop within 30 seconds

### Test 4: Coverage Efficiency

**Duration**: 30-60 minutes (depends on lawn size)
**Observer**: Required for first 10 minutes, then periodic checks

1. Mark lawn with visible grid (chalk lines or flags)
2. Start AI autonomous mode
3. Record coverage progression at 10-minute intervals
4. Stop when mower signals completion or timeout

**Pass Criteria**:
- 97 % of the mowable area covered (owner ruling R27)
- Overlap < 20%
- No large missed areas (> 1m²)
- Battery consumption within expected range

### Test 5: Extended Operation (Soak Test)

**Duration**: 2 hours
**Observer**: Periodic checks every 15 minutes

1. Fully charge battery
2. Start AI autonomous mode
3. Monitor via web dashboard remotely
4. Check for:
   - Consistent inference times
   - No memory leaks
   - Stable GPS fix
   - No unexpected stops

**Pass Criteria**:
- Completes 2 hours without failure
- Inference time stable (< 50ms average)
- No safety interventions (unless obstacle present)
- Battery depletes linearly as expected

## Safety Observer Requirements

### Qualifications
- Familiar with mower operation
- Has the dashboard E-STOP at hand (there is no physical E-stop button)
- Has mobile phone for emergencies
- Can run to mower within 10 seconds

### Responsibilities
1. Maintain visual contact with mower at all times
2. Keep unauthorized persons and pets away from test area
3. Ready to press the dashboard E-STOP immediately if:
   - Mower approaches person/animal
   - Mower leaves boundary
   - Mower tips or becomes unstable
   - Any unexpected behavior
4. Log all observations and anomalies

### Emergency Procedures

1. **Press the dashboard E-STOP** - First action for any safety concern
2. **Clear Area** - Move people/pets away
3. **Assess Situation** - Determine cause of issue
4. **Document** - Record what happened for analysis
5. **Report** - Log incident in test documentation

## Data Collection During Tests

### Recording

Nothing records a run by itself: start the capture recorder before each run and stop it after
([`runbooks/field-trials.md`](runbooks/field-trials.md), "Recorders"). It keeps:
- Position with its fix and correction age, and the IMU
- Lever and blade commands
- The mission with its planned path
- The E-stop and the Pi-Alta link
- Camera pictures

```bash
# AI inference metrics
curl http://localhost:8081/api/v2/ai/metrics

# The recording of a run
curl -X POST http://localhost:8081/api/v2/capture/start -H 'Content-Type: application/json' -d '{"name": "run-1"}'
curl -X POST http://localhost:8081/api/v2/capture/stop

# Finished, aborted and failed runs
curl http://localhost:8081/api/v2/history/jobs
```

### Manual Observations

Record in field notebook:
- Start/end times
- Weather conditions
- Any anomalies observed
- Obstacle encounters
- Coverage quality assessment
- Battery consumption

## Success Criteria Summary

| Test | Minimum Pass | Target |
|------|--------------|--------|
| Manual Override | 100% stop success | < 0.5s response |
| Obstacle Avoidance | 100% avoidance | 30cm+ clearance |
| Boundary Compliance | 0 violations | 50cm+ margin |
| Coverage Efficiency | 97 % of the mowable area (R27) | 97 % or better |
| Extended Operation | 2 hours stable | 4+ hours |

## Failure Handling

### If Test Fails

1. Document the failure mode completely
2. Collect logs from the session
3. Create GitHub issue with:
   - Test name and configuration
   - Expected vs actual behavior
   - Logs and sensor data
   - Environmental conditions
4. Do not proceed to next test until fixed

### Common Issues and Remediation

| Issue | Likely Cause | Remediation |
|-------|--------------|-------------|
| Slow obstacle response | Inference latency | Check Hailo status, reduce input resolution |
| Boundary violations | GPS drift | Verify RTK fix, check NTRIP connection |
| Missed coverage areas | Path planning issue | Adjust pattern parameters |
| Unexpected stops | Safety threshold too sensitive | Review ToF/IMU calibration |
| Battery drains fast | Motor inefficiency | Check wheel alignment, blade balance |

## Sign-Off

Each validation session requires sign-off:

```
Test Date: _______________
Configuration: _______________
Observer Name: _______________
Tests Completed: [ ] 1  [ ] 2  [ ] 3  [ ] 4  [ ] 5
All Tests Passed: [ ] Yes  [ ] No
Notes: _______________________________________________
Signature: _______________
```

## Tractor Platform Addendum

The procedures above were written for the original differential-drive
push-mower. The ride-on mower platform (Toro TimeCutter 77603, 60 in; Constitution Principle V; see
`docs/tractor-platform.md`) introduces a human-proximity/ROPS risk tier those
procedures do not cover: a person may be seated on, or standing near, a
powered machine with a running gas engine. This addendum **extends** — it does
not replace — the procedures above.

**Do not reuse this document's existing slope figures (Configuration D: 10%
grade / 15° stable) or obstacle-clearance figures for the
tractor.** Those numbers were derived for a small, low-center-of-gravity
differential-drive robot. A 60 in zero-turn ride-on mower has a materially
different mass, wheelbase, center of gravity, and rollover risk profile.

**Slope figures — the 77603's are not recorded.** The only figures on record come from the
operator's manual for the earlier 50 in model (TimeCutter Max 50 in, form 3465-589): a **maximum rated
slope of 15°** and a weight of **292 kg (644 lb)**. They were not read from the 77603's manual and
may differ. Until the 77603's rated slope is read from its own manual (an open item, see
`docs/tractor-platform.md`, "Open decisions"), do not test on any slope steeper than 15°. Obstacle-clearance
figures remain unsourced.

**Zero-turn braking caveat**: the machine *does* have a positive parking brake
— the levers' outboard PARK position — but it is **not reachable by the
fore/aft-only servo linkage**, so `emergency_stop()` yields hydrostatic
self-braking only (see `docs/tractor-platform.md`, "Physical integration
decisions"). Slope testing must account for the machine's ability to creep
after an autonomous stop, and the parking brake must be set by hand whenever
the machine is left unattended. Zero-turn mowers also lose steering authority
on slopes when a drive wheel breaks traction, which the differential-drive
figures above do not model.

**Open input needed** (not invented here): the 77603's rated slope and weight
(see the slope-figures note above), and stopping distance and obstacle-clearance
figures for the specific machine as converted. Do not begin obstacle testing until those are supplied and added
to this addendum.

### Test 6: Engine-Running Emergency Stop

**Duration**: 15 minutes
**Observer**: Required

1. A person starts the engine with the key (R4). Authorize motion on `/tractor`
   and complete the operator-attestation gate (Constitution Principle VI).
2. With the engine running and both levers commanded off-neutral / a non-zero
   throttle command active (on a stand with wheels off the ground, or in a
   clear area), trigger emergency stop via each available path in turn:
   web interface stop and API `POST /api/v2/tractor/emergency-stop`. No physical
   E-stop is fitted on this platform (owner decision, constitution 6.0.0), so there is
   no physical path to test. Once the engine-kill relay is wired an E-stop drops it and
   stops the engine (`tractor-platform.md`, open decision 22).
3. For each path, visually/mechanically confirm the E-stop effects stated in
   `docs/tractor-platform.md` ("Safety interlocks"; the acceptance items are in
   `docs/tractor-acceptance-criteria.md`): blade/PTO disengages, the left lever reaches neutral, the right lever
   reaches neutral, throttle reaches idle — and that the **engine keeps running**
   (this is the platform's specified emergency-stop behavior, not a defect; the
   engine is shut off only on a controller fault). Note that the blade cannot be
   engaged from software until the PTO wiring is designed (conflict C1,
   `docs/tractor-platform.md`), so the blade step applies only once it can.
4. Confirm authorization is revoked and a subsequent drive command is
   rejected until an operator clears the E-stop (`POST /api/v2/tractor/clear-emergency`)
   and authorizes again.

**Pass Criteria**: All 3 effects observed on the physical machine for every
stop path, within the latency tiers in Constitution Principle VI (relay:
<100ms; positional command issuance: <100ms; positional physical settle:
<500ms). Measure each lever's physical settle **separately** — an E-stop
drives both simultaneously, which is the worst-case load. The servos run at 12V,
not the earlier 24V design, so the 500ms tier has to be measured, not assumed.
This test's result is necessary evidence, not sufficient evidence: sign-off is per
item of `docs/tractor-acceptance-criteria.md`, and none is met.

### Test 7: Human-Exclusion-Zone Check

**Duration**: 10 minutes
**Observer**: Required

1. Before any blade/PTO engagement or autonomous-motion start attempt,
   confirm the operator-attestation gate is presented and that the action is
   rejected without it.
2. With attestation given, place a person-sized marker (not a live person)
   within the machine's blade/wheel radius and confirm there is no
   sensor-based mechanism that detects or rejects this — i.e., confirm the
   exclusion zone is enforced by the attestation gate as a policy control, not
   by a sensor that does not exist.
3. Confirm the safety observer briefing (see Safety Observer Requirements
   above) explicitly assigns keeping the exclusion zone clear as a human
   responsibility on this platform.

**Pass Criteria**: Attestation gate blocks blade/PTO engagement and
autonomous-motion start when not given; the observer's briefing documents the
exclusion zone as a human, not software, responsibility.

## Revision History

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2026-01-09 | Claude | Initial protocol |
| 1.1 | 2026-07-08 | Claude (tractor-safety-governance) | Added Tractor Platform Addendum (Tests 6-7): engine-running e-stop procedure, human-exclusion-zone check; explicitly flagged real ride-on slope/obstacle figures as an open input, not carried over from the mower figures above |
| 1.2 | 2026-09-01 | Claude | Platform swapped from Craftsman-class Ackermann tractor to 50" Toro TimeCutter zero-turn (Constitution v4.0.0). Test 6 rewritten for the 3-effect e-stop (both levers to neutral) — it previously instructed verifying a clutch and gear selector this platform does not have — with per-lever settle measurement called out. Added the no-positive-parking-brake slope caveat |
| 1.3 | 2026-11-22 | Claude | Aligned the tractor addendum to the owner decisions of 2026-11-21: 60 in model 77603; the 15° / 292 kg figures are marked as the earlier 50 in model's, not the 77603's; no physical E-stop path; E-stop effects cited from `tractor-platform.md`; 24V settle-time rationale removed (servo power is 12V); acceptance criteria noted as not yet written |
| 1.4 | 2026-12-07 | Claude | Backend port is 8081 (the commands named 8000); Test 1's API stop is `POST /api/v2/control/emergency-stop` (the route with the underscore does not exist); Test 4's coverage pass line is the owner's 97 % of the mowable area (R27), not 90 % |
| 1.5 | 2026-12-24 | Claude | No physical E-stop button; sensor routes and recording commands that exist; what keeps the tests from running today; Configuration A at R27's 97 %; push-mower 25° auto-stop removed from Configuration D |
