# Tractor Platform — Safety Acceptance Criteria

This is the sign-off checklist for the converted **Toro TimeCutter MAX Havoc MyRIDE 60 in, model
77603** zero-turn mower before any deployment is represented as constitutionally compliant
(constitution 8.1.0, Principles V and VI). It is governed by the owner decisions D1-D8 and rulings
R1-R35 in `plan/2026-11-22-alignment/00-decisions.md`:

- D2: software engages and disengages the blades (PTO).
- D3: the failsafe is **software-only**: a heartbeat between the Raspberry Pi 5 and the Libre
  Alta. There is no external watchdog and no added physical E-stop.
- D5: on E-stop the engine keeps idling; it is shut off only on a controller fault.
- R4: there is no starter relay. The owner's scope of 2026-10-31 left it out, D6 (press and hold)
  brought it back for a while, and R4 settled it: a person starts the engine with the key.
- R25 and R26: the times that sections 1 and 4 are measured against, fixed before any measurement.

**Status on 2026-12-23: nothing has been measured on the mower, and no measurement below is
checked.** The steps for each section are in `docs/runbooks/safety-acceptance.md`.

**None of these items is satisfied by the unit-test suite passing.** Those tests check
`state.field == value` in-process and keep passing whether or not a command ever reaches real
hardware. A passing suite is necessary evidence, never sufficient evidence, for anything below.

Items that wait for the owner or for an inspection are marked **Blocked on D-xx**, using the IDs
of section D of `plan/2026-11-22-alignment/01-requirements-register.md`. Open items that are not
owner decisions are cited by their row in `docs/tractor-platform.md` ("Open decisions"). A blocked
item stays in this list with its measurement unchanged; being blocked never waives it.

History: the first version of this file (v4.0.0 era) opened with a hardware bus-fault failsafe (a
watchdog on the PCA9685 `OE` pin, or spring-return actuators). Constitution 6.0.0 removed that
requirement by owner decision D3, and the file was retired on 2026-10-30. It is restored here with
section 1 rewritten to the software-only failsafe; every bench measurement of the earlier version
is kept.

## 1. Pi 5 - Libre Alta software heartbeat failsafe (top priority)

The Pi 5 and the Alta exchange a heartbeat. When one stops hearing the other, it must revoke
authorization and command **its own** outputs to a safe state. This is the only stop path when a
controller fails (D3). What it cannot do is stated in the constitution's residual-risk paragraph:
a PCA9685 holds its last pulse when its host or the I2C bus fails, and the surviving controller
cannot write a dead peer's board. The Alta's only lever authority is the servo multiplexer's
select line, which switches the steering servos to the Alta's neutral-only PWM.

State today: both halves of the heartbeat run over the direct Ethernet cable (R20): the backend's
controller link on the Pi 5 (`services/controller_link_service.py`, `GET /api/v2/controllers`) and
`lawnberry-controller-agent` on the Alta (`controller_agent/`, `docs/controller-link-setup.md`). On
the bench the Pi reported the Alta's agent lost 404 to 735 ms after it was stopped, and each side's
fault latch survives a restart (constitution 8.1.0, "Open gaps"). **Losing the Alta stops the mower on
the Pi's outputs** once the platform is enabled (owner ruling R36; tested in simulation only). The
Alta cannot stop anything yet: it has no outputs, because its relay pins and its I2C bus are
undecided (`tractor-platform.md`, open decision 6).

Design checks:

- [ ] The surviving controller's action on peer loss is implemented on both hosts: revoke
      authorization; blade/PTO off on its own output; levers to neutral and throttle to idle on
      the outputs it controls; the Alta also selects its neutral PWM on the multiplexer.
- [ ] Engine off on a controller fault (D5), by one energise-to-run contact per controller (R14).
      The Pi's relay output exists in the config and the code (GPIO 20, R23) and nothing energises
      it yet; the Alta has none. **Blocked on D-01**: the contact form of the kill lead is confirmed
      by inspection first.
- [ ] The heartbeat uses the direct Ethernet cable (R20), with no silent fallback to HaLow.
- [ ] The relays and the multiplexer are supplied from a controller's 5 V header (R21; the owner
      accepted the brown-out risk). Losing the multiplexer supply gives no signal, not neutral:
      the outcome is observed and recorded.
- [ ] A fault stays latched across peer reconnect or reboot until a deliberate operator re-arm;
      recovered connectivity never restarts mowing or re-engages the blade.

Fault injection, on the mower, with the engine running, both levers off neutral, throttle above
idle and the blade engaged where the electrical path allows it (section 12):

- [ ] Pi 5 power removed.
- [ ] Pi 5 hung but powered (backend process stopped, for example `SIGSTOP`).
- [ ] Backend killed (`SIGKILL`) with the Pi alive. For this fault and the one above the outputs
      guard on the Pi (`systemd/lawnberry-outputs-guard.service`) writes the safe outputs: the time
      from the fault to neutral, idle and relays off is recorded separately from the Alta's detection.
- [ ] Backend and outputs guard hung together: systemd ends the backend and writes the safe outputs.
- [ ] Outputs guard killed, and hung: the backend stops the mower itself.
- [ ] Alta power removed.
- [ ] Alta hung but powered.
- [ ] Link partition with both controllers alive: both latch a fault; neither becomes a competing
      master.
- [ ] One-way loss in each direction.
- [ ] Stale, duplicated, replayed and out-of-order heartbeat packets are rejected.
- [ ] Cable unplugged and interface shut down, and peer control packets are shown not to reroute
      over HaLow. (HaLow does not carry the heartbeat, R20; its loss is a field fault, R29.)

Measurements, for every fault above, recorded as numbers with the instrument named:

- [ ] Time from fault injection to fault detection on the surviving controller: at most 0.7 s
      (R25).
- [ ] From detection: blade relay de-energized within 100 ms; safe value issued to each positional
      actuator the survivor controls within 100 ms; each of `left_lever`, `right_lever` and
      `throttle` physically settled within 500 ms (the constitution's tiers, Principle VI),
      measured per actuator as in section 4.
- [ ] **Time to safe state**: from fault injection to the last actuator physically settled, per
      fault: at most 1.2 s (R25). Recorded even when an actuator never reaches its safe state.
- [ ] Where the survivor cannot reach an output, the observed physical outcome is recorded as **not
      safe** and is not credited to the failsafe. A Pi without power is such a case by the owner's
      ruling: the throttle stays on the Pi's PCA9685 (R6), which holds the last pulse while it has
      power, and only the engine kill (R14) then stops the engine.
- [ ] Blade coast-down: time from PTO-off to blade at zero RPM (PTO off is a clutch release, not
      a stopped blade).
- [ ] Monitoring traffic per configured transport: payload size, send rate and measured link
      traffic. The packet of both programs is 52 bytes; the design documents target about 24 bytes
      at 5 Hz.

**A hung or dead backend: the time budget, and what is measured.** R25 leaves 1.2 s from the fault to
the safe state and R26 up to 0.5 s of it for the levers, so the safe pulses must be written 0.7 s
after the fault. No row below was measured on the mower: the backend ran in simulation, and the servo
board and the relays were files. Pi: Pi 5, 2026-12-23, beside its running services, the unit's
`CPUQuota=80%`, 30 runs per signal (`scripts/stop_time_bench_on_the_pi.sh`). Development machine: the
real units, a few runs under load (`tests/integration/test_backend_unit_outputs.py`).

| From the fault to the safe pulses and relays off | Limit | Longest | Where |
|---|---|---|---|
| Backend hung (`SIGSTOP`): noticed 0.4 to 0.5 s after the fault, then killed and written | 700 ms | **554 ms** (median 524) | Pi |
| Backend killed (`SIGKILL`) | 700 ms | **69 ms** (median 54) | Pi |
| Outputs guard hung; killed | 700 ms | 569 ms; 71 ms | development machine |
| Backend and outputs guard hung together | 700 ms | 758 ms: **over the limit**, up to 1.26 s with the levers' travel | development machine |
| Levers' and throttle's travel after that (R26) | 500 ms | **not measured** | mower |

The other side of the limit: the guard must not end a healthy backend. It does so after 500 ms without
a beat (`outputs_guard_timeout_ms`); a beat is due every 100 ms.

| Longest gap between two beats on the Pi, mower authorised and driving | Gap |
|---|---|
| 10 minutes idle | 121 ms |
| 10 minutes with 10514 requests to 84 routes of the API | 166 ms |
| Map saved, coverage preview, start of a mission of 400 waypoints | 130 ms |
| Recording and capture; the same with a disk 0.3 s late | 113 ms; 123 ms |
| First page load of a fresh backend, 60 times | **186 ms** |

No healthy backend was ended; the smallest margin is 314 ms. The CPU quota is part of the gaps: it
stopped the simulated backend for 2.5 % of the time under requests. Not in these times: loading the
real `lgpio`, the real I2C bus, and the real cameras and sensors.

A run earlier the same day gave 329 ms under requests, with 8101 of them in the ten minutes. Three
things changed in between: a thread writes uvicorn's log lines too, the sensors are set up before the
watchdog starts, and Python's garbage collector no longer looks at the loaded libraries. The collector
alone had stopped the installed backend for 169 to 226 ms every four to six minutes; the tilt stop has
200 ms.

A log line of the backend's last millisecond before a kill can be missing from the journal (20 of 20
lost at once, 0 of 20 after 1 ms). The lines `outputs guard:` and `safe outputs:` do not depend on it:
other processes write them.

Not covered, and never to be reported as handled: loss of both controllers, shared power loss, a
stuck relay or PWM output, a jammed linkage, and a controller that is hung yet keeps sending
heartbeats.

## 2. `emergency_stop()` — effects, mechanically observed

`TractorControlService.emergency_stop()` disengages the blade/PTO, returns both drive levers to
neutral and idles the throttle. The engine keeps idling (D5).

- [ ] With the engine running and the mower mid-command (non-neutral levers, non-idle throttle,
      blade engaged where applicable), trigger `emergency_stop()` and confirm on the machine:
  - [ ] Blade/PTO physically disengages.
  - [ ] Left lever physically reaches neutral.
  - [ ] Right lever physically reaches neutral.
  - [ ] Throttle actuator physically reaches idle.
  - [ ] The engine is still running, at idle (D5). **Open:** the stop paths also drop the
        engine-kill relay. Nothing energises it today; once something does, an E-stop would shut
        the engine off, against D5. It is settled with the kill-lead inspection (D-01).
- [ ] Each effect's timing is measured against the constitution's tiers (Principle VI): the GPIO
      relay (blade PTO) within 100 ms of the signal; each positional actuator's safe-value
      *command* issued within 100 ms; each positional actuator's *physical* settle within 500 ms.
- [ ] Authorization is revoked after the stop, a drive command is rejected until the E-stop is
      cleared by an operator, and clearing does not restore authorization.
- [ ] The stop is triggered from each operator path: the dashboard E-STOP control,
      `POST /api/v2/tractor/emergency-stop` and `POST /api/v2/control/emergency-stop`. There is
      no physical E-stop (D3).

## 3. Fault injection: I2C link broken mid-E-stop

- [ ] With an `emergency_stop()` in progress, break the I2C link (physically, or by a simulated
      bus fault) partway through the PWM-bearing calls (left lever, right lever, throttle), and
      confirm the remaining safing steps still complete: each PWM-bearing call is wrapped on its
      own so one bad write cannot abort the rest, and the GPIO blade relay cut (pure GPIO) still
      fires.
- [ ] Confirm the fault is surfaced (logged and, where applicable, escalated), not swallowed. A
      mid-mission I2C write failure must reach the caller so it can trigger an emergency stop.
      This is permanent: a refactor of the PWM send path must not bring back the
      swallow-all-exceptions behaviour of the removed push-mower serial transport.
- [ ] Run on the I2C bus the servo board will actually use: bus 3, the software `i2c-gpio` bus on
      GPIO22/GPIO23 (`deployment-guide.md`, "Software I2C bus"; `tractor-platform.md`, open
      decision 17). The header's I2C1 is off because GPIO3 is the HaLow card's WAKE line.
      `/dev/i2c-3` exists on the deployed Pi since 2026-12-07; the servo board is not wired to it
      yet.

## 4. Per-actuator latency measurement

The limits are the constitution's tiers (R26).

- [ ] Before any of it: the neutral and end pulses of both levers and the throttle's idle pulse are
      measured on this mower (`backend/src/cli/lever_calibration.py`). The numbers in
      `config/tractor.yaml` are illustrative; until measured ones are stored the platform does not
      enable.
- [ ] Relay actuators (blade PTO, engine kill): measured de-energize time on real hardware, engine
      running, against the < 100 ms requirement, **each relay as its own row**. There is no starter
      relay (R4).
- [ ] Positional actuators, command issuance — measured separately per actuator: `left_lever`,
      `right_lever` and `throttle` each get their own time from E-stop signal to the safe-value
      command issued on the bus, against < 100 ms. The two levers are two independently driven
      servos and are two rows, never one "levers" line.
- [ ] Positional actuators, physical settle — measured separately per actuator:
  - [ ] `left_lever`: E-stop signal to physically at neutral, against < 500 ms.
  - [ ] `right_lever`: E-stop signal to physically at neutral, against < 500 ms.
  - [ ] `throttle`: E-stop signal to physically at idle, against < 500 ms.

  This needs physical instrumentation (a potentiometer, a limit switch or high-speed video on
  each actuator), not a log timestamp of the commanded value.
- [ ] The lever settle times are recorded **at the servo supply voltage actually fitted** (12 V
      class, from each servo's own owned converter; the servos' make and ratings are still to be
      inspected) and on the real linkage under the real lap-bar load. A datasheet speed rating
      never stands in for this measurement.

## 5. Navigation controller — interlocked-path-only verification

- [ ] A code review (or an automated check) confirms the navigation controller drives the mower
      only through `tractor_service.py`'s public, interlocked methods (`apply()`,
      `emergency_stop()`, the lever/throttle setters) and never constructs or writes a PCA9685
      channel, a GPIO relay or another raw actuator.
- [ ] The soft-stop / hard-stop distinction holds: routine stops (waypoint reached, mission
      paused) bring both levers to neutral without revoking authorization; a lost Thor link also
      revokes it, and an operator authorizes again (owner ruling R8); only a command failure or a
      genuine emergency escalates to `emergency_stop()`.

## 6. Operator-attestation gate (Principle VI)

Built in software (owner ruling R17, decision brief D-05; `services/tractor_attestation.py`). The
operator confirms, on Manual Control ("Attest area clear"), the owner's sentence: "I confirm nobody
is on the seat, and nobody is within N m of the mower or in line with the deck discharge. I can see
the mower and reach the E-STOP control." N is `config/limits.yaml` `attestation_clear_distance_m`.
One attestation is good for one blade engagement or one autonomous start (a mission start or
resume, the AI drive loop, a Thor plan run); the use that takes it holds it while it lasts. It is
void after an E-stop, any loss of authorisation (revoke, a clear) and 60 s unused. The backend's
`attested` gate refuses blade-on, and mission start and resume, AI start and caller legs refuse
with "operator attestation required". Every attestation given or refused, and every use (what
for, the mission id), is an audit row (`tractor.attest`, `tractor.attestation_used`) with the
client address and the signed-in user when there is one. The lifespan arms the gate at start; if
arming fails, the tractor fails closed (E-stop latched, self-check required).

**Open: the owner has not given N.** Until `attestation_clear_distance_m` is set, no attestation
can be given ("attestation distance not set"), so blade-on and every autonomous start are refused.

- [ ] With N set, blade-on is refused without an attestation and accepted once after one, on the
      mower (SIM tests: `tests/unit/test_tractor_attestation.py`).
- [ ] With N set, a mission start, an AI start and a plan run are refused without one.
- [ ] An E-stop, a revoke and 60 s unused each void it, on the mower.
- [ ] The audit rows name the time, the client, the distance, the wording version and the use.
- [x] The dialog's wording and what is logged are defined (D-05, R17). N is not.

## 7. Tilt cutoff and watchdog

- [ ] IMU tilt cutoff (< 200 ms from threshold breach to blade stop) is wired to the mower's
      blade/PTO path and measured on the machine. The sensor is the Sense HAT's LSM9DS1 on the
      Alta, which streams it to the Pi over the cable (`docs/imu-on-the-alta.md`). **Blocked**: it
      is not on the mower and its mounting is unmeasured (`tractor-platform.md`, open decision 9).
- [ ] The motor-watchdog heartbeat, with an automatic emergency stop on timeout, is wired to the
      mower's actuator loop (built; tested in simulation only), and the stop is measured as in
      section 2 when the loop is stalled.

## 8. OEM seat / operator-presence (OPC) circuit

The Toro manual for the earlier 50 in model (form 3465-589) states the engine shuts off **within
1 second** when the levers are out of PARK and the operator rises. The owner reports the seat
input on this mower always reads occupied. That is a reported condition, not a working interlock.

- [ ] Measure and record the circuit's actual electrical state on the mower; separate the owner's
      report from an instrumented test.
- [ ] Observe the OEM 1-second cutoff on the actual machine before any decision to defeat it.
- [ ] Do not count the seat signal as a heartbeat, an operator-presence sensor, an E-stop channel
      or proof that the area is clear.
- [ ] Satisfy or bypass is decided and documented in `tractor-platform.md`, and whichever is chosen
      is paired with, and never replaces, the attestation gate (section 6). **Blocked on D-04**:
      the owner rules after the measurement (R16).

## 9. Blade interlocks and the reverse definition

Reverse is **both** drive levers negative; one lever negative with the other at or above neutral is
a pivot turn made while otherwise mowing forward (constitution, Principle VI). The owner overruled
that paragraph on 2026-12-04 and has not given another rule (C-12); until he does, it stands here.

- [ ] On the machine, the blade does **not** disengage during a one-lever pivot turn.
- [ ] On the machine, the blade **does** disengage when true reverse is entered; time from both
      levers crossing negative to relay de-energized is measured against < 100 ms.
- [ ] Blade-on is refused when not authorized, with the engine not running, in reverse, or without
      the attestation. "Running" is the charging voltage on the INA3221 (R19); until its threshold
      is measured (section 11) the state is unknown and blade-on is refused for that reason alone.
- [ ] Whether the OEM Reverse Operation System also cuts the blade in reverse is confirmed on the
      bench, not assumed. If it does, both mechanisms are documented with which one is
      authoritative, so the OEM mechanism cannot mask a software regression.

## 10. Lever self-centring — gates what section 1 may credit

The manual does not say whether the motion-control levers return to neutral when released. If they
do not, cutting steering-servo power leaves them where they were: a runaway, not a stop, and no
failsafe outcome in section 1 may credit the steering-servo power relay. **Blocked on D-07** (the
bench check itself is the decision input).

- [ ] By hand, engine off, displace each lever fore and aft and release it. Record whether it
      returns to neutral unaided and the residual offset.
- [ ] Repeat with the servo linkage fitted but unpowered; confirm the linkage does not prevent the
      return (ball-joint friction, pushrod binding, servo cogging torque).
- [ ] If the levers do not self-centre, record that the steering-power-cut path is invalid and the
      section 1 design must change before any powered autonomous test.

## 11. Engine start: a person, with the key (R4/R19; was D6 press-and-hold)

**Superseded 2026-12-07 by owner rulings R4 and R19: software cannot crank the engine.** The
starter relay, the crank endpoints and the keepalive deadman are removed from the code; a person
starts the engine with the key, exactly as the OEM machine does. What remains a software rule is
that the blade and autonomous motion need the engine to be *known* running, and that knowledge can
only be inferred, never commanded.

- [ ] `engine_running_voltage` and `engine_running_sustain_s` are measured on the mower with the
      engine idling at the deck's working speed and the INA3221 charging channel fitted; both are
      `null` in `config/limits.yaml` until then, which refuses blade-on and missions with
      "engine-running signal not calibrated".
- [ ] The mark turns running within `engine_running_sustain_s` of the charging voltage crossing the
      threshold, and off when it falls back: measured on the machine.
- [ ] The engine-kill relay (R23/R14, energise-to-run, GPIO 20) is wired, asserts run with the
      platform enabled, and drops on an E-stop, a revoke, a control fault and a shutdown: each
      measured (relay de-energized within 100 ms of the stop).
- [ ] An unassigned engine-kill or blade pin keeps the platform disabled on the mower and is named
      (the `relay_pins` gate), and `scripts/check_hardware_pin_conflicts.py` passes.
- [ ] The trained operating sequence is the one operators follow: a person starts the engine with
      the levers in PARK, centres the levers, then hands over.
- [ ] The OEM crank interlock (blade switch OFF, levers **in PARK**) is not bypassed by anything in
      the software, because the software has no crank output at all.

## 12. Blade engaged and disengaged by software (D2)

The carrier wires two permission contacts in series; they can withdraw permission but cannot engage
the PTO with the OEM rocker OFF (conflict C1, `tractor-platform.md`). The owner ruled a parallel
engaging contact (R5). **Blocked on D-03**: its electrical design does not exist yet, and the
automotive harness is inspected first (R15).

- [ ] An owner-approved electrical design exists for a contact that switches the PTO clutch
      circuit.
- [ ] On the machine, software engages the PTO, and software disengages it, each observed
      physically and timed (disengage against < 100 ms).
- [ ] A reboot, restart or peer recovery never re-engages the blade automatically.

## Sign-off

No item may be checked off from simulation or unit-test evidence alone. Each needs a real,
instrumented, on-hardware observation, logged with the date, the operator and the measured values
(not only pass/fail) for every latency and fault-injection item.

| Item | Blocked on | Date | Verified By | Measured Result | Notes |
|------|------------|------|-------------|-----------------|-------|
| 1. Software heartbeat failsafe, time to safe state | the Alta acting on a lost peer (the Pi's half is built, R36, tested in simulation); the Alta's outputs (open decision 6); D-01 | | | | |
| 2. E-stop effects (engine keeps idling) | D-01 for the engine-kill relay | | | | |
| 3. I2C fault injection | the servo board wired to bus 3 (open decision 17) | | | | |
| 4. Per-actuator latency (left_lever / right_lever / throttle / blade relay / engine-kill relay) | measured pulses; D-01 for the engine-kill relay | | | | |
| 5. Interlocked-path-only | — | | | | |
| 6. Operator-attestation gate | the distance N (R17) | | | | |
| 7. Tilt cutoff and watchdog | open decision 9 | | | | |
| 8. Seat / OPC circuit | D-04 (R16: measure first) | | | | |
| 9. Blade interlocks and reverse | the engine-running threshold (R19); C-12 | | | | |
| 10. Lever self-centring (gates item 1) | D-07 | | | | |
| 11. Engine start by hand, mark from the charging voltage; kill relay | the engine-running threshold (R19); D-01 | | | | |
| 12. Software blade engage/disengage | D-03 (R5, R15) | | | | |
