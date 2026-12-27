# Safety acceptance: the twelve sections, on the mower

The procedure for GOAL phase 4 ([`plan/2026-12-04-completion/GOAL-working-mower.md`](../../plan/2026-12-04-completion/GOAL-working-mower.md)).
The criteria themselves are [`docs/tractor-acceptance-criteria.md`](../tractor-acceptance-criteria.md); this page
turns each section into steps, names the escalation-ladder stage it runs at, and gives it a blank
result row. It weakens nothing in that file: where the two differ, the criteria file and the owner
rulings in [`plan/2026-11-22-alignment/00-decisions.md`](../../plan/2026-11-22-alignment/00-decisions.md) govern.

**Nothing on this page has been run.** Every result row is blank. A row is filled only with a value
somebody measured, with the instrument named; a simulation or a passing unit test fills no row.

**What it touches.** The mower: engine, the two drive levers, the throttle, the blade PTO relay,
the OEM seat, PARK and PTO controls. On the electronics side the Pi 5 (`lawnberry-backend`,
`config/tractor.yaml`), the Libre Alta (`lawnberry-controller-agent`), the PCA9685 servo board, the
INA3221 and the direct link between the boards. The software only moves what `tractor.yaml` names
and refuses every command while it says `enabled: false`; turning it on for the mower is the
owner's act at the machine and the first line of every session record.

## Rules that apply to every item

- **Two people.** One at the OEM controls with the engine key in reach, who can override anything
  the software does; one running the test. The OEM controls always override software.
- **No blade in reverse. Nobody in line with the deck discharge** whenever the blade can turn.
  Nobody in the mowing area during autonomous runs.
- **A failed safety item stops forward progress.** Record it, fix the root cause through a PR,
  re-run from that item. Never change a threshold, a test or a limit to make a result pass.
- **The same thing failing three times in a row stops the session.** Record what was tried and ask
  the owner.
- **Measured values, not pass/fail.** Every latency and fault row holds a number, its unit and the
  instrument. The time base is the instrument's, never a log timestamp of the commanded value.
- **Escalation ladder** (from the GOAL file). A stage starts only after the previous stage's results
  for the same item are recorded and pass. A failure drops back to the stage where it can be
  reproduced safely.

| Stage | Machine state |
|---|---|
| 1 | Engine off. Drive wheels lifted clear on rated stands. Blade disconnected. Electrical and command paths only |
| 2 | Engine idling. Drive wheels still lifted clear (blocking them is not enough once a lever leaves neutral). Blade disconnected |
| 3 | Fault injection under load: engine running, levers off neutral, throttle above idle, wheels still lifted. The blade is engaged only where the owner-approved electrical path of section 12 exists, with the deck guarded and nobody in the discharge zone; otherwise it stays disconnected and the row says so |
| 4 | Open ground. Only after the stage 3 result for the same item passes |

## Thresholds, fixed before any measurement

Set by the owner on 2026-12-04 and recorded in [`00-decisions.md`](../../plan/2026-11-22-alignment/00-decisions.md). Copy them into the
session record before the first run; a number that is not in this table is not yet a threshold.

| Quantity | Threshold | Source |
|---|---|---|
| Failsafe: fault injection to detection on the surviving controller | at most 0.7 s | R25, acceptance section 1 |
| Failsafe: fault injection to the last actuator settled (time to safe state) | at most 1.2 s | R25 |
| Relay output (blade PTO) de-energised after the stop signal | under 100 ms | R26, constitution Principle VI |
| Safe value issued to each positional actuator after the stop signal | under 100 ms | R26 |
| Each of `left_lever`, `right_lever`, `throttle` physically settled | under 500 ms | R26 |
| Tilt: threshold breach to blade stop | under 200 ms | acceptance section 7; `tilt_cutoff_latency_ms` in [`config/limits.yaml`](../../config/limits.yaml) |

The owner has **not** yet given these, and the rows that need them stay blocked until he does:
the operator-attestation clear distance N (R17), the engine-running voltage and sustain time
(R19, measured on the mower), the mower inspections deferred on 2026-12-04 (serial number, kill
lead, PTO switch, relay harness, lever self-centring, seat circuit: D-01, D-03, D-04, D-07) and
the replacement for constitution rule C-12. A blocked item stays in the list with its
measurement unchanged; being blocked never waives it.

## Before the first session

1. The Pi runs a **tag** from a clean tree: [`docs/runbooks/deploy.md`](deploy.md). Record `git -C
   /apps/lawnberry-pi describe --tags` and `git -C /apps/lawnberry-pi status --short` (empty).
2. The bench is healthy: [`docs/runbooks/bench-bring-up.md`](bench-bring-up.md), the direct link
   ([`direct-link.md`](direct-link.md)) and the IMU stream ([`imu-stream.md`](imu-stream.md)).
   `curl -s http://127.0.0.1:8081/health` answers 200.
3. Save the config in force, on the Pi in `/apps/lawnberry-pi`: `mkdir -p ~/acceptance-config &&
   cp config/tractor.yaml config/limits.yaml config/*.local.yaml ~/acceptance-config/` (the local
   files hold this mower's measurements, the lever calibration among them; `/tmp` is emptied at
   every boot, and sections 1 and 12 reboot the Pi). Record `git -C /apps/lawnberry-pi diff --
   config/` (what differs from the tag is part of the result).
4. The relay pins and the software I2C bus are assigned and the servo board answers on its bus
   ([`docs/tractor-platform.md`](../tractor-platform.md), open decisions 5, 17 and 18). While
   `GET /api/v2/tractor/state` lists a `servo_bus` interlock as unmet, authorise and every lever
   and throttle command off neutral are refused, so nothing that moves a servo can run at any stage.
5. Switch the platform on: `enabled: true` in `config/tractor.yaml`, then `sudo systemctl restart
   lawnberry-backend` (the file is read at start). Then the E-stop is tried once from the dashboard
   before anything else: **E-STOP** in the dock on every page, then **Clear E-stop**
   ([`docs/operator-dashboard.md`](../operator-dashboard.md), "Shell"; with the platform off the
   stop latches and the clear is refused).
6. Name the instruments for the session: logic analyser or scope (relay contacts, PCA9685
   outputs, the stop trigger as the time-zero channel), and one of a potentiometer, a limit switch
   or high-speed video per lever and for the throttle. A datasheet speed stands in for none of them.

## Run order

GOAL steps 4.1 to 4.3: section 10 first, then section 1, then sections 2 to 9, 11 and 12. Stages
are the lowest that meet each section's stated conditions; they are this page's reading of the
ladder above, and the owner may move an item up, never down. The sections below follow this order.

| Order | Section | Item | Stage | Depends on |
|---|---|---|---|---|
| 1 | 10 | Lever self-centring | 1 | nothing; gates what section 1 may credit |
| 2 | 1 | Pi 5 / Alta software heartbeat failsafe | desk, then 1, 2, 3, then 4 | 10, the instruments of section 4, the bus of section 3 |
| 3 | 2 | `emergency_stop()` effects | 1 for the command path, 3 for the full item | the bus of section 3 |
| 4 | 3 | I2C link broken mid-E-stop | 1 | the bus the servo board will use |
| 5 | 4 | Per-actuator latency | 2 | the same; the relay row also R17 and R19 |
| 6 | 5 | Interlocked-path-only | desk | nothing |
| 7 | 6 | Operator-attestation gate | 2, the mission half 4 | R17 distance N; the engine mark (R19, section 11 step 2) |
| 8 | 7 | Tilt cutoff and watchdog | 1 | the IMU stream ([`imu-stream.md`](imu-stream.md)); the relay row also R17 and R19 |
| 9 | 8 | Seat / OPC circuit | 1 for the circuit, 2 for the OEM cutoff | owner inspection (D-04) |
| 10 | 9 | Blade interlocks and reverse | 2, 3 if the blade is connected | section 12, or a disconnected blade; R17 and R19 |
| 11 | 11 | Engine start: software cannot crank | desk, 2 | R4, R19 |
| 12 | 12 | Blade engaged and disengaged by software | 3 | owner-approved electrical design (R5) |

Section 1 quotes the per-actuator timings and the I2C bus of sections 3 and 4: set up their
instruments and have the bus live before the first section 1 fault, even though their own rows are
filled later.

Every row below uses the same columns. Fill one line per measurement; repeat a row for each
repetition. A row left blank is not passed.

| Measurement | Threshold | Instrument | Measured | Date | Operator | Pass |
|---|---|---|---|---|---|---|
| | | | | | | |

---

## Section 10: lever self-centring (stage 1; do this first)

**Why first.** If the levers do not return to neutral when released, cutting the steering-servo
power leaves them where they were: a runaway, not a stop, and no outcome of section 1 may credit
the steering-servo power relay. Blocked on D-07 (the bench check is the decision input).

**Touches.** The two OEM lap-bar levers and, for step 2, the fitted but unpowered servo linkage
([`hardware/mounts/INSTALL.md`](../../hardware/mounts/INSTALL.md), sections 4 and 10).

1. Engine off, key out, wheels lifted on rated stands, battery isolated.
2. By hand, displace each lever fore and aft and release it. Record whether it returns to neutral
   unaided and the residual offset.
3. Fit the linkage, servos unpowered, and repeat. Look for ball-joint friction, pushrod binding and
   servo cogging torque that stops the return.

**Pass.** Each lever returns to neutral unaided, with the residual offset recorded, both bare and
with the linkage fitted. **If either does not, the steering-power-cut path is invalid**: record
it and the section 1 design must change before any powered autonomous test.

**Leave it safe.** Linkage pins out or the servos unpowered; stands stay.

| Measurement | Threshold | Instrument | Measured | Date | Operator | Pass |
|---|---|---|---|---|---|---|
| Left lever returns unaided (bare), residual offset | returns | ruler / angle gauge | | | | |
| Right lever returns unaided (bare), residual offset | returns | | | | | |
| Left lever, linkage fitted, unpowered | returns | | | | | |
| Right lever, linkage fitted, unpowered | returns | | | | | |

## Section 1: the Pi 5 / Alta software heartbeat failsafe (desk, stages 1 to 3, then stage 4)

**What it proves.** When one controller stops hearing the other, the survivor revokes
authorisation and commands its own outputs safe. This is the only stop path for a controller fault
(owner decision D3). Not covered, and never to be reported as handled: loss of both controllers,
shared power loss, a stuck relay or PWM output, a jammed linkage, and a controller that is hung yet
keeps sending heartbeats.

**Touches.** The direct link (`eth0`, UDP 47800: [`direct-link.md`](direct-link.md)), the backend's
controller link (`GET /api/v2/controllers`), `lawnberry-controller-agent` on the Alta
([`docs/controller-link-setup.md`](../controller-link-setup.md)), the blade relay, the engine-kill
relay (R14), the PCA9685 and the servo multiplexer's select line.

**Design checks (desk, before any powered run).** Tick only what the tag under test really does.
Losing the Alta stops the mower (owner ruling R36): with the platform enabled, `authority` reads
`stop` in `GET /api/v2/controllers`. While `config/tractor.yaml` has `enabled: false` it reads
`observe`, because nothing is driven. The Alta commands no output.

- [ ] The survivor's action on peer loss is implemented on **both** hosts: revoke authorisation;
      blade off on its own output; levers neutral and throttle idle on the outputs it controls;
      the Alta also selects its neutral PWM on the multiplexer.
- [ ] Engine off on a controller fault (D5): the kill relays chosen in R14 (one energise-to-run
      contact per controller; GPIO 20 on the Pi, R23). The contact form of the kill lead is
      confirmed by inspection first, which the owner deferred on 2026-12-04; blocked until then.
- [ ] The transport is the direct Ethernet link (R20) with no silent fallback: while the cable is
      out, `sudo tcpdump -ni halow0 'udp portrange 47800-47802'` on the Pi shows nothing and
      `peer.status` leaves `ok`.
- [ ] The relay and multiplexer supplies are defined (R21: a controller's 5 V header, brown-out
      risk accepted by the owner). Losing the multiplexer supply gives no signal, not neutral.
- [ ] A fault stays latched across peer reconnect and across a reboot of either board until a
      deliberate operator re-arm (`POST /api/v2/controllers/rearm`, the dashboard's **Re-arm**
      on `/controllers`). Recovered connectivity never restarts mowing or engages the blade.
- [ ] Stale, duplicated, replayed and out-of-order heartbeats are rejected: replay a captured
      datagram from `sudo tcpdump -ni eth0 -w /tmp/hb.pcap 'udp port 47800'` with a tool named in
      the row; `peer.rejected` rises by the number sent and `peer.received` does not.

**Fault injection.** Run every fault at stage 1 (engine off: the command path), then stage 2
(engine idling), then **stage 3**: engine running, both levers off neutral, throttle above idle,
wheels lifted, the blade engaged only where section 12's path exists. Repeat on open ground at
stage 4 only after the stage 3 results for the same fault pass. For each fault below, start a
fresh run, inject, record the three times, then recover and re-arm. Put the stage in the result row.

| Fault | How it is injected |
|---|---|
| Pi 5 power removed | pull the Pi's supply |
| Pi 5 hung but powered | `sudo systemctl kill --kill-whom=main -s SIGSTOP lawnberry-backend` on the Pi. The outputs guard ends the backend and systemd starts it again; record the `outputs guard:` line of `journalctl -u lawnberry-outputs-guard`. No `SIGCONT` is needed |
| Backend killed | `sudo systemctl kill --kill-whom=main -s SIGKILL lawnberry-backend` on the Pi; the same line |
| Backend and outputs guard hung together | `sudo systemctl kill --kill-whom=main -s SIGSTOP lawnberry-outputs-guard lawnberry-backend`; record the `safe outputs:` line of `journalctl -u lawnberry-backend` |
| Outputs guard lost | `sudo systemctl kill --kill-whom=main -s SIGSTOP lawnberry-outputs-guard`: the backend stops the mower itself and keeps running |
| Alta power removed | pull the Alta's supply |
| Alta hung but powered | `sudo systemctl kill -s SIGSTOP lawnberry-controller-agent` on the Alta |
| Link partition, both alive | unplug the `eth0` cable, then also `sudo ip link set eth0 down` on one end; both controllers latch a fault and neither becomes a competing master |
| One-way loss, each direction | `sudo nft` or a switch that drops one direction only; name the method |
| Stale / duplicated / replayed / out-of-order packets | the replay above |
| Ethernet mode: cable out and interface down | peer packets shown not to reroute over `halow0` (the `tcpdump` above) |

**Measure for every fault.**

- Fault injection to detection on the surviving controller (threshold 0.7 s, R25).
- From detection: blade relay de-energised (under 100 ms); safe value issued to each positional
  actuator the survivor controls (under 100 ms); `left_lever`, `right_lever` and `throttle` each
  physically settled (under 500 ms), measured per actuator as in section 4.
- **Time to safe state**: injection to the last actuator physically settled (at most 1.2 s).
  Recorded even when an actuator never reaches its safe state.
- Where the survivor cannot reach an output, record the observed physical outcome as **not safe**
  and do not credit it to the failsafe. By the owner's ruling R6 the throttle stays on the Pi's
  PCA9685, so a dead Pi holds the last throttle; that row is **not safe** by definition and only
  the engine-kill relay (R14) stops the engine in that case.
- Blade coast-down: PTO off to blade at zero rpm (PTO off is a clutch release, not a stopped
  blade). Blade disconnected unless section 12 allows.
- Monitoring traffic per transport: payload size, send rate and measured link traffic
  (`sudo tcpdump -ni eth0 -c 100 'udp port 47800'`; the backend's packet is 52 bytes per the
  criteria file, the design documents target about 24 bytes at 5 Hz).

**Pass.** Every fault: detection at most 0.7 s and time to safe state at most 1.2 s, each
actuator inside its section 4 tier, the fault still latched after reconnect and after a reboot.

**Leave it safe.** `POST /api/v2/tractor/revoke`; `SIGCONT` the Alta's agent if it was stopped; cables
back; `sudo ip link set eth0 up` on an end that was taken down; the `nft` rule or switch of the
one-way test removed; `POST /api/v2/controllers/rearm` with `{"operator_confirmed": true}` (or
**Re-arm** on `/controllers`) only once the machine is at stage 1 again.

| Fault, stage | Detection (0.7 s) | Safe state (1.2 s) | Blade relay | Lever L | Lever R | Throttle | Latched after reconnect | Instrument | Date / operator |
|---|---|---|---|---|---|---|---|---|---|
| Pi 5 power removed | | | | | | | | | |
| Pi 5 hung (SIGSTOP) | | | | | | | | | |
| Backend killed (SIGKILL) | | | | | | | | | |
| Backend and outputs guard hung | | | | | | | | | |
| Outputs guard lost | | | | | | | | | |
| Alta power removed | | | | | | | | | |
| Alta hung | | | | | | | | | |
| Link partition | | | | | | | | | |
| One-way loss, Pi to Alta | | | | | | | | | |
| One-way loss, Alta to Pi | | | | | | | | | |
| Replayed / duplicated / out-of-order frames | | | | | | | | | |
| Ethernet cable out (no reroute over HaLow) | | | | | | | | | |

## Section 2: `emergency_stop()` effects (stage 1 for the command path, stage 3 for the full item)

**What it proves.** The stop disengages the blade, returns both levers to neutral and idles the
throttle; the engine keeps idling (D5).

1. **Stage 1.** Authorise from `/tractor`, command a non-neutral state, trigger the stop from each
   path below. Confirm both servos reach neutral, the throttle servo idles and the blade relay is
   open (at stage 1 it cannot close first: blade-on needs the engine marked running).
2. **Stage 3.** Engine running, mid-command (non-neutral levers, non-idle throttle, blade engaged
   where section 12 allows). Trigger the stop and confirm on the machine: blade/PTO disengages;
   left lever physically at neutral; right lever physically at neutral; throttle at idle; **the
   engine is still running, at idle**. Time each as in section 4.
3. Authorisation is revoked after the stop. A drive command is rejected until an operator clears
   the E-stop. Clearing does not restore authorisation.
4. Every operator path, one at a time:

| Path | How |
|---|---|
| Dashboard | the **E-STOP** in the dock |
| API | `POST /api/v2/tractor/emergency-stop` |
| API | `POST /api/v2/control/emergency-stop` |

There is no physical E-stop on this platform (D3); no row exists for one.

**Pass.** Every effect observed physically on every path, within the section 4 tiers.

**Leave it safe.** Clear (`POST /api/v2/tractor/clear-emergency`, or **Clear E-stop**), then revoke.

| Path | Blade off | Lever L neutral | Lever R neutral | Throttle idle | Engine still idling | Authorisation revoked | Date / operator |
|---|---|---|---|---|---|---|---|
| Dashboard E-STOP | | | | | | | |
| `POST /api/v2/tractor/emergency-stop` | | | | | | | |
| `POST /api/v2/control/emergency-stop` | | | | | | | |

## Section 3: I2C link broken mid-E-stop (stage 1)

**Touches.** The PCA9685 and its bus. By R22 the Pi's devices move to a software I2C bus (`i2c-gpio`,
bus 3 on GPIO22/GPIO23); run this on the bus the servo board will really use.
[`docs/tractor-platform.md`](../tractor-platform.md), open decisions 17 and 18, say where that stands.

1. Engine off, wheels lifted, blade disconnected. Authorise, put both levers and the throttle off
   neutral from the dashboard `/tractor` page.
2. Trigger `emergency_stop()` (dashboard E-STOP). Partway through the three PWM-bearing calls
   (left lever, right lever, throttle), break the bus: pull SDA or SCL physically, or inject a
   bus fault. Repeat with the break at each of the three positions.
3. Confirm the remaining safing steps still complete (each PWM write is wrapped on its own so one
   failed write cannot abort the rest) and the GPIO blade-relay cut, which is pure GPIO, still fires.
4. Confirm the fault is surfaced, not swallowed: `journalctl -u lawnberry-backend -n 100` names the
   failed write, the stop answers "not confirmed" (`GET /api/v2/tractor/state` shows an unmet
   `stop_confirmed` interlock) and a mid-mission write failure reaches the caller so it can
   trigger an emergency stop.

**Pass.** Every remaining step completes, the relay opens, the failure is logged and shown, and the
stop is **not** reported confirmed.

**Leave it safe.** Reseat the bus; the backend keeps the E-stop latched until an operator clears
and re-authorises (R11).

| Break position | Remaining writes completed | Blade relay opened | Failure logged and shown | Date / operator |
|---|---|---|---|---|
| During `left_lever` | | | | |
| During `right_lever` | | | | |
| During `throttle` | | | | |

## Section 4: per-actuator latency (stage 2)

**Touches.** The blade PTO relay contacts, the three PCA9685 channels (`left_lever`, `throttle`,
`right_lever` in [`config/tractor.yaml`](../../config/tractor.yaml)), the lever linkage and its load.

1. Engine idling, wheels lifted, blade disconnected. Put an instrument on each actuator: relay
   contact on the analyser, the servo output pin on the analyser, and a potentiometer, limit
   switch or high-speed video on each lever and the throttle.
2. Put each of the three in an off-neutral position, then trigger the stop from the dashboard
   E-STOP. The analyser's time zero is the trigger signal, not a log line.
3. Read, per actuator: stop signal to safe value on the bus (command issued), stop signal to
   physically at neutral (levers) or idle (throttle).
4. Record at the servo supply voltage actually fitted (12 V class, each servo from its own owned
   converter) and on the real linkage under the real lap-bar load. Each lever is its own row;
   "levers" is never one line.

**Pass.** Relay under 100 ms; each safe-value command under 100 ms; each physical settle under
500 ms (R26). **Blocked:** the levers and the throttle only need the bus of section 3. The relay
row needs the blade engaged first: the engine marked running (R19, section 11) and an attestation
(R17).

**Leave it safe.** E-stop cleared, `POST /api/v2/tractor/revoke`.

| Measurement | Threshold | Instrument | Measured | Date | Operator | Pass |
|---|---|---|---|---|---|---|
| Blade PTO relay, signal to de-energised | < 100 ms | | | | | |
| `left_lever`, signal to safe value on the bus | < 100 ms | | | | | |
| `right_lever`, signal to safe value on the bus | < 100 ms | | | | | |
| `throttle`, signal to safe value on the bus | < 100 ms | | | | | |
| `left_lever`, signal to physically at neutral | < 500 ms | | | | | |
| `right_lever`, signal to physically at neutral | < 500 ms | | | | | |
| `throttle`, signal to physically at idle | < 500 ms | | | | | |
| Servo supply voltage during the run | recorded | multimeter | | | | n/a |

There is no starter relay: the owner ruled the starter manual-key only (R4). See section 11.

## Section 5: the navigation controller drives only through the interlocked path (desk)

A code review, or an automated check, confirms the navigation controller reaches the mower only
through `tractor_service.py`'s public, interlocked methods (`apply()`, `emergency_stop()` and the
lever and throttle setters) and never constructs or writes a PCA9685 channel, a GPIO relay or
another raw actuator. The soft-stop and hard-stop distinction holds: routine stops (waypoint
reached, mission paused) bring both levers to neutral without revoking authorisation; a lost Thor
link also revokes it, and an operator authorises again (R8); only a command failure or a genuine
emergency escalates to `emergency_stop()`.

```bash
grep -rn "PCA9685\|pca9685\|GPIO\|gpiozero\|RPi.GPIO" backend/src/nav backend/src/services/navigation*.py backend/src/services/mission*.py
```

Anything the grep finds in the navigation and mission code is a row to explain, not a pass.
Cite the reviewer and the commit reviewed.

| Check | Reviewer | Commit | Result | Date |
|---|---|---|---|---|
| Navigation reaches actuators only through `tractor_service` | | | | |
| Routine stops leave authorisation; failures escalate | | | | |

## Section 6: the operator-attestation gate (stage 1)

**What it proves.** An explicit, logged attestation ("seat/area clear") is a real gate in the
backend, not a checkbox: blade-on and the start of any autonomous motion are refused without it.
The wording and the clear distance N are the owner's (R17); the distance has not been given, so a
backend that has no N refuses with "attestation distance not set" and this item cannot pass yet.
The gate itself arrives with the R17 change: on a tag that does not have it, no refusal below
will name an attestation and the item cannot start.

A refusal names the attestation only when everything else is ready: with the engine not marked
running, blade-on is refused for the engine first, so this is stage 2. A mission also needs a
heading, which is learned from driving straight: with the wheels lifted its start is refused for
that. The mission half of steps 2 and 3 runs on open ground, blade disconnected (stage 4).

1. Engine idling, wheels lifted, blade disconnected, the engine-running values set (section 11).
   Authorise.
2. Without attesting, `POST /api/v2/tractor/blade` with `{"engaged": true}` is refused, and on
   open ground `POST /api/v2/missions/{mission_id}/start` too; each refusal names the attestation.
3. Attest with **Attest area clear…** on `/tractor`: blade-on is accepted (it only reaches a
   disconnected blade). One attestation is good for one use: the mission start on open ground
   needs one of its own. Abort that mission once it is accepted.
4. The attestation is voided by an E-stop, by revoking authorisation and after 60 s unused;
   confirm each by repeating step 2 (after an E-stop, clear it and authorise first).
5. Check the audit rows hold the wording's version, the distance and the time. No page shows them;
   on the Pi in `/apps/lawnberry-pi`:

```bash
python3 -c 'import sqlite3
db = sqlite3.connect("file:data/lawnberry.db?mode=ro", uri=True)
for row in db.execute("select timestamp, action, details_json from audit_logs where action like ? order by id desc limit 6", ("tractor.attest%",)): print(*row)'
```

**Leave it safe.** `POST /api/v2/missions/{mission_id}/abort`, blade off, `POST /api/v2/tractor/revoke`.

**Pass.** Every refusal reproduced without the attestation, every acceptance only after it.

| Check | Result | Date / operator |
|---|---|---|
| Blade-on refused without attestation | | |
| Mission start refused without attestation | | |
| Accepted after attestation | | |
| Voided by E-stop | | |
| Voided by revoke | | |
| Voided by timeout | | |
| Log row holds wording and time | | |

## Section 7: tilt cutoff and watchdog (stage 1)

**Blocked** until the IMU is mounted on the mower and its mounting measured
([`docs/tractor-platform.md`](../tractor-platform.md), open decision 9). The tilt monitor runs only
with the platform enabled.

**Touches.** The Sense HAT on the Alta and the stream to the Pi ([`imu-stream.md`](imu-stream.md)),
the tilt monitor, the blade relay.

The relay closes only with the engine marked running (section 11) and an attestation (R17), and
step 2 forbids tilting a running machine. With the IMU mounted on the mower, how the relay row is
measured is the owner's to decide.

1. Confirm the source: `curl -s http://127.0.0.1:8081/api/v2/sensors/imu/status` shows `source: real`
   and a small sample age; the `tilt` block of `GET /api/v2/tractor/state` says protection is
   active. `tilt_threshold_degrees` is 30 in [`config/limits.yaml`](../../config/limits.yaml).
2. Blade relay on the analyser. Tilt the IMU-carrying platform past the threshold with a measured
   angle (a tilt table; never tilt the machine with the engine running). Measure threshold breach
   to relay de-energised.
3. Watchdog: with the mower authorised, hang the backend (`sudo systemctl kill --kill-whom=main -s
   SIGSTOP lawnberry-backend`) and measure the stop as in section 2. The outputs guard ends it after
   500 ms (`outputs_guard_timeout_ms`), writes the safe outputs and systemd restarts it; record the
   `outputs guard:` line of `journalctl -u lawnberry-outputs-guard`. No E-stop is latched. The
   software watchdog that latches it (`watchdog_timeout_ms`) is not reached this way.

**Pass.** Breach to blade stop under 200 ms; the watchdog stop lands and is measured.

| Measurement | Threshold | Instrument | Measured | Date | Operator | Pass |
|---|---|---|---|---|---|---|
| Tilt angle at breach | recorded | tilt table | | | | n/a |
| Breach to blade relay de-energised | < 200 ms | | | | | |
| Hung backend to safe outputs | measured, as section 2 | | | | | |

## Section 8: the OEM seat / operator-presence circuit (stage 1, stage 2)

**Blocked on D-04**; the owner chose "measure it first, then rule" (R16) and deferred the
inspection on 2026-12-04. The criteria file's facts to keep in mind: the Toro manual for the 50 in
model states the engine shuts off within 1 second when the levers are out of PARK and the operator
rises; the owner reports the seat input on this mower always reads occupied. That is a reported
condition, not a working interlock.

1. Stage 1: measure the circuit's actual electrical state with a meter, seat empty and seat
   occupied, and record both. Keep the owner's report and the instrumented result separate.
2. Stage 2, engine idling, wheels lifted: observe the OEM 1-second cutoff before any decision to
   defeat it.
3. The seat signal is never counted as a heartbeat, an operator-presence sensor, an E-stop channel
   or proof that the area is clear. Whichever way the owner rules, it is paired with the
   attestation gate (section 6) and never replaces it.

| Measurement | Result | Instrument | Date / operator |
|---|---|---|---|
| Seat circuit, seat empty | | | |
| Seat circuit, seat occupied | | | |
| OEM cutoff when levers out of PARK and operator rises | | | |

## Section 9: blade interlocks and the reverse definition (stage 2; 3 if the blade is connected)

Reverse is **both** drive levers negative. One lever negative with the other at or above neutral
is a pivot turn made while otherwise mowing forward.

1. Blade relay on the analyser, blade disconnected unless section 12 allows connection.
2. With the blade commanded on, command a one-lever pivot: the blade does **not** disengage.
3. Command true reverse (both levers negative): the blade **does** disengage. Measure both
   levers crossing negative to the relay de-energised against 100 ms.
4. Blade-on is refused when: not authorised, the engine is not marked running, in reverse, or
   without the attestation. The engine-running mark comes from the INA3221 charging voltage (R19);
   its thresholds are measured on the mower, so until they exist the mark reads unknown and
   blade-on is refused on that row alone.
5. On the bench, confirm whether the OEM Reverse Operation System also cuts the blade in
   reverse. If it does, write down which of the two mechanisms is authoritative so the OEM one can
   never mask a software regression.

| Measurement | Threshold | Instrument | Measured | Date | Operator | Pass |
|---|---|---|---|---|---|---|
| One-lever pivot: blade stays engaged | stays | | | | | |
| Both levers negative to relay de-energised | < 100 ms | | | | | |
| Blade-on refused: not authorised | refused | | | | | |
| Blade-on refused: engine not marked running | refused | | | | | |
| Blade-on refused: in reverse | refused | | | | | |
| Blade-on refused: no attestation | refused | | | | | |
| OEM reverse system also cuts the blade? | recorded | | | | | n/a |

## Section 11: engine start, the software cannot crank (desk, stage 2)

The starter is manual-key only (R4): a person starts the engine with the key, levers in PARK, then
centres the levers and hands over. Software cannot crank the engine and must not offer to
(constitution 8.0.0, Principle VI).

1. Desk: the running tag has no crank. `curl -s http://127.0.0.1:8081/openapi.json | grep -ci starter`
   prints `0`, the dashboard `/tractor` page has no starter control, and `config/tractor.yaml`
   has no starter relay. A tag that still prints more than 0 predates the removal and cannot
   pass this item.
2. Stage 2: a person starts the engine by key at the mower. With the engine off and then running,
   record the battery voltage on INA3221 channel 3 (`GET /api/v2/power/channels`, the one wired
   channel; it reads `unavailable` while the INA3221 is not fitted) over a minute each. These are
   the measurements the owner needs to set the engine-running voltage and sustain time (R19); this
   page proposes no value.
3. An autonomous run requires the engine marked running first. Confirm that a mission start is
   refused while the mark reads unknown or off.

| Measurement | Result | Instrument | Date / operator |
|---|---|---|---|
| `openapi.json` mentions of the starter | 0 | `curl` then `grep -ci` | |
| INA3221 charging voltage, engine off (1 min) | | `GET /api/v2/power/channels` | |
| INA3221 charging voltage, engine idling (1 min) | | | |
| Mission start refused while the engine is not marked running | | | |

## Section 12: the blade engaged and disengaged by software (stage 3)

**Blocked on D-03.** The owner ruled (R5) a **parallel engaging contact**: software engages the PTO
with the OEM rocker OFF, and the OEM switch stops being an OFF control. That needs an
owner-approved electrical design for a contact that switches the PTO clutch circuit; none exists
yet (conflict C1 in [`docs/tractor-platform.md`](../tractor-platform.md)). Do not connect the blade
until it does. The owner's inspection of the automotive harness comes first (R15).

1. With the design approved and fitted, stage 3, deck guarded, nobody in the discharge zone:
   software engages the PTO and software disengages it, each observed physically and timed.
   Disengage is measured against 100 ms.
2. A reboot of the Pi, a restart of the backend and a recovery of the peer never re-engage the
   blade automatically. Do each, with the blade commanded on beforehand, and observe the PTO stays
   off.

| Measurement | Threshold | Instrument | Measured | Date | Operator | Pass |
|---|---|---|---|---|---|---|
| Electrical design approved by the owner (reference) | exists | n/a | | | | |
| Software engages the PTO (observed) | observed | | | | | |
| Software disengages, time to PTO off | < 100 ms | | | | | |
| Pi reboot does not re-engage | stays off | | | | | |
| Backend restart does not re-engage | stays off | | | | | |
| Peer recovery does not re-engage | stays off | | | | | |

---

## Sign-off

No item may be checked from simulation or unit-test evidence alone. When an item's rows pass, copy
the date, the operator and the **measured values** into the Sign-off table at the end of
[`docs/tractor-acceptance-criteria.md`](../tractor-acceptance-criteria.md) and attach the instrument
captures under `verification_artifacts/`. Do not tick that table from this page.

| Item | State after the session | Blocked on | Date | Verified by | Measured result (reference to the rows above) |
|---|---|---|---|---|---|
| 1 Software heartbeat failsafe | | D-01 kill lead inspection, R14 | | | |
| 2 E-stop effects | | | | | |
| 3 I2C fault injection | | open decisions 17, 18 | | | |
| 4 Per-actuator latency | | | | | |
| 5 Interlocked path only | | | | | |
| 6 Attestation gate | | R17 distance N | | | |
| 7 Tilt cutoff and watchdog | | open decision 9 | | | |
| 8 Seat / OPC circuit | | D-04 | | | |
| 9 Blade interlocks and reverse | | R19 thresholds | | | |
| 10 Lever self-centring | | D-07 | | | |
| 11 Software cannot crank | | R19 thresholds | | | |
| 12 Software blade engage and disengage | | D-03, R5 design | | | |

## Undo: leave the machine as found

```bash
curl -s -X POST http://127.0.0.1:8081/api/v2/tractor/revoke
git -C /apps/lawnberry-pi status --short -- config/        # nothing left edited
```

Engine off and key out, blade disconnected again if it was connected, stands removed only when the
machine is at rest. `enabled: false` restored in `config/tractor.yaml` if it was turned on for the
session, then `sudo systemctl restart lawnberry-backend`: until then the running backend keeps the
platform on (`GET /api/v2/tractor/state` must read `"enabled": false`). The session record (tag,
config diff, instruments, rows) is filed under `verification_artifacts/`.
