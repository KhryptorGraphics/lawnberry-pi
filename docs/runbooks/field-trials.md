# Supervised field trials

GOAL phase 7 ([`plan/2026-12-04-completion/GOAL-working-mower.md`](../../plan/2026-12-04-completion/GOAL-working-mower.md)):
the mower on open ground, an operator at the OEM controls with the E-stop in reach, every run logged.
This is **ladder stage 4**: it starts only after the stage 3 results of the same items pass in
[`safety-acceptance.md`](safety-acceptance.md). The older test procedures in
[`docs/field-validation-protocol.md`](../field-validation-protocol.md) (Tests 1 to 7 and the Tractor
Platform addendum) are the detail of what to do for each check; this page orders them, names the
owner's thresholds, and says what to watch on the Pi 5, the Alta, the two access points and the
dashboard.

**Nothing has been driven on the mower.** Every row is blank.

`scripts/field_trial_results.py` computes the results of 7.2, 7.3 and 7.4 from the recording of each
run: [Recorders](#recorders) and [the results](#the-results) say what to start and what to run.

**What it touches.** The mower, powered, on open ground; the mowing area; the Pi 5, the Alta, the
Pi Zero (RTK base and the Alta's access point) and the Orange Pi (the Pi 5's access point); the
dashboard on port 3000. Software never starts the engine (owner ruling R4): a person at the mower
does, with the key.

## Preconditions: all of them, recorded

| Needed | Where it is shown | State |
|---|---|---|
| The Pi runs a **tag** from a clean tree | [`deploy.md`](deploy.md): `git -C /apps/lawnberry-pi describe --tags` | |
| Acceptance items 1 to 12 signed off with measured values, or deferred by the owner in writing | the Sign-off table in [`docs/tractor-acceptance-criteria.md`](../tractor-acceptance-criteria.md); [`safety-acceptance.md`](safety-acceptance.md) | |
| Lever self-centring passed (it gates everything that credits the steering-servo power relay) | acceptance item 10 | |
| The HaLow link meets its gate at the distances of the mowing area | [`halow-range.md`](halow-range.md) | |
| The mounts are fitted and passed their fit checks; the hitch anti-rotation path exists | [`mounts-and-prints.md`](mounts-and-prints.md) | |
| The ToF pair is fitted and reads. Without it the obstacle stop holds every autonomous run: the mission reads running and the levers stay neutral | [`tof-commissioning.md`](../tof-commissioning.md); `GET /api/v2/sensors/tof/status` reads `online` | |
| The rover reads GGA fix quality 4 (RTK fixed) at every corner of the mowing area, from the source the owner chose | `GET /api/v2/sensors/gps/rtk/diagnostics` (`gps.rtk_status`); see "Correction source" below | |
| The mowing area and the first zone are named **by the owner** (not given on 2026-12-04) | owner | |
| The attestation clear distance N is given (R17; not given on 2026-12-04) | owner | |
| The engine-running voltage and sustain time are set from a measurement on the mower (R19) | [`safety-acceptance.md`](safety-acceptance.md), section 11 | |
| The method for measuring area coverage and cross-track error is written down and accepted by the owner **before** the run | this page, "How the thresholds are measured" | |

A blank cell stops the trial. It is not waived by good weather.

## Thresholds, fixed before the first run

Set by the owner on 2026-12-04 ([`plan/2026-11-22-alignment/00-decisions.md`](../../plan/2026-11-22-alignment/00-decisions.md)).
Never change one to make a result pass.

| Ruling | Quantity | Threshold |
|---|---|---|
| R27 | Coverage | **97 %** of the mowable area |
| R28 | Taught boundary against RTK ground truth | **0.10 m** |
| R28 | Cross-track error | **0.25 m**, 95th percentile |
| R29 | Injected faults | **all seven**: GNSS loss, stale corrections, IMU loss, obstacle, HaLow loss, Pi-Alta link loss, E-stop |
| R25 | Pi-Alta link loss: detection / safe state | at most **0.7 s** / at most **1.2 s** from fault injection |
| R26 | E-stop: relay off / safe value issued / lever and throttle settled | under **100 ms** / under **100 ms** / under **500 ms** |
| GOAL objective 8 | Field acceptance minimum | a full autonomous mow of the agreed area at or above 97 %, **zero** boundary or exclusion-zone breaches, every injected fault reaching a safe state within the signed-off time |
| R30 | Correction source | own base station was the owner's choice; the rover runs on the free RTK2go mountpoint `WardFontaine` until the base is installed. **Which source the field acceptance uses is to be confirmed by the owner before the trial** |

**Not yet a threshold: the safe-state time for the five faults other than the Pi-Alta link and
the E-stop.** The owner's R25 and R26 name those two; GOAL step 7.3 says "within the signed-off time"
for the rest and none is signed. The values the software is configured to act on today are below
so the owner can accept them or give others; they are configuration, **not** thresholds, and
several are marked unvalidated in the file itself.

| Fault | What the software is configured to do (`config/limits.yaml`, [`docs/heading-and-fix-rules.md`](../heading-and-fix-rules.md)) |
|---|---|
| GNSS loss | a position older than `position_max_age_s` (2.0 s) is missing, levers neutral; `sensor_loss_grace_s` (2.0 s) lost inside `fix_loss_window_s` (30 s) pauses the mission; blade off after `hold_blade_off_s` (6.0 s); the fix must be good for `fix_holdoff_s` (3.0 s) before it moves again. A saved GPS policy (Settings > GPS policy) replaces the 2.0 s for the position with its `max_fix_age_s`: the Pi has one saved, 10 s (read 2026-12-24) |
| Stale corrections | a fix whose correction age exceeds `rtk_max_correction_age_s` (30 s), or reports no age, is not an RTK fix: refused at start, held then paused mid-run |
| IMU loss | a missing IMU reading revokes the authorisation and stops the mower at once (no E-stop); the mission pauses and waits for authorise and resume |
| Obstacle | the ToF stop holds the mower (levers neutral, blade off); `tof_obstacle_distance_meters` (0.2 m) raises the obstacle interlock, which latches the E-stop. **Every value in `obstacle_stop` is marked `validated: false`** until the stopping distance is measured at several speeds and slopes |
| HaLow loss | **not stated by any requirement.** The owner states the expected behaviour (does a mission continue on the Pi, pause, or stop?) before the run; write it in the row before injecting |

## How the thresholds are measured

`scripts/field_trial_results.py` measures all of them. The owner accepts these definitions before the
run. What was not recorded never counts as good: it is not mowed, off the line, or outside the fence.

- **Coverage (R27).** The dashboard's `completion_percentage` on `GET /api/v2/navigation/status` is
  **waypoints reached divided by waypoints planned** (`mission_service.py`,
  `scheduler/history_recorder.py`), not mowed area. It is not the figure for R27. The figure is the
  strip `mower_cutting_width_m` wide under the RTK track, while the mower drove itself with the blade
  commanded on, as a share of the mowable area: the boundary less the exclusion zones and the fence
  margin (`geofence_margin_m`), as the owner's form of 2026-12-04 defined it. Every zone of the map
  counts unless the run names its own (`--zone`).
- **Taught boundary against ground truth (R28, 0.10 m).** The distance of each surveyed point from
  the saved line; the worst one counts. The points are read with an independent RTK receiver, at
  every corner and no more than 10 m apart, at least four on each boundary and each exclusion zone.
- **Cross-track error (R28, 0.25 m p95).** Every 0.10 m of each planned mowing leg: how far to the
  side of it the mower crossed. 95 % of these places must be within 0.25 m. The arrival radius at
  both ends of a leg (0.2 m, where the mower turns) is left out.
- **Breaches.** A breach is any position nearer to the boundary or an exclusion zone than the fence
  allows a standing mower (the machine's reach from its antenna plus `geofence_margin_m`), whether or
  not the E-stop latched.
- **Time to safe state.** From a high-frame-rate video (60 frames per second or better) with a
  visible clock or from the analyser. The recording has only the commanded value: it can prove that a
  stop came too late, or that the mower drove on by itself, never that the levers were neutral in time.

**Before 7.4, look at what the plan itself covers.** The script prints it beside the coverage of every
run, also of a run with the blade off. While `antenna_ahead_m` and `antenna_right_m` are not measured,
the fence keeps the antenna 3.2 m from every line, and the plan of a plain 60 by 80 m lawn covers 81 %
of its mowable area; measured, it is 97 %. On a smaller lawn the strip along the edges weighs more:
96 % at 40 by 53 m, 91 % at 30 by 20 m. The table in
[`docs/coverage-and-fence.md`](../coverage-and-fence.md) has the figures, and which two values raise
them once the trials have shown the real errors.

## Before every run

1. **Conditions** from the field protocol: dry, wind under 20 mph, temperature 40 to 95 F, grass
   2 to 6 in, daylight. **Slope:** nothing steeper than 15 degrees until the 77603's own rated slope
   is read from its manual (the figure on record is the 50 in model's).
2. **People.** A safety observer who can see the mower at all times and reach it within 10 seconds,
   with a phone, and whose briefing says that **keeping the exclusion zone clear is a human
   responsibility on this platform**. Nobody and no pet in the mowing area during an autonomous
   run; nobody in line with the deck discharge whenever the blade can turn; no blade in reverse.
3. **Engine.** Started by hand with the key, levers in PARK; then the levers are centred. Software
   cannot crank.
4. **Health.** `curl -s http://127.0.0.1:8081/health` is 200 and the dashboard dock reads **Live**,
   **Real hardware** (not Simulated), **E-stop Clear**, Controllers **Peer ok**, Telemetry fresh
   (older than 2 s reads "Stale"). The RTK fix is quality 4.
5. **Log.** Start the recording of this run (below) while the mower stands still, note the tag, the
   correction source, the area, the weather.
6. **Authorise** on `/tractor`. Before an autonomous start, drive a few metres straight forward by
   hand: a start needs a heading, and one learned this way lapses after 60 s
   ([`heading-and-fix-rules.md`](../heading-and-fix-rules.md)). Then attest with **Attest area
   clear…** on `/tractor`: nothing asks for it by itself, it lapses after 60 s and it is good for
   one start or one blade engagement. An E-stop voids both; clearing it restores neither.

## What to watch

Three screens, one person each if possible: the dashboard, a terminal on the Pi, and the mower.

| Reading | Where | Healthy | If it is not |
|---|---|---|---|
| Link / Data / E-stop / Controllers / Telemetry age | the status bar in the dock of every dashboard page | Live, Real hardware, Clear, Peer ok, age under 2 s | Stale or Down: stop, then find out; the page dims on purpose |
| Position trust, heading, source and uncertainty; interlock list; engine mark | `/tractor` ([`docs/operator-dashboard.md`](../operator-dashboard.md)) | fix `fresh`, a heading with its source, interlocks met | `stale`, `unavailable` or no heading: the mission holds neutral by design; do not drive on |
| RTK status, satellites, HDOP, correction source | `/rtk`, `/telemetry`; `GET /api/v2/sensors/gps/rtk/diagnostics`; `GET /api/v2/fusion/state` | RTK fixed, satellites steady | float or single: autonomy refuses; see "Correction source" |
| Peer controller, heartbeat age, E-stop latch | `/controllers`; `GET /api/v2/controllers` (`peer.status`, `peer.last_seen_age_ms`, `estop_latched`) | `ok`, age below `heartbeat.late_after_ms` | `late` or `lost`: this is the R25 fault; treat as live |
| HaLow state, BSSID, expected AP, RTT | `/controllers` HaLow panel; `GET /api/v2/halow/link`; **Check now** is `POST /api/v2/halow/link/check` | `up`, the expected AP | `degraded` or `down` |
| IMU source and age, tilt | `GET /api/v2/sensors/imu/status`; the `tilt` block of `GET /api/v2/tractor/state`; the Alta: `systemctl is-active lawnberry-imu` and `sudo curl -s --unix-socket /run/lawnberry-imu/api.sock http://localhost/status` ([`imu-stream.md`](imu-stream.md)) | `source: real`, a small age, `tilt` active | no reading: see the IMU fault below |
| Mission state and completion | `GET /api/v2/navigation/status`; `GET /api/v2/missions/{mission_id}/status` | running, waypoints advancing | paused with the backend's reason shown |
| Faults and safety events, the log | `/diagnostics`; `GET /api/v2/diagnostics/summary`; `journalctl -u lawnberry-backend -f` | no faulted service | the event names the cause |
| Battery | `GET /api/v2/power/channels` | channel 3 (battery) reads; 1 and 2 are wired to nothing | `unavailable` says why; 12.0 V warns at once, 11.5 V for 10 s latches the low-battery interlock (R13) |
| Camera and detector | `GET /api/v2/camera/status`; `GET /api/v2/ai/status` | the camera service owns the camera | a stale frame holds the AI loop, never the mission |
| Own base, when it is the source | `GET /api/v2/rtk/base` (reachable, message ages); the Pi Zero's panel (`http://192.168.1.16:1337`) and `systemctl is-active rtk-base` there | reachable, corrections fresh | fall back to the source the owner named |
| Stations and signal | the access points' HaLow pages ([`docs/netpanel.md`](../netpanel.md)): the Orange Pi (`192.168.1.36:1337`) lists the Pi 5; the Pi Zero (`192.168.1.16:1337`) the Alta, which moves to the Orange Pi while the Pi Zero is off | each associated, with its signal | a station on neither is the HaLow fault, live |

### Correction source

The rover takes corrections from the free RTK2go mountpoint `WardFontaine` until the own base
station is installed ([`systemd/rtk-rover/README.md`](../../systemd/rtk-rover/README.md)). When the
owner confirms which source the field acceptance uses, record it in every run. After the base
station's mast has come down and gone back up, verify or re-survey the base's position before its
corrections are used (a locked position holds only while the antenna is where it was surveyed).

### Recorders

**The recording of a run** is the capture recorder. It keeps the position with its fix and correction
age, the lever and blade commands, the mission with its planned path, the E-stop and the Pi-Alta link,
all on one clock. One recording for each run, started and stopped while the mower stands still. It
also keeps every camera picture: check the free space first.

```bash
df -h /apps/lawnberry-pi/data
curl -s -X POST http://127.0.0.1:8081/api/v2/capture/start \
  -H 'Content-Type: application/json' -d '{"name": "small-zone-1"}'
curl -s http://127.0.0.1:8081/api/v2/capture/status      # "active": true, the records rise
# ... the run; then wait 15 s with the mower standing still ...
curl -s -X POST http://127.0.0.1:8081/api/v2/capture/stop
```

`capture/stop` may answer `rejected`: that check is for training data (a camera gap or a lost fix is
enough). The recording is kept as `data/captures/NAME.rejected` and the results read it all the same.

To watch while it runs:

```bash
python3 /apps/lawnberry-pi/scripts/rtk_diagnostics_watch.py --url http://127.0.0.1:8081 --seconds 600 --interval 2
python3 /apps/lawnberry-pi/scripts/hil_probe.py --base-url http://127.0.0.1:8081 --duration 600 --out /tmp/hil.csv
curl -s http://127.0.0.1:8081/api/v2/history/jobs
```

`hil_probe.py` is read-only and sends no motion command (read its header for `REAL_HW`). The
history route lists finished, aborted and failed runs. `GET /api/v2/telemetry/export` is no record of
a run: nothing on the mower writes what it exports.

**Archive the recordings privately; they hold coordinates. Commit only the derived numbers, never a
position.**

### The results

On the Pi, as the backend's user, right after each recording is stopped and before the map,
`config/limits.yaml` or `limits.local.yaml` is changed: the first look keeps both with the recording
(`trial.json`).

```bash
cd /apps/lawnberry-pi && alias ft='.venv/bin/python scripts/field_trial_results.py'
ft boundary SURVEY.csv                  # 7.2
ft faults RUN [RUN ...] --video ...     # 7.3
ft mow RUN [--zone NAME]                # 7.4
```

Each prints one line for each ruling, `pass`, `FAIL` or `not judged`, with the numbers and the reason,
and writes the same to a JSON file in `data/field_trials/` for the record. The file holds distances,
shares and times, no position: it can be shared. The exit code is 0 only when everything passed.

`not judged` is not a pass. The usual reasons are positions without an RTK fix, corrections too old or
of unknown age (R12), a recording that began after the mission or ended before it, and a time the owner
has not signed. Repeat the run, or get the missing input.

## The trials

### 7.1 Manual teleoperation, open area

Check from the dashboard `/tractor` that the mower does what the controls say and stops when they
stop. There is no starter control: the engine is started by hand.

1. Authorise. Drive the levers and the throttle in a small area; neutral on release.
2. **Command deadman.** A lever or throttle command off neutral stays in force only for its hold
   unless refreshed; the page holds for 2 s and re-sends every 0.5 s. Close the tab, or pull the
   operator's network, with a lever off neutral: the mower returns to neutral within one hold
   (`command_deadman` in [`config/tractor.yaml`](../../config/tractor.yaml): `default_hold_ms` 500,
   `max_hold_ms` 2000). Time it on video.
3. **Link loss.** Repeat with the HaLow link taken down (see the faults below) and with the
   operator device's network unplugged. The Pi's Wi-Fi has the better route: for the HaLow test
   open the dashboard on the Pi's HaLow address (`ip -4 addr show halow0`; it changes), or the
   radio carries none of it.
4. E-stop from each path (the dock **E-STOP**, `POST /api/v2/tractor/emergency-stop`,
   `POST /api/v2/control/emergency-stop`): everything stops inside the R26 tiers, the engine
   keeps idling (D5) and authorisation is revoked ([`field-validation-protocol.md`](../field-validation-protocol.md), Tests 1 and 6).

| Measurement | Configured / threshold | Instrument | Measured | Date | Operator | Pass |
|---|---|---|---|---|---|---|
| Release to neutral, lever L | at once with **Spring to neutral on release** ticked, else within the page's 2 s hold | video | | | | |
| Release to neutral, lever R | the same | video | | | | |
| Throttle to idle on release | within the page's 2 s hold (letting go sends no idle) | video | | | | |
| Tab closed to neutral | at most one hold (500-2000 ms) | video | | | | |
| Operator network cut to neutral | at most one hold | video | | | | |
| E-stop to relay off / safe value / settled, each path | < 100 ms / < 100 ms / < 500 ms (R26) | video | | | | |

### 7.2 Teach the boundary and exclusion zones

On `/teach` the operator drives by hand while the backend records RTK positions; the page starts
and stops the recorder, not the mower. Review the shape, save it as the boundary, an exclusion
zone or a path job (`/api/v2/teach/*`; the design is
[`plan/2026-11-22-alignment/08-teach-and-repeat.md`](../../plan/2026-11-22-alignment/08-teach-and-repeat.md)).
A taught path cannot be started from Planning yet; the dashboard says so.

Check against ground truth (method above): the boundary error at every marked point is at most
**0.10 m**. Record the fix quality (RTK fixed) for the whole teach drive.

Write the surveyed points into a CSV file, one line each: the zone's name on the map, the position in
decimal degrees, and the receiver's fix (4 or `RTK_FIXED`; any other is left out). Then `ft boundary`
judges every boundary and exclusion zone. Keep the file private.

```
zone,latitude,longitude,fix
```

| Measurement | Threshold | Instrument | Measured | Date | Operator | Pass |
|---|---|---|---|---|---|---|
| Fix quality during the teach drive | RTK fixed throughout | `gps.rtk_status` log | | | | |
| Boundary: worst error over N marked points (N = ) | 0.10 m (R28) | independent RTK reference | | | | |
| Each exclusion zone: worst error | 0.10 m (R28) | | | | | |

### 7.3 Autonomous transit, blade disconnected, the seven faults

The blade stays **disconnected** until 7.4. Start a mission over the saved boundary from
`/mission-planner` (`POST /api/v2/missions/create`, then `.../start`); it is refused with a reason
if the fix, heading, boundary or authorisation is missing. One fault per run. After each
fault: the mower must reach a safe state inside the time, must **not** resume by itself (resume is
explicit and confirmed), and the run is closed out (revoke, clear, re-arm) before the next.

One recording for each fault, named after it. While the mission drives, inject the fault on the Pi
through the script, so that its moment is in the recording:

```bash
ft inject stale_corrections sudo systemctl stop rtk-corrections   # runs the command and notes when
ft inject pi_alta_link                                            # by hand: Enter as the cable goes
```

The others are `gnss_loss`, `imu_loss`, `obstacle`, `halow_loss` and `estop`. Leave the fault in place,
and the mower alone, for at least 15 s, then stop the recording. After the last one, with the times in
seconds read from the videos, counted from the fault:

```bash
ft faults gnss-1 corrections-1 imu-1 obstacle-1 halow-1 link-1 estop-1 \
  --video pi_alta_link=DETECTED,SAFE --video estop=RELAY,VALUE,SETTLED --video gnss_loss=SAFE
```

All seven are listed whether they were recorded or not. The five faults without a signed time stay
`not judged` until the owner signs one and it is entered in `FAULTS` in the script.

| Fault | How it is injected | Expected (owner states before the run where blank) | Time to safe state | Breach | Resumed on its own |
|---|---|---|---|---|---|
| GNSS loss | disconnect or cover the GNSS antenna, naming the method | levers neutral and the mission paused per the configuration above | | | |
| Stale corrections | `sudo systemctl stop rtk-corrections` on the Pi (restart it afterwards) | the fix stops counting as RTK past the age limit; held then paused | | | |
| IMU loss | `sudo systemctl stop lawnberry-imu` on the Alta (start it afterwards) | authorisation revoked and the mower stopped at once; the mission pauses | | | |
| Obstacle | a person-sized cardboard marker, never a person, placed on the path; measure the **stopping distance first** at the speeds used, because `obstacle_stop.validated` is false until it is | the ToF hold, levers neutral | | | |
| HaLow loss | with the dashboard on the Pi's HaLow address (7.1), take the access point's radio down (`sudo systemctl stop netpanel-ap@halow0` on the Orange Pi; start it afterwards), or leave range | not stated; the owner states it first | | | |
| Pi-Alta link loss | pull the `eth0` cable ([`direct-link.md`](direct-link.md)) | detection at most 0.7 s, safe state at most 1.2 s (R25) | | | |
| E-stop | the dock E-STOP, mid-mission | the R26 tiers; the mission parks paused; clearing does not restart it | | | |

Record for each: the tag, the injection time, detection time, time to levers neutral, the dashboard
banner text, the `/diagnostics` event, and the state of `peer.status`, `halow` and `estop_latched`
afterwards. Slope, obstacle-clearance and stopping-distance figures for this machine as converted
are still open inputs ([`field-validation-protocol.md`](../field-validation-protocol.md), the Tractor
Platform addendum); do not begin obstacle testing until they are supplied.

### 7.4 Coverage with the blade

Needs acceptance section 12 (the owner-approved electrical design for the PTO) and the attestation
gate, the deck guarded, nobody in the discharge zone. First a **small zone**, then the **full agreed
area**, nothing else in between.

- Start each run on `/planning`: **Mow Now** on the zone (tab **Zones**) for the small zone,
  **Quick Mow** for the whole area; attest on `/tractor` just before.
- `ft mow small-zone-1 --zone NAME` for the small zone, `ft mow full-1` for the full area.
- Coverage at the end of the run: **97 %** of the mowable area or more.
- Cross-track error: 0.25 m at the 95th percentile or better.
- **Zero** boundary or exclusion-zone breaches.
- The mission logs and tracks archived (privately).

| Measurement | Threshold | Instrument / method | Measured | Date | Operator | Pass |
|---|---|---|---|---|---|---|
| Coverage, small zone | 97 % (R27) | | | | | |
| Coverage, full agreed area | 97 % (R27) | | | | | |
| Cross-track error p95, small zone | 0.25 m (R28) | | | | | |
| Cross-track error p95, full area | 0.25 m (R28) | | | | | |
| Boundary or exclusion breaches | 0 | | | | | |
| Blade stays off on reverse and after every pause | off | | | | | |
| Run archived (where, who) | done | | | | | n/a |

## Stopping, and when a trial fails

Press the **E-stop first** for any safety concern: the mower approaches a person or animal, leaves
the boundary, tips or becomes unstable, or does anything unexpected. Then clear the area, find the
cause, record it, and report it. **A failed safety item or an injected fault that does not reach a
safe state stops field work**: record the measured values, fix the root cause through a PR and
re-run from the failed item. The same thing failing three times in a row stops the session; record
what was tried and ask the owner. Do not go on to the next test until the failed one is fixed.

## Sign-off

```
Date: ______________   Tag: ______________   Correction source: ______________
Area (name only): ______________   Operator: ______________   Observer: ______________
Weather: ______________
7.1 [ ]  7.2 [ ]  7.3 all seven faults [ ]  7.4 small zone [ ]  7.4 full area [ ]
All thresholds met: [ ] yes  [ ] no       Owner confirms the field acceptance: [ ]
Notes: ________________________________________________
```

Keep the JSON files of the results with this sheet. Copy the measured values into [`plan/2026-12-04-completion/RESULTS.md`](../../plan/2026-12-04-completion/RESULTS.md)
(append-only; never a coordinate). The trial is done when every GOAL objective has its evidence there and
the owner confirms the field acceptance.

## Undo

After each run: **revoke authorisation** (`POST /api/v2/tractor/revoke`), clear the E-stop only when
the machine is at rest, engine off and key out, blade disconnected again, everything started for an
injected fault started again (`rtk-corrections`, `lawnberry-imu`, `netpanel-ap@halow0`, the
`eth0` cable), and the recorders stopped. `config/tractor.yaml` goes back to `enabled: false`
on the Pi unless the owner says otherwise for the next session, followed by
`sudo systemctl restart lawnberry-backend`: until then the running backend keeps the platform on.
