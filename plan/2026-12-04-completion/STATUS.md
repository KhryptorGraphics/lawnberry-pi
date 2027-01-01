# Completion status: 2026-12-24

**Since then (2026-12-29):** #83 to #93 are merged. The Pi 5 runs `v3.1.0-rc5`; the Alta runs `v3.1.0-rc3` with the
repository's stereo relay and the clock setting of rc4. The yard detector's training has ended: its best round is converted
for the Hailo-8L and was scored on the Pi's chip, and it is installed nowhere. The ground-type model's first training has
ended; it is scored on held-out pictures and runs nowhere. The Pi 5 lost its power twice (27 and 28 December), and its daily
package update restarts the mower's services (`RESULTS.md`, last five sections). The rest of this page is of 24 December.

Where the project stands on 2026-12-24, written from `main` (`cca58921`), the tags up to
`v3.1.0-rc2`, `RESULTS.md`, the journal and what was read on the boards today between 06:30 and
08:05 UTC. It replaces the status of 2026-12-07.

**What is true in one paragraph.** `main` holds everything merged since `v3.0.0`, up to pull request
#82: the fixes from two reviews of the code, a lost Libre Alta stops the mower (R36), one guard for
everything that drives by itself, a fence that holds the whole machine, an outputs guard for a hung
or dead backend, the code for a yard detector and an operations page. `v3.1.0` is not tagged: the
Pi 5 runs the release candidate `v3.1.0-rc2` and the Alta `v3.1.0-rc1`. **Nothing has been driven,
cut or measured on the mower.** The tractor platform is `enabled: false`, so the software drives no
lever, throttle or blade. Both controllers hold a latched fault until a person re-arms them. The
yard detector is still in training on the Thor, until about 27 December; there is no result and no
yard model runs on any board. The rover has no RTK fix. There are two HaLow access points, one for
the Pi 5 and one for the Alta.

## What landed since `v3.0.0`

Squash merges on `main`, from `git log`. `v3.0.1` (2026-12-08) holds #65 to #69; the later ones are
in no final tag yet. (#61 to #64 are part of the `v3.0.0` tag.)

| PRs | What |
|---|---|
| #65, #66, #67, #69, #70, #71 | records: `v3.0.0` and `v3.0.1` deployed, the Pi 5's software I2C bus, the Alta detector's 30 minutes, the Pi Zero's radio |
| #68 | the VLA reads the USB stereo camera's left eye |
| #72, #73 | netpanel: a base-station dashboard, RTK start at boot on or off |
| #76 | detector trainer: resume, receipts, recipe checks |
| #77 | stereo camera controls written on every open; a relative depth view on the dashboard and pi5panel; the tilt monitor also runs with the platform disabled |
| #79 | interlock events reach `SafetyMonitor` again on the default platform |
| #80 | `scripts/capture_yard_frames.py`, camera frames for detector training |
| #81 | base station: one-piece round-pole box, 4 in power box, longer mast |
| #82 | two reviews (12 faults of the software, 12 of perception) closed in code; R36; the outputs guard; one guard for every mover; the fence for the whole machine; lever calibration; return home to the saved Home; mowing zones and exclusions; one list of 61 classes; a stereo depth guard; operations page; cut-line view |

Not merged, open on 2026-12-24: #59 (draft, Pi Zero HaLow files), #74 (netpanel re-pointed at the
Pi Zero), #75 (the two access points) and #78 (tilt tests on the default platform), which GitHub all
reports as conflicting with `main`; also the old drafts #16 and #17 (agent tooling, not requested).

What behaves differently at the mower is in `docs/RELEASE_NOTES.md`, entry `v3.1.0`.

## Device state, 2026-12-24 (read on the boards)

**Pi 5** (`192.168.1.60`, `10.73.56.1` on the link). Runs `v3.1.0-rc2`, no change to a tracked file
(untracked backup copies of earlier hand edits remain). Backend, outputs guard, camera, web server,
panel, remote access, the backup and certificate timers, `gpsd`, the GNSS bridge and the correction
client are active, the services without a restart; `lawnberry-health` is disabled, as before.
`/health` answers 200 with `degraded`: the power monitor is switched off. The platform is
`enabled: false`, not authorised, engine off, blade off. The tilt monitor runs
(`tilt_protection_active`, the Alta's IMU fresh to 0.02 s, inside the 30 deg limit). The heartbeat
is `ok`, the failover state `fault_latched` (`peer_reported_fault`): it needs a re-arm. Both stereo
eyes and the Pi Camera give lit pictures. The Hailo runs the COCO `yolo26s` (`zoo-yolo26s-coco`,
live). Stereo depth from the Thor is offline, and the vision guard gives no verdict because the
mower's front edge is not measured. GPS: **no RTK fix**; between no fix (0 satellites) and a plain
fix with 3 to 5 satellites during the reads (the journal of 2026-12-23 records the rover's antenna
as unplugged); corrections from a public RTK2go base are arriving. HaLow: `up` on the Orange Pi's
network, the access point and the house router both answer. `/dev/i2c-3` exists; the ToF pair is not
fitted, the power monitor is off and no environmental sensor is declared. 72 C, the firmware has
recorded the soft temperature limit since boot (`0x80000`), and no fan is connected.

**Libre Alta** (`192.168.1.63`, `10.73.56.2` on the link). Runs the code of `v3.1.0-rc1` (48 Python
files compared, all equal to the tag and to `main`). The IMU sender, the heartbeat agent, the NPU
detector, the panel, the HaLow client and its watchdog are active and enabled, without a restart.
The detector runs COCO SSDLite MobileDet on the NPU at 5.0 frames/s (p95 44 ms); the cut line is
installed and switched off (`"cutline_model": ""`). The agent only reports (`observe`) and holds a
latched fault (`peer_timeout`). HaLow: station of the Pi Zero (`pizero-halow`). Hardware watchdog
60 s (R31). The Pi Camera's stream is relayed by the hand-installed `lawnberry-video-relay`; the
repository's `stereo_relay` is not installed.

**Orange Pi 4 Pro** (`192.168.1.36`). The Pi 5's access point, `orangepi4pro-halow0`: it answers the
Pi over the radio (8 ms). Its panel answers on :1337; nothing behind the sign-in was read.

**Pi Zero 2 W** (`192.168.1.16`). The Alta's access point, `pizero-halow`, and the own RTK base. Its
panel answers on :1337; nothing behind the sign-in was read. The journal of 2026-12-23 records that
the base has no satellites (antenna unplugged) and moves to a new place, so it needs a new position
there; until then the rover stays on RTK2go.

**Thor** (`192.168.1.64`). The yard detector is in training (`thor-real-v2` active, to end about
27 December); `thor-final-hef` waits for it and converts it. Neither the stereo depth service nor
the recording receiver is installed, so the Pi's uploads have nowhere to go. GR00T N1.7, Cosmos and
3DGRUT have not run there since 23 December (`docs/autonomy-toolchain-matrix.md`); the owner asked
on 24 December for them back, and the restore from the backup was under way at 08:00 UTC, unchecked.

**Deployed:** `v3.1.0-rc2` on the Pi 5, `v3.1.0-rc1` on the Alta. **Not deployed:** `v3.1.0`; a
yard model on any board; the cut-line model; the Thor's stereo depth service and the Alta's stereo
relay.

## Owner items still open

Features gated on these show "not decided" or "not fitted"; nothing guesses them. The open decisions
are listed in `docs/tractor-platform.md` (numbers in brackets), the rulings in
`plan/2026-11-22-alignment/00-decisions.md`.

1. **The C-12 replacement rule.** The owner overruled the 7.0.0 blade-interlock wording on
   2026-12-04 and has stated no replacement; constitution 8.1.0 keeps it pending.
2. **Attestation distance N** (R17). `attestation_clear_distance_m` is `null`, so blade-on and every
   autonomous start are refused.
3. **The mowing area** and first zone, for the field trials.
4. **Mower inspections** (deferred by the owner on 2026-12-04): serial number and engine suffix,
   converter labels, kill lead, PTO switch, relay harness, lever self-centring, seat circuit.
5. **The Alta's relay pins and I2C bus** (6). Until then the Alta has no outputs, and a dead Pi
   leaves the throttle where it was (R6).
6. **Engine-running voltage** (R19, 10). `engine_running_voltage` and `engine_running_sustain_s` are
   `null`, so blade-on and missions are refused until they are measured.
7. **The blade engaging contact** (C1, R5; 8). Its electrical design needs the owner's approval
   before software may engage the PTO.
8. **Field acceptance's RTK source** (R30): the own base or a public one.
9. **The IMU-loss ruling's wording.** The code cites R29 for "revoke and stop, no E-stop latch";
   `00-decisions.md` records R29 as the fault list only.
10. **The engine-kill relay at an E-stop** (22). The stop paths drop it, D5 lets the engine run on.
    To settle before wiring it.
11. **May a camera stop the mower** (20). The stereo guard and the pauses of the Thor's plan are
    built; they are off until measured or enabled.
12. **Should a short wait of the Thor revoke the authorisation** (21). Every pause does today.
13. **Where the temperature sensor sits** (23): a high reading ends a run.
14. **Rain and a return to base** (24): rain refuses a mission, not a return.
15. **Small lawns** (25): the edge strip by hand, or tighter margins once trials show the errors.
16. **The drive model's teacher** (26): how two levers become steering and throttle, and the
    `msgpack` libraries that pictures in a recording need.
17. **The approach tests** (R34): approved once the camera is mounted; on a hand-pushed cart not
    yet. No yard detector goes live without them.
18. **A freeze of the Alta on purpose**, with the owner beside the board (R31).

## Settled since 2026-12-07

| Item of the last status | Settled by |
|---|---|
| Pi Zero radio | a Heltec HC01P card on the Seeed carrier: the Pi Zero is an access point (#71) |
| Pi Zero replaces the Orange Pi | two access points instead: the Orange Pi for the Pi 5, the Pi Zero for the Alta and the RTK base (`docs/halow-topology.md`, R32) |
| Base position on the Zero | locked there on 2026-12-09 from the rover's RTK fix, instead of the Orange Pi's saved one (`RESULTS.md`, WP7.2-4); the base moves again (below) |
| Pi 5 backup, certificate and remote-access units | enabled, and active today |
| Alta detector at boot | enabled, and running today |
| `v3.0.0` | deployed, then `v3.0.1`, `v3.1.0-rc1` and `-rc2` |
| Which camera feeds the VLA | the USB stereo camera's left eye (`v3.0.1`) |
| Whether losing the Alta stops the mower | yes, R36 (#82) |
| Where the final model is converted for the Hailo | on the workshop's processor, R33; scoring it on the Pi's chip, R35 |

## Needs the machine, the bench or the field

- The bench measurements of `docs/tractor-acceptance-criteria.md` (70 of its 71 boxes are unchecked)
  and `docs/production-readiness-validation.md`, run from `docs/runbooks/safety-acceptance.md` and
  `bench-bring-up.md`; the supervised trials from `field-trials.md`; the HaLow range test from
  `halow-range.md`.
- Before the platform can be enabled: the lever calibration (`bench-bring-up.md`, step 5; the Pi
  has no `config/tractor.local.yaml`), and the PCA9685, INA3221 and BME280 on GPIO22/23 (R22). The
  ToF pair is not fitted either.
- To measure on the mower: the antenna's place and the front edge (`docs/coverage-and-fence.md`;
  until then a 20 x 16 m lawn is 37 % mown, 86 % after), the camera mounts and the stereo pair
  (`scripts/camera_calibrate.py`, `stereo_calibrate.py`, `stereo_geometry.py`), the Sense HAT's
  mounting matrix (identity placeholder), the engine-running voltage, the battery under load (R13,
  `config/limits.yaml`), stop distance and lever travel.
- Stop times with real outputs. So far simulation: the outputs guard wrote safe outputs at most
  554 ms after a hang and 69 ms after a kill; with backend and guard hung together it took 758 ms,
  over the 700 ms that R25 leaves. The 200 pulled cables of R36 were over loopback.
- The tilt cutoff, the IMU-loss stop and the watchdog are tested in simulation, not on the mower.
- The PCA9685 read-back and RESTART are checked only against a fake bus.
- Perception: the yard detector (training, conversion, approach tests); the cut line has not learned
  this lawn (`docs/runbooks/cutline-data.md`); the Alta detector's person-or-pet check (the Pi Camera
  picture is no longer black); no VLA model exists, and training one needs real mow data.
- The RTK base: antenna, a new position after its move (`docs/runbooks/rtk-base.md`, "When the base
  moves"), then the rover's cutover. The rover's own antenna.
- A fan for the Pi 5 (`hardware/mounts/carrier_77603/README.md` plans an Active Cooler).
- Prints: no print, fit or load test of this revision of the base-station parts is recorded, and the
  clamps and box-to-clamp joint are not checked for the mast's 48 N m in a 35 m/s gust: take the mast
  down ahead of high winds. Mounts per `hardware/mounts/INSTALL.md` and
  `docs/runbooks/mounts-and-prints.md`.

## Found, not fixed

- **The kill relay is never energised.** `relays.engine_kill` (GPIO 20) exists and every stop drops
  it, but nothing sets it (item 10).
- **R13 as built.** 11.5 V sustained for 10 s latches the low-battery interlock; 12.0 V only logs a
  warning (`backend/src/safety/live_triggers.py`), while the constitution's acceptance row says each
  is sustained.
- **After a stall the Sense HAT's yaw returns only once the gyro offset is learned again**, which
  needs a still second (`alta_imu/tilt.py`, `backend/src/drivers/sensors/lsm9ds1.py`). Whether an
  idling engine allows one is not measured.
- **The README's licence**: it names MIT and the repository has no `LICENSE` file.
- **Stale text, not changed here:** `AGENTS.md` and the constitution's open gaps say the tilt
  monitor does not start while the platform is disabled; since #77 it does (`backend/src/main.py`).
  `docs/tractor-platform.md`: rows 3 and 4 (relay and multiplexer supply open, against R21), row 17
  (no `/dev/i2c-3` on the Pi), row 18 (the Sense HAT on the Pi, pins in `known_conflicts`; the list
  is empty), "no REST route yet" for the Thor link, and the starter in the route list, the Thor
  section and row 15. The constitution quotes 559 ms and 88 ms where the acceptance table has 554 ms
  and 69 ms. `RESULTS.md` (2026-12-08) asks for `bcf_mf08551.bin` on the Pi Zero's card, and
  `systemd/halow-pi5/morse.conf` records that file as killing transmit on that card model.
  `config/hardware.yaml` still names a starter.
- Not re-checked today: `tests/integration/test_connection_guard_e2e.py` (socket-flood timing)
  failed once under heavy parallel load on 2026-12-04 and passed on rerun.
