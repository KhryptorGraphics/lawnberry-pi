# Completion status: 2026-12-07

Where the project stands on 2026-12-07, written from `main` (`1681f3ef`), the tag `v3.0.0`,
`RESULTS.md` and what was read on the boards today. It replaces the status of the
2026-12-04 integration, which said nothing had been deployed.

**What is true in one paragraph.** Every software work package of the completion plan is on
`main`: the owner's rulings of 2026-12-04, the IMU on the Libre Alta, the direct Ethernet link,
the Alta's NPU detector, the three admin panels, the own-RTK-base path, the HaLow topology, the
stereo camera, the runbooks and constitution 8.1.0. The Pi 5 runs `v3.0.0`. **Nothing has
been driven, cut, printed or measured on the mower.** The tractor platform is `enabled: false` on
the deployed Pi, so its safety monitors are not running there. The bench measurements, the field
trials and the owner items below are still open. There is **no HaLow access point** right now.

## What landed on `main`

Squash merges, grouped by the work packages (WP) of the completion plan the owner approved on
2026-12-07. Titles are from `git log origin/main`.

| Work package | PRs | What |
|---|---|---|
| Leftovers and setup | #26 | a restarted yaw gets its own heading reference |
| | #27 | `admin`/`admin` is no longer a login |
| | #28 | the three boards captured before any change (`docs/device-captures.md`) |
| | #30 | the secret scanner excuses the panel's fetch credentials mode, and `docs/secret-scanning.md` |
| WP1 direct Ethernet link (R20) | #35 | the Pi 5 and the Alta on one /30, `systemd/controller-link/` |
| WP2 IMU on the Alta | #29 | the Sense HAT moves to the Alta (`alta_imu/`), the Pi reads its sealed stream (`remote-udp`), IMU loss is a safe state (revoke and stop, no E-stop latch), the altapanel IMU tab |
| WP3 heartbeat over Ethernet | #49 | the heartbeat runs on the link; the Alta keeps its fault latch in `StateDirectory` |
| WP4 NPU detector (R18) | #36, #41 | the Alta's detector on its NPU, and the Pi's side (frame route, receiver, `/api/v2/ai/detectors`); advisory only |
| WP5 panels in the repository | #33 | netpanel (altapanel arrived with #29) |
| WP6 Pi 5 panel | #50, #55 | `pi5panel`, and its Vision tab for the stereo camera |
| WP7 RTK own base (R30) | #32, #51, #57 | `/api/v2/rtk/base`; the rover can take the own base and the base installs from the repository (`--role rtk-base`, `--role rtk-rover`); `RTK_BASE_RECEIVER` and `RTK_BASE_UART_HOLD_GPIO` |
| WP8 rulings and safety gaps | #31 | R13 battery and temperature from live readings, start gates, R1 telemetry rate |
| | #34 | R4/R19 software cannot crank, R23/R14 kill relay and PTO pin |
| | #40 | R12 correction age for every RTK fix, R2 Python 3.12 CI, `not_fitted` health, dead surface removed |
| | #43 | R7 return to base through every gate, R9 hold stands down a manual command, R11 PCA9685 brown-out set up again |
| | #44 | R17 operator attestation gate |
| | #48 | R22 the Pi's I2C devices on software bus 3, GPIO22/23 |
| | #39, #58 | contract tests state R1's rate; an unsaved settings profile answers 304 |
| WP9 AI and Thor | #45 | one Hailo owner (the camera service), the VLA over its socket, `/api/v2/thor/link` and `/thor/uploads` |
| | #46, #56 | the stereo camera feeds the Hailo detector and the Pi Camera feeds the Alta; stereo routes and a dashboard card |
| WP10 dashboard | #47 (with #53) | GPS policy is the mission fix gate, Thor card, detectors card, dead test scaffolding gone; #53 was merged into #47's branch and landed with it |
| | #42 | the HaLow link check is bound to the radio and reports its access point |
| WP11 HaLow topology | #52 | the topology and the boards' live files enter the repository |
| WP12 release and records | #37 | constitution 8.0.0 |
| | #38, #54, #60 | runbooks (bench, link, IMU, deploy, recovery, acceptance, range, prints, field); the deploy runbook as run for rc1 |
| | this change | constitution 8.1.0, this file, `AGENTS.md`, `CLAUDE.md` |

Not merged: #59 (draft: Pi Zero 2 W HaLow files, the radio does not work yet), #16 and #17
(not requested; #17 is the agent bridge, tooling only).

**Behaviour change:** a Thor plan that drops out, pauses or goes stale leaves the mower neutral
with authorisation revoked. An operator authorises again before anything moves; nothing from the
Thor authorises, clears a latch or bypasses a gate (`backend/src/services/thor_link_service.py`;
ruling R8).

## Device state, 2026-12-07 (read on the boards)

**Pi 5** (`192.168.1.60`, `10.73.56.1` on the link). Runs `v3.0.0`, clean tree. Backend,
frontend, camera, database and `pi5panel` are active; `/health` answers 200. Units and root
scripts equal rc1 except three never installed, left to the owner: `lawnberry-backup.*`,
`lawnberry-cert-renewal.*` (with `/usr/local/sbin/lawnberry-renew-certificates.sh`) and
`lawnberry-remote-access.service`; `lawnberry-health` is installed but disabled, as before. The
placeholder `lawnberry-sensors.service` is removed. The stereo camera is active (2560x960) and the
Hailo detector (`zoo-yolo26s-coco`) is online on its left eye. The Pi Camera v2 frame is black
(mean 2.2 of 255): lens cap or a dark scene. There is **no `/dev/i2c-1` and no `/dev/i2c-3`**: the
`dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=22,i2c_gpio_scl=23` line is not in `config.txt` and the Pi
was not rebooted, so the PCA9685, INA3221, BME280 and the ToF pair do not answer. Tractor
platform `enabled: false`. Rover: RTK2go (NTRIP) profile, RTK fixed, 33 satellites, correction
age 1.0 s.

The `pi5panel` Overview renders at 390 and 1365 px with no console error and no page overflow
(the tab strip scrolls inside itself at 390 px). Its Mower row reads "Overall critical; offline:
power, tof", because the INA3221 and the ToF pair are configured on I2C bus 3, which does not
exist until the overlay line is added.

**Libre Alta** (`192.168.1.63`, `10.73.56.2` on the link). `lawnberry-imu` and
`lawnberry-controller-agent` are active and enabled. `lawnberry-npu` was found stopped and
disabled; it was started by hand at 16:33 UTC (teflon delegate on the NPU). `RESULTS.md` WP4.5
records the 30-minute gate as five rows met and one open: 4.998 frames/s, 0 errors, 0 restarts,
0 rejected by the Pi, the Pi's IMU age never over 0.2 s (largest 0.081 s), SoC at most 44.4 C,
`infer_ms_p95` at most 43.7 ms. The open row is a person or pet detected in view, which the black
Pi Camera v2 frame does not allow, so `lawnberry-npu` is running and **not enabled at boot**. The
Alta's services were installed during the bench session from branch files (`RESULTS.md` WP2,
WP3, WP4); `RESULTS.md` does not record a redeploy from the rc1 tag.

**Orange Pi 4 Pro** (`192.168.1.61`). Powered off by the owner. Its two hats (the Seeed WM1302
carrier with the Wio-WM6108 HaLow card, and the Waveshare LC29H(BS) RTK hat) were moved to a
Raspberry Pi Zero 2 W. `RESULTS.md` WP7 records its survey as locked and verified, and the stream
it published as carrying empty MSM messages, so a rover could not fix on it.

**Pi Zero 2 W** (`192.168.1.16`, hostname `pizero`). netpanel on :1337. The RTK hat is in jumper
position B: the receiver answers on `/dev/ttyS0` at 115200 only while GPIO25 is held high (it
holds the carrier's L76K GPS in reset; `gpio=25=op,dh` in `config.txt`).
`rtk-base-configure --status`: `firmware=LC29HBSNR11A01S mode=2 MSM=0 1005=1 ephemeris=0`. A
temporary `str2str` stream from it gave the rover RTK fixed for 300 consecutive epochs.
`rtk-base.service` is installed, disabled and never started: no verified position record exists on
the Zero. HaLow: morse 2.2.3 builds (single job, 1 GB swap); the MM6108 loads its firmware (56 of
56 attempts on one boot) but `halow0` cannot be brought up (1704 SPI data errors -71, 224 command
timeouts). Ruled out by test: the RTK hat's 1 Hz pulse on GPIO18 and which Wi-Fi radio carries
the uplink. Boots at SPI clock 25, 8 and 1 MHz earlier ended in `morse_firmware_prepare failed:
-5`. Not yet tried: a cold power cycle with the card reseated, and a boot with only the HaLow
carrier fitted. **The board has not answered since 17:27 UTC**, when it was rebooted with
`speed=4000000` added to its HaLow overlay line; at 17:52 UTC its address did not resolve from
the Pi 5, and the owner reports it stayed powered. Why is unresolved (`RESULTS.md`). The Pi 5's
`HALOW_PEER_ADDR` and the Alta's HaLow watchdog probe address were changed to `192.168.1.16` in
anticipation.

**Deployed:** `v3.0.0` on the Pi 5 (final tag cut and deployed 2026-12-07); the Alta's services as above. **Not deployed:** the I2C overlay line and the rewiring to GPIO22/23; the three Pi units
above; the Alta's `lawnberry-npu` at boot; the own RTK base (rover is on NTRIP); any HaLow access
point.

## Owner items still open

Features gated on these show "not decided" or "not fitted"; nothing guesses them.

The plan's list:

1. **The C-12 replacement rule.** The owner overruled the 7.0.0 blade-interlock wording on
   2026-12-04 and has not stated a replacement. Constitution 8.1.0 keeps it marked pending.
2. **Attestation distance N.** `attestation_clear_distance_m` is `null`, so no attestation can be
   given and blade-on and every autonomous start are refused (R17, #44).
3. **The mowing area.** Needed for the first zone and the field trials.
4. **Mower inspections:** serial number (and engine suffix), kill lead, PTO switch, relay
   harness, lever self-centring, seat circuit. The owner deferred them on 2026-12-04 ("We are not
   to the point of development yet that requires this").
5. **The Alta's relay pins and I2C bus.** Until they are decided the Alta has no outputs, the
   heartbeat stays observe-only, and a dead Pi leaves the throttle where it was (R6; acceptance
   section 1 records that outcome as not safe).
6. **Whether a camera detector may stop the mower.** Both detectors are advisory today; nothing in
   the stop path reads them.
7. **Engine-running voltage thresholds.** `engine_running_voltage` and
   `engine_running_sustain_s` are `null`: the `engine_running` interlock refuses blade-on and
   mission starts until they are measured on the mower (R19).
8. **Whether field acceptance uses the own base** (R30 asked for the own base and also for the
   free public base meanwhile).

Further items from the bench:

9. **Pi Zero radio:** the Zero currently answers at `192.168.1.16`; the 10 MHz overlay is
   configured, but the last check found no `halow0` after a Morse SPI firmware/probe failure.
   `netpanel-ap@halow0` and `rtk-base` are inactive. AP+RTK coexistence is not verified; a
   physical card reseat and successful HaLow-only boot remain the next hardware step.
10. **Zero replaces Orange Pi:** resolved by the owner on 2026-12-07; Pi Zero 2 W is the
    permanent HaLow AP + RTK base target. The AP and RTK service are not yet running together.
11. **Base position on the Zero:** resolved by the owner on 2026-12-07; carry the Orange Pi's
    saved position rather than resurveying. The value remains private and is not copied here.
    The Zero's base is currently inactive, so live use of the carried position is unverified.
12. **Pi 5 I2C:** the software bus overlay is installed and verified after one reboot (#66);
    the PCA9685, INA3221 and BME280 still need wiring to GPIO22/23 (R22).
13. **Pi 5 units:** resolved by the owner on 2026-12-07; backup and certificate-renewal timers
    and remote-access service are enabled and active.
14. **Alta NPU boot:** resolved by owner override on 2026-12-07; `lawnberry-npu` is enabled and
    active. It reports Teflon at 5 Hz; a direct Pi camera-feed request returned HTTP 200 in 33 ms.
    The status retains an earlier feed-timeout error. The Pi Camera v2 remains black, so the
    person/pet check and detection quality are unverified; this override does not pass the gate.
15. **`v3.0.0`:** cut and deployed 2026-12-07; the Pi 5 runs it (settled).
16. **The blade engaging contact (C1, R5).** The owner ruled a parallel engaging contact with the
    OEM PTO switch off; the electrical design needs the owner's approval before anything engages
    the PTO from software.
17. **The IMU-loss ruling's wording.** The code cites R29 for "revoke and stop, no E-stop latch,
    authorise again"; `plan/2026-11-22-alignment/00-decisions.md` records R29 as the fault list
    only. The behaviour is written in constitution 8.1.0 and `docs/imu-on-the-alta.md`.
18. **The engine-kill relay against "the engine keeps idling on an E-stop".** The E-stop and the
    shutdown park drop the kill relay (`tractor_stop.py`), which would shut the engine once
    something energises it. Settle with the kill-lead inspection (item 4).
19. **VLA camera:** resolved by the owner on 2026-12-07; use the USB stereo camera's left eye.
    The VLA image-input source now follows that decision; the Pi Camera v2 remains the Alta NPU
    feed. There is no trained VLA model yet, so model predictions remain unvalidated.

## Settled since 2026-12-04 (rows of the old "Owner decisions still open")

| Old row | Settled by |
|---|---|
| C-07 telemetry rate, C-10 Python 3.12 | R1 (#31, #39) and R2 (#40), ratified |
| SD-3 resuming after a Thor blip | R8: an operator re-authorises; no change |
| Obstacle hold with `apply_to_manual: true` | R9: it stands down a command in force (#43) |
| D-15 authentication | R3: off (the unit sets `OPERATOR_AUTH_REQUIRED=0`); `admin`/`admin` removed (#27) |
| Starter, D6 against the 2026-10-31 scope | R4: manual key only; code removed (#34) |
| Blade PTO wiring (C1) | R5 chose a parallel engaging contact; the design is item 16 |
| Failsafe pass/fail time | R25: detection at most 0.7 s, safe state at most 1.2 s (to be measured) |
| Throttle on a dead Pi | R6: stays on the Pi's PCA9685 |
| RTK correction age | R12: a known-fresh age is required (#40) |
| Obstacle hold in reverse | R10: kept |
| PCA9685 brown-out | R11: set up again, E-stop stays latched (#43) |
| `RETURN_HOME` with nothing executing it | R7: drives home through every gate (#43) |
| Battery thresholds | R13: 12.0 V / 11.5 V, 10 s (#31) |
| Register D-01, D-03 to D-10 | R14 to R23: kill relays, harness inspection first, measure the seat first, attestation wording, starter moot, charging voltage, direct Ethernet, supply from a controller's 5 V header, software I2C bus (R22), relay pins (R23) |

## Needs the machine, the bench or the field

- Every bench measurement of `docs/tractor-acceptance-criteria.md` and
  `docs/production-readiness-validation.md`, run from `docs/runbooks/safety-acceptance.md` and
  `bench-bring-up.md`; the supervised trials from `field-trials.md`; the HaLow range test from
  `halow-range.md`.
- PCA9685 read-back and RESTART are checked only against a fake bus: the Pi has no I2C bus 3 yet.
- The tilt cutoff, the IMU-loss stop and the watchdog have run only in simulation. The Sense HAT
  mounting matrix is the identity placeholder until it is on the mower.
- No VLA model exists: the second Hailo slot was exercised with a stand-in network, and training
  needs real mow data (`docs/ai-training-pipeline.md`).
- Prints: the base-station coupon and saddle test piece first, then the post clamp, mast and dock;
  mounts per `hardware/mounts/INSTALL.md` and `docs/runbooks/mounts-and-prints.md`.
- The mast: the 35 m/s gust is calculated only as far as the dock; the box-to-clamp interface and
  the post clamp were not checked for the 41 N m twist. Take the mast down ahead of high winds.

## Found, not fixed

- **The kill relay is never energised.** `relays.engine_kill` (GPIO 20) exists and every stop
  drops it, but no code sets it (`config/tractor.yaml` says so). See item 18.
- **R13 as built.** 11.5 V sustained for 10 s latches the low-battery interlock; 12.0 V only logs
  a warning (`backend/src/safety/live_triggers.py`), while the constitution's acceptance row says
  each is sustained.
- **After a stall the Sense HAT's yaw returns only once the gyro offset is learned again**, which
  needs a still second; both `alta_imu/tilt.py` and `backend/src/drivers/sensors/lsm9ds1.py`
  reset the offset on a gap. Whether an idling engine allows a still second is not measured.
  Until then there is no `yaw_relative`, so no fused heading. A restarted yaw gets a new heading
  reference (#26).
- **Stale text, not changed here:** `docs/tractor-platform.md` still lists the starter routes
  (line 252), says the Thor link has no REST route (line 517) and "the starter" (line 519), and
  its open-decisions rows 5, 9, 10, 11, 13, 17 and 18 describe unassigned relay pins, a Sense HAT
  on the Pi, an assumed engine mark, no kill output and no Alta heartbeat. The header comment of
  `config/tractor.yaml` (lines 6 to 7 and 70 to 71) still says the relay pins are unassigned and
  names a starter.
- The rover takes corrections from RTK2go (`WardFontaine`) until the own base is back (items 9
  to 11).
- Not re-checked today, carried from the 2026-12-04 file: `tests/integration/test_connection_guard_e2e.py`
  (socket-flood timing) failed once under heavy parallel load and passed on rerun.

Dropped from the 2026-12-04 "Found, not fixed" because `main` no longer has them: the Thor
geofence against the saved boundary and the missing link status route (`/api/v2/thor/link`,
#45); a changed `rtk_max_correction_age_s` reaching the GPS driver only after a restart
(`CorrectionAgeLimit`, #45); the AI check that gated on the deleted ultrasonic array (the three
range slots carry the front ToF, #45); the rover's correction units missing from the installer
(`--role rtk-rover`, #51). Dropped as no longer relevant: issue #15 (closed 2026-12-04), the GPIO
`known_conflicts` rows (the list is empty: R24 and the Sense HAT's move to the Alta), the new
backend unit pair (installed at rc1), and the shared-`node_modules` vitest remark (not
re-observed).
