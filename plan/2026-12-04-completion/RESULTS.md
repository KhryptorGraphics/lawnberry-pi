# Results log: GOAL-working-mower.md

Append-only. One entry per step, newest last. Measured values are recorded as numbers with the
instrument and the operator named. An entry never replaces an earlier one; a correction is a new
entry that names the one it corrects.

## 2026-12-04 - Setup

- Worktree `/home/kp/thordrive/lawnberry-pi-goal`, branch `docs/goal-project-completion`, from
  `origin/main` `3cce1b8`.
- Read in full: `STATUS.md`, `00-decisions.md`, `01-requirements-register.md`, the constitution
  (7.0.0), `docs/tractor-acceptance-criteria.md`, `docs/production-readiness-validation.md`; and
  the "Open decisions" table of `docs/tractor-platform.md`.
- Device reachability, `ssh -o BatchMode=yes -o ConnectTimeout=6 <host> hostname`:

  | Host | Result |
  |---|---|
  | `pi` (192.168.1.31) | no route to host |
  | `192.168.5.63` | connection timed out |
  | `alta` (192.168.1.121) | no route to host |
  | `pizero-openmanet` (10.41.254.1) | connection timed out |

  No device was reached. Nothing on any device was read or changed.

## 2026-12-04 - Phase 0 preparation (steps 0.1-0.5)

- Decision brief written: `plan/2026-12-04-completion/PHASE0-decision-brief.md`. It lists every
  owner decision of steps 0.1-0.5 with options, consequences and a recommendation. No decision is
  taken by it.
- Step 0.4, feasibility. Sources read: the Raspberry Pi overlay README (`i2c0-pi5` .. `i2c3-pi5`,
  `i2c-gpio`, `uart4-pi5`) and `rp1.dtsi` on kernel branch `rpi-6.12.y`
  (`rp1_i2c3_22_23` = GPIO22, GPIO23); `spec/hardware.yaml`; `config/tractor.yaml`;
  `config/hardware.yaml`; `hardware/halow/alta-pi/halow-hc01p.dts` (the HaLow card's pinout);
  Pololu's product page for the #2806 multiplexer (four channels M1-M4/S1-S4, select threshold
  about 1700 us, master inputs in control when SEL is lost and FAILMODE is off).
- Step 0.4, dry run of the recommended plan on a scratch copy (`/tmp/goal0/dry`, not committed):
  I2C3 on GPIO22/23 as bus 3, ToF XSHUT on GPIO17/27, ToF interrupt rows dropped, HaLow GPIO7/8
  added, `known_conflicts` removed, relays on GPIO26 / GPIO16 / GPIO20.

  | Check | Result |
  |---|---|
  | `scripts/check_hardware_pin_conflicts.py`, scratch copy with the plan | exit 0, "0 known" |
  | `scripts/check_hardware_pin_conflicts.py`, repository as it is | exit 0, "1 known" (pin 32), both relays unassigned |

  Not verified, because no device was reachable: that GPIO7/8 are taken by the HaLow card on the
  Pi, the Pi 5's reset pull state on GPIO16/20/26, the relay modules' trigger polarity, the GNSS
  card's own header pins, and which I2C bus the Alta can offer.
- Phase 1 has not started. It starts when the Phase 0 answers are recorded and step 0.6 is merged.

## 2026-12-04 - Phase 0 answers received

- The owner answered the Phase 0 form. Every answer is recorded, dated, in
  `plan/2026-11-22-alignment/00-decisions.md` ("Owner rulings 2026-12-04", R1-R30).
- Gate status after the answers:

  | Step | Acceptance | State |
  |---|---|---|
  | 0.1 | answers recorded, constitution amended | **not met**: C-12 overruled with no replacement rule; C-07 and C-10 ratified |
  | 0.2 | one recorded answer per item | met (R3-R13) |
  | 0.3 | one answer per item, or a named owner action with a date | **not met**: the mower inspections are deferred without a date; the attestation distance is missing |
  | 0.4 | answers recorded; pin plan passes with no waiver | **not met**: the software bus has no pins yet |
  | 0.5 | thresholds recorded | **not met**: the mowing area is missing; all numeric thresholds are set (R25-R29) |
  | 0.6 | every answer encoded, PR merged | not started |

- Phase 1 has not started.

## 2026-12-04 - Owner-directed work on the Pi 5 (outside the phase order, by owner instruction)

The owner gave the Pi's address and instructed: set up the rover's RTK on a free public base near
the yard, bring the new accelerometer HAT into service, work on the Pi 5 only, leave HaLow aside.

### Device state as found (read-only)

Captured to `verification_artifacts/2026-12-04-pi5-capture/` (credentials, the rover's position,
MAC and global IPv6 addresses removed).

| Item | Found |
|---|---|
| Host | `pi5`, Raspberry Pi 5 Model B Rev 1.0, Ubuntu 24.04.5, kernel 6.12.21-morse+, Python 3.12.3, on wlan0 |
| Checkout | `/apps/lawnberry-pi` on `feat/project-alignment` at `ee24915`, 17 modified files and 4 untracked paths (`pi5-working-tree.patch`, `04-git-state.txt`). `STATUS.md` and issue #15 describe an older state (`8547cb1`, 16 changes). |
| Services | backend, frontend, camera, sensors, database active; `rtk-gps-bridge`, `rtk-corrections` and `gpsd` active |
| HATs | ID EEPROMs: "Sense HAT" (Raspberry Pi, product 0x0001 version 0x0001) and "M.2 HAT+ M Key" |
| I2C1 | present although `config.txt` has `dtparam=i2c_arm=off`: 0x1c and 0x6a (LSM9DS1), 0x46 (Sense HAT controller), 0x5c (LPS25H), 0x5f (HTS221, bound to a kernel driver) |
| HaLow | the Morse driver's probe failed at boot (`morse_spi_find_token failed`, probe error -5); there is no `halow0` interface. Not worked on, by owner instruction. |

### RTK correction source

**Order of work, recorded as it happened:** the unit files and the keys of `/etc/default/rtk-ntrip`
were read before the change, and the original file is kept on the Pi as
`/etc/default/rtk-ntrip.bak-20261204`. The capture was committed to the repository only after the
change, which is the wrong order under the goal's device rule. No other device change was made
before the capture was committed.

| Step | Result |
|---|---|
| Before | mountpoint `deepsouth` on rtk2go.com; GGA quality 2, 30 satellites, HDOP 0.6, age field empty. The GGA uplink position in the file was far from where the rover is. |
| Distance to `deepsouth` | far beyond the reach of RTK (rover GGA position against the caster table) |
| Nearest free base | `WardFontaine`, under 10 km by the caster table; the next nearest is out of reach. Source: the public RTK2go table (726 mountpoints with a position). |
| Change | `NTRIP_MOUNT=WardFontaine`, GGA uplink position set to the rover's own (3 decimals), comment block rewritten; `systemctl restart rtk-corrections` once. Caster, port and credentials unchanged. |
| Base stream, decoded on the Pi for 12 s | RTCM 1006, 1033, 1074, 1084, 1094, 1124, 1230, each at 1 Hz, 0 CRC failures. Receiver "SEPT MOSAIC-X5", firmware 4.14.10.1. Baseline from message 1006: **8.11 km**. Signals: GPS 1C+2W, GLONASS 1C+2C, Galileo 1C+5Q+7Q, BeiDou 2I+6I. |
| After, first 7 minutes | GGA quality **5 (RTK float)** on 420 of 420 epochs; no fixed epoch. Correction age mean 1.1 s, maximum 3.0 s. 31-32 satellites, HDOP 0.5-0.6. |

Not yet met: Objective 5 asks for quality 4 (fixed) at every corner of the mowing area. The base
sends no GPS L5 and no BeiDou B2a, so for the rover (an L1/L5 receiver) only Galileo is common on
two frequencies.

### RTK correction source, continued

| Step | Result |
|---|---|
| Next 30 minutes (17:22-17:52 UTC) | GGA quality **5 (RTK float)** on 1800 of 1800 epochs; no fixed epoch. Correction age mean 1.0 s, maximum 2.0 s; 33-34 satellites, HDOP about 0.8. In all, 37 minutes of float and no fix. |
| Other free bases | The Centipede network (open-source bases, `crtk.net` / `caster.centipede.fr`, 1334 mountpoints with a position) has none closer than 1102 km. RTK2go's next nearest after `WardFontaine` is 147 km. `WardFontaine` stays. |
| Corrections stalled | At 18:09 UTC the corrections stopped (str2str logged 0 bps for 15 minutes) and the receiver fell back to quality 2 with no age, while the base stayed up on the caster (`SNIP::STATUS`: up 3.5 h) and a fresh connection received data at once. |
| Cause, reproduced | str2str counts its own GGA writes as activity, so its 30 s inactivity timeout never fires while a GGA goes out every 10 s. Against a caster stand-in on the Pi that goes silent after 5 s: GGA every 2 s with a 5 s timeout, one connection held for 45 s; GGA every 20 s, a reconnect after each silence (4 connections in 45 s). |
| Change | `rtk-corrections.service` on the Pi: GGA every 60 s (`-n 60000`) instead of 10 s, timeout and reconnect unchanged (30 s); the original unit is in `~/lawnberry-backups/2026-12-04/` on the Pi. `/etc/default/rtk-ntrip` and its backup made root-only (0600; they hold the caster login). Restarted at 18:27 UTC: data again within 5 s. |
| Kept in the repository | `systemd/rtk-rover/`: both units, `/etc/default/gpsd` and the backend's GPS drop-in, as deployed (sha256 equal to the Pi's files), and `rtk-ntrip.example` with the login and the position left empty. Goal step 2.1's "rover correction unit added to `systemd/`" is met by this. |

Still not met: quality 4 (fixed). The base sends GPS L1 C/A and L2 P(Y) only, so of the rover's
L1/L5 signals GPS and BeiDou have one frequency in common with the base and Galileo two. Where the
antenna sits on the Pi bench (sky view, multipath) is not recorded. The next step is the owner's:
the antenna outdoors with a clear sky, then the same watch.

### IMU: the Sense HAT

| Step | Result |
|---|---|
| Identified | Sense HAT (ID EEPROM product 0x0001 version 0x0001). On bus 1: LSM9DS1 accelerometer/gyroscope 0x6a (`WHO_AM_I` 0x68) and magnetometer 0x1c (0x3d), LPS25H 0x5c (0xbd), HTS221 0x5f, LED/joystick controller 0x46. The HAT's `rpi-sense` overlay turned I2C1 on although `config.txt` has `dtparam=i2c_arm=off`. |
| Driver | `imu.transport: lsm9ds1-i2c` in the existing IMU driver: `WHO_AM_I` checked before any write; 119 Hz, 500 dps, +/-4 g, block data update; a tilt filter (gyroscope propagation, gravity correction only near 1 g, gyroscope offset learned at rest). 26 unit tests (`tests/unit/test_lsm9ds1.py`). |
| Read on the Pi, 75 s, through the repository's driver (not the deployed backend) | first reading after 0.06 s; offset learned after 2.0 s, (3.55, 4.19, -1.88) dps; roll 103.8 deg (sd 0.19), pitch -46.8 deg (sd 0.04), the board's own pose with no mounting set; 9.51 m/s^2; worst sample age 0.012 s; relative yaw drift 0.15 deg/min over 73 s; 0 samples refused. |
| Pin conflict found | The deployed backend held GPIO22 and GPIO23 as outputs, low (`tof_config` XSHUT pins), and GPIO23 is the HAT's joystick interrupt, an input from the HAT. With no ToF sensor on the bus, both XSHUT lines were commented out of the Pi's `config/hardware.yaml` (original in `~/lawnberry-backups/2026-12-04/`) and the backend restarted: both lines are free, all services active. |
| Registry | `spec/hardware.yaml`: the Sense HAT's pins and addresses added; it shares GPIO3, GPIO8 and GPIO25 with the HaLow card and GPIO23 with the ToF right XSHUT, listed as known conflicts against `docs/tractor-platform.md` row 18. The two ToF interrupt rows removed (ruling R24). |

Not yet done: the deployed backend still runs `ee24915` with local changes, which has no Sense
HAT support; the HAT feeds the dashboard only after `main` with this change is deployed (goal
step 2.3). Not measured: the HAT on the mower, its mounting, the tilt cutoff on the machine.

### The Pi's uncommitted work (goal step 2.2)

The checkout's 17 modified files and one untracked test (`tests/unit/test_camera_configuration.py`)
are camera work dated 2026-11-25: the stereo camera opened on its stable
`/dev/v4l/by-id/...-video-index0` path, `camera.primary` sizes applied at camera-service start, a
stereo `enabled` flag, and the Picamera2 model in the camera status. None of it is in `main`. It
applies cleanly onto `main` and is ported in the same PR as one commit (the device diff plus
formatting: `ruff format` and one long line wrapped; two of its tests patched a module attribute that only exists where picamera2 and
OpenCV are installed and now pass `raising=False`). Issue #15's list (16 changes at `8547cb1`,
ultrasonic disabled) no longer describes the device: the ultrasonic code is gone from `main` (D4)
and the device diff no longer touches it.

### RTK after the reconnect fix

| Step | Result |
|---|---|
| 25 minutes from the restart at 18:27 UTC | GGA quality 5 (float) for the first 718 epochs, then **quality 4 (RTK fixed) from 18:39:40 UTC to the end of the watch, 782 epochs, no drop back**. Correction age mean 1.1 s, maximum 11 s (once). 34-35 satellites. |
| Backend's view | `/api/v2/dashboard/telemetry`: `rtk_status: RTK_FIXED`, accuracy 0.03 m, `fix_state: fresh`. |

This is the rover at rest on the bench, about 12 minutes to the first fix. Objective 5 (fixed at
every corner of the mowing area) is still to be measured in the yard.

### Deployed to the Pi 5 (part of goal step 2.3)

| Step | Result |
|---|---|
| Backups, `~/lawnberry-backups/2026-12-04/` on the Pi | the pre-deploy commit and branch (`ee24915`, `feat/project-alignment`), the working-tree diff, the untracked camera test, `config/` and `data/` (tar), `lawnberry.db` through SQLite's backup API (integrity ok, 9 tables), `frontend/dist` (tar) |
| Code | the commits of this PR copied to the Pi over the LAN (GitHub was unreachable from the workstation at the time) and checked out on the Pi's branch `deploy/2026-12-04-candidate`: `main` at `3336e2a` plus this PR. Working tree clean apart from three untracked directories that were already there (`.gps-fix-backup-20260707-183638`, `.local-libcamera`, `wifi-admin`). |
| Before the switch | the same code booted in a sandbox on the Pi (port 8091, its own config, data and log directories, stereo camera off): up in 6 s, IMU reading, GPS RTK fixed. |
| Frontend | `npm ci` and `npm run build` (type-check included) on the Pi, `dist` and `node_modules` replaced. |
| Python | the existing `.venv` (uvicorn 0.50.2, fastapi 0.139.0, pydantic 2.13.4, smbus2 0.6.1) runs it; nothing installed. |
| After `systemctl restart lawnberry-camera lawnberry-backend lawnberry-frontend` | backend healthy 6 s after restart; every unit active (backend, frontend, camera, database, `rtk-corrections`, `rtk-gps-bridge`, gpsd, `wifi-halow-admin`). Telemetry: IMU `source: real`, roll 103.3, pitch -46.5, `calibration: 2`, `orientation_health: healthy`; GPS RTK fixed, 33 satellites, 0.03 m. The Telemetry page shows the same (screenshot taken from the workstation). Tractor state: tilt `unavailable`, protection inactive, detail "the IMU reads, but the tilt monitor is not running (tractor platform disabled)". Overall health `critical` because the ToF, environmental and power sensors are offline (none is fitted or reachable), as before the switch. |

Not done in step 2.3: the Pi runs the PR's head, not a tagged `main`; `install_services.sh` was not
run, so the units are the hand-installed ones (the placeholder `lawnberry-sensors.service` is still
enabled); readiness sections 1 and 2 are not checked. Rollback: `git checkout feat/project-alignment`,
`git apply` the saved diff, restore `frontend/dist` from the tar, restart the three units.

### The Pi on `main`, and issue #15 (goal step 2.2)

| Step | Result |
|---|---|
| PR #24 merged | `main` at `eaf88e0`, the same tree as the PR head the Pi was already running |
| The Pi's checkout | its `main` fast-forwarded from `23a6e4d` to `eaf88e0` over the LAN and checked out: no file changed, no restart, no tracked changes; every unit still active |
| Live, after the switch | 65 of 65 GGA epochs RTK fixed (36 satellites, correction age 1.0 s, 0.03 m); IMU `calibration: 2`, `orientation_health: healthy`; tilt `unavailable` (tractor platform disabled) |
| Issue #15, category A | `main` carries #12; the installed backend unit and the repository's both set `OPERATOR_AUTH_REQUIRED=0` |
| Issue #15, category B | moot under D4: no ultrasonic driver in the deployed code, no ultrasonic key in `config/limits.yaml` (the two old keys are dropped with a warning), and the obstacle stop reads only `tof_left` and `tof_right`. `/sys/kernel/debug/gpio` shows no header line held apart from GPIO8 (`spi0 CS0`, the HaLow card's SPI). |
| Left over | the AI inference still reads the deleted array as 0 cm (`STATUS.md`, "Found, not fixed") |

Issue #15 is closed with this evidence. Still not done in step 2.3: no tag, and
`install_services.sh` was not run.

The Sense HAT's yaw after a stall (review finding, fixed)

The LSM9DS1 filter starts again after any gap of more than 0.1 s between samples (and a
reopened bus builds a new one): the gyro offset is learned anew and the yaw counts from a new
zero. The driver kept calling that yaw `power_on`, and it reached the heading estimator about
1.5 s after the last sample: inside the 2 s silence limit, and a jump of at most 180 deg over
that time passes the 180 deg/s turn-rate limit. The estimator took the restart for a turn.

| Step | Result |
|---|---|
| Reproduced, unfixed `main` (`6975794`), SIM, the real `_Lsm9ds1Source` on a fake bus into `HeadingEstimator` | 6 s north, then a 90 deg clockwise pivot: fused heading 90.7 deg. A 0.5 s stall with the mower standing still: **fused heading 0.0 deg, reported valid**, the mower facing 90 deg. |
| Fix | every start of the yaw gets its own `heading_reference`: `power_on` for the driver's first, then `filter_restart_<n>` after each filter restart or reopened bus (the count is the driver's, so it survives a reopen). The estimator's existing reference check drops the offset. |
| Tests | `tests/unit/test_lsm9ds1.py`: the stall scenario through `HeadingEstimator` (no valid heading after the restart, reason "reference changed"), a reopened bus gives a new reference, the filter counts its restarts. All three fail on `6975794` and pass with the fix. |

Not changed: the offset is still cleared on a gap, so after a stall the yaw needs a still
second to return (`STATUS.md`, "Found, not fixed").
Device capture, 2026-12-07 (WP0.5)

Read on the three boards over SSH; committed under `verification_artifacts/2026-12-07-*-capture/`
with every Wi-Fi, SAE, NTRIP and operator credential redacted. No coordinates were committed.

| Board | Result |
|---|---|
| Pi 5 `192.168.1.60` | `main` `eaf88e0`; uncommitted login edit in `backend/src/api/rest_v1.py` and `backend/src/api/routers/auth.py`; `eth0` carrier 0; no `/apps/lawnberry-pi/.env`; the only runtime secret file is `/etc/lawnberry/operator-auth.env` (root 0600) |
| Alta `192.168.1.63` | `eth0` carrier 0; Sense HAT on `/dev/i2c-1` at 0x6a/0x1c/0x5c/0x5f/0x46; `etnaviv` not loaded; `ldto list` has no `npu` overlay; `npu@ff100000` DT node present; Python 3.10.12; 223 GB free |
| Orange Pi `192.168.1.61` | `rtk-base` inactive/disabled; `lan.nft` accepts 192.168.0.0/16 on tcp/5017 and 2101; nothing on :5017. The stored survey record said `valid: 1`, 2465 observations at 06:47:45 UTC, but a live read (`rtk-base-configure --survey-status`, 07:32:46 UTC) returned **`valid: 2`, 3600 observations**: the survey completed, the receiver holds the survey state, and the file was a stale cache |

The survey reading is a lesson worth keeping: the survey state lives in the receiver, so no process
on the host has to be running for it to continue, and `survey-status.json` is only as fresh as the
last `--survey-status` call that wrote it. `kp` on the Orange Pi needs a sudo password (`sudo -n` is
denied for every command tried); the Pi 5 and Alta allow passwordless sudo.

# WP8a: battery, temperature and start gates (2026-12-07)

| Item | Result |
|---|---|
| R13 limits | `config/limits.yaml` and the models now carry 12.0 V low, 11.5 V critical, `battery_sustain_s: 10`. Unit tests over the shipped limits pass. |
| Live triggers | `safety/live_triggers.py` samples the power and environmental readings on the obstacle monitor's 20 Hz cycle: critical sustained 10 s latches, recovery above 11.5 V clears, the 12.0 V level warns only, and a stale power reading decides nothing. 9 tests. |
| Not stop-class | `LOW_BATTERY` and `HIGH_TEMPERATURE` are not in `STOP_CLASS_INTERLOCKS`, so the trigger does not latch the E-stop: it refuses a mission start and shows in telemetry. Whether a flat battery must latch the stop is an owner ruling, recorded in STATUS. |
| Start gates | `MissionService._drive_refusal` refuses on an active low-battery interlock and on `get_planning_advice` saying `no-mow`; `insufficient-data` is not a refusal. 4 tests. |
| Weather rules | The advice gained rain (`precipitation_mm`) and wind (`wind_speed_ms`) rules; no source supplies either yet, which `PROVIDES_NOTE` already says. Thresholds are ASSUMED. |
| Dead method | `NavigationService.start_autonomous_navigation` deleted (GitNexus impact: no callers; text search: only its definition and `tests/unit/test_weather_rules.py`, both removed). |
### WP1: the direct Ethernet link, 2026-12-07 (R20)

| Step | Result |
|---|---|
| Carrier | `eth0` carrier 1 on both boards after the Pi's power cycle; the Alta's `dmesg` had trained 1 Gbps at 02:53 before the outage |
| Netplan | `/etc/netplan/60-lawnberry-controller-link.yaml` (0600) on both, `netplan generate` + `networkctl reload` + `networkctl reconfigure eth0` (never `netplan apply`) |
| Addresses | Pi `10.73.56.1/30`, Alta `10.73.56.2/30`, link-local off, no gateway, no DNS |
| Pass | `ping -c 20 -i 0.2 -I eth0` 0% loss both ways; `ip route get` shows `dev eth0` from each side; SSH over `192.168.1.x` still answers on both |
| Latency | Alta→Pi min/avg/max 0.466/0.527/0.876 ms; Pi→Alta showed one 1001 ms outlier (first contact) then sub-millisecond |
| Key | generated on the Pi (64 hex), in `/apps/lawnberry-pi/.env` (0600) and `/etc/lawnberry/link.env` (0640 root:lawnberry) on the Alta; never printed |
| Measured after | the Alta's IMU stream: `sent` rising, 80-byte datagrams at 50 Hz to `10.73.56.1:47801` seen by `tcpdump` on the Pi |

### WP9: the Hailo on the Pi 5, 2026-12-07

| Step | Result |
|---|---|
| `hailortcli fw-control identify` | Device Architecture **HAILO8L**; Part Number HM21LB1C2LAE; Product Name HAILO-8L AI ACC M.2 B+M KEY MODULE EXT TMP; Firmware Version 4.24.0 (release, app, extended context switch buffer) |
| Holder at the time | `fuser /dev/hailo0` as `kp` listed none; `sudo fuser -v` afterwards showed the camera service's python process holding it. `identify` ran beside it; the detector stayed `active` with its inference count rising |
| Naming | the module is a Hailo-8L everywhere; `scripts/hailo_compile.sh --hw-arch` defaults to `hailo8l` |
| Shared device (one scheduled VDevice, round robin) | with the detector released, a check from `/tmp` (nothing installed) configured the detector HEF (`yolo26s`, 640x640x3) and a second HEF in the VLA slot (`mobilenet_v1_h8l.hef`, 224x224x3, a stand-in: no VLA HEF exists) on one VDevice |
| Alternating inferences | 20 (10 each), every output finite. Detector 27.4-29.9 ms (first 29.85, then 27.4-28.6); second model 6.5-7.1 ms |
| Slot rules | configuring a held slot again refused; the VDevice stayed open with the second model after the detector let go, closed after both; a fresh detector on a new VDevice afterwards worked (27.3 ms) |
| After | no holder of `/dev/hailo0`; `reload_detector` gave `active`, `hardware_available: true`; the scripts were deleted from `/tmp` |

### Stereo camera feeds the Hailo detector, 2026-12-07

Branch `complete/stereo-hailo`, camera service run from a checkout of it on the Pi 5 in place of
`lawnberry-camera.service` (backend stopped for the run, both units restarted after, `/health`
200).

| Check | Result |
|---|---|
| `stereo_status` | `active`, 2560x960 pairs, 1280 per eye, frame age 0.04 s |
| `detector_status` | `active`, `zoo-yolo26s-coco`, 80 classes, Hailo present, `source` `stereo_left` |
| CSI stream at the same time | `streaming`, `Picamera2 (imx219)` |
| Analyses per second (10 s window) | 16.3 with capture and inference in turn; 27.7 with them overlapped |
| Hailo inference | 21.97 ms, 23.11 ms |
| `get_stereo_frame` | left and right eyes, 960x1280x3 each, age 0.08 s |
| `/dev/video0` and `/dev/hailo0` holders | the camera service only |
| Tests needing OpenCV, on the Pi | 36 passed (stereo feed, stereo driver, Hailo detections, camera AI) |
| Live content (06:24 local, dark room) | **Not verified.** The left eye read mean 2.6 of 255 (max 19) and the CSI camera in the same room read 0.6, so 494 sampled frames with zero detections say nothing about the model. Re-run with the room lit and a person or chair in view |
| Real photo through the service's own preprocess, Hailo and decode, shaped like a left eye (1280x960) | `bus` 0.96 and four `person` (0.94, 0.87, 0.86, 0.70), 27.5 ms on the Hailo (34.3 ms with preprocessing and decode), every box inside 1280x960 |

Before this change the backend process held `/dev/video0` (the stereo camera) and the camera
service ran YOLO26s on the CSI frames.
### The IMU on the Alta, 2026-12-07 (WP2)

| Step | Result |
|---|---|
| Alta tab, reproduced? | No. With the sampler ahead of it (state `running`, 119 Hz configured, 120.7 Hz measured, 10,246 samples), a second instance of the same code rendered the whole IMU tab — sampler card, fused roll/pitch, three live charts, vibration, environment, calibration — with no console error. `status()` and `analysis()` both serialize strictly, so the planned NaN hypothesis was not the cause; the cause was not reproduced. |
| Fix applied anyway (by outcome) | `_json_safe` in the panel's JSON writer plus `allow_nan=False`: a non-finite float becomes `null`, tested by feeding a NaN sample through `/api/imu`. The IMU renderer now says "IMU data unavailable" when the panel returns no reading instead of throwing. Deployed to `/opt/altapanel`; service restarted. |
| Chip ownership | `alta_imu/` (standalone, stdlib only) owns `/dev/i2c-1`: sampler moved from `altapanel/sensehat.py`, tilt filter copied from the backend with a 2000-sample parity test, 50 Hz datagram, socket API. `panels/altapanel/imu_client.py` is the only path the panel has to the chip. |
| Pi side | `BNO085Driver` transport `remote-udp`: binds `10.73.56.1:47801`, accepts only the configured peer with a valid MAC and an RFC 1982 sequence under the same boot id, retires an ended boot id, and maps `yaw_epoch` into `heading_reference` (`alta_<boot>:<epoch>`). 13 tests, including the driver end to end and the 0.2 s staleness. |
| IMU loss | Revoke and safe stop once on the transition to no reading, no E-stop latch; the `imu_reading` gate blocks blade-on, motion, throttle and authorise until a reading returns. Tests cover the transition, the refusal, and that a monitor that never had a reading does not revoke. |
| Not yet measured | Nothing on the mower: the mounting matrix is still identity, and the 0.2 s freshness follows the tilt-cutoff budget, not a measurement of this link. The device pass needs the Pi back. |

Two stop-path tests changed with the `imu_reading` gate, and their new expectation is the ruling
itself: with the IMU gone, `authorize()`, motion and the blade are all refused (`imu_not_reading`),
the E-stop clear is never blocked, and the blade stays off through `tilt_verified` as before. The
shutdown suite's monitor now supplies a level reading instead of none, because a monitor that never
reads holds that gate, which is its own test.

### WP4: the NPU node and the detector, 2026-12-07 (R18)

| Step | Result |
|---|---|
| WP4.1 `ldto enable npu` | `npu does not exist and cannot be added` on this vendor tree |
| WP4.1 hand overlay | `systemd/alta-npu/lawnberry-npu.dts` (`&npu { status = "okay"; }`), compiled with `dtc -@`, applied through configfs `overlays/lawnberry-npu`; status `applied`; node `status` reads `okay` |
| A wrong turn, corrected | the first check looked for a Rockchip `rknpu` driver (none in this kernel) and concluded the NPU could not run. The A311D's NPU is a VeriSilicon VIPNano-QI, a Vivante core, driven by the in-tree `etnaviv` |
| WP4.1 driver | `modprobe etnaviv` after the overlay: `etnaviv-gpu ff100000.npu: model: GC8000, revision: 7120`, "etnaviv has been instantiated on a NPU, for which the UAPI is still experimental", `[drm] Initialized etnaviv 1.4.0 ... on minor 3`; `/dev/dri/renderD129` (root:render 0660). `halow0` stayed associated |
| WP4.2 runtime root | `debootstrap --variant=minbase bookworm /opt/lawnberry-npu/rootfs` (verified with Debian's current `debian-archive-keyring`; Ubuntu 22.04's keyring predates bookworm's keys), then `mesa-teflon-delegate 25.0.7-2~bpo12+1` from bookworm-backports (`/usr/lib/teflon/libteflon.so`), Python 3.11.2, NumPy 1.24.2, Pillow 9.4.0, `tflite-runtime 2.14.0` from PyPI. Reproducible as `systemd/alta-npu/build-rootfs.sh` |
| WP4.2 model | `ssdlite_mobiledet_coco_qat_postprocess.tflite` SHA-256 `32c486140391eb4dc43fca7113ad392be632dc5366687f2731f73d740678693f`; `coco_labels.txt` SHA-256 `dc183f003fc753c4c43fae6fdf7f387559449573f13fa32e517fb7453fd380f1` (Coral test data) |
| NPU vs CPU, Pi camera frame | 20 inferences each on one 1920x1080 frame from the Pi's `/api/v2/camera/frame`, resized to 320x320: CPU (XNNPACK) p50 208.7 ms, p95 211.6 ms; Teflon p50 30.4 ms, p95 32.4 ms, first 25.0 ms; Teflon load 63.9 s (the graph compiles for the NPU at load). No object at 30 % or more in that frame on either |
| NPU vs CPU, a person | `alta_npu --once --frame grace_hopper.jpg` (Coral `grace_hopper.bmp`, SHA-256 `c43444bf3b1b1e3080551ca194bd231da4b67f20fc91454502915a6b806b614f`) as user `lawnberry-npu` with the unit's sandbox (RootDirectory, `DevicePolicy=closed`, `DeviceAllow=char-drm rw`, group `render`): Teflon load 62.8 s, inference 27.0 ms, "tie" 68 % and "person" 68 %; CPU: "tie" and "person" 67-68 % plus a partial "person" at 41.8 % that the NPU scored under 40 % |
| WP4.3 the unit | `lawnberry-npu.service` (Type=notify) reported ready after 62.6 s ("teflon delegate, model loaded in 62.6 s, 5 frames/s to 10.73.56.1:47802"), 0 restarts, key loaded (`sending: true`), status file written every second (SoC 44.3 C). The Pi's deployed backend has no `npu-frame` route yet: 140 feed errors in 30 s, answered 404 and then 429 by the Pi's rate limiter; the loop now backs off up to 5 s while the feed fails. Stopped until the Pi side is deployed |
### WP3: the controller heartbeat over the Ethernet link, 2026-12-07

| Step | Result |
|---|---|
| Pi `.env` | copied to `.env.bak-20261207-wp3` first, then seven `LAWNBERRY_CONTROLLER_*` lines appended (role `primary`, names, `10.73.56.1`, peer `10.73.56.2`, transport `ethernet`, port `47800`); mode 0600 unchanged; the key line was already set. Backend restarted 10:59:57 UTC; `GET /api/v2/controllers` answered 8 s later with `heartbeat.state: running`, `designed_transport: true`, `47800` bound on `10.73.56.1` |
| Alta install | user `lawnberry-agent` created; `controller_agent/` (committed files only, `git archive`) to `/opt/lawnberry/controller_agent`; `/etc/lawnberry/controller-agent.json` (`10.73.56.2` to `10.73.56.1`, `ethernet`, `47800`); unit installed and `enable --now` at 11:10:55 UTC, reading the key from the existing `/etc/lawnberry/link.env`. `--check`: `OK: backup at 10.73.56.2:47800, peer 10.73.56.1, ethernet, every 200 ms, key present (64 bytes)` |
| Directories | `/run/lawnberry-controller-agent` holds `status.json`; `/var/lib/lawnberry-controller-agent` (`lawnberry-agent`, 0750) holds `fault-latch.json` |
| Both sides after the start | Pi: `peer ok`, `hears_us true`, `reported peer_validated`, `rejected 0`; Alta `--status`: `peer ok`, `hears_us true`, `failover peer_validated`, `authority observe` |
| Hard line | `tcpdump` on the Pi, filter `udp port 47800`, 10 s per interface: `eth0` 92 lines (both directions); `halow0` and `wlan0` `0 packets captured` |

#### Heartbeat age, 5 minutes (11:11:29 to 11:16:29 UTC, the Pi's API polled from the Pi)

| Measure | Result |
|---|---|
| Samples answered | 619 (the backend's per-client limit of 2 requests/s refused the rest with 429; the sampler asked 4 times a second) |
| `peer.last_seen_age_ms` | min 1, p50 100, p95 193, p99 199, **max 294**; none at or above 400 |
| `peer.status` / `failover.state` | `ok` in 619 of 619 / `peer_validated` in 619 of 619; one peer session id throughout |
| Counters over the window | `received` +1498 (5 Hz for 300 s is 1500), `rejected` +0 |
| Alta's own log, 11:10:56 to 11:17:57 | no `late` or `lost` edge in those 7 minutes (the first one is the 431 ms gap logged at 11:17:57) |
| Wire, 50 s capture on the Pi's `eth0` with kernel timestamps (gaps under 1 s; the three deliberate silences left out) | Alta to Pi: 173 gaps, min 196, p50 200, p99 202, max 202 ms; Pi to Alta: 250 gaps, min 199, p50 200, p99 234, max 238 ms; none of either at 300 ms or more |
| Pi's stamp of a heartbeat against the wire | the Pi's "last seen" time was 3 to 8 ms after the datagram's capture time in all three silences below: it does not process heartbeats late |

A second 5-minute window (11:19:58 to 11:24:58) is not a clean sample and is not used: another
agent restarted `lawnberry-backend` on the Pi at 11:23:27 and 11:25:18 (journal: `sudo systemctl
stop lawnberry-backend lawnberry-camera` from `/tmp/lb-stereo`), which is what the Alta logged as
`late`, `lost`, and a `peer_timeout` latch at 11:23:28. Two further `late` edges outside those
restarts (age 431 ms at 11:17:57, 402 ms at 11:25:02) came while the Pi was busy with other work
(load average 2.0 to 2.6 and a python process at 132 % CPU at 11:27 and 11:31; the cause of those
two gaps was not measured). Neither is a loss: the margin to 600 ms is what a loaded Pi eats.

#### Peer loss, the latch and the re-arm

| Step | Result |
|---|---|
| Alta agent stopped (5 runs, the stop sent over an ssh session opened beforehand) | the Pi's API first showed `peer: lost`, `failover: fault_latched`, reason `peer_timeout` **404, 450, 563, 628, 735 ms (median 563)** after the stop command was issued; the Pi's own heartbeat age on that first `lost` poll was 606 to 617 ms in four runs and 795 ms in the fifth (a late poll). The polls were 50 ms apart while the limiter's burst of 20 lasted, then about one answered poll every 500 ms |
| Wire view (3 stops, 2 polls/s) | last Alta datagram on the wire, then the Pi's API: `late` at +405 ms (age 400), `lost` at +612, +658 and +911 ms after it. The Pi flips to `late` at 400 ms and `lost` at 600 ms of silence, as designed |
| An earlier derived figure, withdrawn | the loop also computed "the last heartbeat relative to the stop command" from poll time minus age; it came out up to 200 ms before the command, which is impossible. The wire capture shows the Pi's ages are right, so the fault was in that estimate (workstation and Pi clocks, response latency), and it is not reported |
| Latch survives a backend restart | with the latch held and the agent stopped, `sudo systemctl restart lawnberry-backend` (11:19:03 to the API answering at 11:19:10): `fault_latched`, reason `peer_timeout`, `rearm_required: true`, log line "Controller fault latch restored after restart (peer_timeout)" |
| Re-arm while the peer is lost | `POST /api/v2/controllers/rearm {"operator_confirmed": true}` answered **409** "Cannot re-arm: the peer controller is still lost" |
| Agent started again | peer `ok` at once; the agent came up `fault_latched`, reason `peer_reported_fault` (the Pi told it); the Pi stayed latched, `reported fault_latched` |
| Alta's latch survives its own restart | `fault-latch.json` `{"active": true, "reason": "peer_reported_fault"}` in `/var/lib/lawnberry-controller-agent` (0644, owner `lawnberry-agent`); `systemctl restart lawnberry-controller-agent` at 11:19:27: `latch_restored`, `fault_latched`, five `would_do` lines in `--status` |
| Re-arm, both sides | Pi `POST` re-arm: **200**, `failover.state: peer_validated` (11:19:39); Alta `python3 -m controller_agent --rearm`: `rearmed: fault latch cleared; state peer_validated (nothing on the machine changed)`, exit 0, file now `{"active": false, "reason": null}` |
| Five stop, start, re-arm cycles | in each of the five per-run result lines: Pi `fault_latched`/`peer_timeout` at the first `lost`, and again after the agent returned; Pi re-arm HTTP 200; Alta `rearmed (exit 0)`; then `peer ok`, `peer_validated`. The script's last line printed `false` for `all_latched_peer_timeout` and `all_rearmed` because it compared tuples with lists: that is a bug in the measuring script, not a failure (the per-run lines are the evidence). The three-stop capture was re-armed the same way |
| Final state | agent `active` and `enabled`; Pi `peer ok`, `peer_validated`, `rejected 0`; Alta `peer_validated`; latch file `{"active": false, "reason": null}`. `authority` stays `observe` on both sides; nothing was actuated |

Auth: `OPERATOR_AUTH_REQUIRED=0` in the deployed backend unit, so the re-arm route accepted the
request without a token (`require_operator_auth` returns at once). With it on, it needs a bearer
token from `/api/v2/auth/login` or an `X-Session-Id` manual-control session.

A restart of the backend is a Pi loss to the Alta: at 11:23:27 the other agent's restart made the
Alta latch `peer_timeout`, and when the backend returned the Pi latched too (`peer_reported_fault`);
both were re-armed by hand before the next test (Pi 200, Alta `rearmed`). After every backend restart with the Alta attached, both sides must be
re-armed (documented in `docs/controller-link-setup.md`).

`systemd-run -p EnvironmentFile=` on the Alta, 2026-12-07: `KEY=primary   # note` is read as
`primary   # note` (a trailing comment stays in the value); `KEY="Pi 5"` and `KEY=Pi 5` both read
`Pi 5`. The old `.env` example in `docs/controller-link-setup.md` had trailing comments on every
line and would have left the link `not_configured`; the example now puts comments on their own
lines.

## 2026-12-07 - WP6: the Pi 5 panel (pi5panel) replaces three panels

- Pi 5 (192.168.1.60): `/opt/pi5panel` installed from PR #50; `pi5panel.service` enabled, listening on :1337. The admin
  password was set with `python3 -m pi5panel passwd` fed from stdin (never in argv or a file in git).
- Old panels disabled and inactive (their unit files kept): `wifi-halow-admin`, `gps-admin`, `wificommand`,
  `wifi-halow-hostapd`, `wifi-halow-dnsmasq`, `wificommand-hostapd`, `wificommand-dnsmasq`. `ss -ltn` shows only :1337;
  :8088 and :1377 are closed. `/apps/lawnberry-pi/wifi-admin` moved to `~/lawnberry-backups/2026-12-07/`.
  Rollback: `panels/pi5panel/README.md`.
- Live check: the Playwright smoke (`PI5PANEL_URL=http://192.168.1.60:1337`) passed at 390 and 1365 px for all eleven tabs
  with no console error and no sideways scroll; screenshots looked at. Observed live: RTK fixed with 35 satellites, the
  GigaDev-BASE profile and the own-base profile adopted from gps-admin, Vision showing the CSI frame at mean brightness 0
  ("dark, not a camera fault"), Detectors "route not available on this backend" (PR #41 not deployed).
- Found by the browser, not by unit tests: index.html loaded app.js as a classic script (blank page). Found by a captured
  fixture: `morse_cli channel` output is tab-indented.
- `lawnberry-backend` was not restarted. Not verified: the write paths on the live Pi (Wi-Fi join, HaLow settings, source
  switch) were not exercised, so no link was interrupted.
### WP7: the RTK base and the rover's own-base input, 2026-12-07

Read on the Orange Pi (`192.168.1.61`) and the Pi 5 (`192.168.1.60`) between 11:00 and 11:35 UTC.
No service or configuration was changed on either board (temporary files were created and deleted).
The records in `/var/lib/rtk-base` were read through a list of named fields, so no coordinate reached
a transcript or this file.

| Item | Result |
|---|---|
| Survey, from the records (not a live read) | `survey-started.json`: started 06:06:44 UTC, 3600 s. `survey-status.json`, last written by a live `--survey-status` at 07:32:46 UTC: `valid: 2`, 3600 observations, mean accuracy **5.7 m**, position present. The lock's own copy of the survey evidence (`accepted-position.json`): `valid: 2`, mean accuracy 5.6 m. |
| Why no live `--survey-status` | The base is running. The tool stops `rtk-base.service`, reads the receiver and starts it again, so a read would have interrupted the stream; and a receiver locked in fixed mode no longer sends the status message (the tool's failure record from 04:25 UTC is that very error: `no checksummed PQTMSVINSTATUS received within 5 seconds`). The records are what its last successful read wrote. |
| Workflow stage | Locked at 07:33:19 UTC (source `survey`). The Orange Pi's boot ID differs from the one recorded at the lock, `cold_boot_verified: true`, and `fixed-verified` exists (both written 10:37:02 UTC). So the plan's WP7.3 and WP7.4 had been carried out before this task, by someone this task did not see; it did none of them. |
| Service | `rtk-base.service` active since 10:37:18 UTC with 0 restarts, `UnitFileState=disabled`. `str2str` publishes TCP 5017 and the NTRIP caster on 2101 that netpanel's stream settings add; both listen. |
| Stream on `:5017`, 11:04 to 11:28 UTC | Decoded with an independent CRC-24Q parser and again with netpanel's own `rtcm.Framer` (same result), 0 CRC failures. In 90 s: 541 frames, 1005 and the MSM7 messages 1077, 1087, 1097, 1117 and 1127 about once a second each, **no ephemeris message** (1019, 1020, 1042, 1046). **Every MSM message is empty**: satellite mask 0, 22-byte payload, 301 of 301 in 60 s. No NMEA sentence appeared in a 10 s look. A rover cannot get a fix from this. The cause (antenna, sky view, receiver state) is not diagnosed: reading the receiver means stopping the service. |
| What the route would say | By reading `rtk_base.py` (PR #32), not by calling it (it is not deployed): `reachable` is true for any CRC-valid frame and `message_types` lists the numbers, so this stream would show as answering with all five MSM types. The runbook's S5 and the dashboard card's caution say so. |
| Rover, Pi 5 | `/etc/default/rtk-ntrip` selects `RTK_SOURCE=ntrip` (RTK2go `WardFontaine`); `rtk-corrections` active since 02:25:58 EST (07:25:58 UTC) with 0 restarts, untouched. 8 GGA sentences in 8 s: quality 4 in all, 35 satellites, correction age 1.0 to 2.0 s. |
| The new input, run for real | `str2str -in tcpcli://192.168.1.61:5017 -out file://<temporary file> -s 10000 -r 5000`, 9 s, on the Pi 5 (the unit's own-base options, writing to a file and not to the bridge on :5016): connected over `wlan0`, 1485 bytes, 54 RTCM frames, 0 CRC failures (the empty MSM stream above). File deleted. The route and the firewall path from the rover therefore work. |
| Deployed variant | The Pi has gps-admin's `rtk-corrections.service` (`RTK_SOURCE`, `RTK_TCP_*`). The repository unit keys on `RTK_BASE_ADDR` as the plan says; the Pi's file has `RTK_SOURCE=ntrip` and no `RTK_BASE_ADDR`, so the new unit takes the caster there, as before. |
| Firewall | `nft -c -f systemd/rtk-base/lan.nft` passes on the Orange Pi (nftables v1.1.6, syntax check only, nothing loaded). The deployed `/etc/rtk-base/lan.nft` is netpanel's: it accepts 10/8, 172.16/12 and 192.168/16 on 5017 and 2101 before its drop. The repository file is the default for a base without netpanel; the installer never replaces an existing one. |
| Repository against the boards | `rtk-base.service` and `rtk-base-configure` in the repository had drifted from the Orange Pi's (the unit lacked `EnvironmentFile` and the start limit, the tool lacked `--duration`, the no-fix survey report and the failure record). Both now equal the board's (sha256 `b85cd036...` and `12ed16c0...`); the udev rule was already identical. The tests that pinned the old read-only `--status` were changed to the deployed behaviour. |

### HaLow topology in the repository, 2026-12-07 (WP11)

| Check | Result |
|---|---|
| Access point | Orange Pi 4 Pro, `hostapd_s1g` on `halow0`, SSID `orangepi4pro-halow0`, S1G operating class 71, channel 28 (the Pi 5 reads 5640 MHz), `br-ap` holding `192.168.1.61/32` |
| Stale addresses on the Pi 5's `halow0` | before: `192.168.77.1/24`, `10.41.254.3/16` and the lease `192.168.1.184/24`. Sources: `/etc/systemd/network/60-halow0.network.d/90-wificommand.conf` (the old wificommand AP mode) and `95-pizero-station.conf` (a fixed peer address on the Pi Zero AP's subnet). Nothing else in `/etc/netplan`, `/etc/systemd/network`, `/usr/local/sbin`, `/etc/default`, `/etc/NetworkManager`, `/apps/lawnberry-pi/.env` or `/etc/lawnberry` assigned or used them; `/etc/dnsmasq.d/wificommand.conf` still names 192.168.77.1 but its service is inactive |
| Change | both drop-ins copied to `~/lawnberry-backups/2026-12-07/` on the Pi 5 and removed; `95-orangepi-station.conf` (DHCP only) added; `networkctl reload` and `networkctl reconfigure halow0`, run over `wlan0` with the rollback ready (copy the two files back, delete the new one, same two commands). The link was never down for SSH |
| After | `ip -4 -o addr show halow0 | wc -l` = 1 (`192.168.1.184/24`, metric 700), associated to `a8:dd:9f:4d:c6:b1`, `ping -I halow0 -c 5 192.168.1.61` 0 % loss, 3.7 / 4.7 / 5.5 ms; source rule `from 192.168.1.184 lookup 915` and `halow-lan-routes.timer`, `halow-failover.service` active |
| Orange Pi `iw dev halow0 station dump` | exactly two stations: `a8:dd:9f:4d:c6:17` (the Alta, whose `halow0` reads that address) and `6e:58:aa:1e:1d:ee` (the Pi 5). Same two before and after the change |
| Updated `halow_station_check.sh` on the Pi 5 (read-only, routing file from the repository) | all PASS, the two `scan_freq` lines SKIP (`HALOW_SCAN_FREQ` unset; the live wpa config does not pin the scan) |
| Updated `halow_link_watch.sh` on the Pi 5 (`HALOW_WATCH_DRY_RUN=1`, state in `/tmp`) | associated, the ping bound to `halow0` to `192.168.1.61` answered, `down` = 0 |
| Live differences found and followed | Pi 5 `wpa_supplicant-halow0.conf` has one network block (the plan assumed two); Pi 5 `halow-txcap` reads `HALOW_TX_DBM` (26 dBm) where the repository's copy forced 27 dBm; the Alta's overlay is the WM1302 `halow-wm1302.dts` (the repository carried the Heltec one), its supplicant is `halow-client`/`halow-watchdog` (the repository carried `halow-link.sh`), and it has no `/etc/default/halow-routing` |
| Not verified | `halow-routing.pi5` was run from `/tmp`; it is not installed in `/etc/default/` on the Pi 5, and the installed `halow-*.sh` copies are still the old ones (WP12 deploys). Nothing was changed on the Alta or the Orange Pi |
### WP2e: the IMU, end to end on the bench, 2026-12-07

| Step | Result |
|---|---|
| Alta sampler | `lawnberry-imu` active; `/status` reports `state: running`, all four sensors present, bus `/dev/i2c-1` |
| Alta stream | `stream.sent` rising, `dropped: 0`, peer `10.73.56.1:47801` |
| Af the Pi | `tcpdump -ni eth0 'udp port 47801'` → 80-byte datagrams from `10.73.56.2`, 50 Hz |
| Pi backend (branch `complete/wp2-altanu-imu`) | `/api/v2/sensors/imu/status` → `source: real`, `age_s: 0.019`, roll −3.49°, pitch 0.74°, `heading_reference: alta_55951c60_0` |
| IMU loss | the Alta's unit stopped for ~4 s: the endpoint read `source: unavailable`, `detail: no datagram from the Alta IMU node`, `stream: {accepted: 0, peer 10.73.56.2}` — no stale reading was served, and no 0.0 age |
| Recovery | unit restarted: back to `source: real` within 4 s, with a **new** `heading_reference` (`alta_55951c60_0`) — a restarted sender is a new heading session, as the yaw fix requires |
| Fixed on the way | `/sensors/imu/status` hardcoded `last_read_age_s=0.0` and `running=True`; it now reports the driver's word, the age it reached, why, and the stream counters (5 tests) |
### WP8c: the starter is removed (R4/R19, R23/R14), 2026-12-07

| Item | Result |
|---|---|
| Software cannot crank | `tractor_starter.py`, the three `/tractor/starter/*` routes, the relay, the crank state fields, the config block and the front end (`StarterHold.vue`, `useHoldToCrank.ts`, the API calls, the store's `applyStarterReply`) are gone. `test_tractor_starter.py` and `StarterHold.spec.ts` deleted; every other test that cranked now sets the engine the way production does. |
| Engine mark | `TractorState.engine_detail`/`engine_voltage_v`; `TractorControlService.note_charging_voltage` judges the mark from the INA3221 reading the live-trigger sample already carries. `engine_running_voltage`/`engine_running_sustain_s` are `null` in `config/limits.yaml`: the `engine_running` gate refuses blade-on and missions with "engine-running signal not calibrated" until they are measured. |
| Engine kill | `relays.engine_kill { gpio: 20, active_high: true }` (R23/R14), energise-to-run: parked off at `initialize`, dropped by `_relays_off` and by `stop_engine`, reported as `engine_kill_output`. Included in `unassigned_relays`, so it keeps the platform disabled on the mower until the harness is confirmed. |
| PTO pin | `relays.blade_pto.gpio: 26` (R23); `check_hardware_pin_conflicts.py` passes with both pins in `spec/hardware.yaml`… (pending, WP8.7). |
| Tests | backend unit + contract suites and the front end's 757 unit tests pass; `vue-tsc --build` clean; ruff check/format clean. |
| Not done | The constitution amendment (WP12, one amendment for every changed MUST) and the acceptance criteria' bench measurements, which need the mower. |

## WP8.8: software I2C bus (R22), Pi 5 check, 2026-12-07 11:01 UTC (read only; config.txt untouched)

| Item | Result |
|---|---|
| `ls /dev/i2c-*` on the Pi 5 | `/dev/i2c-11`, `/dev/i2c-13`, `/dev/i2c-14` only (`i2cdetect -l`: a DesignWare adapter and two `107d5082x0.i2c` adapters). No `/dev/i2c-1` (the Sense HAT left) and no `/dev/i2c-3`. |
| config.txt | `dtparam=i2c_arm=off`; no `i2c-gpio` line. `/boot/firmware/overlays/i2c-gpio.dtbo` exists; its README: params `i2c_gpio_sda`, `i2c_gpio_scl`, `bus` (non-zero preferred bus number), clock delay default 2 us = about 100 kHz. |
| GPIO22, GPIO23, GPIO17, GPIO27 (and GPIO2/3) | `gpioinfo` (libgpiod 1.6.3, gpiochip0 = pinctrl-rp1): all `unused input`; RP1 `pinmux-pins`: `(MUX UNCLAIMED) (GPIO UNCLAIMED)`. Free. (`pinctrl` is not installed; the RP1 debugfs gave the same answer.) |
| Registry | `python3 scripts/check_hardware_pin_conflicts.py` exits 0 (and `--self-test`); GPIO 26 (PTO) and 20 (engine kill) of #34 do not collide with 22/23/17/27. |
| Not done | The `dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=22,i2c_gpio_scl=23` line is not in config.txt and the Pi was not rebooted (WP12). No I2C device is connected, so nothing was probed on bus 3; pull-ups on GPIO22/23 are not measured. The carrier CAD generators (`hardware/mounts/carrier_77603/wiring_*.py`) still route the PCA9685 to header pins 3/5. |

## WP12.1-3: `v3.0.0-rc1` tagged and deployed to the Pi 5, 2026-12-07 16:31 UTC

- Tag `v3.0.0-rc1` = `49cb6ea3` (main, CI green: lint, sim-tests, secret-scan, docs drift, TODO policy). Previous
  commit on the Pi: `029a906e`, no tracked local change (`git diff` 0 lines).
- Steps: `docs/runbooks/deploy.md` as rewritten in this change (checkout, `npm run build` 46 s, backend and
  frontend units from the tag with the old ones in `/root/lawnberry-units.bak-20261207`, `/opt/pi5panel` synced,
  restart of camera, backend, frontend and panel). The full installer was not run: it would enable units that
  are off on this Pi.
- After: all four services active; `/health` 200; UI 200 and `/api/v2/camera/stereo/status` 200 through the UI
  server; IMU running (`last_read_age_s` 0.016); stereo camera `active`, 2560x960, frame count rising, left and
  right frames 1280x960 JPEG with mean brightness 142; MJPEG stream delivers parts; Hailo detector online on
  `stereo_left_*` frames (`zoo-yolo26s-coco`); tractor `enabled: false`, not authorised, blade off; no
  warning-level line from the three units in the first 12 minutes.
- The Pi Camera v2 frame is black (1920x1080, mean 2.2, max 21 of 255): the camera answers, the scene or the
  lens is dark. The Alta detector reads that frame, so "0 detections" from it says nothing yet.
- `lawnberry-npu` on the Alta was stopped and disabled before the deploy; started by hand against the deployed
  `/api/v2/camera/npu-frame`: teflon delegate on the NPU, 5.0 fps, p95 43.6 ms, the Pi accepts every result
  (0 rejected). It is still disabled at boot.
- Not done: the I2C overlay line and the rewiring to GPIO22/23 (no `/dev/i2c-1` or `/dev/i2c-3` on the Pi, so
  the PCA9685, INA3221, BME280 and ToF pair do not answer); the units listed as "left as installed" in the
  runbook; `--role rtk-rover` (the rover is in use).

## WP4.5: the Alta detector's 30-minute gate, 2026-12-07 16:35-17:38 UTC (not passed: one item open)

`lawnberry-npu` (teflon delegate, `ssdlite_mobiledet_coco_qat_postprocess.tflite`) started by hand at 16:33:46 UTC
against the deployed `/api/v2/camera/npu-frame?size=320`. Both ends sampled once a minute for 1904 s (31 samples),
then the Pi's IMU status polled for a further 1800 s with the detector still running.

| Criterion (plan WP4.5) | Measured | |
|---|---|---|
| 30 minutes at 5 Hz | 4.998 frames/s on the Alta, 5.0 accepted/s on the Pi; lowest reported fps 4.95 | met |
| No lock-up; SSH uninterrupted | all 31 samples answered on both boards; errors feed/frame/infer/send 0; 0 restarts; 0 rejected by the Pi; largest result age seen 269 ms | met |
| Pi IMU age never over 0.2 s | second window: 3619 readings (about 2 per second), largest age 0.081 s, p99 0.035 s, none over 0.2 s; stream rejected 0. 5001 of the 8620 polls got no answer, which matches a 120-per-minute request limit (not confirmed); 30 polls at 5 Hz afterwards all returned 200 | met for the readings taken |
| SoC temperature under 80 C | 44.4 C at most | met |
| `infer_ms_p95` under 150 | 43.7 ms at most (p50 43.5) | met |
| A person or pet in view detected | not possible: the Pi Camera v2 frame is black (mean 2.2 of 255) | **open** |
| Memory | `MemoryCurrent` 347 MB after 34 minutes (limit 600 MB) | recorded |

After 64 minutes: 19300 frames, 5.02 fps, p95 43.7 ms, 44.0 C, 0 errors, 0 restarts. `lawnberry-npu` is running and
**not enabled at boot**: the plan enables it only when every row is met.

### WP4.5 continuity, measured 2026-12-08 16:22 UTC

The 30-minute gate's continuity is now read from systemd on the Alta, not inferred (Marshal SSH via the
direct link `10.73.56.2`; the Alta's WiFi stick rejects SSH): `lawnberry-npu`
`ActiveEnterTimestamp=2026-12-07 16:33:46 UTC`, `ActiveState=active`, `NRestarts=0` -> **23.8 hours
continuous** at the time of the check, with the two measured 5 fps samples (38,797 -> 38,872 accepted
over 15 s, infer 42-44 ms, age 115-172 ms) in the same window. The person-in-view row remains the only
open gate row (Pi Camera v2 frame still black, mean 1.8/255), so `lawnberry-npu` stays disabled at boot.

## Pi Zero 2 W as HaLow access point and RTK base: state at 17:40 UTC, 2026-12-07 (board not answering)

- RTK hat in jumper position B works while GPIO25 is held high: `rtk-base-configure --status` on `/dev/ttyS0`
  gave `firmware=LC29HBSNR11A01S mode=2 MSM=0 1005=1 ephemeris=0`; a temporary `str2str` stream gave the rover RTK
  fixed for 300 consecutive epochs (panel verdict "confirmed"). The unit's GPIO hold check, run under systemd with
  the unit's environment: exit 0 as installed, exit 1 with its message on a pin that is not output-high, exit 0
  with the setting empty. `rtk-base` is installed, disabled and has never been started (no position record).
- HaLow: morse 2.2.3 (DKMS, single-job build). Boots at 25, 8 and 1 MHz (ZeroHalowAp) ended in
  `morse_firmware_prepare failed: -5`. On a later boot at 25 MHz the firmware loaded on every attempt (56 of 56
  over 2 h 13 min) but `halow0` could not be set up: 1704 SPI errors (-71), 224 command timeouts, 55 driver
  restarts; `hostapd_s1g` exits with "Could not set interface halow0 flags (UP): Connection timed out".
- Ruled out by test on that boot: the RTK receiver's 1 Hz pulse on GPIO18 (off, on, off for about 2 minutes each
  with `PAIR752`, not saved: firmware loads 3/3, 4/4, 3/3; the carrier routes header pin 12 to mini-PCIe finger 8,
  which the Wio-WM6108 V30 schematic leaves unconnected), and which Wi-Fi radio carries the uplink (USB dongle,
  then the built-in radio: 5 more loads, none failed). The carrier's buck regulator enable is tied to 5 V.
  GPIO25 reaches only the carrier's GPS reset: fingers 19 and 25 are unconnected on the card.
- Rule breaches by an agent, both reverted: four live `modprobe -r morse` / `modprobe morse` runs and one boot
  with `spi_use_edge_irq=1` (`hardware/halow/alta-pi/GOAL-halow-uplink.md` forbids both).
- **Last command before the board stopped answering (17:27 UTC):** `dtoverlay=netpanel-halow` changed to
  `dtoverlay=netpanel-halow,speed=4000000` in `/boot/firmware/config.txt` (backup `config.txt.bak-20261207-speed`),
  `systemctl stop netpanel-ap@halow0`, `systemctl reboot`. No answer on 192.168.1.16, 192.168.1.36 or
  `pizero.local` for 15 minutes, and a ping sweep of the LAN from the Pi 5 found neither radio. About 100
  minutes earlier the uplink profile had been bound to the built-in radio (`connection.interface-name wlan0`,
  backup `/root/nm-connections.bak-20261207b`), so the USB dongle can no longer take the uplink. The owner
  reports the board stayed powered and never left; at 17:52 UTC its address still did not resolve from the Pi 5
  (`ip neigh`: INCOMPLETE, ssh: no route to host). Why it does not answer is unresolved: the probing itself
  (SSH every 30 s with a 10 s connect timeout) has not been ruled out, nor a slow boot or a different address.
  Probing is now one ping from the Pi 5 every 5 minutes, SSH only after two good pings. Pending on the board: `speed=4000000` (the owner asked
  for 8 MHz if it works; 8 MHz has not been tried since the firmware started loading).
- Not tried: a cold power cycle with the card reseated, and a boot with only the HaLow carrier fitted.
- 8 MHz boot (the owner's ask), 2026-12-07 19:08 UTC: the same failure as 25 and 1 MHz — the firmware
  download dies about 0.75 s in (`cmd53_write fn=2 0x00000000:14 ... ret:-71`), `probe failed -5`, no
  `halow0`. The clock is ruled out in the cold-boot regime as well. The config is left at
  `speed=8000000`. The stop rule applies: the next step is physical — power off, reseat the mini-PCIe
  card, boot with only the HaLow carrier fitted, then re-stack with the RTK hat in position B.

## WP12.1: the final tag `v3.0.0`, cut and deployed to the Pi 5, 2026-12-07 18:52 UTC

- `v3.0.0` = `1681f3ef` (main, CI green: lint, sim-tests, secret-scan, docs drift, TODO policy).
  Deployed per `docs/runbooks/deploy.md`: checkout the tag, restart camera, backend, frontend and
  panel. No frontend, systemd or panel file changed between `v3.0.0-rc1` (`49cb6ea3`) and this tag,
  so the bundle and the units were not rebuilt.
- After: `git describe --tags` = `v3.0.0`, clean tree; backend, frontend, camera and `pi5panel`
  active; `/health` 200; UI 200; stereo camera `active` 2560x960 with a 0.04 s old frame.
- The owner items still open are unchanged and listed in `STATUS.md`.
## WP8.8 on the Pi 5: the software I2C bus is enabled, 2026-12-07 19:03 UTC (one reboot)

- `dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=22,i2c_gpio_scl=23` added to `/boot/firmware/config.txt`
  in its own `# >>> lawnberry i2c software bus (R22)` block (backup `config.txt.bak-20261207-i2c`),
  one reboot. GPIO22/23 were recorded free at 11:01 UTC.
- After: `dmesg` shows `i2c-gpio 300000002.i2c: using lines 593 (SDA) and 594 (SCL)`; `/dev/i2c-3`
  exists; `i2cdetect -y -r 3` is empty (no device wired yet); the `servo_bus` gate no longer
  blames the bus (it checks the bus exists; board-absent is reported when the platform is
  enabled, which is `false`); backend, frontend, camera and panel active; `/health` 200;
  `git describe --tags` = `v3.0.0`, clean tree.
- The PCA9685, INA3221 and BME280 still need wiring to GPIO22/23 (owner).

## Owner decisions and enactment, 2026-12-07

- **VLA image input:** the owner selected the USB stereo camera's left eye. The AI loop's frame
  recorder already captures the stereo pair from the camera service; the VLA's `image` input
  now consumes `MowerDataFrame.stereo_left`. The Pi Camera v2 remains the Alta NPU feed.
- **Alta NPU boot:** at the owner's direction, `lawnberry-npu` was enabled and confirmed active
  on `ubuntu@192.168.1.63`. The last Pi Camera v2 sample was black (mean 1.8/255); therefore
  the manual person/pet detection check is unverified, not passed.
- **Pi 5 units:** the owner chose backup, certificate renewal and remote access. The backup and
  certificate timers are enabled/active; `lawnberry-remote-access.service` is enabled/active.
- **Pi Zero:** the owner chose the Zero 2 W as the permanent Orange Pi replacement and chose
  to carry the Orange Pi's saved RTK position, without publishing the coordinates. The last
  check found `speed=10000000`, no `halow0`, and both `netpanel-ap@halow0` and `rtk-base`
  inactive; the kernel still reports Morse SPI firmware preparation/probe failure. AP+RTK
  coexistence remains unverified and needs hardware recovery.

- Post-enable check: `lawnberry-npu` remained enabled/active (`state=running`, `delegate=teflon`,
  `fps=5.0`, `frames=116394`). A direct Alta-to-Pi request for
  `/api/v2/camera/npu-frame?size=320` returned HTTP 200, 2,304 bytes in 33 ms. The status file
  still carries an earlier feed-timeout `last_error`; the successful probe does not prove there
  are no intermittent errors.
## Pi Zero 2 W HaLow: the 10 MHz boot and the end of the software levers, 2026-12-08 10:23 UTC

Boot `bd08a325`, owner power cycle, jumper A, RTK hat on the header, USB Wi-Fi dongle removed,
`dtoverlay=netpanel-halow,speed=10000000`, `options morse spi_inter_block_delay_bytes=250`, and the
90 s `morse-halow` `ExecStartPre` delay. The firmware loads at boot+109 s, then the **first data block
write** fails exactly as on every earlier boot:

```
morse_spi spi0.0: Loaded firmware from morse/mm6108.bin, size 478456, crc32 0xf2bfb6fc
morse_spi_find_data_ack failed
morse_spi spi0.0: spi: cmd53_write fn=2 0x00000000:15 r=0x10050002 b=0x00100002 (ret:-71)
morse_firmware_prepare failed -> probe failed -5
```

Counters this boot: `fw_load=1 prepare_failed=1 probe_failed=1 spi_-71=7`, no `halow0`.

| Lever tried across boots | Result |
|---|---|
| SPI clock 25, 8, 4, 1, 10 MHz | identical first-block `ret:-71`; 4/8/10 MHz in the cold regime |
| `spi_inter_block_delay_bytes` 1 then 250 | no change |
| 90 s settle before `modprobe morse` | probe at boot+109 s fails the same way |
| USB Wi-Fi dongle removed | no change |
| True cold power cycle | warm and cold boots both fail; cold dies at the first block, warm later |

The RTK half is independently solved on jumper A: the receiver answers on the CP2102N USB bridge
(`firmware=LC29HBSNR11A01S mode=2 MSM=0 1005=1`), GPIO25 is held output-high by its boot block, and
`/etc/rtk-base/receiver.env` points at the by-id path. `rtk-base` itself is **disabled** and fails to
start with `no fixed-position record or accepted candidate` - exactly the pending position decision
(lock a survey, or carry the Orange Pi's record over). The plan enables it only after the lock and the
cold-cycle attestation (WP7.3-4), so this is the expected state, not a fault. The HaLow half has no
software lever left. The card or the Seeed
WM1302 carrier is the suspect; the next step is a different card (Heltec) or carrier (owner hardware).

## v3.0.1 deploy: the VLA reads the USB stereo left eye, 2026-12-08 17:55 UTC

- Tag `v3.0.1` = `ffa1c672` (main: #68 the VLA source change + #69 the record dedupe). The tag was
  cut only after the push run's `sim-tests` reached `completed/success`; lint, secret-scan, TODO
  policy and docs drift were already green on the head.
- Pi 5: `git checkout -qf v3.0.1`; `git describe --tags` = `v3.0.1`, tracked tree clean. No frontend,
  systemd or dependency change since `v3.0.0`, so only the backend restarted (no `uv sync`, no
  `npm build`).
- `backend/src/services/ai_inference_service.py` carries the stereo-left input (three `stereo_left`
  references): the VLA reads the USB stereo camera's left eye; the Pi Camera v2 feed stays for the
  Alta NPU - the owner's device split.
- After: backend, camera and frontend `active`; `/health` 200. IMU `source: real`, age 0.012 s.
  Stereo `active` 2560x960, frame age 0.04 s. Detectors: hailo online, alta_npu online, delegate
  `npu`.
- `/health` `overall_status: critical` is the pre-existing not-wired sensor state, not a v3.0.1
  regression (`backend/src/core/health.py` is unchanged between `v3.0.0` and `v3.0.1`): gps, imu and
  stereo_camera healthy; environmental `not_fitted`; **tof** and **power** are declared on software
  I2C bus 3 (R22) but their boards are not wired yet, so they read `offline/critical`. Open
  observation for the owner, not a deploy blocker: tof/power read `critical` while environmental
  reads `not_fitted` although all three are declared in `config/hardware.yaml` - the
  fitted/not-fitted mapping is inconsistent for declared-but-unreachable sensors.

## Pi Zero 2 W becomes the HaLow access point: the Heltec card works on the Seeed carrier, 2026-12-08 18:21 UTC

The owner seated the Heltec HT-HC01P V2 (MM6108-MF08551, Mini PCIe) on the Seeed WM1302 carrier
that had been holding the failing Quectel FGH100M / Wio-WM6108 card. On a fresh boot the Morse
driver probes it and `halow0` comes up as an access point - the card swap unblocks the Pi Zero
HaLow AP that every software lever (SPI clock 25/8/4/1/10 MHz, inter-block delay 1/250, the 90 s
settle, dongle out, warm and cold boots) had failed to bring up with the Seeed card. The SPI
pinout is compatible after all; the earlier "not a drop-in" reading was too pessimistic about the
edge wiring.

Measured on the Zero (boot `c04fb61e`):

- `morse-halow` and `netpanel-ap@halow0` both active; `halow0` UP, bridged into `br-ap`.
- AP: SSID `orangepi4pro-halow0`, channel 28, operating frequency 916 MHz, **operating BW 8 MHz**
  (the GOAL file's mandatory bandwidth), primary BW 2 MHz.
- `page_stats`: Beacon Tx 3134, Data Tx climbing, **Page write fail: 0**, No page: 0 - the SPI
  link to the card is solid, unlike the Seeed card's `cmd53_write ret:-71`.
- Stations: `Num assoc STAs: 2`. The **Pi 5** (`02:00:00:00:00:61`) reports "Connected to
  c2:5a:30:53:a6:e3 ... SSID orangepi4pro-halow0" (the Zero's AP MAC); the **Alta**
  (`a8:dd:9f:4d:c6:17`) is fully associated (AUTH/ASSOC/AUTHORIZED, WPA2-SAE) with rx 133 / tx 84.
  Both mower boards reconnected to the Zero as stations - the Zero has replaced the Orange Pi as
  the mesh access point.

Caveat - board config file: the driver still loads `bcf_fgh100mhaamd.bin` (the Quectel/Seeed
card's BCF). Heltec's FAQ requires `bcf_mf08551.bin` for the MM6108-MF08551 and warns other BCFs
"may result in abnormal RF power output"; that file is not in `/lib/firmware/morse/`. TX is capped
at 26 dBm by `tx_max_power_mbm=2600`, so commanded power cannot run away, but the RF calibration
is for the wrong module. Follow-up: obtain `bcf_mf08551.bin` (or the closest US MF BCF) and re-test.

This retires the "Pi Zero is retired" line in the topology docs: the Zero is now the HaLow
access point and, with the LC29H on jumper A / the USB bridge, the intended RTK base host.

## Pi Zero fresh RTK survey and the panel re-pointed at the Zero, 2026-12-08 21:54 UTC

The owner chose a fresh survey over carrying the Orange Pi record. `rtk-base-configure
--survey --duration 1200` ran on the Zero's LC29H(BS), polled every 60 s to completion:
**valid=2, 1200 observations, mean accuracy 5.2 m**. Accuracy hovered 4.7-5.7 m the whole
run and never converged toward centimetres, matching the Orange Pi's 5.7 m survey on the
same antenna: the limit is antenna sky view / multipath, not survey length. The fix itself
is not recorded here. That position was not locked; the base was locked the next day from
the rover's RTK-fixed solution (WP7.2-4 below).

netpanel was re-pointed at the Zero in PR #74, which was not merged then. `main` had its
device list and uplink address another way by 2026-12-24 (#82: no entry for the board the
panel runs on, no stored HaLow leases, `UPLINK` at `192.168.1.16`, DHCP accepted), and
took the PR's board-neutral wording ("this board" instead of "this Orange Pi") on
2026-12-24.

## WP7.2-4: RTK base locked, cold-cycled and streaming (Pi Zero), 2026-12-09

- Position locked and verified from the co-located LC29H(DA) rover's RTK-fixed (GGA quality 4)
  solution against WardFontaine, ellipsoidal height from the base's own SVIN survey; the GGA
  field-9 altitude was excluded as a datum outlier (EGM84 geoid cross-check). Coordinates are not
  recorded here. `rtk-base-configure --verify-fixed --port /dev/ttyUSB0` exits 0.
- Host is the Pi Zero 2 W (not the Orange Pi). `/etc/rtk-base/receiver.env` binds
  `RTK_BASE_RECEIVER=/dev/ttyUSB0` — the promoted record's serial path; the by-id symlink resolves
  to the same CP2102N. Backup `receiver.env.bak-20261209`.
- nft 1.0.6 rejects `destroy table inet …` (syntax error). `systemd/rtk-base/lan.nft` now uses
  `add table inet lawnberry_rtk` + `flush table inet lawnberry_rtk` (idempotent on 1.0.6);
  `nft -c -f` exits 0 and `table inet lawnberry_rtk` is applied.
- `rtk-base.service` enabled and active; `ss -ltn` shows `0.0.0.0:5017`; str2str reads
  `/dev/ttyUSB0` at ~9.5–10 kbps.
- RTCM decode (12 s capture, pyrtcm 1.2.1): 131/131 frames valid, 0 CRC errors — 1005 (station
  ARP) + MSM7 1077/1087/1097/1117/1127 (GPS/GLONASS/Galileo/QZSS/BeiDou) + ephemeris
  1019/1020/1042/1046. No 1006; 1005 alone carries the ARP the rover needs.
- Not done here: rover cutover (WP7.6-7) — the Pi 5 rover still pulls WardFontaine.

- Rover state measured 2026-12-09 (Pi 5 192.168.1.60): `/etc/default/rtk-ntrip` has
  `RTK_SOURCE=ntrip`, `RTK_BASE_ADDR=` and `RTK_BASE_PORT=` empty; `rtk-corrections` active;
  GGA quality 4 (RTK fixed), 34 sats, HDOP 0.55, diff age 1.0 s. The rover is on the external
  NTRIP (WardFontaine), not the Pi Zero base — the cutover has not been applied.

- Live netpanel on the Zero (:1337, `/opt/netpanel`) was patched to the same add+flush pattern
  and restarted (backup `rtkbase.py.bak-20261209`); `render_nft` now returns add+flush and no
  `destroy`, so a stream edit through the panel cannot reintroduce the nft 1.0.6 failure.

## v3.1.0-rc1 on the Pi 5 and the Alta, 2026-12-24 02:10 to 02:20 UTC

- Tag `v3.1.0-rc1` = `ad7ce1f3`, the head of #82 (not merged yet), on which all 17 checks passed.
- Pi 5: from `v3.0.1` with ten files edited by hand (all of it in the tag, or replaced there by a later
  form). Installed as `docs/runbooks/deploy.md` says, the three units together. `git status` is clean.
  Backend, outputs guard, camera, web server and panel active, no restart, no warning in the first minutes.
  After that the new loop watch reported a hold of 169 to 226 ms every four to six minutes: Python's garbage
  collector, fixed after this tag.
  Tilt over the cable at 0.01 s, both eyes of the stereo pair, the Hailo detector `live`, the radio `up`
  and answered from behind the access point. `/health` went from `critical` to `degraded`; what is left is
  the power monitor, which the owner switched off.
- Alta: from the same tag as `docs/runbooks/deploy-alta.md` says. Agent, tilt sender, NPU detector and panel
  active, no restart; the detector runs at 5 frames/s in 44 ms. The cut line is installed and switched off
  (`"cutline_model": ""`): its model has not learned this lawn.
- Seven pages opened in a browser without an error.
- Both sides hold a latched fault, as after every restart (R36). A person re-arms them. The mower platform
  stays `enabled: false`, so nothing is driven and the guard only waits.
- Not measured: anything on the mower.

## v3.1.0-rc2 on the Pi 5, 2026-12-24 04:02 to 04:25 UTC

- Tag `v3.1.0-rc2` = `9a2e92b3`, the head of #82 (not merged yet), on which all 17 checks passed. New against
  rc1: the garbage collector leaves the loaded libraries out, and the general limit is 5 requests a second and
  60 at once. None of the changed files runs on the Alta, which stays on rc1.
- Installed like rc1. All five services active, no restart, the same addresses answer.
- Holds of the event loop over 100 ms: with rc1 21 in 110 minutes, 169 to 226 ms, six of them over 200 ms.
  With rc2 none in the 21 minutes after the start-up. During the start-up both versions hold it for 3.3 s and
  1.7 s while the sensor drivers load; with the platform enabled they load before the watchdog starts.
- The camera service logged about 1,000 warnings an hour, "Connection lost": the backend opens one connection
  for each picture and hangs up. No fault. It is a debug line after this tag.
- Processor: 70 to 73 C with nothing to do, 79 C during the bench. `vcgencmd get_throttled` says 0x80000: the
  soft temperature limit was reached since the start on 22 December. The Pi's device tree has the fan
  `disabled`, so none is connected; `hardware/mounts/carrier_77603/README.md` plans an Active Cooler.
- Not measured: anything on the mower.

## v3.1.0-rc3 on the Pi 5 and the Alta, 2026-12-27 16:35 to 16:39 UTC

- Tag `v3.1.0-rc3` = `6dfd049a`, `main` after #87, on which all checks passed. New against rc2: #83 to #87. Both boards
  held exactly the files of rc2 before (those of the Alta are the same in rc1), with no edit of a tracked file.
- Pi 5: installed as `docs/runbooks/deploy.md` says. Two Python packages were missing and are installed: `msgpack-numpy`, without
  which a recorded drive has no pictures, and `pytest-timeout`. Three units and `halow-station-check.sh` are the tag's;
  `halow-lan-routes.sh` was edited on this Pi and stays (the tag changes only its comments). `/etc/lawnberry` was closed to the
  services and is open now, as `docs/second-mower.md` says. All five services active, no restart, no warning in the first 25
  minutes; `/health` says `healthy`; the tilt sensor, both eyes, the Hailo's and the Alta's detector work as before. 72 C.
- A recording at the desk, 21 s with both eyes: 80 pictures, 16 MB, each with its line in the index. Without a position: the
  rover has no fix there.
- Alta: from the same tag as `docs/runbooks/deploy-alta.md` says. Agent, tilt sender, NPU detector, panel and radio watchdog
  active, no restart; 5.0 pictures a second in 45 ms. The cut line stays off.
- The stereo relay is on the Alta (`scripts/install_stereo_relay_alta.sh`) in place of `lawnberry-video-relay`, which had
  failed since 26 December: it was tied to an address the radio no longer has. The Pi Camera's stream and the stereo pair
  (1.45 Mbit/s) reach the Thor over the Wi-Fi. No result has gone back through it yet: the Thor's service is not installed.
- The Alta froze again at 13:33 UTC, before the install and for the fifth time since it is watched. Its hardware watchdog (R31)
  restarted it after a minute, and it was back after two and a half.
- Both sides hold a latched fault, as after every restart (R36). A person re-arms them. The platform stays `enabled: false`.
- Not measured: anything on the mower.

## v3.1.0-rc4 on the Pi 5, the clock setting on the Alta, 2026-12-27 19:07 to 20:19 UTC

- Tag `v3.1.0-rc4` = `c32eb044`, `main` after #91. New against rc3: #88 to #91.
- Pi 5: installed as `docs/runbooks/deploy.md` says, 20:17 to 20:19 UTC, without an undo. It changes the camera service and the
  dashboard; no setting, unit, database layout or package. All five services active, no restart, no warning since; `/health`
  answers; the tilt sensor, both eyes, the Hailo's and the Alta's detector work as before.
- All 15 pages of the dashboard opened in a browser without an error. The AI page says `Runs on the Hailo: No` for the driving
  model and `Present` for the detector's chip.
- Alta, 19:07:15 UTC: `lawnberry-cpufreq.conf` is in, as `docs/runbooks/deploy-alta.md` says (R40). It worked at once, without a
  restart: not a moment at 500 MHz since. At the next start it comes after 10.6 s; the kernel's clock driver, built in, is
  ready after 2.7 s. The programs there are those of rc3; rc4 has no change for them.
- What will show whether the step was the cause: at one freeze in 30 h, six days without one (until 2027-01-02 19:07 UTC) would
  be luck 1 time in 120. `lawnberry-video-relay`, which ran in all five runs that froze, was replaced 2.5 h earlier, so a quiet
  week may also be due to that.
- Both sides hold a latched fault, as after every restart (R36). A person re-arms them. The platform stays `enabled: false`.
- Not measured: anything on the mower. The rule for a covered or dark lens has not met one on the Pi yet; it holds only drives
  that the Thor plans.

## v3.1.0-rc5 on the Pi 5, 2026-12-27 23:43 UTC

- Tag `v3.1.0-rc5` = `366274c6`, `main` after #93. New against rc4: #92 (the records of rc4, the `.env` check that downloads for
  itself) and #93 (nothing drives, records or learns through a covered lens).
- Pi 5: installed as `docs/runbooks/deploy.md` says, 23:43 UTC, without an undo. Nothing was built: rc5 changes no setting, unit,
  database layout, package or page of the dashboard. The camera service, the backend and the frontend were restarted. All five
  services active, no restart since; `/health` answers; the tilt sensor, both eyes, the Hailo's and the Alta's detector work as before.
- The installing script now refuses while a model is scored on the Hailo chip (`hef-score`), and waits when that begins during the
  installation: a restart of the camera service would end that run, and it is not repeated by itself.
- The Alta keeps rc3 and the clock setting of rc4; rc5 has no change for it.
- Both sides hold a latched fault, as after every restart (R36). A person re-arms them. The platform stays `enabled: false`.
- Not measured: anything on the mower. The rule of #93 has not met a covered or dark lens on the Pi: from 20:23 to 23:53 UTC the left
  eye's picture was read every 20 s (615 times) and was never dark.

## The yard detector on the Pi's chip, the first dark picture, and two hours without the Pi: 2026-12-28, 00:10 to 06:50 UTC

- **The yard detector.** The training of the 61-class detector (`real_v2`) ended on 27 December after 150 rounds. Its round 115
  was converted for the Hailo-8L on the workshop's processor (01:15 to 05:38 UTC, at the first try) and scored on the Pi 5's
  chip from 06:46:07 to 06:49:07 UTC. The live detector was off for those 3 minutes and is back with the zoo model.
- On 1,164 held-out photos the chip finds 0.632 of the 3,228 boxes at confidence 0.25 (the float model: 0.643) at the same
  precision, 0.753; of people, pets, wildlife and children together 0.737 (0.751). With `logit_offset` 0.26 no class loses more
  than 0.10 recall against the float model. The table: `docs/autonomy-toolchain-matrix.md`, "The final model on the chip".
- **Nothing is installed.** No yard model runs on any board. The run with the offset is the one that decides, and it passed.
  Still to do for this model: the second look, the class limits and the approach tests (R34, on hold), and then installing
  it with the corrected sidecar.
- **The rule of #93 met its first dark picture on the Pi.** At 04:24:50 UTC the light went off in the room where the mower's
  camera stands. Between two readings 20 s apart the mean grey of the left eye's picture fell from 22.7 to 2.5; the rule said
  "sees nothing", and the detector went from live to stale with "the left lens of the stereo camera sees nothing: is it covered,
  or is it too dark or too bright?". All 105 readings to 04:59 UTC said the same and none flickered; the detector still said so
  at 06:50 UTC. The picture is a dark room with one small lamp. Not seen yet: the way back when the light returns.
- **The Pi 5 was off from 00:11 to 02:09 UTC.** Its own log says "Undervoltage detected!" at 00:10:20 and at 00:11:25, the only
  such lines since 20 December, and ends there, without a shutdown; the Alta saw the cable to it go dead a second later. Its
  HaLow radio stayed associated to the access point meanwhile. It started again at 02:09:06 UTC; how is not on record. After it:
  `v3.1.0-rc5`, every service active, 5.0 V at the input, no throttle flag, the latched faults of every restart. The Pi's
  supply needs a look before anything drives.
- Not measured: anything on the mower.

## The ground-type model, the restored tools on the card, and the Pi 5 without power again: 2026-12-28 and 29

- **The ground-type model is trained.** `ground_v1` ended its 100 rounds on 2026-12-28 at 19:28 UTC after 17.5 hours on the
  Thor (the trainer's best mean IoU 0.72, at round 98). The follow-up exported it to ONNX (the same class as the checkpoint on
  every pixel of 18 held-out pictures) and scored it on 5,519 held-out pictures of 9 public sources, each at its own size.
- Of the ground a mower must not drive on, 5.6 % was called drivable; counting only what does damage (bed, water, drop-off,
  hole, hard obstacle, other), 3.0 %. Of the drivable ground, 5.4 % was called not drivable. Mean IoU of the 13 classes: 0.74.
  Worst: soil (23 % called drivable), drop-off (21 %), hole (16 %; learned and tested mostly on road potholes), bed (11 %).
- What these numbers cannot tell: the same pictures chose the checkpoint, and none comes from this mower's camera. Of the two
  sources at mower height, one marks no ground that is forbidden; the other (733 pictures of 2 recordings) gives 2.3 %.
  The model is not compiled for the Hailo, and nothing steers or stops by its mask. `docs/ai-architecture.md`.
- **GR00T, Cosmos and 3DGRUT pass on the Thor's card again** (2026-12-28, 20:06 to 20:38 UTC, nothing else on the card):
  their first run there since they came back from the backup. `docs/autonomy-toolchain-matrix.md`, "Moved on the Thor".
  A run the day before, beside heavy processor jobs, had given GR00T's right answers at 1.5 to 2.5 times its recorded time.
- **The Pi 5 was without power a second time**, from 2026-12-28 14:25:53 UTC to 2026-12-29 18:18 UTC. Its log ends in the
  middle of ordinary requests: no shutdown, and this time no "Undervoltage detected!" line before it. How it came back is not
  on record. After it: `v3.1.0-rc5`, every service active, 5.08 V at the input, no throttle flag, the latched faults of every
  restart. Two losses of power in two days: the supply needs a look before anything drives.
- **The Pi's daily package update restarts the mower's services.** On 2026-12-28 at 11:30:40 UTC and on 2026-12-29 at
  19:06:59 UTC, each time within half a minute of an `unattended-upgrade` run that replaced libraries, the camera service and
  the backend were stopped and started (on the 28th ssh, the firmware updater and `lawnberry-remote-access` with them, and
  the outputs guard with the backend). The stops were clean, and nothing was driving. By all signs this is `needrestart` 3.6,
  which is installed: nothing on the Pi tells it to leave the mower's units alone. On a mower at work the control software
  would be restarted at an hour nobody chose. Not changed: what the Pi may update by itself is the owner's decision.
- Both update runs also ended with an error: the stock kernel package `6.8.0-1068-raspi` cannot be configured, because the DKMS
  module `spi-gpio-paced` 1.0 does not build for it. The Pi runs `6.12.21-morse+`, and the update tries again every day.
- **The rule of #93 lets go by itself.** The camera service that began on 2026-12-28 at 02:09:31 UTC with the rule's message was
  live when the light went off at 04:24 UTC: the same process, which writes the message again only after ten seconds of seeing.
  The message came at both starts after the power returned (also 2026-12-29, 18:18:51 UTC) and not at the restart of 19:07 UTC,
  after which the detector is live. The return of daylight on the 28th is not in the log: the service writes only when a lens
  stops seeing, and the power went at 14:25 UTC.
- Not measured: anything on the mower.
