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
| Before | mountpoint `deepsouth` on rtk2go.com; GGA quality 2, 30 satellites, HDOP 0.6, age field empty. The GGA uplink position in the file was about 170 km from where the rover is. |
| Distance to `deepsouth` | 194 km (rover GGA position against the caster table) |
| Nearest free base | `WardFontaine`, 8.5 km by the caster table; next nearest 147 km. Source: the public RTK2go table (726 mountpoints with a position). |
| Change | `NTRIP_MOUNT=WardFontaine`, GGA uplink position set to the rover's own (3 decimals), comment block rewritten; `systemctl restart rtk-corrections` once. Caster, port and credentials unchanged. |
| Base stream, decoded on the Pi for 12 s | RTCM 1006, 1033, 1074, 1084, 1094, 1124, 1230, each at 1 Hz, 0 CRC failures. Receiver "SEPT MOSAIC-X5", firmware 4.14.10.1. Baseline from message 1006: **8.11 km**. Signals: GPS 1C+2W, GLONASS 1C+2C, Galileo 1C+5Q+7Q, BeiDou 2I+6I. |
| After, first 7 minutes | GGA quality **5 (RTK float)** on 420 of 420 epochs; no fixed epoch. Correction age mean 1.1 s, maximum 3.0 s. 31-32 satellites, HDOP 0.5-0.6. |

Not yet met: Objective 5 asks for quality 4 (fixed) at every corner of the mowing area. The base
sends no GPS L5 and no BeiDou B2a, so for the rover (an L1/L5 receiver) only Galileo is common on
two frequencies.

