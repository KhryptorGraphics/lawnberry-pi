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
