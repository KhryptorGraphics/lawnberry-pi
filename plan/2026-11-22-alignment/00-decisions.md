# Alignment decisions

Owner decisions taken during the project-wide alignment. These govern where documents disagree.
Sources for each contradiction are in `01-requirements-register.md`.

## Decided by the owner

| # | Topic | Decision | Consequence |
|---|---|---|---|
| D1 | Mower model | Toro TimeCutter **77603** (60 in) | Platform doc, config, spec and constitution change from 77502. |
| D2 | Blade (PTO) | **Software engages and disengages the blades** | The dashboard keeps a blade on/off control. See conflict C1. |
| D3 | Failsafe | **Software-only** heartbeat between Pi and Alta; no external watchdog, no added physical E-stop | Constitution amended (major version). The software stop path is the only stop path. |
| D4 | Old push-mower platform | **Removed entirely** | RoboHAT, joystick control page, IBT-4 blade driver and ultrasonic code and tests are deleted. |
| D5 | Engine on E-stop | **Keeps running**: levers neutral, blades off, engine idles | Engine is shut off only on a controller fault. |
| D6 | Starter | **Press and hold**, with a maximum crank time; stops on release or link loss | Replaces the fixed 800 ms pulse. Starting still needs a person at the mower (OEM park interlock). |
| D7 | Solar | Removed (2026-11-21) | Done in commit `5eeab8a`. |
| D8 | Commits | One commit per finished, tested phase on `feat/project-alignment`; no push, no deploy | |

## HaLow (owner statement, not a choice between the offered options)

The Pi 5 and the Libre Alta are both connected over HaLow to the Pi Zero access point now, and are
available for testing and configuration. A second access point is planned so the Pi 5 and the Alta
each get their own, on different channels.

Applied as: the link model is **per controller** (each controller reports its own link and the
access point it is on), not one shared link. The HaLow link service and router were merged into
the trunk on 2026-12-04 (`integration/2026-12-04`); the controllers report fills this controller's
link from it, and the peer's link stays "not available" (not observable from this side).

## Conflict created by these decisions

**C1. Blade control versus the carrier wiring.** D2 says the software engages the blades. The
carrier committed in `e6496fa` mounts K-PI and K-ALTA as two *permission* contacts in series, and
its wiring sheets and README describe permit-only PTO. A design in which software engages the PTO
needs a contact that switches the PTO clutch circuit itself. That wiring is not designed. The CAD
and wiring pictures are unchanged; on this point they are superseded and need an owner-approved
electrical design before the project can be called aligned.

## Defaults applied where the owner has not ruled (October 30 documents win)

- Throttle servo: designed to be driven from the Alta's PCA9685 channel 1. `config/tractor.yaml` still
  drives it from the Pi's channel 1, because the Alta's I2C bus and address are undecided.
- GNSS: LC29H-DA (as configured), not ZED-F9P.
- Operating system: as deployed (Ubuntu 24.04 on the Pi 5); the "Bookworm exclusively" wording goes.
- INA3221: battery is channel 3.

## Still open (shown in the dashboard as "not fitted" / "not decided")

- Seat / operator-presence circuit: satisfy or bypass.
- Engine-kill contact form and the mower's serial number.
- Relay coil supply, multiplexer supply, relay GPIO pins, the Alta's I2C bus and address.
- Converter makes and models.
- `docs/tractor-acceptance-criteria.md`: restored 2026-12-04 and rewritten to D3 (software heartbeat
  failsafe); its pass/fail fault-to-safe-state time is still an owner decision.
- Starter: D6 (press-and-hold, 2026-11-22) contradicts the 2026-10-31 scope update on `origin/main`
  (manual key start only, no starter relay). The trunk keeps D6 with the relay pin unassigned;
  the owner must rule which one stands.
