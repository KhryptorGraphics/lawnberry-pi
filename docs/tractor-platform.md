# Ride-on Zero-Turn Mower Platform (Toro TimeCutter conversion)

The platform is a converted **Toro TimeCutter MAX Havoc MyRIDE 60 in zero-turn mower
(ZTR), model 77603** — a gas-engine vehicle with twin-lever hydrostatic drive — not a
differential-drive robot. There is no steering wheel, gas pedal, clutch, or gear selector: each
of the two drive levers independently commands its own side's ground speed and direction, and
the mower's own hydrostatic transaxles turn that into motion (push a lever forward to drive
that side forward, pull it back to reverse it, center it to stop that side). The engine and
both hydrostatic transaxles are kept stock; servos push and pull the existing drive levers.

**Nothing in this document has been validated on the mower.** Where it says "decided" it means
the owner or the constitution has ruled; it does not mean built, wired or bench-tested.

The older ASMC-04B **24 V** servo power design is superseded. The mower's 12 V starting battery
feeds each steering servo through its own owned converter, and the owner-reported "150 kg-class"
servos' make, rated voltage and current are still to be inspected
(`2026-10-30-integrated-hardware-and-control-decisions.md`). `hardware.md` and the linkage
estimate under `hardware/mounts/` were written for the earlier 50 in model (see "Legacy
references" at the end) and are sourcing and estimate references only, not an order sheet or a
fit for the 77603.

The platform exposes the five discrete actuators below, driven by two controllers.

## Controllers and links

- **Raspberry Pi 5 — primary controller.** Runs the backend, the dashboard and normal motion.
- **Libre Alta — backup controller.** A running second controller that watches the Pi and holds
  the throttle servo and the multiplexer select line. It never takes over mowing; it only stops.
- **Failsafe is software-only (owner decision, constitution 6.0.0).** The two controllers monitor
  each other by heartbeat. There is no external hardware watchdog and no added physical E-stop.
  The design is in `2026-10-30-primary-backup-software-control.md` and
  `2026-10-30-software-only-dual-controller-failover-design.md`; it is **not implemented and not
  validated**. What exists in the backend is an observe-only heartbeat service
  (`services/controller_link_service.py`, `GET /api/v2/controllers`): it reports the peer and takes
  no action when the peer is lost, and it stays off until `config/controllers.yaml` is filled in.
- **HaLow links are per controller.** The Pi 5 and the Alta each have their own HaLow link to an
  access point. Today both are on the Pi Zero access point; a second access point on a different
  channel is planned so each controller has its own. Which transport carries the Pi-to-Alta
  heartbeat (HaLow or a direct Ethernet cable) is not selected.

## Actuators

| Actuator | Type | Drive | Range / semantics |
|----------|------|-------|-------------------|
| left_lever | positional | Pi PCA9685 (I2C PWM, ch 0), through the servo multiplexer | −1 (full reverse) .. 0 (neutral) .. +1 (full forward) |
| throttle | positional | Designed for the **Alta's** PCA9685, ch 1. **Today `config/tractor.yaml` drives it from the Pi's PCA9685 ch 1**, because the Alta's I2C bus and address are undecided (open decision 6) | 0 (engine idle) .. 1 (full RPM) |
| right_lever | positional | Pi PCA9685 (I2C PWM, ch 2), through the servo multiplexer | −1 (full reverse) .. 0 (neutral) .. +1 (full forward) |
| starter | momentary relay | GPIO (pin open) | **press-and-hold** crank with a maximum crank time; stops on release or link loss |
| blade (PTO) | software on/off | **No engaging contact is designed** (conflict C1 below) | engage / disengage by software is the owner's requirement, not a working function |

Direction is intrinsic to each lever's own position — there is no separate
steering, gas-pedal, clutch, or gear actuator. **Reverse is defined as BOTH
levers negative.** One lever negative while the other is at or above neutral
is a routine zero-radius pivot turn made while otherwise mowing forward, not
reverse — this distinction matters directly for the Reverse Operation System
interlock below.

Positional actuators are PCA9685 I2C PWM channels (0-indexed; `config/tractor.yaml`'s
`pca9685:` block sets the Pi board's I2C address/bus/frequency — moved off the PCA9685's 0x40
power-on default, which collides with the INA3221 power monitor, to 0x41). The Alta's board, bus
and address are not decided (see "Open decisions"). The address and GPIO assignments are
cross-checked by `scripts/check_hardware_pin_conflicts.py` (wired into
`.github/workflows/hardware-guard.yml`). Calibrate each channel's `us_min/us_center/us_max` on the
bench.

### Blade (PTO) wiring: conflict C1 (open electrical-design item)

The owner decided that **software engages and disengages the blades** (PTO). The wiring on
record does not do that. The computer-box carrier (`hardware/mounts/carrier_77603`) mounts two
relay modules, K-PI and K-ALTA, as **two permission contacts in series** in the OEM-authorized
clutch feed (`2026-10-30-dual-controller-electrical-model.md` section 4). That arrangement can
only **withdraw** permission; it cannot engage the PTO when the OEM rocker is OFF. A design in
which software engages the PTO needs a contact that switches the PTO clutch circuit itself, and
**that contact is not designed**. Until an owner-approved electrical design exists, the dashboard's
blade control is a requirement, the hardware cannot be described as able to engage the PTO, and
the carrier's wiring sheets are superseded on this point. On the machine as it stands, the OEM PTO
switch (the rectangular rocker, Toro 139-6368 in the applicable serial range; the switch type is
still to be verified) is what engages the blade.

## Safety interlocks (standard lawn-tractor, ANSI/OPEI-style)

- **Engine start** only when *authorized + both levers neutral + blade off*.
  A hydrostatic ZTR has no clutch pedal, so there is no separate
  clutch-pressed condition to check. Starting is **press-and-hold with a maximum crank time**; it
  stops on release or on loss of the link, and there is no software-latched start. Starting needs
  **a person at the mower**: the OEM interlock requires the levers in PARK (see "Physical
  integration decisions", item 3). There is no autonomous start. (See "Configuration"
  for the state of `config/tractor.yaml`.)
- **Blade/PTO** engages only when *authorized*, with the *engine running*, *not in reverse* and
  after the operator attestation (constitution 7.0.0, Principle VI);
  entering reverse (both levers negative — see the actuator table above)
  **auto-disengages the blade** (Reverse Operation System). A one-lever pivot
  turn is not reverse and does not, by itself, disengage the blade. Note the
  mower's own OEM mechanical Reverse Operation System may also cut the blade
  in reverse independently of this software interlock; which one actually
  fires (or both) must be confirmed on the bench, not assumed — see
  the current [software-control decision](2026-10-30-primary-backup-software-control.md) for the latest ownership model.
- **Emergency stop** has three effects: disengages the blade/PTO, returns
  both drive levers to neutral, and idles the throttle — **the engine keeps
  running and idles**; authorization is revoked and further commands are
  blocked until cleared. The engine is shut off **only on a controller fault** (a controller
  detecting that its peer's heartbeat has stopped). There is no clutch/brake actuator for
  `emergency_stop()` to press — levers-to-neutral gives only the hydrostatic transaxles'
  own self-braking, not a positive parking brake (see "Physical integration decisions" below).

### What the software-only failsafe does and does not cover

A PCA9685 board holds its last commanded pulse if the I2C bus or host is lost —
it does not fail safe on its own. `PCA9685Driver` propagates any write failure
that occurs after hardware was confirmed present (as opposed to a tolerated
no-op when no board is wired up at all) so a real transport fault is visible to
callers. The earlier plan for a physical bus-fault failsafe (a watchdog driving the board's `OE`
pin) was **removed** by the constitution's 6.0.0 amendment; the owner's decision is a
software-only peer heartbeat.

Residual risk, in plain words: the software stop path is the only stop path. A controller that
hangs but stays powered is caught only by its peer. A surviving controller cannot neutralize a
peer's frozen PCA9685 outputs, and engine-off or PTO-off does not return the levers to neutral.
Loss of both controllers, shared power loss, a stuck relay and a jammed linkage are not covered.
The bench tests for all of this, including the measured time from a controller fault to a safe
state, are in [`tractor-acceptance-criteria.md`](tractor-acceptance-criteria.md) (section 1); none
has been run.

## Physical integration decisions

Sourced from the Toro operator's manuals (the earlier **TimeCutter Max 50 in, form
3465-589**, and, for the 77603, manual **3473-450C** cited by the 2026-10-30 research) plus items
still open at bench time. The manual settled several
questions that were previously guesses — those are marked **confirmed**.

1. **Lever kinematics — two axes (confirmed).** The motion-control levers
   move fore/aft (Fast – Slow – NEUTRAL – Reverse) *and* swing **outboard to
   PARK**. Per the manual, PARK is both the parking brake and a condition of
   the engine-crank interlock. The servo linkage in `hardware/mounts/`
   deliberately actuates **fore/aft only** and is designed to stay clear of
   the outboard swing (ball joints at both rod ends plus a quick-release
   clevis pin at the lever). Verify the full outboard sweep by hand, with
   the linkage fitted, before running the engine.
2. **A positive parking brake exists, but this linkage cannot reach it
   (confirmed).** Contrary to an earlier revision of this document, the
   machine is **not** limited to passive hydrostatic self-braking: moving
   the levers outboard to PARK engages a real parking brake. It is simply
   not reachable by a fore/aft-only actuator, so **engaging the parking
   brake remains a manual action**. `emergency_stop()`'s levers-to-neutral
   therefore yields hydrostatic braking only, and the documented slope
   limit still applies to autonomous operation — but the machine itself has
   a proper brake, and a future outboard actuator could reach it.
3. **Autonomous engine start is physically impossible with this linkage
   (confirmed).** The manual's interlock requires the blade switch OFF *and*
   the levers **in PARK (outboard)** before the engine will crank. Software's
   `require_levers_neutral_to_start` checks levers **centred** — a different
   position. These are not equivalent and must not be conflated. The starter
   relay can energise the solenoid, but the OEM interlock will refuse to
   crank unless a human has first placed the levers in PARK. **Operating
   sequence: human starts the engine with levers in PARK, moves them to
   centre, then hands over to autonomous control.**
4. **Seat / operator-presence switch (confirmed behaviour, decision open).**
   The manual specifies the engine shuts off **within 1 second** whenever the
   levers are out of PARK and the operator rises from the seat. The owner
   reports that the seat input on this mower always reads occupied. Empty-seat
   autonomy therefore cannot work until this circuit is deliberately
   addressed. Whichever way it is resolved — satisfy vs. bypass — MUST be
   documented here once decided, and MUST be explicitly paired with the
   Constitution's operator-attestation gate (Principle VI) as the
   compensating control: bypassing a physical presence switch is only
   acceptable alongside a logged, enforced software attestation that stands
   in for it. **Status: undecided — open item** (see "Open decisions"). For supervised bring-up the
   simplest and safest answer is to ride along, leaving the interlock intact.
5. **Manual choke (confirmed).** The machine has a separate, manual choke
   control (the round knob above the ignition; it is not the PTO). No actuator drives it; **cold
   starting is a human action in every phase** of this build.
6. **Lever self-centring — UNVERIFIED, and it still matters for the failsafe.**
   The earlier bus-fault failsafe design assumed that cutting servo power lets the levers'
   own return springs pull them to neutral. The manual does not state whether these levers
   self-centre. **If they do not, cutting servo power leaves the levers where
   they sat — a runaway, not a stop.** With the failsafe now software-only, this decides what
   the steering-servo power relay can and cannot be credited with. Check this by hand before
   building anything that depends on it. **Status: open, highest-priority bench check.**

### Machine data from the manual

| Value | Figure (earlier 50 in model, form 3465-589) |
|---|---|
| Weight | 292 kg (644 lb) |
| Maximum rated slope | 15° |
| Cutting width | 127 cm (50 in) |
| Throttle | continuous-variable lever, SLOW–FAST |
| Bypass levers | both sides of the engine; disengage hydro drive for pushing |

These figures are from the 50 in manual and **have not been replaced with the 77603's**: its
weight, rated slope and 60 in cutting width are not recorded here. Do not treat the 15° as the
77603's limit.

**Model**: the deployment target is the **Toro TimeCutter MAX Havoc MyRIDE 60 in, model 77603**
(owner decision D1, 2026-11-21). Earlier work targeted a 50 in model (see "Legacy references").
Toro publishes no lap-bar coordinates, so measure the serial plate and linkage on the 77603 before
fabricating.

## Configuration

`config/tractor.yaml` maps actuators to PWM channels / GPIO relays and sets the
interlock flags. `pca9685.bus` is the Linux I2C bus number of the servo board
(`/dev/i2c-<bus>`, default 1); it is configurable, and a bus that does not exist on the
computer is reported as the `servo_bus` interlock (open decision 17). The relay pins
(`relays.starter.gpio`, `relays.blade_pto.gpio`) are unassigned (`null`) and the platform
does not enable until both are set to pins that pass `scripts/check_hardware_pin_conflicts.py`
(open decision 5). Set `enabled: true` on the converted mower. When enabled, the
autonomous AI loop drives the mower via `ActionPrediction.to_tractor_command()`
(mapped into left/right lever + throttle + blade PTO). The AI model's own action-prediction
output space still describes a
single differential-style steering axis (see `docs/ai-architecture.md`); owning
the steering-to-twin-lever mixing inside `to_tractor_command()` is an open item
for the actuation/navigation workstream, not yet resolved here.

**State of `config/tractor.yaml` at the time of this alignment pass** (another phase is editing
it, so re-check it before relying on this): the model is 77603 and the starter is press-and-hold
(`max_crank_s`, `keepalive_timeout_s`, `rest_s`); the throttle is still on the Pi's PCA9685 channel 1
instead of the Alta's; the blade is still a single latching GPIO relay (conflict C1); the relay GPIO
numbers are unassigned (`null`): the earlier placeholders 5 and 26 were removed because GPIO 5 is
the HaLow card's RESET line.

## API & UI

- REST: `/api/v2/tractor/*` — state, per-actuator setpoints (left lever, right
  lever, throttle), blade, press-and-hold starter (`starter/start`, `starter/keepalive`,
  `starter/stop`), authorize/revoke, stop-engine, emergency-stop/clear. The routes are in
  `backend/src/api/routers/tractor.py`. Command routes answer 503 while `enabled: false`,
  except commands in the safe direction (neutral lever, idle throttle, blade off).
- REST: `/api/v2/controllers`, `/api/v2/controllers/rearm` and `/api/v2/power/channels`
  (`backend/src/api/routers/controllers.py`).
- UI: the manual-control view (`/tractor`) and the controllers view (`/controllers`). What each
  shows, and what it shows as not available, is in `docs/operator-dashboard.md`.
- None of this is validated on the mower.

## Pi ↔ Thor link (autonomy W7)

The Thor runs strategy (coverage plan, waypoints); the Pi keeps every safety
decision. `backend/src/models/thor_link.py` defines protocol v1: one compact JSON
UDP datagram per message, at most 1,200 B. The uplink (10 Hz) carries position,
RTK fix, distilled detections and health; raw imagery never crosses HaLow. The
downlink carries waypoint windows (at most 16 per datagram, indexed by
`start_index`) or `pause`. `backend/src/services/thor_link_service.py` is the Pi's
slow loop. It is separate from `TractorSafetyMonitor` and the watchdog, and never
feeds them. When no valid downlink arrives within 0.5 s, or on `pause`, it enters
**safe hold**: blade off, then both levers neutral through the interlocked
`TractorControlService` methods, without revoking authorization (a soft stop; its acceptance check
is section 5 of [`tractor-acceptance-criteria.md`](tractor-acceptance-criteria.md)). It re-asserts
neutral if anything moves the mower while held, and resumes only on a fresh plan.

On the Thor, `backend/src/nav/thor_strategist.py` answers each uplink with the next
waypoint window. It pauses unless the fix is `rtk_fixed`, adds confident detections
as keep-out circles and replans the uncovered remainder, never regresses progress on
stale reports, and saves/loads coverage state for resume. In-sim tests
(`tests/unit/test_thor_strategist.py`) show >97% coverage with zero boundary/no-go
leg violations on a 60 × 40 m yard with a flower bed. They do not include learned
policy or Isaac Sim runs (W3/W4 blocked).

**Not yet wired into `main.py`.** It stays unwired until rung 1 (bench) of the
test ladder, so two unproven subsystems never go live together. Toolchain status
per host is in `docs/autonomy-toolchain-matrix.md`.

## Open decisions

This is the single list of items the owner has not decided or that are not yet known. Other
documents point here and do not restate guesses. Nothing below is built or verified.

| # | Item | What is known | Blocks |
|---|------|---------------|--------|
| 1 | Seat / operator-presence circuit: satisfy or bypass | OEM shuts the engine off within 1 s when the operator rises with levers out of PARK; the owner reports the input always reads occupied. Must be paired with the constitution's attestation gate if bypassed. | Unattended or empty-seat operation |
| 2 | Engine-kill contact form, and the mower's serial number / engine suffix | The candidate is two parallel normally-closed, energize-to-run contacts (ground-to-kill); the form and engine interface are blocked on inspection. The serial selects the OEM wiring revision. | Any engine-off control |
| 3 | Relay coil supply | The 5 V relay modules need a regulated 5 V; the source is undecided. | All relays |
| 4 | Servo multiplexer supply | Pololu #2806; losing its supply gives no signal, not neutral; no supply branch is chosen. | Steering through the multiplexer |
| 5 | Relay GPIO pins | None decided. `config/tractor.yaml` now leaves both **unassigned** (`gpio: null`). The earlier placeholders were starter GPIO 5 and blade PTO GPIO 26; on the deployed Pi the HaLow card's overlay owns GPIO 3 (WAKE), 4, 9, 10, 11 and uses **GPIO 5 as RESET**, so initialising the starter relay would have driven the radio's reset line. While a pin is unassigned the backend does not enable the platform (`starter relay pin not assigned — see docs/tractor-platform.md open decisions`, shown as the `relay_pins` interlock and in the 503 the tractor routes answer), and `scripts/check_hardware_pin_conflicts.py` (CI: hardware-guard) fails on any relay pin that `spec/hardware.yaml` `pins.gpio_used` already lists, the HaLow card's pins included. Choose pins that are free on **both** registries. | Starter, PTO and kill contacts; enabling the platform |
| 6 | The Alta's I2C bus and address | Its PCA9685 carries the throttle (ch 1) and the multiplexer select line; the address is "to verify" and must not collide with the Pi's. | Throttle, steering source select |
| 7 | Converter makes and models | Two steering converters and two battery-to-USB-C converters are owned; their models and ratings are not on record, which is why the carrier uses slotted pads. | Power budget, mounting |
| 8 | The PTO engaging contact (conflict C1 in `plan/2026-11-22-alignment/00-decisions.md`) | The carrier has two permission contacts in series; none engages the PTO. The software drives one `blade_pto` relay output and the dashboard offers blade on/off. | Blade on/off from software |
| 9 | A real BNO085 read | Off simulation the IMU driver returns no reading. Tilt protection is therefore inactive, and heading is absent, so a mission start or resume is refused on hardware (409 `heading_unavailable`); a mission that loses heading or position holds neutral, then safe-stops and pauses after `sensor_loss_grace_s` (`config/limits.yaml`, 2 s). | Tilt protection; autonomous driving |
| 10 | Engine-run sensing | Nothing measures whether the engine runs. "Running" is assumed after a starter hold of at least `min_crank_s`. | Trustworthy engine state; blade and mission interlocks that depend on it |
| 11 | Engine-kill output | No output exists in the config or the code; `stop-engine` cannot stop the engine: it brings the levers to neutral, the throttle to idle and the blade off, and sets the software mark to off (see item 2). | Stopping the engine from software |
| 12 | Hardware triggers for the obstacle and geofence stops | The obstacle trigger is called only from a simulation-only debug route. The geofence-breach stop in `api/navigation.py` is evaluated only inside three routes (`debug/gps/inject`, `debug/geofence`, `nav/waypoints`), and the geofence it tests is set only by the debug route; no periodic check runs it against the live position. | Obstacle and boundary stops on the mower |
| 13 | The Alta-side heartbeat | The Alta-side implementation must match the 52-byte packet format in `plan/2026-11-22-alignment/05-controller-api.md`. That format is this backend's, not the design documents' (they target about 24 bytes). What will run on the Alta is not decided, and the heartbeat has not been exchanged between two real controllers. | Any peer monitoring |
| 14 | Schedules, GPS-loss policy and coverage-plan routes | The backend has none; the dashboard shows each as not available. | Timed jobs, GPS-loss behaviour settings, coverage preview |
| 15 | ~~Whether lever and throttle commands should require authorisation~~ **Resolved 2026-11-22: they do.** | The backend refuses a lever command off neutral (beyond ±0.05) and a throttle command above idle when the tractor is not authorised (`"motors not authorized"`), as it does blade-on and the starter. The safe direction is never refused for lack of authorisation: levers to neutral, throttle to idle, blade off, starter release, revoke, E-stop. The safe direction is also accepted while the E-stop is latched. Revoking also writes both levers to neutral, the throttle to idle and the blade off. An E-stop revokes authorisation and clearing it does not restore it; authorising is refused (409) while the E-stop is latched or a tilt/obstacle interlock is active. A mission start or resume is refused (409 `not_authorized`) on an unauthorised tractor, a revoke mid-mission pauses it at once (not on the next control tick), and the AI drive loop neither starts nor continues without it; autonomy never authorises by itself. Only one thing drives at a time: a second mission or the AI loop is refused while a mission is active (409 `another_mission_active`). Software only, checked in SIM; not validated on the mower. | Nothing |

| 16 | Header pin 32 / GPIO12 has two roles | `spec/hardware.yaml` lists it as both "ToF Right Interrupt" and "BNO085 TX" (Pi 5 `uart4-pi5` puts TXD4 on GPIO12). Both cannot be true. No winner is picked. The pin is listed in `spec/hardware.yaml` `pins.known_conflicts` with this row as its decision, so the pin checker prints it as a KNOWN conflict and hardware-guard stays green; the waiver covers exactly these two roles on this pin (any other conflict, or a third role here, fails), and the entry must be removed when one role is moved or removed. Nothing may be wired to pin 32 until then. UART-RVC needs only the sensor's TX into the Pi's RXD4 (pin 33), so the IMU may not need pin 32 at all; the ToF sensors are on I2C1, which is off on this Pi (item 17). | The IMU and ToF wiring; removing the known_conflicts entry |
| 17 | I2C1 is switched off on the Pi 5 | `/boot/firmware/config.txt` on the deployed Pi has `dtparam=i2c_arm=off`, because GPIO3 (SCL1) is the HaLow card's WAKE line. There is no `/dev/i2c-1`, so the PCA9685 servo board (0x41) and the INA3221 power monitor (0x40), both configured on bus 1, cannot be reached on that machine (nor the ToF, BME280 and OLED). The software now says so instead of failing generically: the tractor state has a `servo_bus` interlock ("I2C bus 1 is not enabled on this computer", lever and throttle commands refused; neutral, idle and every stop are still accepted), and `GET /api/v2/sensors/power/status` and the diagnostics power row carry the same sentence. Options: **(a)** move the I2C devices to another bus with its own pins (for example a `dtoverlay=i2c-gpio` software bus or another hardware I2C controller on free pins) and set `pca9685.bus` in `config/tractor.yaml` and the INA3221 `bus` in `config/hardware.yaml` to its number; **(b)** re-route the HaLow WAKE line off GPIO3 and re-enable `i2c_arm`. Neither is chosen; the hardware configuration was not changed. Not verified on the Pi in this change (the fact is taken from `docs/imu-bno085.md`). | Steering, throttle, battery reading, ToF, weather sensor, OLED on the Pi |

Items 9 to 17 were surfaced by the 2026-11-22 alignment work from the code and the deployed Pi's
configuration; none is an owner ruling.

Also unresolved, noted during the alignment (not owner rulings):

- **Acceptance criteria are written but none is met.** [`tractor-acceptance-criteria.md`](tractor-acceptance-criteria.md)
  (restored 2026-12-04 with constitution 7.0.0) lists the bench measurements for the E-stop,
  starter, failsafe and latency requirements; every item is unchecked, and the items blocked on
  an owner decision are marked with its register ID.
- The 77603's own weight, rated slope and cutting width (above).
- The starter's crank and rest times. The engine manufacturer's limit is a 5 s crank and a 15 s rest
  after a failed start; the owner asked for 5 s between attempts
  (`2026-10-30-integrated-hardware-and-control-decisions.md`); `config/tractor.yaml` currently sets
  its own values. No ruling fixes them.
- Lever self-centring (above, item 6) and the choice of transport for the Pi-to-Alta heartbeat.
- Which code owns the steering-to-twin-lever mixing in `to_tractor_command()`.

## Code

- `models/tractor_control.py`, `drivers/actuators/tractor_actuators.py`,
  `services/tractor_service.py`, `api/routers/tractor.py`.

## Legacy references (earlier model, not in baseline)

Earlier work targeted the Toro TimeCutter MAX 50 in MyRIDE, **model 77502**. It is not the
deployment target (owner decision D1). Its pushrod estimate,
`hardware/mounts/TORO_77502_LINKAGE.md`, is that model's estimate and is kept as a path only; the
machine-data table above is also from that model's manual (form 3465-589).
