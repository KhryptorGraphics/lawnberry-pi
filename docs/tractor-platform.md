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

The platform has the four actuators below (the starter row records its removal) and an
energise-to-run engine-kill relay on the Pi (GPIO 20; every stop drops it, nothing energises it yet:
open decision 11).

## Controllers and links

- **Raspberry Pi 5 — primary controller.** Runs the backend, the dashboard and normal motion.
- **Libre Alta — backup controller.** A running second controller that watches the Pi. The design
  gives it the multiplexer select line (the throttle servo stays on the Pi, R6) and lets it only
  stop, never take over mowing; today it commands no output (it reports).
- **Failsafe is software-only (owner decision, constitution 6.0.0).** The two controllers monitor
  each other by heartbeat. There is no external hardware watchdog and no added physical E-stop.
  The design is in `2026-10-30-primary-backup-software-control.md` and
  `2026-10-30-software-only-dual-controller-failover-design.md`; it is **not validated**, and of the
  Alta's half only the heartbeat exists (its outputs are undecided). The Pi's half **stops the
  mower** (owner ruling R36): see [Losing the second controller](#losing-the-second-controller).
- **HaLow links are per controller.** The Pi 5 is a station of the Orange Pi's access point, the Alta
  of the Pi Zero's with the Orange Pi as its fallback (R32); each reports its own link
  (`docs/halow-topology.md`). The Pi and the Alta are also joined by a direct Ethernet cable
  (`systemd/controller-link/`, 10.73.56.0/30), which carries their heartbeat (R20,
  `docs/controller-link-setup.md`).

## Actuators

| Actuator | Type | Drive | Range / semantics |
|----------|------|-------|-------------------|
| left_lever | positional | Pi PCA9685 (I2C PWM, ch 0), through the servo multiplexer | −1 (full reverse) .. 0 (neutral) .. +1 (full forward) |
| throttle | positional | Pi PCA9685 (I2C PWM, ch 1). It stays on the Pi's board (owner ruling R6, 2026-12-04; it was first designed for the Alta's), so a dead Pi holds the last throttle | 0 (engine idle) .. 1 (full RPM) |
| right_lever | positional | Pi PCA9685 (I2C PWM, ch 2), through the servo multiplexer | −1 (full reverse) .. 0 (neutral) .. +1 (full forward) |
| starter | **none — removed (R4)** | — | software cannot crank: a person starts the engine with the key at the mower |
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
`.github/workflows/hardware-guard.yml`). The pulses of both levers and the throttle are calibrated at
the mower ([`runbooks/bench-bring-up.md`](runbooks/bench-bring-up.md), step 5) and kept in
`config/tractor.local.yaml`; without them the platform stays off on real hardware.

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

- **Engine start is by hand (R4, 2026-12-07, supersedes D6).** Software cannot crank: the starter
  relay, its endpoints and keepalive, the crank state and the dashboard control are gone from the
  code and the config. A person starts the engine at the mower with the key, because the OEM
  interlock requires the levers in PARK (see "Physical integration decisions", item 3), which the
  drive linkage cannot reach. There is no autonomous start.
- **The engine-running mark is the charging voltage on the INA3221 (R19).** Its threshold is a
  measurement on the mower; until it is measured the state reads *unknown* — never "running"
  because a command was sent, never "off" by default. An autonomous run needs the mark to be
  running.
- **Blade/PTO** engages only when *authorized*, with the *engine running*, *not in reverse* and
  after the operator attestation (constitution 7.0.0, Principle VI);
  entering reverse (both levers negative — see the actuator table above)
  **auto-disengages the blade** (Reverse Operation System). A one-lever pivot
  turn is not reverse and does not, by itself, disengage the blade. Note the
  mower's own OEM mechanical Reverse Operation System may also cut the blade
  in reverse independently of this software interlock; which one actually
  fires (or both) must be confirmed on the bench, not assumed — see
  the current [software-control decision](2026-10-30-primary-backup-software-control.md) for the latest ownership model.
- **A blade engaged by hand needs its operator.** It goes off 2 s
  (`command_deadman.max_hold_ms`) after that person's last command, with the levers and the
  throttle. The tractor page keeps it on while it is open, visible and connected; it can only
  prolong the engagement it made, so nothing that reconnects switches the blade on again. The
  page then says why the blade went off. A mission's blade follows the mission.
- **Emergency stop** has three effects: disengages the blade/PTO, returns
  both drive levers to neutral, and idles the throttle — **the engine keeps
  running and idles**; authorization is revoked and further commands are
  blocked until cleared. The engine is shut off **only on a controller fault** (a controller
  detecting that its peer's heartbeat has stopped). There is no clutch/brake actuator for
  `emergency_stop()` to press — levers-to-neutral gives only the hydrostatic transaxles'
  own self-braking, not a positive parking brake (see "Physical integration decisions" below).

### What the software-only failsafe does and does not cover

A PCA9685 board holds its last commanded pulse if the I2C bus or host is lost —
it does not fail safe on its own. Every write failure, and a board that is not
there, reaches the caller (see "An output that does not answer"). The earlier plan for a physical
bus-fault failsafe (a watchdog driving the board's `OE` pin) was **removed** by the constitution's 6.0.0 amendment; the owner's decision is a
software-only peer heartbeat.

**A backend that crashes or hangs.** `lawnberry-outputs-guard.service`
(`backend/src/cli/outputs_guard.py`) is a second small process on the Pi. The backend tells it the
safe pulses and pins before it drives anything, and its event loop then sends a beat every 0.1 s.
While the mower is authorised or an output is off its safe state, 0.5 s without a beat
(`outputs_guard_timeout_ms` in `config/limits.yaml`), or a closed connection, make the guard kill the
backend and write neutral, idle and relays off. If the guard itself is lost, the backend stops the
mower and refuses to authorise until a guard answers. If both hang, systemd ends the backend and runs
`backend/src/cli/safe_outputs.py`, as it does after every end of the backend. The measured times are
in [`tractor-acceptance-criteria.md`](tractor-acceptance-criteria.md), section 1.

Residual risk, in plain words: the software stop path is the only stop path. A Pi that stands still
as a whole (its kernel, or its power) is caught only by its peer. A surviving controller cannot neutralize a
peer's frozen PCA9685 outputs, and engine-off or PTO-off does not return the levers to neutral.
Loss of both controllers, shared power loss, a stuck relay and a jammed linkage are not covered.
The bench tests for all of this, including the measured time from a controller fault to a safe
state, are in [`tractor-acceptance-criteria.md`](tractor-acceptance-criteria.md) (section 1); none
has been run.

### Losing the second controller

**The mower stops (owner ruling R36).** The Pi hears the Alta's heartbeat every 200 ms
(`services/controller_link_service.py`, `config/controllers.yaml`).

| What happens | What the Pi does |
|---|---|
| The Alta is silent for 600 ms: a pulled cable, no power, a hung or stopped agent | The safe stop: authorisation revoked, blade and engine-kill relay dropped, levers neutral, throttle idle. A mission is paused. |
| The Alta's agent restarts, however quickly, or reports a fault of its own | The same safe stop. |
| The Pi's backend restarts | It parks the outputs and comes back without an authorisation. The Alta has noticed the restart and reports it, so the Pi comes back latched. |
| The Alta is heard again | Nothing by itself. Authorise stays refused until a person re-arms on the Controllers page. That person then authorises on the tractor page. |
| The Alta has not been heard since the backend started, or the heartbeat does not run | Authorise is refused; the `peer_link` interlock says why. |
| No heartbeat is configured, or its timing cannot meet ruling R25 | The platform does not enable; the `platform_enabled` interlock names what is missing. |

The key is `interlocks.stop_on_peer_loss` in `config/tractor.yaml`. A missing key means `true`, and
the calibration file cannot change it. In simulation (`SIM_MODE=1`) a simulated Alta answers.

No E-stop latches. The Pi looks at the Alta at the moment the 600 ms are over, not at its next send
(ruling R25 allows 700 ms). Measured in simulation only, over loopback: in 200 cable
pulls while mowing the loss was detected within 602 ms and every output was safe within 604 ms.

Not covered:

- A backend whose event loop stands still detects nothing. The outputs guard ends it after 0.5 s.
- Each side has its own latch. With only the Pi re-armed, the Alta can no longer report that it has
  stopped hearing the Pi. The Pi still notices when the Alta falls silent. Re-arm both sides.
- The Alta commands no output. It cannot stop a mower whose Pi has failed.

### An output that does not answer

Only `SIM_MODE=1` simulates. On the mower the relays are driven through `lgpio`, and every write is
read back. A relay pin that cannot be opened, written or read back, or a servo board that is missing,
has these effects:

- The `relay_pins` or `servo_bus` interlock names the output, and authorise is refused.
- A stop answers "not confirmed" with that output, repeats the write every second, and the E-stop
  cannot be cleared before it lands. A missing servo board needs a backend restart.
- A blade-off that does not land latches the E-stop. A blade-on that does not land is taken back.
- The self-check reads the pins every 200 ms; a pin at the wrong level trips the watchdog.

While the platform is switched off (`enabled: false`) nothing is driven: a dead pin shows in the
interlock list, but an E-stop does not wait for it.

`lgpio` opens `/dev/gpiochip4`, then `/dev/gpiochip0`, and accepts only the chip of the 40-pin header
(`pinctrl-rp1` on a Pi 5). `LAWNBERRY_GPIOCHIP` names another number if the kernel moves it.

**Servo-board brown-out (ruling R11).** The actuation self-check reads the PCA9685 back every
cycle. There used to be no brown-out detector: a board that lost power was one more failed
read-back, the watchdog latched the E-stop, and only a backend restart set the chip up again
(a restart has dropped the Pi off HaLow before). The brown-out is now derived from the
registers the read-back already reads: MODE1 back at its power-on value (asleep with
auto-increment cleared, a pair the driver never writes) or PRESCALE back at its power-on 0x1E.
On it the self-check latches the E-stop first (which revokes the authorisation), sets the chip
up again on the driver's writer thread, and writes the safe outputs onto it (levers neutral,
throttle idle, blade off). The next cycle verifies the chip and feeds the watchdog again. The
E-stop stays latched (reason `pca9685_brownout`) until an operator clears it and authorises
again: a power dip never resumes motion by itself. Datasheet register semantics, tested on a
register-file model only; confirm on the breakout.

**Obstacle hold on a manual command (ruling R9).** With `apply_to_manual: true`
(`config/limits.yaml` `obstacle_stop`, shipped `false`), an obstacle hold stands down an
operator or teleop command that is already in force, not only the next one: the blade drops
and both levers go to neutral at once (before, the command ran on until its deadman, up to
`command_deadman.max_hold_ms`). The throttle and the authorisation are left as they are and
no E-stop latches; the tractor state's `interlock_reason` reads `motion held: <reason>` while
the hold lasts, and the operator drives again once the guard releases. With the shipped
`false` a person's commands are not limited at all, as before.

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
   "levers neutral" means levers **centred** — a different
   position. These are not equivalent and must not be conflated. (There is
   no starter relay any more, R4, and the two `require_*_to_start` interlock
   flags went with it.) The OEM interlock will refuse to crank unless a human
   has first placed the levers in PARK. **Operating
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

These figures are from the 50 in manual and **have not been replaced with the 77603's**: its rated
slope is not recorded here (its weight and cutting width are under "Open decisions"). Do not treat
the 15° as the 77603's limit.

**Model**: the deployment target is the **Toro TimeCutter MAX Havoc MyRIDE 60 in, model 77603**
(owner decision D1, 2026-11-21). Earlier work targeted a 50 in model (see "Legacy references").
Toro publishes no lap-bar coordinates, so measure the serial plate and linkage on the 77603 before
fabricating.

## Configuration

`config/tractor.yaml` maps actuators to PWM channels / GPIO relays and sets the
interlock flags. `pca9685.bus` is the Linux I2C bus number of the servo board
(`/dev/i2c-<bus>`; the shipped value is **3**, the software `i2c-gpio` bus on GPIO22/GPIO23 of
owner ruling R22, `deployment-guide.md` "Software I2C bus"); it is configurable, and a bus that
does not exist on the computer, or a board that does not answer on it, is reported as the
`servo_bus` interlock naming the configured bus (open decision 17). The relay pins
(`relays.blade_pto.gpio`, `relays.engine_kill.gpio`) carry the owner's pins — 26 and 20 (R23) —
and the platform does not enable while a pin is missing;
`scripts/check_hardware_pin_conflicts.py` checks them against `spec/hardware.yaml`; there is no
starter relay (R4). Set `enabled: true` on the converted mower. When enabled, the autonomous AI loop drives the mower via `ActionPrediction.to_tractor_command()`
(mapped into left/right lever + throttle + blade PTO). The AI model's own action-prediction
output space still describes a
single differential-style steering axis (see `docs/ai-architecture.md`); `to_tractor_command()`
mixes it into the two levers (the arcade mix of `to_motor_commands()`), untested on the mower.

**State of `config/tractor.yaml`:** the model is 77603; there is no starter section (R4);
the throttle is on the Pi's PCA9685 channel 1 (R6); the blade is still a
single latching GPIO relay (conflict C1); the relays are the PTO on GPIO 26 and the engine kill on
GPIO 20 (R23), and GPIO 5 stays free because it is the HaLow card's RESET line.

## API & UI

- REST: `/api/v2/tractor/*` — state, per-actuator setpoints (left lever, right
  lever, throttle) and a combined `command`, blade, the operator attestation (`attest`),
  authorize/revoke, stop-engine, emergency-stop/clear-emergency. There is no starter route (R4). The
  routes are in `backend/src/api/routers/tractor.py`. Command routes answer 503 while the platform is
  not enabled. Revoke, stop-engine and emergency-stop are always accepted; neutral, idle and blade
  off too once the outputs have been initialised, which `enabled: false` never does. An E-stop
  latched on a disabled platform (a tilt does that) is cleared with `POST
  /api/v2/control/emergency_clear`, not `clear-emergency`.
- REST: `/api/v2/controllers`, `/api/v2/controllers/rearm` and `/api/v2/power/channels`
  (`backend/src/api/routers/controllers.py`).
- UI: the manual-control view (`/tractor`) and the controllers view (`/controllers`). What each
  shows, and what it shows as not available, is in `docs/operator-dashboard.md`.
- None of this is validated on the mower.

## Pi ↔ Thor link (autonomy W7)

The Thor runs strategy (coverage plan, waypoints); the Pi keeps every safety
decision: the Thor is **advisory** (it suggests, the Pi decides; alignment register C-19). `backend/src/models/thor_link.py` defines protocol **v2**, the
authenticated one (the unauthenticated v1 was never wired into `main.py`, so v2
replaces it with no compatibility path): one UDP datagram per message, at most 1,200 B
including a 32-byte authentication tag. Three pieces cooperate on the Pi:

- `backend/src/services/thor_link_service.py` is the slow loop: socket, authentication,
  freshness, and **safe hold** (below). Its only actuation authority is the hold; it never
  moves the mower. It is separate from `TractorSafetyMonitor` and the watchdog and never
  feeds them.
- `backend/src/services/thor_plan_follower.py` is the **only consumer of the plan**. It turns
  each accepted window into legs and drives them through the local navigation loop, behind a
  local gate ([How a plan becomes motion](#how-a-plan-becomes-motion)).
- `backend/src/services/thor_link_wiring.py` reads `config/thor_link.yaml` (with
  `thor_link.local.yaml` over it), checks the
  preconditions and starts both; `main.py` calls its two lifespan hooks
  (`start_thor_link_for_app` after the tractor safety and the obstacle monitor,
  `stop_thor_link_for_app` before the park). It is **off by default**
  ([Enabling the Thor link](#enabling-the-thor-link)); with the flag off the hook reads the
  file, logs one line and builds nothing.

On the Thor, `scripts/thor_link_client.py` is the minimal counterpart
([Thor side](#thor-side)). Both ends were exercised together over real UDP on loopback in
`SIM_MODE` (`tests/integration/test_thor_link_e2e.py`); nothing has run on HaLow or on the
mower.

### Message set

Compact JSON, raw imagery never crosses HaLow. There are no other message types: no
e-stop command, no arm, no velocity, and no acknowledgement beyond the `sid`/`ack`
echo described below.

Uplink, Pi → Thor, 10 Hz (doubles as the Pi's heartbeat):

| Field | Meaning |
|---|---|
| `v` | protocol version, `2` |
| `sid`, `seq` | Pi session id (random 48-bit, new per service run) and uplink counter (0, 1, 2, …) |
| `t_ms` | Pi monotonic clock, ms |
| `lat`, `lon`, `heading_deg`, `fix` | position, heading, RTK quality (`none`/`gps`/`dgps`/`rtk_float`/`rtk_fixed`) |
| `detections` | at most 16 × `{c, b, r, p, x}`: class (at most 24 characters), bearing °, range m, confidence; `x` only when the side of the picture, or of the detector's second look, cuts the thing off: how far from its place, m across the heading (right positive), one or two values |
| `detections_dropped` | only when detections had to be left out to fit one datagram: how many |
| `det` (`detector`) | `{s, a}` (`state`, `age_s`): whether the Pi's detector is looking (`live`, `stale`, `down`, `off`) and the age in s of the newest frame its model processed. An empty `detections` means nothing was seen only while `live`. Absent from an older Pi |
| `estop`, `safe_hold`, `hold_fault`, `blade` | Pi state; `hold_fault` = the hold could not be confirmed |
| `waypoint_index` | the Pi's progress along the plan |

Downlink, Thor → Pi (one per uplink):

| Field | Meaning |
|---|---|
| `v`, `sid`, `ack` | version, and the `sid` and `seq` of the uplink this answers (echoed) |
| `plan_id` | at most 32 characters |
| `start_index`, `waypoints` | window of at most 16 `{lat, lon, blade}` starting at plan index `start_index`; lat/lon are quantised to 1e-7° (≈1.1 cm) on the wire |
| `pause` | hold; any waypoints are ignored |

Worst-case datagrams, from `tests/unit/test_thor_link.py` and `test_thor_link_uplink_fit.py`:
uplink 1,198 B (every field at its widest: the detector's state, 16 detections of the longest
shipped class name, `unknown_obstacle`, 16 characters, full-precision doubles; lat/lon are
quantised to 1e-7° and heading to 0.1° on the wire), downlink window 1,009 B; the uplink bound
at 10 Hz is 12 kB/s. A test fails when a new field or a longer class name pushes that uplink
over 1,200 B. Where boxes are cut off (`x`) is not in that figure: it is the first to go. The
budget rests on HaLow measured at one site so far
(`docs/autonomy-toolchain-matrix.md`).

An uplink is the heartbeat, so it is never refused for its size. One that would exceed 1,200 B
(16 detections with 24-character class names come to 1,326 B) is thinned by `fit_uplink`: first
`x` is left out, then class
names are clipped to the longest length that fits (never below 8 characters), then the least
confident detections are dropped (farthest first among equals) and the count goes out as
`detections_dropped` (absent when the list is complete); the detector's state is never
dropped. If the state builder itself raises, or
its payload cannot be made to fit, a bare uplink (session, counter, clock, e-stop/hold/blade
flags) is sent instead and counted in `builder_errors`; `uplinks_degraded` and
`detections_dropped` count the thinning. The Thor must read a non-zero `detections_dropped` as
"obstacles exist that were not listed".

### Authentication

A datagram is `tag(32) ‖ json`, with `tag = HMAC-SHA256(key, direction-label ‖ json)`.
The label differs per direction, so the Pi's own uplink reflected back at it fails; the
tag covers the exact bytes received, so nothing is re-serialised to verify. The
receiver checks the size cap, then the tag in constant time (`hmac.compare_digest`),
and only then parses the JSON: unauthenticated bytes never reach the parser, and they
never refresh the heartbeat.

- **Key**: `THOR_LINK_KEY`, hex, at least 32 bytes (`openssl rand -hex 32`), the same
  value on Pi and Thor. Read through `SecretsManager` like the other secrets:
  environment first (for example a systemd `EnvironmentFile`, mode 0600), then
  `config/secrets.json` (git-ignored, mode 0600; see `config/secrets.example.json`).
  It is never logged. There is no key id or rotation protocol: to rotate, replace the
  key on both hosts and restart both ends.
- **No key, no start**: `ThorLinkService(...)` raises `LinkKeyError` if no key is
  configured, if it is malformed or under 32 bytes, if it does not look random, or if it is
  the published `SIM_LINK_KEY` while `SIM_MODE` is off. With `SIM_MODE=1` and nothing configured
  it uses `SIM_LINK_KEY` and logs a warning. That key is in the repository and
  authenticates nothing; tests and simulation may also pass any explicit key.
- **Key quality**: the tag is the only real control, so `validate_key` refuses, with an explicit
  reason that never echoes the key: all zero bytes, one byte repeated (`aa`×32), a repeating unit
  shorter than 16 bytes (`password`×4, so only 8 bytes of secret) and fewer than 16 distinct byte
  values. A key from `openssl rand -hex 32` is never refused (odds below 1 in 10¹³). The published
  sim key is refused from a file, the environment or the secrets store unless `SIM_MODE=1`, on the
  Pi and in `thor_link_client.py` alike.
- **Source allowlist** (optional): `allowed_sources=["10.0.0.0/24", "192.168.1.5"]`
  drops datagrams from other addresses before any decoding. It sheds noise; it is
  not a control, because UDP source addresses can be spoofed. Off by default in the service
  (`config/thor_link.yaml` defaults it to the Thor's address), as the Thor may answer from a
  different interface address than the one the Pi sends to. Entries are parsed strictly:
  `192.168.1.64/24` (host bits) is an error rather than a quiet `192.168.1.0/24`, `0.0.0.0/0` is
  an error (write `allowed_sources: any`), and a network wider than one LAN (`10.0.0.0/8`) is an
  error unless `allow_wide_sources: true` acknowledges it.
- **Flood bound**: a token bucket per source address (20 datagrams/s or twice the uplink rate,
  burst = the uplink memory, 18 at the defaults) and one for the whole port (four times that)
  sit in front of the HMAC, with at most 64 sources remembered. The legitimate Thor sends one
  datagram per uplink, so it never sees the limit; the peer that last delivered an accepted
  downlink skips the port bucket, so strangers cannot starve it. Measured on a development box
  with a loopback flood of 1,200 B datagrams against the real socket (3 s, one sender process):
  before the bound 357,034 datagrams were received and every one cost an HMAC; after it 519,121
  were received and 78 reached the HMAC (the burst plus 20/s), the rest being dropped as `rate`.
  The cost per received datagram fell from about 8.3 µs to 5.7 µs, but a saturating flood still
  kept about 90 % of one core busy in both runs, because asyncio's own receive path dominates;
  the event loop stayed responsive (maximum timer lag 0.5 ms before, 2 to 5 ms after, with a test
  suite running alongside). So the bound limits the HMAC, parsing and logging work, not the cost
  of receiving: an upstream firewall rule (nftables rate limit on the HaLow interface) is still
  the real defence against a flooded radio link, and nothing here has been measured on the Pi.
- The tag authenticates, it does not encrypt: position, detections and waypoints are
  visible to anyone on the link.

### Replay, restart and stale plans

The Pi picks a random `sid` per service run and numbers its uplinks. A downlink must
answer exactly one uplink by echoing its `sid` and `seq` (as `ack`). The Pi remembers
when it sent its last few uplinks and accepts a downlink only if it passes these checks
in order; the reason a datagram was dropped is counted in `rejects` (total in
`rejected`):

| # | Check | Reason |
|---|---|---|
| 1 | source in the allowlist, if one is set | `source` |
| 2 | datagram ≤ 1,200 B | `oversize` |
| 3 | tag valid (a datagram too short to hold one fails here) | `auth` |
| 4 | schema valid: ≤ 16 waypoints, lat/lon finite and in range, bounded integers | `malformed` |
| 5 | `sid` is this run's | `session` |
| 6 | `ack` is below the next uplink `seq`, i.e. an uplink this run really sent | `future_ack` |
| 7 | `ack` is above the newest accepted `ack` | `replay` |
| 8 | the answered uplink is still remembered and was sent ≤ `plan_max_age_s` ago | `stale` |
| 9 | plans only: every waypoint is inside the geofence (margin applied) and every leg between consecutive waypoints stays inside it and clear of the no-go zones | `geofence` |

A datagram that passes check 1 must also fit the **datagram budget** (below) before check 2; one
that does not is dropped unread and counted as `rate`.

Only a downlink that passes everything moves state (heartbeat, replay baseline, plan);
a rejected one changes nothing. Rejections are logged at most once per 5 s per cause,
with a count of the suppressed ones, so a flood cannot turn into a log flood. A `pause`
skips check 9: a stop request is never refused for its contents.

- **Thor restart**: the Thor keeps no sequence or epoch state. A fresh process answers
  the next uplink it hears and is accepted at once; anything it sent before the
  restart is dead (check 7).
- **Pi restart**: the new run has a new `sid`, so nothing captured earlier, or aimed
  at another Pi, is accepted (check 5), even if its `ack` would otherwise look fine.
- **Huge counters** (the v1 `seq = 2**62` poisoning): the replay baseline is the Pi's
  own uplink counter, so no packet can move it past what the Pi really sent. Unsigned
  packets die at check 3, an authentic `ack` beyond the Pi's counter at check 6, one
  beyond the schema bound at check 4; none changes state, so the link cannot be
  poisoned even by a key holder.
- **Delay and replay age**: a downlink was produced after the Thor heard the uplink it
  echoes, so `now − send_time(ack)` bounds its age from above using only the Pi's
  clock. No Thor clock and no clock sync are involved.
- **Plan age limit**: `plan_max_age_s` (default 1.0 s) caps that bound for the plan's
  whole life. A downlink already older is refused on arrival (check 8), and
  `current_plan()` stops returning a plan the moment it reaches the cap. It is separate
  from the 0.5 s heartbeat timeout: a Thor that answers promptly cannot keep alive a
  plan built from old information, and a slowly delivered plan lives only for the part
  of the cap it has left.
- No retransmission exists; the Thor answers each uplink with the current window,
  which is the implicit retry. A Thor-initiated pause takes effect on the answer to
  the next uplink, at most one uplink period (100 ms) plus RTT later; the Pi's own
  safety loop is the fast path.

### Link-loss state machine

```mermaid
stateDiagram-v2
    [*] --> Held: service created (no_link)
    Held --> Active: usable plan and the hold confirmed
    Active --> Held: link_timeout, plan_stale or paused
    Held --> Held: each tick, stop again if an output is live or hold_fault
```

**Active**: `current_plan()` returns the latest accepted window. Navigation must poll it
each step; it re-checks the clock on every call, so a plan expires on time even if the
slow loop is late or stopped. **Held** (`safe_hold`): `current_plan()` returns `None`
and `hold_reason` says why:

| `hold_reason` | Entered when |
|---|---|
| `no_link` | nothing accepted yet (initial state) |
| `link_timeout` | no downlink accepted for `timeout_s` (0.5 s) |
| `plan_stale` | the plan's information is older than `plan_max_age_s` (1.0 s) |
| `paused` | the Thor sent `pause` |
| `neutral_unconfirmed` | a usable plan is waiting but the hold is not confirmed |

On entry the plan is discarded and the service runs the common safe stop, revoked:
`TractorControlService.revoke_and_stop` (source label `thor_link`): PTO off, levers neutral,
throttle idle, the authorisation revoked, and whatever was driving (a mission, the AI loop)
paused with the reason `thor_link_lost`. Nothing re-engages on the next command: once the Thor
is back the link leaves hold, but the mower drives again only after an operator authorises it.
The stop is bounded by `neutral_timeout_s` (1.0 s); a stop that has not finished by then keeps
running in its own task and is reported. While held, the stop is repeated every tick if any
output is live (a lever out of neutral, the PTO on, the throttle open: read from the commanded
state, never from the engine flag) or a fault is outstanding.

The hold is *confirmed* when the stop named no actuator it could not confirm and the tractor
state shows no live output. It is the last commanded state, not a measurement: the PCA9685
holds its last pulse on I²C loss, so it does not prove physical neutral.

If the hold is not confirmed (an exception, a timeout, an actuator the stop could not confirm,
or an output still live), the failure is not swallowed: `hold_fault`, `hold_error` and
`hold_failures` are set, an ERROR is logged (rate-limited like the rejections), `hold_fault`
goes out in every uplink, the E-stop latches (`thor_hold_not_confirmed`; once, never while the
latch is already set), the service retries every tick, and it does not leave hold, even for a
perfect plan, until a pass is confirmed. A failure inside the hold evaluation itself is
handled the same way (plan dropped, held, fault reported). Nothing from the Thor clears a latch
or authorises.

### Enabling the Thor link

The link is **off** unless `config/thor_link.yaml`, or `config/thor_link.local.yaml` over it (this
property's own, not in git), says `enabled: true`; with no file, or the shipped one alone, the
lifespan hook builds nothing, looks up no key and binds nothing. Switching it on is an owner
decision: it turns the mower's motion over to authenticated plans from the Thor. Do not
enable it, or `tractor.enabled`, to try it out on the real mower; use `SIM_MODE=1`, or the
bench with the blade disabled and the machine unable to drive away.

**Preconditions, all checked at start-up.** If any fails, the backend logs a CRITICAL line
with the reason, keeps `app.state.thor_link` empty and `app.state.thor_link_error` set, and
carries on with local control only. It never starts a weaker link.

| Needs | Why |
|---|---|
| `tractor.enabled: true` in `config/tractor.yaml` | The link drives the tractor platform only. |
| The tractor safety wiring running (the two-source watchdog and the tilt monitor) | It starts in the same start-up after `tractor.initialize()`. If that failed there is no monitor and so no link. |
| `THOR_LINK_KEY` (hex, at least 32 bytes) in the environment or `config/secrets.json` | Outside `SIM_MODE` a missing, malformed or short key, or the public `SIM_LINK_KEY`, means no link. In `SIM_MODE` with no key the public key is used and a warning says so. |
| `thor_host` (the Thor's IPv4 address) | Uplinks go there; by default only datagrams from that address are accepted. |
| Outside `SIM_MODE`: a `geofence` | A plan is never accepted unbounded. The boundary must include where the mower starts. |
| A saved mowing boundary (the map) | Not checked at start-up, but navigation refuses every plan leg without one (`nav_refused`): it is the per-tick fence of each leg, as for a mission. |

**Steps.**

1. Generate one key, `openssl rand -hex 32`, and install it on both hosts: on the Pi in a
   systemd `EnvironmentFile` (mode 0600) or `config/secrets.json` (git-ignored, 0600; see
   `config/secrets.example.json`); on the Thor in a key file (mode 0600) or the
   environment. There is no rotation protocol: replace it on both and restart both.
2. Write `config/thor_link.local.yaml`, which a deploy keeps (`scripts/stereo_geometry.py` also
   writes it): `enabled: true`, `thor_host`, `bind_host` (the Pi's HaLow address; the default
   `127.0.0.1` hears nobody), and the `geofence` (boundary and no-go zones copied from the map).
   Leave `allow_blade: false` for the first runs.
3. Start the Thor side from a checkout, in the training environment (`docs/gpu-machines.md`; the
   system's Python lacks libraries it needs):
   `"$(python3 -m gpu_host env training)/bin/python" scripts/thor_link_client.py --key-file KEY --plan plan.json`
   (or `--boundary yard.json` for a coverage plan), listening where `thor_port` points.
4. Restart the backend. Expect `Thor link on: blade forbidden, speed 50%, fix rtk_fixed, fence
   on`, then `Thor link: fresh plan received, leaving safe hold` once the Thor answers. The
   client's status line (every 5 s) shows the Pi's fix, hold and progress. The Pi's side is
   `GET /api/v2/thor/link` (running, fresh, plan age, geofence, counters).
5. A person starts the engine at the mower with the key, authorizes the tractor
   (`POST /api/v2/tractor/authorize`) and attests (`POST /api/v2/tractor/attest`, R17), as for any
   other run. The link never authorises, attests, starts the engine or clears a latch, and the
   follower drives only while the tractor is authorized and attested with its engine running. After
   every hold (Thor silent, paused, stale) authorise again; after every stand-down of the follower,
   attest again. Today it cannot drive: `engine_running_voltage` and
   `attestation_clear_distance_m` are null.

**While it is on, the link owns the mower's motion.** With no usable plan (Thor silent,
paused or stale) it holds, and it stops (and de-authorises) anything that moves the mower,
manual driving included. A mission or AI run is not blocked, but the follower stands down
while one is active (`nav_mode_*`). **Off:** `enabled: false` in `config/thor_link.local.yaml` and
restart the backend.

The settings that matter for safety, and their shipped values (all in `config/thor_link.yaml`, change
them in `thor_link.local.yaml`; unknown keys are an error, numbers marked unvalidated are
placeholders to size on the bench):

| Key | Shipped | Meaning |
|---|---|---|
| `enabled` | `false` | the flag |
| `allow_blade` | `false` | the Thor can request the blade; the Pi grants it only if `true` (and then the tractor's own interlocks still apply). With `false` a plan's mowing legs are driven with the blade forced off. |
| `require_fix` | `[rtk_fixed]` | fixes the mower may drive on |
| `max_position_age_s` | `1.0` (unvalidated) | age limit for the GNSS reading and the navigation feed |
| `speed_percent` | `50` (unvalidated) | share of `NavigationService.max_speed`; the protocol has no speed field |
| `geofence.margin_m` | `null` | pulled in from the boundary for every check, never outwards. `null` takes the mower's reach plus `geofence_margin_m` (`config/limits.yaml`, [`coverage-and-fence.md`](coverage-and-fence.md)); a number can only widen that |
| `timeout_s`, `plan_max_age_s` | `0.5`, `1.0` | heartbeat timeout and plan age cap, as in the state machine above; every timing must be finite and above 0, `uplink_hz` at most 50 |
| `bind_host` | `127.0.0.1` | closed unless set |
| `allowed_sources`, `allow_wide_sources` | thor_host only, `false` | strict list of IPs/CIDRs (see Authentication); a network wider than one LAN (IPv4 shorter than /16) is refused unless `allow_wide_sources: true` |

### How a plan becomes motion

```mermaid
flowchart LR
  T["Thor<br/>scripts/thor_link_client.py"] -->|"UDP, HMAC, sid/ack"| L["ThorLinkService<br/>auth, freshness, fence, hold"]
  L -->|"current_plan()"| F["ThorPlanFollower<br/>local gate, plan indices"]
  F -->|"drive_caller_leg(leg, gate)"| N["NavigationService leg loop, 5 Hz<br/>fix gate, fence, obstacle guard"]
  N -->|"apply(source=thor_follower)"| A["TractorControlService<br/>E-stop, gates, deadman, limiter"]
  F -.->|"stand-down only: blade off, levers neutral"| A
  L -.->|"hold only: revoke_and_stop"| A
```

A plan reaches the actuators only through the solid path. The two dotted lines are the only
commands the link and the follower issue themselves, and both are stops.
`NavigationService.drive_caller_leg` is the mission leg loop (`go_to_waypoint`) for a leg that
belongs to no mission, with every gate a mission leg has: it refuses the leg (`nav_refused`,
the reason in `status()["refusal"]`) while a mission or the AI loop drives, without
authorisation or a running engine, without a usable saved boundary, or when the straight leg
from the mower leaves it or crosses an exclusion zone (with the per-tick margin at the leg's
speed). While the leg runs it is an autonomous run (`autonomy_active`: the obstacle monitor and
the navigation blade permit see it), the fix gate and the per-tick fence apply (a breach latches
the E-stop), the obstacle guard holds or caps each tick, and the commands carry the
`thor_follower` label, so the obstacle limiter at the lever chokepoint caps them too. The
caller's gate is polled at the top of every tick; the leg never reads mission state or moves the
path's waypoint index.

**The local gate**, re-checked on every control tick before a command is sent. The first
failure soft-stops the mower (levers neutral, then blade off if the follower had been
driving) and is recorded as the follower's `reason`; counts are in `status()["stand_downs"]`.

| `reason` | The follower stands down because |
|---|---|
| `link_hold`, `empty_window` | the link has no usable plan (held, paused, timed out, aged out) or the window is empty |
| `out_of_sync` | the window does not contain this Pi's next waypoint (see below) |
| `plan_changed`, `target_changed` | the plan moved under a running leg (new `plan_id`, shifted window, other coordinates or blade request); the leg ends and the next step re-selects |
| `tractor_disabled`, `estop` | the tractor platform is off, or the E-stop is latched (a tilt latches it) |
| `not_authorized`, `engine_not_running` | no operator authorization (every hold revokes it), no running engine |
| `interlock_<gate id>` | a tractor gate refuses lever motion now (`stop_confirmed`, `servo_bus`, `actuation_verified`...) |
| `low_battery`, `interlock` | the battery or another safety interlock is active |
| `nav_refused` | navigation refused the leg before anything moved (see above), or ended it on the way: the mower does not move, or the tractor refuses the command |
| `nav_mode_<mode>` | the navigation mode is not `idle` or `manual`: a mission, AI or return-home run owns the mower |
| `no_position`, `no_heading`, `nav_feed_stale`, `gnss_stale`, `fix_<label>` | position or heading is missing, the navigation feed or the GNSS reading is older than `max_position_age_s`, or the fix is not in `require_fix` |
| `outside_fence`, `leg_blocked`, `fence_check_failed` | the mower is outside the fence, the straight leg to the target leaves it or crosses a no-go zone, or the fence could not be evaluated |
| `gate_error`, `follower_error` | a bug in the follower: it stands down, logs and backs off |

**Plan indices.** The Pi reports the first waypoint it has not reached as `waypoint_index` in
every uplink (absent until it has adopted a plan). The first plan of a run, and any new
`plan_id`, is adopted at its `start_index`. After that every window must still contain the Pi's
own index; a window that starts beyond it, or ends before it, is `out_of_sync` and the mower
stands still until the two agree, which is the Thor's job (it follows the reported index). A
window that starts behind the Pi but still contains its index is fine. Arrival (within
`NavigationService.waypoint_tolerance` of the target) advances the index by one. The window
runs out every 16 waypoints: the mower waits for the next window, normally one or two uplinks.

**Policy that is the Pi's alone.** Speed is `speed_percent`, never the Thor's. The blade is
requested only if the waypoint asks for it *and* `allow_blade` is true, and then
`TractorControlService.engage_blade` still refuses it with the E-stop latched, unauthorized, a
stopped engine, in reverse, or while the navigation blade permit holds (obstacle). The link checks every waypoint of a window
against the fence and every straight leg between consecutive waypoints (inside the fence pulled
in by the margin, clear of the no-go zones; the whole window is rejected otherwise); the follower
checks the one leg the link cannot see, from the mower's own position to the next waypoint.

**What wins over a valid plan** (each is a test in `tests/integration/test_thor_link_e2e.py`,
run against a Thor that never pauses):

| Interlock | Behaviour |
|---|---|
| E-stop | Levers neutral, authorization revoked, every command refused. The plan stays valid on the wire and nothing moves. After a human clears the latch the mower does **not** restart until a human authorizes it again. |
| Tilt | Latches the E-stop: blade off, drive stopped. Level again does not clear it; an authenticated `clear-emergency` and a new authorisation do. |
| Stale position, degraded fix, outside the fence, a mission running | Stands down; it goes on when the condition has cleared and a person has attested again (R17). |
| A limiter at `TractorControlService.set_levers` | Plan commands pass through `apply()` and so through it: a leg is held back there exactly like a mission leg, and the follower does not know or care. |
| No authorization, no attestation, engine not running | Never drives. |
| Thor silent or paused | Hold: the common safe stop, authorization revoked; the follower's leg ends at its next tick, and after the Thor is back an operator authorises again. |

**Obstacles.** The follower has no obstacle logic of its own. A plan leg gets exactly what a
mission leg gets: the obstacle guard read every tick of the leg loop (a hold stands the mower
down; otherwise the forward speed is capped), the obstacle monitor's stand-down and interlock
(the leg is an autonomous run), the navigation blade permit, and, because the commands carry
the `thor_follower` label, the obstacle limiter at the lever chokepoint.

If the follower dies, the command deadman returns the levers to neutral within its hold. The
failsafe is software-only (owner decision D3).

**Latency.** The leg ends within one navigation tick (0.2 s) of the plan expiring and the
link neutralises on its own tick (`1/uplink_hz`); a command already in flight when the hold
begins can land once more, and the link then re-asserts neutral each tick. These bounds
come from the code and from SIM tests on a real clock; no latency has been measured, and
the time from timeout to physical lever neutral is unknown.

### Thor side

`scripts/thor_link_client.py` is the smallest Thor that satisfies the Pi: run from the repo
root with the training environment's Python (step 3 above), `--plan plan.json` and the key from
`THOR_LINK_KEY=<hex>` or `--key-file FILE` (mode 0600 enforced), or `--sim` with `SIM_MODE=1` for the
public key.
`--plan` serves a waypoint list in windows; `--boundary` hands a boundary and no-go zones to
the coverage strategist (`backend/src/nav/thor_strategist.py`), which answers each uplink at
once and plans beside the answers. Detections become keep-outs: people and animals fade a few
seconds after they left the picture, things stay until their spot was seen empty. While the
detector is live, the legs before the first blocked one go on; otherwise it pauses with the
reason in `plan_id`. It pauses unless the fix is `rtk_fixed`, never regresses progress on
stale reports, and can save and load coverage state. `SIGUSR1` pauses, `SIGUSR2` resumes,
`kill -s RTMIN` clears the keep-outs, `--pi IP` restricts uplink sources.

**What the Thor must do** (the client does all of it; any other Thor must too, because the
Pi's replay rule protects the Pi only):

- verify every uplink with `decode_uplink(data, key)` and drop failures without answering;
- drop uplinks whose `seq` is not newer than the last seen for that `sid` (a new `sid` means
  the Pi restarted and its counters start over), keeping a bounded table of sessions;
- answer each accepted uplink once, to its source address, echoing `sid` and `seq` (as `ack`),
  pauses included, since the Pi ignores anything unechoed;
- pause, and ask for no new plan, while the Pi reports no `rtk_fixed` fix, an e-stop or a hold
  fault, or while its detector is not live;
- answer a planner failure with a pause rather than silence (`thor_link_client.py` also turns a
  planner answer that does not echo `sid`/`seq` into a pause that does);
- refuse to start without a key, refuse a weak key and never fall back to, or accept, the public
  key outside `SIM_MODE`, and never log the key;
- shed floods before doing any HMAC work (the client keeps a token bucket per source and one for
  the port), and rate-limit its own logging.

**What remains on the Thor side** (not in this repository, or not done):

- a supervised service around the client (unit, restart policy, logs); today it is a script;
- key provisioning and rotation; one key serves both directions, and the link authenticates
  but does not encrypt;
- one source of truth for the boundary: the Thor's `--boundary` and the Pi's `geofence` are
  two copies, nothing compares those two;
- persisting and resuming coverage state (`ThorStrategist.save/load`) across Thor restarts
  is not wired into the client;
- obstacle detections: the Pi's uplink carries the camera service's Hailo detections, placed on
  the ground from the camera geometry (`detections` in `config/thor_link.local.yaml`); while that
  geometry is not measured it carries none and `GET /api/v2/thor/link` says so. The Pi's own
  stop is independent of them;
- HaLow addressing and firewalling (UDP 47101 between the two hosts only) and the measured
  far-yard round trip and loss (audit M-52).

### Remaining work and known gaps

- **Resume after a hold needs an operator**: every hold and every pause of the Thor revokes the
  authorisation, a short wait for a person to pass included, so a mower
  never drives again on a returning Thor alone. That holds for short link blips too (owner ruling
  R8).
- `/tractor/*` and the control routes do not consult the hold (audit WP-P3-02): while held,
  the link stops and de-authorises instead of rejecting.
- Timing is proven only on a real clock over loopback in `SIM_MODE` and on a fake clock; time
  from timeout to physical lever neutral, HaLow round trip and loss are unmeasured.
- The uplink carries no battery and no link counters (audit WP-P3-04).
- Two fences: the link's `geofence` (plan acceptance) and the saved map (each leg's per-tick
  fence). `GET /api/v2/thor/link` compares them and names the difference; nothing refuses a start
  because of one.

## Open decisions

This is the single list of items the owner has not decided or that are not yet known. Other
documents point here and do not restate guesses. Nothing below is built or verified.

| # | Item | What is known | Blocks |
|---|------|---------------|--------|
| 1 | Seat / operator-presence circuit: satisfy or bypass | OEM shuts the engine off within 1 s when the operator rises with levers out of PARK; the owner reports the input always reads occupied. Must be paired with the constitution's attestation gate if bypassed. | Unattended or empty-seat operation |
| 2 | Engine-kill contact form, and the mower's serial number / engine suffix | The candidate is two parallel normally-closed, energize-to-run contacts (ground-to-kill); the form and engine interface are blocked on inspection. The serial selects the OEM wiring revision. | Any engine-off control |
| 3 | Relay coil supply | The 5 V relay modules need a regulated 5 V; the source is undecided. | All relays |
| 4 | Servo multiplexer supply | Pololu #2806; losing its supply gives no signal, not neutral; no supply branch is chosen. | Steering through the multiplexer |
| 5 | ~~Relay GPIO pins~~ **Resolved 2026-12-04 (owner ruling R23).** | Blade PTO GPIO 26, engine kill GPIO 20 (`config/tractor.yaml`). GPIO 5, an earlier placeholder, is the HaLow card's **RESET** line; the card also owns GPIO 3 (WAKE), 4, 9, 10 and 11. While a pin is null the backend does not enable the platform, and `scripts/check_hardware_pin_conflicts.py` (CI: hardware-guard) fails on a relay pin that `spec/hardware.yaml` `pins.gpio_used` already lists. | - |
| 6 | The Alta's I2C bus and address | Its PCA9685 carries the multiplexer select line (the throttle stays on the Pi's board, R6); the address is "to verify" and must not collide with the Pi's. | Steering source select |
| 7 | Converter makes and models | Two steering converters and two battery-to-USB-C converters are owned; their models and ratings are not on record, which is why the carrier uses slotted pads. | Power budget, mounting |
| 8 | The PTO engaging contact (conflict C1 in `plan/2026-11-22-alignment/00-decisions.md`) | The carrier has two permission contacts in series; none engages the PTO. The software drives one `blade_pto` relay output and the dashboard offers blade on/off. | Blade on/off from software |
| 9 | A real IMU read | **2026-12-04: the Sense HAT's LSM9DS1 was read on the Pi 5 bench** by this repository's driver (`imu.transport: lsm9ds1-i2c`): readings from 0.06 s after start, the gyroscope offset learned after 2 s, roll and pitch steady to within 0.2 deg at rest, relative yaw drift 0.15 deg/min over 73 s (`plan/2026-12-04-completion/RESULTS.md`). Not yet measured: the HAT on the mower, its mounting, the tilt cutoff on the machine. Since 2026-12-07 the HAT is on the Libre Alta and the Pi reads it over the cable (`imu.transport: remote-udp`). The yaw is relative to start-up and is published only as `yaw_relative`, so a heading still needs a GPS course first (`docs/heading-and-fix-rules.md`); without one a mission start or resume is refused on hardware (409 `heading_unavailable`), and a mission that loses heading or position holds neutral, then safe-stops and pauses after `sensor_loss_grace_s` (`config/limits.yaml`, 2 s). | Tilt protection on the mower; autonomous driving |
| 10 | The engine-running voltage | The engine counts as running while the INA3221 reads the charging voltage (R19). The threshold, `engine_running_voltage` in `config/limits.yaml`, is not measured yet, so missions and the blade are refused. Measure it with the blade engaging: one reading below it pauses a mission. | Missions, blade |
| 11 | Engine-kill output | The relay is configured on GPIO 20 (R14, R23), energise to run. Nothing energises it and the kill lead is not inspected, so software cannot stop the engine yet. `stop-engine`, the E-stop and the peer failsafe drop it (see item 2). | Stopping the engine from software |
| 12 | ~~Hardware triggers for the obstacle and geofence stops~~ **Built.** | `safety/live_triggers.py` and `safety/obstacle_stop.py` act on live readings, and every leg is checked against the saved map on each tick. Checked in simulation, not on the mower. | - |
| 13 | ~~The Alta-side heartbeat~~ **Built.** | `controller_agent/` runs on the Alta and exchanges the 52-byte packet of `plan/2026-11-22-alignment/05-controller-api.md` with the Pi over the cable, five times a second. It reports only and commands no output (items 6 and 19). | - |
| 14 | ~~Schedules, GPS-loss policy and coverage-plan routes~~ **Built.** | `/api/v2/schedules`, `/api/v2/settings/gps-policy`, `/api/v2/coverage/preview`. | - |
| 15 | ~~Whether lever and throttle commands should require authorisation~~ **Resolved 2026-11-22: they do.** | The backend refuses a lever command off neutral (beyond ±0.05) and a throttle command above idle when the tractor is not authorised (`"motors not authorized"`), as it does blade-on. The safe direction is never refused for lack of authorisation: levers to neutral, throttle to idle, blade off, revoke, E-stop. The safe direction is also accepted while the E-stop is latched. Revoking also writes both levers to neutral, the throttle to idle and the blade off. An E-stop revokes authorisation and clearing it does not restore it; authorising is refused (409) while the E-stop is latched or a tilt/obstacle interlock is active. A mission start or resume is refused (409 `not_authorized`) on an unauthorised tractor, a revoke mid-mission pauses it at once (not on the next control tick), and the AI drive loop neither starts nor continues without it; autonomy never authorises by itself. Only one thing drives at a time: a second mission or the AI loop is refused while a mission is active (409 `another_mission_active`). Software only, checked in SIM; not validated on the mower. | Nothing |

| 16 | ~~Header pin 32 / GPIO12 has two roles~~ **Resolved 2026-12-04 (owner ruling R24).** | The two ToF interrupt rows (pin 31 / GPIO6 and pin 32 / GPIO12), which no driver used, were removed from `spec/hardware.yaml`; pin 32 is only the BNO085's TXD4 and its `known_conflicts` entry is gone. | - |
| 17 | I2C1 on the Pi 5 | `/boot/firmware/config.txt` on the deployed Pi has `dtparam=i2c_arm=off`, because GPIO3 (SCL1) is the HaLow card's WAKE line. While the Sense HAT sat on this Pi (2026-12-04 to 2026-12-07) its ID EEPROM overlay turned I2C1 back on, and the servo board (0x41) and the INA3221 (0x40), then configured on bus 1, did not answer; the HAT is on the Libre Alta now (item 18). The software reports a missing bus instead of failing generically: the tractor state has a `servo_bus` interlock ("I2C bus 3 is not enabled on this computer", lever and throttle commands refused; neutral, idle and every stop are still accepted), and `GET /api/v2/sensors/power/status` and the diagnostics power row carry the same sentence once the power monitor is marked fitted (`power_monitor: false` today). **Owner ruling R22 (2026-12-04): the Pi's I2C devices go on a software bus (`i2c-gpio`) on two free pins; 2026-12-07: GPIO22 (SDA, header pin 15) and GPIO23 (SCL, header pin 16), `/dev/i2c-3`.** `pca9685.bus` in `config/tractor.yaml` and the ToF, INA3221 and BME280 `bus` keys in `config/hardware.yaml` are now 3; `spec/hardware.yaml` `pins.i2c_buses` holds the `dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=22,i2c_gpio_scl=23` line and the pin checker verifies it. The line is in `/boot/firmware/config.txt` on the deployed Pi and `/dev/i2c-3` exists (checked 2026-12-24); with the platform enabled and no board answering, the `servo_bus` interlock names the board at 0x41. The PCA9685's SDA/SCL wires go to header pins 15/16, not pins 3/5, and the carrier's wiring drawings (`hardware/mounts/carrier_77603/wiring_*.py`) show them there (`tests/unit/test_carrier_wiring.py` compares them with the configs). | Steering, throttle, battery reading, ToF, weather sensor, OLED on the Pi |
| 18 | ~~The Sense HAT and the HaLow card share pins~~ **Resolved 2026-12-07: the HAT is on the Libre Alta.** | On the Pi 5 the HAT (fitted 2026-12-04; I2C1 on GPIO2/3, joystick on GPIO23, ATtiny88 on GPIO25 and GPIO8) and the HaLow card (GPIO3 WAKE, GPIO25, SPI0 with CE0 on GPIO8) could not both work: on 2026-12-04 the HaLow driver's probe failed at boot (`morse_spi_find_token failed`). The Pi keeps the card's pins and reads the IMU from the Alta (`imu-on-the-alta.md`); `spec/hardware.yaml` `pins.known_conflicts` is empty. GPIO22/23 are the software I2C bus (item 17) and the XSHUT lines are GPIO17 (left) and GPIO27 (right), commented in `config/hardware.yaml` until the ToF pair is fitted. | - |
| 19 | ~~Whether losing the second controller stops the mower~~ **Resolved 2026-12-23: it does (owner ruling R36).** | See "Losing the second controller". Tested in simulation, not on the mower. | - |

| 20 | Whether a camera may stop the mower | The stereo guard slows and holds, and every pause of the Thor's plan stops the run; both are off until they are measured or enabled. The detectors only advise. The ToF sensors and the E-stop are independent of all of them. | Relying on a camera for people |
| 21 | Whether a short wait of the Thor should revoke the authorisation | Every pause does today, also "planning" and "someone is close": 9 to 14 times in a simulated hour. A wait that keeps the authorisation is possible (an empty plan window holds the mower). | Mowing by the Thor's plan without a person each time |
| 22 | The engine-kill relay at an E-stop | An E-stop drops it, so the engine stops once the relay is wired (item 11). Decision D5 lets the engine run on. | Wiring the relay |
| 23 | High temperature ends a run | The value is the BME280's: the air around it, not the processor. It refuses a start and ends a run from 80 C for 10 s and clears at 75 C. Where the sensor sits is not recorded. | - |
| 24 | Rain and a return to base | Rain refuses a mission, not a return. A critically low battery refuses both. | - |
| 25 | Small lawns | With the antenna measured the plan covers 86 to 89 % of lawns up to 30 x 20 m and 97 % from about 55 x 73 m (R27). The rest is the strip along the edges: by hand, or with tighter `geofence_heading_error_deg` and `coverage_tracking_error_m` once trials show the real errors. | R27 on small lawns |
| 26 | The drive model's teacher | Recordings now carry the lever commands; `train_vla.py` learns steering and throttle. How two levers become those two numbers is not decided, so it skips the new recordings. Pictures in a recording need `msgpack` and `msgpack-numpy`, which are not among the approved libraries. | Training the drive model |

Items 9 to 17 were surfaced by the 2026-11-22 alignment work from the code and the deployed Pi's
configuration, item 18 by the 2026-12-04 capture of the Pi 5 and items 19 to 26 by the audits of 2026-12-23. None
is an owner ruling unless it says so.

Also unresolved, noted during the alignment (not owner rulings):

- **Acceptance criteria are written but none is met.** [`tractor-acceptance-criteria.md`](tractor-acceptance-criteria.md)
  (restored 2026-12-04 with constitution 7.0.0) lists the bench measurements for the E-stop,
  starter, failsafe and latency requirements; every item is unchecked, and the items blocked on
  an owner decision are marked with its register ID.
- The 77603's rated slope. Its weight (318 kg) and cutting width (152 cm) are in Toro's manual 3473-450C.
- Lever self-centring (above, item 6).
- Whether the arcade mix in `to_tractor_command()` is the right steering-to-twin-lever mixing.

## Code

- `models/tractor_control.py`, `drivers/actuators/tractor_actuators.py`,
  `services/tractor_service.py`, `api/routers/tractor.py`.

## Legacy references (earlier model, not in baseline)

Earlier work targeted the Toro TimeCutter MAX 50 in MyRIDE, **model 77502**. It is not the
deployment target (owner decision D1). Its pushrod estimate,
`hardware/mounts/TORO_77502_LINKAGE.md`, is that model's estimate and is kept as a path only; the
machine-data table above is also from that model's manual (form 3465-589).
