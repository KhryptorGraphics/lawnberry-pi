# Phase 0 decision brief

Prepared 2026-12-04 for steps 0.1-0.5 of `GOAL-working-mower.md`. Every item below is an **owner
decision**. Nothing here is decided: the recommendation is the agent's, and it becomes a ruling only
when the owner selects it. Rulings are then recorded in
`plan/2026-11-22-alignment/00-decisions.md` and encoded by step 0.6.

Source abbreviations: **AC** `docs/tractor-acceptance-criteria.md`; **TP** `docs/tractor-platform.md`
("Open decisions" row numbers); **REG** `plan/2026-11-22-alignment/01-requirements-register.md`;
**CON** `.specify/memory/constitution.md` 7.0.0; **ST** `plan/2026-12-04-completion/STATUS.md`;
**EM** `docs/2026-10-30-dual-controller-electrical-model.md`.

## 0.1 Constitution: three changes the documents agent made, not the owner

| ID | Question | Options and consequence | Recommended |
|---|---|---|---|
| C-12 | Which interlocks replace "no blade while the drive motors are active"? | **Ratify**: blade-on is refused unless authorised, engine running, not in reverse and attested; entering reverse (both levers negative) disengages; a one-lever pivot does not. **Overrule**: give the rule you want instead; the old sentence forbids mowing on a ride-on mower. | Ratify |
| C-07 | Telemetry rate | **5 Hz minimum everywhere**: code follow-up, the WebSocket cadence floor rises from 1 Hz to 5 Hz and the controllers topic from about 1 Hz to 5 Hz. **1 Hz minimum, 5 Hz target**: no code change; the constitution is amended back. | 5 Hz minimum |
| C-10 | Python runtime | **3.12 as deployed** (the Pi runs 3.12.3; CI gains a 3.12 job). **3.11**: the Pi must be rebuilt on 3.11. | 3.12 |

## 0.2 Software scope

| ID | Question | Options and consequence | Recommended |
|---|---|---|---|
| D-15 | Authentication | **On**: port finish rows F54-F60 (every control route gated, including `/control/emergency_clear`; credential hardening; WebSocket tickets). The operator logs in. **Off**: the shipped unit keeps `OPERATOR_AUTH_REQUIRED=0`; anyone who can reach the mower's network can authorise, drive and engage the blade. | On |
| Starter | Two owner statements disagree | **Manual key only** (owner update 2026-10-31: "manual key start and manual key stop ONLY ... no starter GPIO/relay"): the starter relay, its dashboard control and its config are removed; AC section 11 reduces to "software cannot crank"; D-06 is moot; one relay and one pin fewer. **Press-and-hold relay** (D6, 2026-11-22): keeps the code; needs a relay, a pin, the lockout ruling (D-06) and a real engine-running signal (D-08) to refuse cranking a running engine. Either way a person starts the engine at the mower, because the OEM interlock needs the levers in PARK. | Manual key only |
| C1 | How does software engage the blade (D2) when the carrier only has permit contacts? | **Series contacts, OEM switch arms**: the operator sets the OEM PTO switch ON at hand-over; software closes or opens its series contact, which engages or disengages the clutch. The OEM switch stays a physical master OFF and no OEM interlock is bypassed. Works only if the OEM switch is a maintained (rocker or pull) type: to be confirmed on the mower. **Parallel engaging contact**: software can engage with the OEM switch OFF; the OEM switch stops being an OFF control and an electrical design is needed. **Operator only**: the operator engages by hand; software only disengages; the dashboard control becomes "blade off". | Series contacts, OEM switch arms |
| Throttle | Throttle when the Pi dies (the Alta cannot write the Pi's PCA9685) | **Third multiplexer channel**: the Pololu #2806 has four channels (M1-M4/S1-S4); Pi throttle on M3, the Alta's idle pulse on S3. A surviving Alta selects neutral levers **and** idle throttle; with the Alta dead the mux stays on the Pi (FAILMODE off). **Throttle on the Alta** (EM): every throttle command crosses the Pi-Alta link, and a dead Alta holds the last throttle. **Stay on the Pi**: a dead Pi holds the last throttle; AC section 1 records it "not safe". | Third multiplexer channel |
| F32 | `RETURN_HOME` has no executor | **Port finish F32**: return-to-base drives to the home point through every gate (CON IX makes return-to-home mandatory). **Remove the mode**: the operator drives back; the constitution must be amended. | Port |
| SD-3 | Resume after a short Thor link blip | **Operator re-authorises** (today). **Automatic** after a blip shorter than a limit you set, when no other interlock changed. | Operator re-authorises |
| Manual hold | With `apply_to_manual: true`, does an obstacle hold also stand down an operator command already in force? | **Yes**: levers go neutral at once. **No** (today): the command runs until the deadman (up to 2 s, about 1.6 m at 0.8 m/s, uncalibrated). The shipped default `apply_to_manual: false` is unchanged either way. | Yes |
| Reverse hold | An obstacle hold also neutralises reverse | **Keep**: there is no rear sensing; an operator backs away by hand. **Allow reverse** under a hold: the mower may back away blind. | Keep |
| Brown-out | PCA9685 brown-out recovery | **Re-initialise the board automatically, E-stop stays latched** until an operator clears and re-authorises; no backend restart (a restart has dropped the Pi off HaLow before, REG HLW-05). **Restart only** (today). **Fully automatic** recovery. | Re-initialise, latch stays |
| RTK | Correction age for autonomy | **Require a known-fresh age**: a GGA without the age field blocks autonomy. Needs a rover NMEA capture to confirm the LC29H-DA reports it; if it never does, this comes back to you. **Reject known-stale only** (today): a GGA without the field passes. | Require known-fresh |
| C-29 | Battery thresholds (a 12 V starting battery, not the old LiFePO4 pack) | **12.0 V low / 11.5 V critical, each sustained 10 s** (rides through a crank; proposal, lead-acid resting voltages). **Keep 10.0 / 9.5 V**. **Your numbers**. | 12.0 / 11.5 V sustained 10 s |

## 0.3 Hardware

Items marked *inspect* cannot be answered from the documents: they need you at the mower. One date
for the inspection batch is enough; a runbook with result rows follows in step 1.3.

| ID | Question | Options and consequence | Recommended |
|---|---|---|---|
| D-01 | Mower serial number and Kawasaki FR691V engine suffix | *Inspect.* The serial selects the OEM wiring revision. | Give them, or the inspection date |
| D-01 | Engine off on a controller fault (D5) versus "no engine kill interface" (2026-10-31) | **Kill relays**: two normally-closed, energise-to-run contacts in parallel to ground (EM), one per controller. Either controller dying, rebooting or losing its coil supply stops the engine, which also stops the blade and the drive. Needs two more relays and the kill-lead contact form confirmed by inspection. **No kill output**: the engine stops by key only; D5's "shut off on a controller fault" is withdrawn and the constitution amended; a controller fault can then only neutralise what the survivor reaches. | Kill relays |
| D-03 | Second PTO contact (two controllers, two HiLetGo relays owned) | **Buy relays** for what the other answers need (PTO needs one contact per controller; kill relays need two more). **Inspect the automotive harness first** and buy only what is missing. *Inspect*: OEM PTO switch type and terminals. | Inspect the harness first |
| D-04 | Seat / operator-presence circuit | **Measure first, then rule** (AC section 8 requires observing the OEM 1-second cutoff before any decision to defeat it). **Keep it working**: an operator sits on the mower for every run; no empty-seat autonomy. **Bypass**: empty-seat autonomy behind the attestation gate. | Measure first |
| D-05 | Attestation wording and log | **Proposed text**: "I confirm nobody is on the seat, and nobody is within N m of the mower or in line with the deck discharge. I can see the mower and reach the E-STOP control." Logged: UTC time, who (session user, or client address when authentication is off), what for (blade or autonomous start), mission id, wording version. Valid for one blade engagement or one mission start; void on E-stop, revoke or 60 s unused. | Proposed text, N from you |
| D-06 | Starter retry lockout (only if the relay starter is kept) | **5 s crank, 15 s rest** (engine manufacturer). **5 s rest** (your earlier request). | 15 s rest |
| D-07 | Lever self-centring | *Inspect*: the bench check is the decision input (AC section 10). | Inspection date |
| D-08 | Engine-running signal | **Charging voltage** on the INA3221: no new hardware; thresholds set from a measurement on the mower; shown as "running (charging voltage)". A false "not running" refuses the blade; a false "running" matters only if the relay starter is kept. **Tach pickup** on the ignition: true RPM, new hardware and a pin. | Charging voltage |
| D-09 | Pi-Alta heartbeat transport | **Direct Ethernet** (10.73.56.1/30 and .2/30): wired, independent of the access point and of the Alta radio's known wedges; `spec/hardware.yaml` loses "bench only". **HaLow**: an access-point fault latches a fault on both controllers. | Direct Ethernet |
| D-10 | Relay, multiplexer and MG995 supply | **Dedicated fused 5 V buck (3 A or more)** for the relay coils and the mux, **plus a 6 V BEC (3 A or more)** for the MG995: two parts to buy. **From a controller's 5 V header**: a relay or a stalled servo can brown out the controller. | Dedicated supplies |
| - | Converter makes and models (two steering, two USB-C) | *Inspect*: read the labels. | Give them, or the inspection date |

## 0.4 Bus and pin plan

**What is taken on the Pi 5 header.** The HaLow card (overlay `halow-dw`) uses header pins 5
(GPIO3, WAKE), 7 (GPIO4), 19/21/23 (GPIO10/9/11, SPI0), 22 (GPIO25) and 29 (GPIO5, RESET), as
`spec/hardware.yaml` records. The Heltec HT-HC01P pinout in
`hardware/halow/alta-pi/halow-hc01p.dts` has those same pins and also pin 24 (GPIO8, chip select)
and pin 26 (GPIO7, BUSY); the registry does not list these two, so they are treated as taken
until read on the Pi. GPIO14/15 are the GNSS UART, GPIO12/13 UART4 for
the BNO085, GPIO0/1 the HAT ID EEPROM. The ToF interrupt rows (GPIO6 and GPIO12) are not used by
any code: `vl53l0x_driver.py` drives only the two XSHUT pins.

**Options for the Pi's I2C devices** (PCA9685 0x41, INA3221 0x40, VL53L0X 0x29/0x30, BME280 0x76).
Pin functions are from the Raspberry Pi overlay README and `rp1.dtsi` (kernel `rpi-6.12.y`).

| Option | What it is | Consequence |
|---|---|---|
| **A. I2C3 on GPIO22/23** (header pins 15 SDA, 16 SCL) | `dtoverlay=i2c3-pi5,pins_22_23`: a hardware controller, `/dev/i2c-3`. The two ToF XSHUT lines move to GPIO17/27 (pins 11, 13). | Two wires move; one boot line; a cold power cycle. The breakout boards' own pull-ups are relied on (only GPIO2/3 have on-board ones). **Recommended.** |
| B. Software bus | `dtoverlay=i2c-gpio` on any two free pins. | Bit-banged at about 100 kHz and timed by the CPU; every stop write to the servo board depends on it. |
| C. The Alta's bus | The Pi's servo board is wired to the Alta. | Every lever command crosses the Pi-Alta link, and the Pi stops being able to neutralise its own levers. Rejected for the servo board. |
| D. USB-I2C bridge | A bridge chip on USB. | The bus number depends on USB enumeration, and a vibrating USB plug is in the stop path of a board that holds its last pulse. Acceptable for sensors only. |
| E. Move the HaLow WAKE line | Rewire pin 5 of the HaLow card and change its overlay, then turn I2C1 back on. | Board rework on the mower's only remote link, whose driver must never be reloaded. |
| Not available | I2C0 (GPIO0/1 ID EEPROM, or GPIO8/9 HaLow), I2C1 on GPIO10/11 (HaLow SPI), I2C2 (GPIO4/5 HaLow, or GPIO12/13 UART4), I2C3 on GPIO6/7 (GPIO7 BUSY) or GPIO14/15 (GNSS). | - |

**GPIO12 (open decision 16).** Recommended: drop both unused ToF interrupt rows. Pin 32 then has
one role, UART4 TXD for the BNO085, and the waiver in `pins.known_conflicts` is removed.

**Relay pins (open decision 5).** Recommended, all on pins that no recorded card uses and that the
Pi documentation gives as pulled low at reset: blade PTO GPIO26 (pin 37), starter GPIO16 (pin 36) if the relay starter is
kept, engine kill GPIO20 (pin 38) if kill relays are chosen. To confirm on the bench before
anything is connected: the relay modules' trigger polarity and that a 3.3 V output switches their
5 V input; the reset pull state with `pinctrl`; the GNSS card's own header pins.

**Dry run.** With option A, the relay pins above, the ToF interrupts dropped, GPIO7/8 added and
the waiver removed, `scripts/check_hardware_pin_conflicts.py` exits 0 with "0 known" (run on a
scratch copy; the registry bus constant set to 3). Nothing in the repository was changed.

**The Alta.** The same card takes the Alta's header pin 5 as WAKE, so the Alta's own PCA9685
(select line, neutral and idle pulses) also needs a bus that is not on pins 3/5. That is read from
the Alta itself at step 2.1 (open decision 6); it needs the Alta powered and reachable.

## 0.5 Acceptance thresholds (fixed before any measurement)

| Item | Options | Recommended |
|---|---|---|
| Failsafe, AC section 1 | Heartbeat 200 ms, three missed. Detection lands 400-600 ms after the fault plus the survivor's check period. From detection the constitution allows 100 ms to issue and 500 ms to settle. **Detection at most 0.7 s and safe state at most 1.2 s** from fault injection, per fault class; **1.0 s** or **1.5 s** total; or your numbers. At 0.8 m/s (uncalibrated full lever) 1.2 s is about 1 m of travel before the levers are neutral. | 0.7 s / 1.2 s |
| Per-actuator latency, AC section 4 | **The constitution's tiers as pass limits**: each relay de-energised under 100 ms; each safe value issued under 100 ms; each of left lever, right lever and throttle settled under 500 ms. Or stricter numbers. | Constitution tiers |
| Field: mowing area | Name and approximate size of the agreed area, and the small first zone for step 7.4. | From you |
| Field: coverage | Share of the mowable area (boundary less exclusions and the fence margin) under the deck, from the RTK track: **95 %**, 97 % or 98 %. | 95 % |
| Field: position error | Taught boundary against RTK ground truth, and cross-track error on coverage passes (95th percentile): **0.10 m / 0.25 m**, 0.10 m / 0.15 m, or 0.20 m / 0.30 m. The fence margin is 0.5 m; the deck is 1.52 m. | 0.10 m / 0.25 m |
| Field: injected faults | GNSS loss, stale corrections, IMU loss, obstacle, HaLow loss, Pi-Alta link loss, E-stop. Each must reach a safe state within the signed-off time. | All seven |
| RTK source | **Own base** (LC29H-BS on the base station, raw RTCM3 on TCP 5017): short baseline, no internet in the loop. **RTK2GO caster** (today's rover unit): needs internet at the mower. | Own base |

Blade coast-down after PTO-off is measured and recorded (AC section 1); no pass limit is proposed.
