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

The Pi 5 and the Libre Alta are both stations of one HaLow access point, the Orange Pi 4 Pro
(`hostapd_s1g`, SSID `orangepi4pro-halow0`, S1G channel 28; measured 2026-12-07). The Pi Zero
access point named when this was decided (2026-11-22) is retired. `docs/halow-topology.md` has the
topology and how the link is judged on it.

**Superseded 2026-12-07.** The access point is the **Orange Pi 4 Pro** (SSID `orangepi4pro-halow0`,
`192.168.1.61`), a bridge into the house LAN; the Pi 5 and the Libre Alta are its two stations
(`halow0` on each, a house-LAN lease over the radio). The Pi Zero 2 W access point is retired and
nothing answers on its address. The second access point described above was not built: both
controllers share one access point and one channel (S1G channel 28). The records are
`hardware/halow/orange-pi/ap/`, `systemd/halow-pi5/` and `hardware/halow/alta-pi/`.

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

## Owner rulings 2026-12-04 (Phase 0 of `plan/2026-12-04-completion/GOAL-working-mower.md`)

Given by the owner on 2026-12-04 through the Phase 0 form; the options and their consequences are
in `plan/2026-12-04-completion/PHASE0-decision-brief.md`. Where a ruling differs from an earlier
one, this section governs. None of it is built yet.

| # | Topic | Ruling | Consequence |
|---|---|---|---|
| R1 | Telemetry rate (C-07) | **5 Hz minimum everywhere**, ratified | The WebSocket cadence floor and the controllers topic rise to 5 Hz. |
| R2 | Python runtime (C-10) | **3.12 as deployed**, ratified | CI gains a 3.12 job. |
| R3 | Authentication (D-15) | **Off** | Finish rows F54-F60 are not ported. Anyone who can reach the mower's network can authorise, drive and engage the blade. |
| R4 | Starter | **Manual key only** | Supersedes D6. The starter relay, its dashboard control and its config are removed; acceptance section 11 becomes "software cannot crank"; D-06 is moot. The constitution's engine-start paragraph is amended. |
| R5 | Blade engagement (C1, D2) | **Parallel engaging contact**: software engages with the OEM PTO switch OFF | Needs an owner-approved electrical design (acceptance section 12). The OEM switch stops being an OFF control. |
| R6 | Throttle when the Pi dies | **Stays on the Pi's PCA9685** | A dead Pi holds the last throttle; acceptance section 1 records that outcome as not safe. Only R14 (engine kill) stops the engine in that case. |
| R7 | `RETURN_HOME` | **Port finish F32** | Return-to-base drives home through every gate. |
| R8 | Thor link blip (SD-3) | **Operator re-authorises** | No change. |
| R9 | `apply_to_manual` and a command already in force | **An obstacle hold stands it down at once** | Code change; the shipped default `apply_to_manual: false` stays. |
| R10 | Obstacle hold in reverse | **Keep**: the hold neutralises reverse too | No change. |
| R11 | PCA9685 brown-out | **Re-initialise automatically; the E-stop stays latched** until an operator clears and re-authorises | Code change; no backend restart needed. |
| R12 | RTK correction age | **Require a known-fresh age** | A GGA without the age field blocks autonomy. Needs a rover NMEA capture; returns to the owner if the receiver never reports the field. |
| R13 | Battery thresholds (C-29) | **12.0 V low, 11.5 V critical, each sustained 10 s** | Replaces 10.0 / 9.5 V. |
| R14 | Engine off on a controller fault (D-01) | **Kill relays**: one energise-to-run contact per controller | D5 stands; the 2026-10-31 "no engine kill interface" is withdrawn. Two more relays; the kill lead's contact form is confirmed by inspection first. |
| R15 | Missing relays (D-03) | **Inspect the automotive harness first**, buy only what is missing | Owner action, no date yet (see below). |
| R16 | Seat / operator-presence (D-04) | **Measure it first, then rule** | Owner action, no date yet. Empty-seat autonomy stays undecided. |
| R17 | Attestation (D-05) | **The proposed wording and log** | The clear distance N in the sentence is not given yet (see below). |
| R18 | Starter rest (D-06) | 15 s | Moot under R4; recorded as answered. |
| R19 | Engine-running signal (D-08) | **Charging voltage on the INA3221** | Thresholds come from a measurement on the mower. |
| R20 | Pi-Alta transport (D-09) | **Direct Ethernet** | `spec/hardware.yaml` loses "bench only" for that link. |
| R21 | Relay, multiplexer and MG995 supply (D-10) | **From a controller's 5 V header** | The owner accepts the brown-out risk named in the brief: a relay or a stalled servo can pull the controller's 5 V down. |
| R22 | I2C bus for the Pi's devices | **A software bus (`i2c-gpio`) on two free pins** | The two pins are not named yet (see below). |
| R23 | Relay pins | **Blade PTO GPIO26 (pin 37); engine kill GPIO20 (pin 38)** | The starter pin is not needed under R4. |
| R24 | GPIO12 / header pin 32 | **Drop the two unused ToF interrupt rows** | Pin 32 has one role; the `known_conflicts` waiver goes. |
| R25 | Failsafe threshold (acceptance section 1) | **Detection at most 0.7 s; safe state at most 1.2 s** from fault injection | Fixed before measurement. |
| R26 | Per-actuator latency (acceptance section 4) | **The constitution's tiers** | Relay off under 100 ms; safe value issued under 100 ms; each lever and the throttle settled under 500 ms. |
| R27 | Field: coverage | **97 %** of the mowable area | |
| R28 | Field: position error | **0.10 m** taught boundary; **0.25 m** cross-track, 95th percentile | |
| R29 | Field: injected faults | **All seven**: GNSS loss, stale corrections, IMU loss, obstacle, HaLow loss, Pi-Alta link loss, E-stop | |
| R30 | RTK correction source | **Own base station** (form). The same day the owner also instructed: set the rover up now on a free public base near the yard. | The rover runs on the nearest free RTK2go base until the own base is installed. Which source the field acceptance uses is to be confirmed. |

## Owner rulings 2026-12-22

Given in the session that found the Alta frozen. The owner does not know what changed at the Alta around
noon on 2026-12-11, when its freezes began.

| # | Question | Ruling | Consequence |
|---|---|---|---|
| R31 | The Alta's built-in hardware watchdog | **On**, for this board only | An exception to HLW-04: a board that stops for 60 s resets itself (`hardware/halow/alta-pi/10-watchdog.conf`, armed since 2026-12-22 22:18 CST). The Pi 5 stays without one (D3, and the rule of 2026-11-08 in `systemd/install_services.sh`). It met its first real freeze on 2026-12-27 at 07:33 CST: the board was back after two and a half minutes. |
| R32 | The Alta's HaLow while the Pi Zero is away | **Fall back to the Orange Pi's access point** | `"fallback"` in `/etc/halow-client/settings.json`. Tested by taking the Pi Zero's network off the air: over in 7 s, back within 5 minutes of its return. |
| R33 | Where the final model is converted for the Hailo | **On the workshop's processor** (2026-12-23). Before that: a short test on its 3080 Ti; when that failed, the 5080 laptop; with the laptop off the network, the 3080 Ti again | The first test took the card off the bus, and the server went down ten minutes later. The second ran without an error at 700 MHz and showed no proven gain over the processor (`docs/autonomy-toolchain-matrix.md`). `thor-final-hef.service` on the Thor starts the conversion when the training ends. The card is tried again only if the final model misses too many children. While the workshop is away (since 2026-12-23; the owner's word: go on without it) his laptop takes its place: the same method, on its processor, only while he does not need the machine. |
| R34 | Detector tests with the mower's camera | **Approved** once the camera is mounted; on a hand-pushed cart instead: **not yet** (2026-12-23) | `docs/runbooks/detector-approach-tests.md`. No yard detector goes live without them. The cart was proposed because a driver would block the camera and be taken for the person. On hold until the owner says so. |
| R35 | The Pi's live detector off while the final model is scored on the real chip | **Yes**, for about five minutes (2026-12-23) | The last step of `thor-final-hef.service` does it, once and without asking again. It installs nothing. Any other model needs a new word. |
| R36 | Whether the mower stops when the Pi loses contact with the Alta | **Yes** (2026-12-23) | `interlocks.stop_on_peer_loss: true` in `config/tractor.yaml`, also the default when the key is missing. A pulled link cable, a hung Alta or a restart of its agent ends the mission in the safe stop, and a person re-arms. The Alta still commands no output. |
| R37 | Commit, pull request and installation of the work of 2026-12-23 | **Yes** (2026-12-23) | On the Pi 5 and the Alta, once the pull request's checks pass, from a tag (`docs/runbooks/deploy.md`). The mower platform stays `enabled: false`. |

## Owner rulings 2026-12-26

| # | Question | Ruling | Consequence |
|---|---|---|---|
| R38 | Where the parts that need a graphics card run | **On both GPU machines**: the Thor, and the server with the 32 GB V100 | Every such part has an installation for each (`gpu_host/`, `docs/gpu-machines.md`; a test holds the list complete). On the V100 the owner's language models go first: our programs wait for the card or leave it. |
| R39 | Where the project is used | **On two properties**: the owner's own with one mower, and the V100 server's with another | Each property has its own mower and its own GPU machine. What differs between them comes from files on the machines, not from the code. |
| R40 | The Libre Alta's lowest clock step | **Forbidden for the four large cores** (2026-12-27) | They stay at 1 GHz or more (`hardware/halow/alta-pi/lawnberry-cpufreq.conf`, in since 2026-12-27 13:07 CST). The step at 500 MHz is the likely, not proven, cause of the board's freezes. Installed without provoking a freeze first: a quiet test would have proved nothing. |

### Not resolved by the 2026-12-04 answers

| Item | State |
|---|---|
| C-12, the blade interlocks that replace "no blade while the drive motors are active" | The owner chose **overrule** and gave no replacement rule. Nothing is ratified and nothing is restored: the 7.0.0 text stays marked as pending until the owner states the rule. |
| Attestation clear distance N (R17) | Not given. |
| Mowing area and first zone (step 0.5) | Not given. |
| The two pins of the software I2C bus (R22) | Not named. Found on the Pi the same day: a Sense HAT is fitted and its ID EEPROM overlay has turned I2C1 (GPIO2/3) back on, although `config.txt` still has `dtparam=i2c_arm=off`. |
| Mower inspections: serial number, engine suffix, converter labels, kill lead, PTO switch type, relay harness, lever self-centring, seat circuit (D-01, D-03, D-04, D-07) | Deferred by the owner on 2026-12-04, in the owner's words: "We are not to the point of development yet that requires this". No date. |

Scope instructions given with the answers (2026-12-04): work on the Pi 5 only, the Alta is not
powered; leave the HaLow radio aside for now; set up the rover's RTK on a free public base near the
yard; bring the newly fitted accelerometer HAT into service.
