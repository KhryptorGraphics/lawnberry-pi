# 01 — Requirements register (documents only)

Worktree `/home/kp/thordrive/lawnberry-pi-align`, branch `feat/project-alignment`, HEAD `5c8a4d8`.
Read-only audit. This register lists what the **documents** say the finished project must do and
expose to the operator. It does not check the code, and it does not resolve conflicts between
documents: where two documents disagree, both rows are kept and cross-referenced to section B.

## How to read it

- **Operator: stated** — what a document explicitly says the operator sees or does. "not stated" means
  no read document names a UI surface, control or field for it.
- **Operator: inferred** — my own inference of what the dashboard would need. Not a document
  requirement. Do not treat it as one.
- **Limits** — numbers carry the qualifier the document gives them (candidate, illustrative, measured).
- **Status** — taken from the source document's own wording:
  `decided` (constitution, config, or owner-selected), `proposed`, `conditional`, `blocked`, `open`,
  `superseded`, `legacy` (describes the push-mower hardware), `measured` (a recorded observation).
  "decided" never means implemented or bench-verified.
- **Xref** — contradiction (C-nn), legacy (L-nn) or owner decision (D-nn) in sections B, C, D.

### Source abbreviations

| Abbr | File |
|---|---|
| CON | `.specify/memory/constitution.md` (v5.0.0) |
| TP | `docs/tractor-platform.md` |
| OD | `docs/operator-dashboard.md` |
| EM | `docs/2026-10-30-dual-controller-electrical-model.md` |
| ID | `docs/2026-10-30-integrated-hardware-and-control-decisions.md` |
| PB | `docs/2026-10-30-primary-backup-software-control.md` |
| FD | `docs/2026-10-30-software-only-dual-controller-failover-design.md` |
| ETH | `docs/2026-10-30-intercontroller-ethernet-alternative.md` |
| PF | `docs/2026-10-30-dual-controller-pto-circuit-feasibility.md` |
| SI | `docs/2026-10-30-toro-77603-starter-ignition-technical-research.md` |
| PS | `docs/2026-10-30-toro-77603-pto-switch-research.md` |
| FU | `docs/2026-10-30-followup-hardware-research-findings.md` |
| OH | `docs/2026-10-30-user-confirmed-owned-hardware.md` |
| BA | `docs/2026-10-30-research-backlog-and-decision-audit.md` |
| HO | `docs/2026-10-30-claude-code-integrated-pto-throttle-handoff.md` |
| BP | `docs/2026-10-30-claude-code-hardware-model-build-prompt.md` |
| TC | `docs/2026-10-30-claude-code-throttle-cad-revised-prompt.md` |
| TA | `docs/2026-10-30-throttle-servo-printable-variants-addendum.md` |
| GR | `docs/2026-10-24-compatibility-gap-register.md` |
| RM | `docs/2026-10-24-development-roadmap.md` |
| PI | `docs/2026-10-24-physical-integration-plan.md` |
| TT | `docs/three-tier-perception-hardware-plan.md` |
| RB | `docs/rtk-base-station-hardware-selection.md` |
| HI | `docs/hardware-integration.md` |
| HOV | `docs/hardware-overview.md` |
| FM | `docs/hardware-feature-matrix.md` |
| NT | `docs/gps-ntrip-setup.md` |
| TM | `docs/autonomy-toolchain-matrix.md` |
| HR | `hardware/halow/alta-pi/README.md` |
| HG | `hardware/halow/alta-pi/GOAL-halow-uplink.md` |
| HS | **off-branch**: `/home/kp/thordrive/lawnberry-pi/hardware/halow/alta-pi/GOAL-halow-stable-mow-link.md` (untracked in the sibling worktree; not in this branch) |
| CR | `hardware/mounts/carrier_77603/README.md` |
| CH / CL / CT / CLG | `config/hardware.yaml` / `limits.yaml` / `tractor.yaml` / `logging.yaml` |
| SH / AR | `spec/hardware.yaml` / `spec/agent_rules.md` |
| CM | `CLAUDE.md` (this worktree's copy) |

---

## A. Requirements register

### A1. Drive / steering levers (DRV)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits (with qualifier) | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| DRV-01 | Left and right drive levers as positional setpoints, −1 (full reverse) .. 0 (neutral) .. +1 (full forward), PCA9685 ch 0 and ch 2 | Tractor view `/tractor`: manual actuation of left lever and right lever "with live state" via `/api/v2/tractor/*`; REST state and per-actuator setpoints | Two sliders with a neutral detent and a live readback | PCA9685 0x41, bus 1, 50 Hz; pulse 1000/1500/2000 µs are "illustrative", "NOT calibrated" | decided (config); `enabled: false`, not commissioned | OD:10; TP:23-27,160-164; CT:11,13-19,23,27; PI:45 | C-01, C-15 |
| DRV-02 | Per-channel bench calibration of `us_min/us_center/us_max` | not stated (constitution requires a diagnostic CLI for "motor calibration") | Calibration fields per actuator | none stated | decided (procedure); not done | TP:43-44; CT:7-8; CON:105 | — |
| DRV-03 | Reverse is defined as both levers negative; one lever negative is a pivot turn, not reverse | not stated | Show "reverse" and "pivot" state | — | decided | TP:31-36; CT:44-46; SH:113-117 | — |
| DRV-04 | Pi 5 is the only source of non-neutral steering; the Alta may write neutral only | not stated | Show which controller holds steering authority | — | proposed (functional model, "nothing verified") | EM:23-24,48-51; FD:25 | C-15 |
| DRV-05 | Parking brake (levers outboard to PARK) is a manual action; the fore/aft linkage cannot reach it | not stated | No park-brake control in the UI; a notice that E-stop gives hydrostatic braking only | — | decided (confirmed from the manual) | TP:81-97 | C-01 |
| DRV-06 | Lever self-centring on servo power loss is unverified; it gates the failsafe design | not stated | — | — | open ("highest-priority bench check") | TP:121-128; EM:179,197 | D-07 |
| DRV-07 | Two 150 kg-class steering servos, each from its own owned converter; servo current never through PCA9685 V+ or the mux | not stated | — | owner-reported 10–12.6 V, "8 A or higher" stall (not bench-verified) | decided (owned); ratings unverified | ID:18-19,33-34; PI:78; OH:8,11 | C-14 |
| DRV-08 | AI action output (single steering axis) must be mixed into twin-lever commands in `to_tractor_command()` | not stated | — | — | open (ownership unassigned) | TP:149-156; CON:50-53; RM:48 | — |
| DRV-09 | Maximum rated slope applies to autonomous operation | not stated | Slope/tilt readout and a configurable limit | 15° — figure from the 50-inch manual 3465-589 | decided (manual figure for the other model) | TP:94-96,135 | C-01, C-13 |
| DRV-10 | Joystick drive on Manual Control, `POST /api/v2/control/drive` | `/control` view: joystick drive (session-gated) | — | — | documented; the doc does not say which platform (I read it as the differential platform) | OD:9,22; HI:132 | L-01 |

### A2. Throttle (THR)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| THR-01 | Throttle setpoint 0 (idle) .. 1 (full RPM), PCA9685 ch 1 on the Pi | Tractor view: throttle with live state | Slider with readback | 1100–1900 µs "illustrative" | decided (config) | TP:26; CT:25; OD:10; PI:15 | C-06 |
| THR-02 | MG995 throttle servo driven from the Alta's own PCA9685 (CH1); Pi CH1 "unused in this model" | not stated | Show which host owns the throttle | — | proposed | EM:29-33; ID:8; FD:22 | C-06 |
| THR-03 | Throttle to idle on E-stop and on a latched peer fault (only if the surviving host controls it) | not stated | — | idle command issued within 100 ms; settled within 500 ms (see SAF-03) | decided (E-stop) / proposed (peer fault) | TP:67-68; FD:123,151-152 | — |
| THR-04 | Independent return-to-idle and fail-safe throttle; no single broken printed link may hold the throttle open | not stated | — | — | proposed (mechanical, unvalidated) | TC:55,73; TA:32 | — |
| THR-05 | MG995 needs a regulated supply | not stated | — | "around 5–6 V" | open (supply undecided) | ID:35 | D-10 |
| THR-06 | Choke is manual; cold start is a human action in every phase | not stated | No choke control in the UI | — | decided | TP:118-120; EM:147-148 | — |

### A3. Blade / PTO (PTO)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| PTO-01 | Blade PTO engage/disengage through a latching GPIO relay | Tractor view: blade PTO; REST "blade"; GUI "BLADE ON/OFF" | — | GPIO 26, active high | decided (config) | CT:32-36; TP:29,160-161; OD:10; ID:44 | C-04 |
| PTO-02 | PTO engages only with the engine running and not in reverse; entering reverse auto-disengages the blade | not stated | Show why engagement was refused | — | decided | TP:59-66; CT:43-46 | — |
| PTO-03 | Operator-attestation gate before blade/PTO engagement | "a deliberate, logged operator action affirming the seat/area is clear" | A confirmation dialog whose acceptance is logged | — | decided (constitution) | CON:82,145 | D-05 |
| PTO-04 | Two series, normally-open, energize-to-allow permission contacts (K_PI, K_ALTA) in the OEM-authorized clutch feed. Permission only: it cannot engage the PTO when the OEM rocker is OFF | ID:44 says a series relay "cannot by itself independently command ON/OFF" | BLADE ON would have to read "permit", and the OEM rocker state would need showing | — | conditional (functional concept, no pin assignment) | EM:74-93; PF:23-44; ID:28,44; BP:59 | C-04, D-03 |
| PTO-05 | Each host has its own `request_pto_off()` on its own output; no peer acknowledgement needed | not stated | — | — | proposed | FD:39; PF:68-69; EM:91-93 | — |
| PTO-06 | No automatic PTO re-engagement after a restart, reboot or peer recovery | not stated | Re-arm control (see DCF-05) | — | proposed | FD:43; PF:52,71 | — |
| PTO-07 | PTO OFF is a clutch release, not a stopped blade; coast-down must be measured | Status must separate "output command acknowledgment vs. observed physical feedback" | — | not measured | proposed / to measure | FD:43,124,167; EM:201; PS:26 | — |
| PTO-08 | PTO controller states OFF, ARMING, PERMITTED, FAULT, E-STOP | not stated | State badge | — | proposed (handoff prompt) | HO:46 | C-16 |
| PTO-09 | Loss of SBC power or watchdog failure must remove blade authorization | not stated | — | — | proposed | HO:44; PS:37 | — |
| PTO-10 | IMU tilt triggers blade cutoff | not stated | Tilt alarm and cutoff event | within 200 ms; threshold 30° | decided; not wired to `tractor_service.py` | CON:89,93,146; CL:5-6 | C-13, C-28 |
| PTO-11 | Legacy blade control `POST /api/v2/control/blade` (IBT-4 H-bridge) | `/control` view: blade; "expect safety lockout by default" | — | GPIO 24/25 | legacy | OD:9,22; HI:12-16,131; CH:33 | L-02 |

### A4. Engine start / kill (ENG)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| ENG-01 | Starter: momentary GPIO relay, timed crank pulse | Tractor view: starter; REST "starter" | — | GPIO 5, `pulse_ms: 800` | decided (config) | CT:30-31; TP:28,160-161; OD:10 | C-05 |
| ENG-02 | Software start interlock: authorized + both levers neutral + blade off | not stated | Show the unmet condition | — | decided | TP:56-58; CT:41-42 | C-05 |
| ENG-03 | The OEM interlock needs the levers in PARK, which the linkage cannot do: no autonomous start. Sequence: a human starts the engine in PARK, centres the levers, then hands over | not stated | A hand-over step in the UI | — | decided (confirmed physical constraint) | TP:98-106; ID:43; FU:12; EM:115-116 | C-05, C-21 |
| ENG-04 | Virtual ignition OFF/RUN toggle; RUN persists until switched OFF or safety revokes it; OFF requests engine shutdown | "GUI contains virtual ignition OFF/RUN toggle" | — | — | proposed ("requirements, not verified wiring") | ID:39-40; SI:80 | D-02 |
| ENG-05 | Press-and-hold START: stops on release, pointer cancel, navigation away, loss of client heartbeat or communication, a fault stop, or engine-running detection. No latched start | "GUI has momentary press-and-hold START" | — | — | proposed | ID:41; SI:80,84 | C-05 |
| ENG-06 | Crank and retry timing; the UI shows the lockout actually enforced | "display actual enforced timer" | — | manufacturer: max 5 s crank, 15 s rest after a failed start. Owner asked for a 5 s retry; the docs enforce 15 s | proposed; owner preference recorded, not approved | ID:42; SI:59,81-83; FU:12 | D-06 |
| ENG-07 | No starter re-engagement with the engine running; restart lockout; maximum retry count; "explicit operator arming per start sequence" | explicit arming per start sequence | Engine-running indicator | needs an engine-running signal; no document names the sensor | proposed | SI:58,60 | D-08 |
| ENG-08 | Engine stop: two parallel NC, energize-to-run kill contacts (K_KILL_PI, K_KILL_ALTA), ground-to-kill | not stated | Engine-stop control and state | — | conditional; contact form and engine interface BLOCKED | EM:95-116,125-126,139 | D-01 |
| ENG-09 | Engine RUN becomes a 2-of-2 permission; an Alta reboot stops the engine | not stated | Explain an engine stop caused by the Alta | — | proposed ("consequence to accept explicitly") | EM:107-109 | — |
| ENG-10 | On E-stop the engine keeps running ("configurable") | not stated | A setting for the configurable behaviour | — | decided (TP) | TP:67-69 | C-03 |
| ENG-11 | Seat / operator-presence circuit: satisfy or bypass is undecided; must be paired with the attestation gate | not stated | — | OEM: engine off within 1 s when the operator rises with levers out of PARK. Owner reports the seat input "always reads occupied" | open | TP:107-117; ID:48-49; FU:10 | D-04, C-21 |

### A5. Dual-controller failover and heartbeat (DCF)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| DCF-01 | Pi 5 primary; Libre Alta hot standby and shutdown backup. The Alta never takes over mowing | not stated | Show both controllers and their roles | — | decided (owner-selected); "not implemented or physically verified" | PB:3-4,9-17; EM:18-24 | C-10, C-15 |
| DCF-02 | Bidirectional peer heartbeat with loss detection | not stated | Heartbeat age per direction | every 200 ms (5 Hz); 3 missed (~600 ms) is a "candidate", "not a measured safety stopping time" | decided (owner-selected), unvalidated | PB:24; FD:98-100; ID:14,55; ETH:35-37 | — |
| DCF-03 | Heartbeat content: protocol version, sender, boot/session id, rising sequence, state/authorization, fault flags; authenticated; stale, repeated or out-of-order packets rejected; freshness by local monotonic receive time | not stated | — | ~24 bytes; 120 B/s = 960 bit/s per direction before headers | proposed | FD:98-99; ETH:35-36; ID:14 | — |
| DCF-04 | Per-host state machine | not stated | State badge per host | `BOOT_DISARMED → PEER_VALIDATED → RUN_AUTHORIZED → FAULT_LATCHED` | proposed | FD:105-112 | C-16 |
| DCF-05 | A fault stays latched across peer reconnect or reboot until "a deliberate human re-arm following inspections and functional checks" | "deliberate local re-arm" | Re-arm control with confirmation, available on each host | — | proposed | FD:110,125,154; PB:38 | — |
| DCF-06 | On peer failure the survivor revokes run/start/PTO/movement permission, requests PTO OFF and ENGINE OFF on its own outputs, and requests neutral and idle only where it has control. No waiting for the peer, Thor or the web UI | "reports the fault" | Fault banner with cause | — | proposed | FD:119-125; PB:14-15; ID:52-53 | C-03 |
| DCF-07 | Link partition with both hosts alive: both enter FAULT_LATCHED; no competing masters | not stated | — | — | proposed | FD:112; PB:16 | — |
| DCF-08 | `status_api`: UI status, fault reason, last peer time, command acknowledgment versus observed physical feedback | this list is the stated UI content | — | — | proposed (module list) | FD:167 | — |
| DCF-09 | Capability reporting: `NEUTRAL_NOT_COMMANDABLE`, `STEERING_POWER_CUT_NO_NEUTRAL_CONTROL` | "report ... not success" | Show these as fault qualifiers | — | proposed | FD:56,123,150,165 | — |
| DCF-10 | Peer transport is selected explicitly: Mode A HaLow or Mode B direct Ethernet. No silent fallback | "illustrative setting" `intercontroller_transport = halow \| ethernet` with separate addresses/interfaces | A settings field plus an "active transport" readout | Mode B example addresses 10.73.56.1/30 and .2/30 | proposed (both modes); none selected | ETH:9-14,30,39,46,48; FD:92; ID:13 | D-09, C-11 |
| DCF-11 | Dashboard telemetry is separate from peer health; losing the web UI or Thor must not block a local shutdown | not stated | — | dashboard updates "approximately 1 Hz" | proposed | FD:101; ETH:38; PB:25 | C-07 |
| DCF-12 | No additional external watchdog module and no added physical E-stop switch | not stated | — | — | decided (owner-selected, recorded as a risk acceptance) | ID:56; PB:32; BA:40-41; BP:53 | C-02 |
| DCF-13 | Not covered: both hosts failed, shared power loss, stuck relay or PWM, jammed linkage, a wedged-but-alive host (T8). "Do not report this case as handled, negligible, or validated" | a reporting rule, not a UI spec | The UI must not show these as protected | — | decided (scope limit) | PB:17; EM:68-72,186; FD:13 | — |
| DCF-14 | Offline simulation and tests for each single-host failure, freeze, restart, stale packets, one-way loss | not stated | — | — | proposed; EM names `hardware/control/dual_controller_sim.py` as its executable counterpart | FD:169; PB:41; EM:11-12; BP:62 | — |

### A6. Servo multiplexer (MUX)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| MUX-01 | Pololu #2806: Pi PWM on M1/M2, Alta PWM on S1/S2, OUT1/OUT2 to the steering servo signal lines; only the Alta writes SEL | not stated | Show the selected steering source | SEL at 50 Hz: 1000 µs = Pi, 2000 µs = Alta; threshold 1696 µs ±64 µs; invalid after ≈130 ms | conditional (owned; "bench validation pending") | EM:28-47,142,149-152; FD:68-82 | — |
| MUX-02 | FAILMODE jumper OFF is mandatory; the mux has no safe-start; mux supply loss gives no signal, not neutral | not stated | — | — | conditional | EM:52-53,66-67; FD:82,88 | — |
| MUX-03 | Failure truth table T1–T9 | not stated | — | — | proposed (modelled; physical outcome "unknown" in every row) | EM:55-72 | — |

### A7. Relays (RLY)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| RLY-01 | Steering-servo power enable relay (one HiLetGo); cutting power does not command neutral | not stated | Servo-power state and control | — | conditional (owner allocation; host ownership unresolved) | EM:122,140; FD:45-56; PF:58 | C-17 |
| RLY-02 | Contacts required: Pi PTO, Alta PTO, Pi engine stop, Alta engine stop, starter. Only two HiLetGo modules are confirmed | not stated | Relay state per function | — | conditional / blocked (inventory) | EM:118-131; PF:54-64 | C-17, D-01, D-03 |
| RLY-03 | Relays default to OFF at boot, on power loss and on a floating GPIO; relay polarity verified | not stated | — | — | open (to verify) | PI:20,68; PB:40 | — |
| RLY-04 | Relay modules need a regulated 5 V supply; source undecided | not stated | — | 5 V | open | ID:36 | D-10 |
| RLY-05 | Two SBC GPIO outputs are never tied together | not stated | — | — | decided (design rule) | ID:54; PB:29; EM:44 | — |

### A8. HaLow radio link (HLW)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| HLW-01 | HaLow is the mower's off-mower link (base station, Thor, web UI) | "Add observability for ... network" | Link state, signal, bitrate tile | measured Pi→Thor 4.79 Mbit/s, Thor→Pi 4.61 Mbit/s, RTT avg 18 ms (one location) | measured; "not yet across the yard" | TM:17,30-43; RM:58 | C-09 |
| HLW-02 | Raw imagery never crosses HaLow; a 500 kbit/s monitoring stream plus 10 Hz control fits | not stated | — | 1,200 B × 10 Hz = 12 kB/s per direction, "about 2% of measured capacity" | decided (budget) | TP:171; TM:39-42,60 | — |
| HLW-03 | Alta uplink acceptance: usable association, IRQ rate in tens per second, each direction at the model rate, reproducible across a cold power cycle | not stated | — | floor 4.5 Mbit/s per direction; spread ≤ 10 % over ≥ 5 transfers; 0 SPI failures in the first 60 s of boot | open (goal; storm criteria "both still fail") | HG:16-28,44,51-52; HR:2327-2338 | — |
| HLW-04 | Never reload the Morse driver, never reset through `/dev/watchdog`; the only sanctioned reset is a physical power cycle; the Alta has no remote reset path. **Exception (R31, 2026-12-22):** the Alta's own hardware watchdog resets it after 60 s without a sign of life | not stated | Any remote "restart radio" control would break this rule | — | decided (operating rule) | HR:2550-2552,2553,2584-2586; HG:203-214 | — |
| HLW-05 | "Do not stop or restart the backend without physical access": stopping `lawnberry-backend` also stops `lawnberry-camera`, and the Pi then dropped off HaLow until power-cycled | not stated | Guard any backend-restart control | — | measured (2026-10-06 incident) | TM:76 | — |
| HLW-06 | Reconnect after an AP restart | not stated | Reconnect counter | re-associated "within 10 s", kept its DHCP lease | measured (2026-10-27) | HR:2503-2516 | — |
| HLW-07 | Link watchdog `halow-link-watch` reboots a host after 10 min of link loss; it must not run on the Alta. `halow-lan-routes.timer` restores routes every 15 s | not stated | Watchdog state | 10 min; 15 s | decided (rule) | HR:2592-2603; HG:247-250; TM:66 | — |
| HLW-08 | AP transmit power cap | not stated | — | `tx_max_power_mbm=2000` (20 dBm) after the 28 dBm outage. Off-branch: EIRP ≤ 36 dBm, ≤ 24 dBm with 12 dBi antennas | measured / off-branch goal | TM:47-49; HS:78 | — |
| HLW-09 | Stable link through a full mow job | not stated | — | ≥ 500 kbit/s UDP, 10 Hz ping at 0 % loss, RTT < 500 ms, up to ~400 m, 8 MHz channel | open (off-branch goal; Track A "not started") | HS:10,85 | — |
| HLW-10 | Radio hardware and topology are unconfirmed (Seeed WM6108 Mini PCIe is SPI-only; two-radio and base topology) | not stated | — | — | open | FU:22-24; BA:29 | C-09 |

### A9. Pi ↔ Thor link (TLK) — not in the requested subsystem list; kept separate

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| TLK-01 | Protocol v1: one compact JSON UDP datagram per message. Uplink carries position, RTK fix, distilled detections, health. Downlink carries waypoint windows or `pause` | not stated | Thor link state | ≤ 1,200 B per datagram; uplink 10 Hz; ≤ 16 waypoints per datagram | decided; "protocol verified in software; link measured" | TP:168-173; TM:92 | — |
| TLK-02 | Safe hold: blade off, then both levers neutral, without revoking authorization; resumes only on a fresh plan | not stated | "Safe hold" indicator and plan age | entered when no valid downlink arrives within 0.5 s, or on `pause` | decided; not wired into `main.py` | TP:175-179,189-191; RM:58 ("Thor plan age") | — |
| TLK-03 | Thor may suggest waypoints; it never energizes actuators, clears E-stop or overrides Pi interlocks | not stated | — | — | decided | RM:19; TT:19-20 | C-19 |
| TLK-04 | Owner target: Thor is the primary navigation and decision computer | not stated | — | — | open (owner target versus implemented behaviour) | RM:76; GR:48 | C-19 |

### A10. RTK GNSS and NTRIP (GNS)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| GNS-01 | Rover receiver: Quectel LC29H-DA on UART | not stated | — | `/dev/ttyAMA0`, 115200 baud; product page says 1 Hz RTK | decided (config, deployed Pi) | CH:8-11; TM:14,27-28; HOV:545-551; RB:7 | C-08 |
| GNS-02 | NTRIP corrections forwarded by the Pi | Configured in `.env` and `config/hardware.yaml`, not in the UI: `NTRIP_HOST`, `NTRIP_PORT`, `NTRIP_MOUNTPOINT`, `NTRIP_USERNAME`, `NTRIP_PASSWORD`, `NTRIP_SERIAL_DEVICE`, `NTRIP_SERIAL_BAUD`, `NTRIP_GGA_LAT/LON/ALT`, `NTRIP_GGA_INTERVAL`, `gps_ntrip_enabled` | Settings fields for the same values | GGA interval default 10 s | decided (guide written for the ZED-F9P) | NT:362-377,398; CH:54; HI:83-87 | C-08 |
| GNS-03 | RTK status on the dashboard | GPS widget shows "RTK FIXED" or "RTK FLOAT", satellite count, HDOP; map position updates smoothly; green "RTK FIXED" indicator | — | satellites ≥ 12; HDOP < 2.0; `accuracy_horizontal` < 0.05 m; update every 0.1–1 s; < 5 cm drift when stationary | decided (verification checklist) | NT:522-528,1094-1097 | — |
| GNS-04 | RTK Diagnostics view | `/rtk`: NTRIP throughput and GPS fix quality | — | — | decided | OD:15 | — |
| GNS-05 | Base station receiver and host | not stated | Base-station health and correction age | — | conditional ("comparison only"); LC29H-BS is the "preferred first check"; ZED-F9P "NOT selected" | RB:3-7,20-22; PI:82; TT:9 | C-09, D-11 |
| GNS-06 | GPS loss or degradation: revert to MANUAL with restricted operation; the Thor strategist pauses unless the fix is `rtk_fixed`; RTK is never used alone for personnel safety | not stated | Fix-loss alarm and the mode change it caused | — | decided | CON:99,149; TP:182; RB:29 | — |
| GNS-07 | Correction age, fix transitions, base outage to be tested and observed | "Add observability for ... GPS quality" | Correction age readout | — | proposed | RM:34,58 | — |

### A11. IMU (IMU)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| IMU-01 | BNO085 on UART4 (`/dev/ttyAMA4`, GPIO 12/13) | not stated | — | 3,000,000 baud | decided in spec; on the deployed Pi there is no IMU and `BNO085Driver` "is a stub that returns constant 0/0/0" | SH:29; HI:59-62; CH:12-13; TM:76 | C-28 |
| IMU-02 | IMU metrics on the Telemetry view | `/telemetry`: live IMU metrics | — | — | decided | OD:14; HOV:451 | — |
| IMU-03 | Tilt safety (see PTO-10, SAF-05) | not stated | — | 30° threshold, 200 ms | decided; not wired to the tractor | CL:5-6; CON:89 | C-13 |

### A12. Cameras and AI perception (CAM)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| CAM-01 | `camera-stream.service` is the only owner of the camera; other services use IPC | not stated | — | — | decided (constitution) | CON:72; AR:8-9 | — |
| CAM-02 | Primary Pi Camera 2 (CSI) and ELP USB stereo camera | not stated in OD (HOV: "live monitoring via web interface") | Camera feed panel | 1920×1080 @ 30; stereo 2560×960 @ 30 | decided (config) | CH:36-50; HOV:327 | — |
| CAM-03 | AI & Model Control view | `/ai`: enable/disable autonomous AI, deploy a `.hef` model, live inference metrics, dataset export. Endpoints `GET /api/v2/ai/status\|metrics\|health\|datasets`, `POST /api/v2/ai/{enable,disable,model,metrics/reset}`, `POST /api/v2/ai/datasets/{id}/export` | — | — | decided | OD:13,25-27 | — |
| CAM-04 | Accelerator is Hailo-8L; HEFs compiled for `hailo8l`; detector YOLO26s (YOLO26m if recall needs it) | not stated | Show accelerator and model identity | measured 41.7 FPS (YOLO26s), 20.6 FPS (YOLO26m); HOV target inference < 50 ms | decided (toolchain decision) | TM:21-26,209-216; HOV:514 | C-23 |
| CAM-05 | Acceleration order Coral USB (isolated venv) → Hailo → CPU; `pycoral`/`edgetpu` banned from the main environment | not stated | — | — | decided (constitution) | CON:66; AR:4 | C-23 |
| CAM-06 | Three-tier perception: Alta NPU + Pi Hailo + Thor; one navigation arbiter; Thor advisory | not stated | — | — | proposed ("DESIGN PROPOSAL, not tested") | TT:3,15-20 | D-12 |
| CAM-07 | Teleop capture logging with an integrity gate | not stated (router `backend/src/api/routers/capture.py` is named) | Capture start/stop control | — | built, unit-tested; "Pi session blocked" | TM:76-77 | — |
| CAM-08 | Stereo VR / pan-tilt manual driving with a dead-man input | not stated | — | — | proposed (P5, optional); FM: pan-tilt "Not in Baseline" | RM:51-54; FM:112 | — |

### A13. Obstacle sensors (OBS) — not in the requested subsystem list; kept separate

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| OBS-01 | Two VL53L0X ToF sensors | "the ToF tiles should update with live distances" | — | 0x29 / 0x30; obstacle distance 0.2 m | decided (config) | CH:15-27; CL:13; HI:46 | — |
| OBS-02 | Ultrasonic obstacle stop | not stated | Enabled/disabled state | e-stop below 30 cm; `ultrasonic_enabled: false` | disabled in config; owner target is four JSN-SR04T (open) | CL:15-17; GR:44; PI:74-76; FU:34-35 | C-20, D-13 |
| OBS-03 | Optional 2D LiDAR | not stated | — | — | open (model unspecified); FM: "Not in Baseline" | GR:21; FM:286 | — |
| OBS-04 | Sensor health alarms, timestamps and fused obstacle model | "Add observability for ... sensor health" | — | — | proposed | RM:35-37,58; GR:51 | — |

### A14. Mapping and zones (MAP)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| MAP-01 | Maps view: polygon editor for boundary, exclusion and mowing zones; home marker | `/maps` as described; `GET/PUT /api/v2/map/configuration`; Maps is "the editor of record" | — | — | decided ("sun" marker is a solar remnant) | OD:11,28-29 | C-27 |
| MAP-02 | Geofence: zero tolerance; a violation triggers an immediate stop and operator notification | "operator notification" | — | `geofence_buffer_meters: 0.5` | decided (constitution) | CON:99,148; CL:11 | — |
| MAP-03 | Map providers: Leaflet/OSM primary, Google optional with an API key; GeoJSON, Shapely validation, overlap detection | "Maps: Provider selection, API keys, caching options" in settings | — | — | decided (documented in a legacy-era doc) | HOV:464-477,487 | — |

### A15. Missions and coverage planning (MIS)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| MIS-01 | Mission Planner view | `/mission-planner`: map-based waypoint mission planning | — | — | decided | OD:18 | — |
| MIS-02 | Navigation modes MANUAL, AUTONOMOUS, EMERGENCY_STOP, CALIBRATION, IDLE | `/control/mode` (operator-auth) | Mode indicator | — | decided | CON:99; OD:23-24 | — |
| MIS-03 | Pause, resume, return-to-base | `/control` system controls via `POST /api/v2/navigation/{pause,resume,return}` | — | — | decided | OD:9,23 | — |
| MIS-04 | Parallel-line coverage patterns with configurable overlap | not stated | Overlap field | — | decided (constitution) | CON:99 | — |
| MIS-05 | Operator-attestation gate before the start of any autonomous motion | deliberate, logged operator action | Confirmation dialog | — | decided (constitution) | CON:82,145 | — |
| MIS-06 | Thor coverage strategist: keep-out circles from detections, replans the remainder, saves and loads coverage state for resume | not stated | Coverage progress and resume | sim: > 97 % coverage on a 60 × 40 m yard | "verified (software)" | TP:181-187; TM:91 | — |
| MIS-07 | Return-to-home and return-to-charging-station are mandatory | not stated | — | — | decided (constitution); "charging station" has no counterpart in the gas-mower docs | CON:102 | C-27 |
| MIS-08 | Dashboard KPIs include coverage progress | named in the constitution | — | — | decided | CON:105 | — |

### A16. Scheduling (SCH)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| SCH-01 | Calendar-based schedules within user-defined operating windows | `/planning`: jobs, schedules, and a Zones tab | — | — | decided | CON:102; OD:12 | C-21 |
| SCH-02 | Job state machine IDLE → SCHEDULED → RUNNING → PAUSED → COMPLETED → FAILED, with audit logging | not stated | Job state and history | — | decided | CON:102 | — |
| SCH-03 | A job must verify all safety systems first; any safety fault aborts it and "requires operator intervention" | operator intervention | — | — | decided | CON:102 | — |

### A17. Weather (WX)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| WX-01 | Jobs must not start in rain, high wind or low battery; weather-aware postponement | not stated | Postponement reason | no thresholds stated for rain or wind | decided (constitution) | CON:102 | — |
| WX-02 | BME280 environmental sensor (0x76); dashboard shows "environmental conditions" | named in the constitution | — | `high_temperature_celsius: 80.0` | decided in spec; `env_sensor` is commented out in `config/hardware.yaml` | SH:25; CON:105; CL:12; CH:57 | — |

### A18. Safety and E-stop (SAF)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| SAF-01 | Default OFF at startup; motion needs explicit operator authorization | REST authorize / revoke | Authorize control and state | — | decided | CON:80; TP:160-161 | — |
| SAF-02 | Emergency stop: blade/PTO off, both levers neutral, throttle idle; authorization revoked; commands blocked until cleared | `/control`: emergency stop; REST emergency-stop / clear | Clear control with confirmation | — | decided | TP:67-73,160-161; OD:9,22 | C-03 |
| SAF-03 | Tiered E-stop latency | not stated | Measured latency in diagnostics | relay de-energized < 100 ms; safe value issued < 100 ms; physically settled < 500 ms (measured, not inferred) | decided (constitution) | CON:84-87,141-143; CL:4 | — |
| SAF-04 | Bus-fault failsafe for a hold-last-value transport (PCA9685), verified by fault injection | not stated | — | — | decided ("NON-NEGOTIABLE"); "no hardware/software design yet" | CON:41-43,91,144; TP:46-52 | C-02 |
| SAF-05 | Software watchdog heartbeat on all motor control, automatic E-stop on timeout | not stated | Watchdog state | `watchdog_timeout_ms: 1000` | decided; open gap on the tractor since 3.0.0 | CON:39-40,89,150; CL:10 | C-02 |
| SAF-06 | Safety violations are logged with timestamps and "require operator acknowledgement for recovery"; "safety system status" is a required dashboard KPI | operator acknowledgement; dashboard shows safety system status (CON:105) | Acknowledge control | — | decided | CON:80 | — |
| SAF-07 | OEM interlocks (seat, PARK, PTO) are never bypassed | not stated | — | — | decided | ID:43,56; PB:32; FU:12 | D-04 |
| SAF-08 | Hardwired E-stop and independent watchdog that work when Pi, Thor, HaLow, I2C or servo software fails | not stated | — | — | proposed (10-24 plan); rejected by the owner on 10-30 | PI:48; RM:17,24; BA:41 | C-02 |
| SAF-09 | Release gates: no live motion while H-01..H-08 are open; no autonomous mowing; no remote VR driving | not stated | — | — | decided (gap register) | GR:33-36 | — |
| SAF-10 | Fault injection for reliability testing and operator training | not stated | — | — | decided (constitution) | CON:105 | — |
| SAF-11 | Dead-man and authenticated sessions before any live VR or manual remote operation | not stated | — | — | proposed ("security review needed") | GR:20; RM:53-54 | C-18 |

### A19. Power and battery (PWR)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| PWR-01 | INA3221 power monitor: channel 3 = battery, channels 1 and 2 unused | `/telemetry`: live power metrics; constitution KPI "battery state" | Voltage and current tile | 0x40; 50 A / 75 mV shunt = 0.0015 Ω | decided (constitution 5.0.0); code still labels the battery "channel 1" | CON:28-35,75,105; CH:28-31; SH:54-71; OD:14 | D-14 |
| PWR-02 | Battery thresholds; no job start on low battery | not stated | Threshold settings | low 10.0 V, critical 9.5 V | decided (config) | CL:7-8; CON:102 | C-29 |
| PWR-03 | Tractor supply: 12 V starting battery; one battery-to-USB-C converter per controller; one converter per steering servo | "Add observability for ... power" | Rail health per converter | 12 V nominal; Pi needs about 5.1 V / 5 A | decided (owned); ratings unverified | ID:31-33,20; OH:11,13; RM:58 | C-14, C-29 |
| PWR-04 | Motor current limit | not stated | — | `motor_current_max_amps: 5.0`; no document says which platform or motor it applies to | decided (config) | CL:9 | — |

### A20. Settings (SET)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| SET-01 | Settings view | `/settings`: hardware / network / telemetry profile, branding | — | — | decided | OD:16 | — |
| SET-02 | Settings categories: Hardware (SIM mode, RoboHAT serial port), Network, Telemetry, Control (lockout timeouts, blade safety), Maps, Camera, AI, System (log levels, update preferences, branding); profiles with dual persistence, version-conflict detection, audit logging | as listed | — | — | decided (legacy-era doc; includes a RoboHAT field) | HOV:479-496 | L-01 |
| SET-03 | `config/tractor.yaml` `enabled: true` is valid only with a complete `tractor:` spec section and zero pin/address conflicts | not stated | Platform-mode indicator; no UI toggle is described | — | decided (constitution) | CON:77; SH:103-108,131-134; CT:10-11 | — |
| SET-04 | Board-specific hardware abstraction; no implicit Pi GPIO numbering on the Alta or Orange Pi | not stated | — | — | proposed | TT:25; HO:50 | C-10 |
| SET-05 | UI style: retro 1980s cyberpunk, Orbitron, neon palette | constitution | — | #00ffff, #ff00ff, #ffff00 | decided | CON:109 | — |

### A21. Diagnostics and logs (DIA)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| DIA-01 | Real-time telemetry over WebSocket | Dashboard `/`: "live telemetry tiles + map, WebSocket-driven" | — | "5Hz minimum" (CON:105,109); "≤1s (1Hz minimum, 5Hz target)" (CON:147); "default 1Hz" (HOV:460) | decided, with conflicting numbers | CON:105,109,147; OD:8; HOV:458-462; FM:533 | C-07 |
| DIA-02 | Telemetry view with diagnostic export | `/telemetry`: live RTK / IMU / power / hardware-stream metrics + diagnostic export | — | export JSON/CSV; SQLite persistence | decided | OD:14; HOV:461-462 | — |
| DIA-03 | Structured JSON logging, rotating files, microsecond timestamps for safety events, motor commands, navigation decisions and operator interactions | not stated | Log viewer | 10 MB files, 5 backups, 7-day retention, event history 500 | decided | CON:105; CLG:1-16 | — |
| DIA-04 | Diagnostic CLI tools for live sensor testing, motor calibration and fault analysis "without UI dependency" | CLI, not UI | — | — | decided | CON:105; CM:54 | — |
| DIA-05 | Log bundles for incident analysis; `/metrics` Prometheus endpoint "recommended" | not stated | Bundle download | metrics interval 10 s, retention 60 min | decided / recommended | CON:105; CLG:8-11 | — |
| DIA-06 | Observability for E-stop, GPS quality, sensor health, power, network, Thor plan age, actuation faults, operator authentication | the list is the stated content | — | — | proposed (P6) | RM:58 | — |
| DIA-07 | Docs Hub | `/docs`: in-app documentation browser | — | — | decided | OD:17 | — |

### A22. Remote access / TLS (REM)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| REM-01 | Dashboard routes are auth-gated except `/login`; manual control is session-gated; system controls need operator auth | as stated | Login view | — | decided in OD; GR records `OPERATOR_AUTH_REQUIRED=0` as the selected default | OD:4,22-24; GR:20 | C-18, D-15 |
| REM-02 | ACME/TLS service, certificate timers, remote-access daemon | not stated in the read docs | Certificate status | — | named only in CLAUDE.md | CM:48,54,60 | — |
| REM-03 | Reaching the mower: backend port 8081; dashboard on port 3001; AP forwards `:1337` → Pi web UI and `:2222` → Pi ssh | not stated | — | — | measured (deployment facts) | TM:14,61-65; NT:518 | — |

### A23. OTA / deployment (DEP)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| DEP-01 | All services run as managed systemd units (`lawnberry-backend`, `-frontend`, `-camera`, `-sensors`, `-database`, ACME/cert/backup timers) | not stated | Service status | — | decided | CON:113; CM:60 | — |
| DEP-02 | Platform: Raspberry Pi OS Bookworm 64-bit, Python 3.11, Pi 5 or Pi 4B only | not stated | — | — | decided (constitution); the deployed Pi runs Ubuntu 24.04.4 and Python 3.12.3 | CON:63; TM:14 | C-10 |
| DEP-03 | OTA / software update | Only "update preferences" under System settings and "software and firmware update access" as a maintenance point | — | — | no OTA requirement is stated in any read document | HOV:407,490 | — |
| DEP-04 | Computer-box carrier inventory: Alta + HaLow HAT, Pi 5 + AI HAT+ + LC29H GPS HAT + HaLow carrier, 2 relays, 4 converters, INA3221, 2 PCA9685, Pololu mux, 3 SMA jacks, relay harness | not stated | — | — | prototype ("nothing has been printed or fitted") | CR:3-4,34-45 | C-17 |
| DEP-05 | Agents never auto-merge or deploy to the mower | not stated | — | — | decided (roadmap rule) | RM:93 | — |

### A24. Simulation mode (SIM)

| ID | Feature or control | Operator: stated | Operator: inferred | Limits | Status | Source | Xref |
|---|---|---|---|---|---|---|---|
| SIM-01 | `SIM_MODE=1` gives complete test coverage without hardware; mock drivers replicate latency, failure modes and state transitions | not stated | A visible "SIMULATION" banner | — | decided (constitution) | CON:69; CM:42 | — |
| SIM-02 | SIM mode is a Hardware settings entry | "Hardware: SIM mode" | — | — | decided (legacy-era doc) | HOV:483 | — |
| SIM-03 | Dual-controller behaviour is simulated offline before any hardware | not stated | — | — | proposed | EM:11-12; FD:169 | — |

---

## B. Contradictions between documents

| ID | Subject | Side 1 | Side 2 |
|---|---|---|---|
| C-01 | Mower model | 50-inch TimeCutter, model 77502: TP:3,140; PI:2; CT:1; SH:96; CON:77 | 60-inch TimeCutter MAX Havoc MyRIDE, model 77603, "supersede legacy model 77502 assumptions": ID:4; EM:3; BP:31. The 15° slope, 292 kg and cutting width in TP:132-138 come from the 50-inch manual |
| C-02 | Independent failsafe | Bus-fault failsafe "NON-NEGOTIABLE" (CON:91), mandatory watchdog (CON:89), hardwired E-stop (PI:48; RM:17,24) | Owner: no additional external watchdog, no added physical E-stop (ID:56; PB:32; BA:40-41; BP:53) |
| C-03 | Engine on a stop | E-stop: "the engine keeps running (configurable)" (TP:67-69) | Peer fault: ENGINE OFF (PB:14-15; FD:122); an Alta reboot stops the engine (EM:107-109) |
| C-04 | What the blade control does | One latching relay on GPIO 26 engages and disengages (CT:32-36; TP:29); GUI "BLADE ON/OFF" (ID:44) | Two-contact permission that cannot engage with the OEM rocker OFF (EM:74-93; PF:36). Owner reports a momentary PTO toggle (GR:46; PI:80); EM:8 and PS call it a rocker; switch type still to verify (PS:48) |
| C-05 | Starter | Fixed 800 ms pulse (CT:31); start with levers neutral (CT:41; TP:56); FM:209 "✅ Functional on hardware" | Press-and-hold with no latch (ID:41); OEM needs PARK so autonomous start is impossible (TP:98-106); starter "not modelled" (EM:115-116,141) |
| C-06 | Throttle host | Pi PCA9685 ch 1 (CT:25; TP:26; PI:15) | Alta PCA9685 CH1, Pi CH1 unused (EM:29-33; ID:8; FD:22) |
| C-07 | Telemetry rate | "5Hz minimum" (CON:105,109) | "1Hz minimum, 5Hz target" (CON:147); "default 1Hz" (HOV:460); "1-10Hz" (FM:533); dashboard "approximately 1 Hz" (FD:101) |
| C-08 | Rover GNSS | ZED-F9P over USB (CON:75; SH:8-12; HI:65; NT:21; FM:42) | LC29H-DA on UART (CH:8-11; TM:14,27-28; HOV:545-551) |
| C-09 | Base station and HaLow AP hosts | Pi Zero 2 W hosts the HaLow endpoint and a ZED-F9P base (TT:9); AP is a Pi Zero 2 W (HR:2505) | Pi Zero RTK base + Orange Pi HaLow intermediary with LC29H-BS (PI:82; RM:77); AP radio on an Orange Pi 4 Pro (TM:47); ZED-F9P base on an Orange Pi or Pi 5 (RB:22). Subnets also differ: 192.168.50.x (TM:17), 192.168.1.146 for the Alta (HR:2511), 10.41.x.x off-branch (HS:24-25) |
| C-10 | Platform | Bookworm + Python 3.11 "exclusively", Pi 5 or 4B (CON:63; CM:7) | Deployed Pi: Ubuntu 24.04.4, Python 3.12.3 (TM:14); a Libre Alta is a second controller (PB:9) |
| C-11 | Ethernet | `ethernet: { bench_only: true }  # Not for mower runtime` (SH:93) | Mode B: all Pi–Alta traffic on direct Ethernet (ETH:12) |
| C-12 | Blade versus drive | "Safety interlocks MUST prevent blade operation when drive motors are active" (CON:80) | Blade runs while mowing forward; only reverse disengages it (TP:59-62) |
| C-13 | Tilt versus slope (my reading: these may be meant as different limits) | `tilt_threshold_degrees: 30.0` (CL:5) | "Maximum rated slope 15°" (TP:135) |
| C-14 | Steering servo voltage | ASMC-04B run at 24 V from a boost converter (HOV:256-259,273-274,285-294) | 12 V RDS51150SG, 24 V design superseded (TP:11-18); 150 kg-class at 10–12.6 V (ID:18,33; PI:78); recorded as H-05 and H-20 (GR:11,45) |
| C-15 | Actuation architecture | Five actuators on one Pi PCA9685 (CON:77; TP:19-29; SH:110-124) | Two PCA9685 boards, a servo mux, steering-power relay, PTO permission pair, engine-kill pair (EM:28-41,118-127; ID:9) |
| C-16 | State names | `DISARMED → PEER_HEALTHY → RUN_ALLOWED → STOP_REQUESTED / REARM_REQUIRED` (PB:38) | `BOOT_DISARMED → PEER_VALIDATED → RUN_AUTHORIZED → FAULT_LATCHED` (FD:105); PTO states OFF/ARMING/PERMITTED/FAULT/E-STOP (HO:46) |
| C-17 | Relay allocation | Both HiLetGo modules are "K-PI, K-ALTA" (CR:37) | One HiLetGo for steering power, one for the Pi PTO contact, the Alta PTO contact "not in verified inventory" (EM:120-129; PF:56-60) |
| C-18 | Authentication | Routes auth-gated, controls session- and operator-gated (OD:4,22-24) | `OPERATOR_AUTH_REQUIRED=0` as the selected default (GR:20, citing `PRODUCT.md`, which I did not read) |
| C-19 | Thor's role | Thor may only suggest; advisory (RM:19; TT:20) | "Thor is intended as the primary navigation/decision computer" (RM:76; GR:48) |
| C-20 | Ultrasonics | Three HC-SR04 on GPIO 4/27/11 and 17/10/9 (HOV:559-565); "Four HC-SR04" (PI:57); "Planned side sensors" (FM:83) | Disabled because the HaLow HAT owns GPIO 4/9/10/11 (CL:17); owner target is four JSN-SR04T (GR:44; FU:34) |
| C-21 | Unattended autonomy | Calendar-scheduled autonomous jobs (CON:102) | A human must start the engine in PARK (TP:98-106); the seat circuit is undecided (TP:107-117) |
| C-22 | Deleted document still cited | `docs/tractor-acceptance-criteria.md` cited at CON:43,87,91; SH:100; HOV:251,294,312; FM:202,219 | The file does not exist; TP:52 and ID:57 say it was "retired" |
| C-23 | AI accelerator | "Hailo-8 AI Hat", conflicts with RoboHAT (SH:36-39); optional (FM:125); "CPU-based OpenCV processing (current)" (FM:131-135) | Hailo-8L M.2 on PCIe, installed and benchmarked (TM:14,21-26) |
| C-27 | Solar remnants | See section C, L-07 | Constitution 5.0.0 removed solar (CON:158-186) |
| C-28 | IMU | BNO085 "✅ Implemented" on UART4 (FM:58; SH:29; HI:59-62); GPIO 12 doubles as ToF interrupt and UART4 TX (SH:143,145; GR:9) | No IMU on the deployed Pi; driver stub returns 0/0/0 (TM:76). The 200 ms tilt cutoff depends on it |
| C-29 | Battery | LiFePO4 12.8 V 30 Ah (SH:47-53; HOV:186-198); thresholds 10.0 / 9.5 V (CL:7-8) | Mower 12 V starting battery with charging and cranking transients (ID:31) |

Minor: Pi RAM is 16 GB in HOV:71, 8 GB in FM:20 and TM:14. Numbering gaps (C-24 to C-26) are intentional; nothing was removed.

## C. Requirements describing hardware no longer in the design

| ID | Legacy item | Where it still appears |
|---|---|---|
| L-01 | RoboHAT RP2040 → Cytron MDDRC10 drive, L298N fallback, Hall encoders, 12 V worm-gear motors | CON:75; SH:73-80,156; CH:32,59; HI:98-103,125; HOV:22-27,45,55-56,87-112,215-227,382,483; FM:174-177,380,499; CM:7,49; OD:9,22 (joystick drive) |
| L-02 | IBT-4 blade H-bridge on GPIO 24/25, 997 DC blade motor | SH:82-88,140-141; CH:33,60; HI:12-20,138; HOV:59,62-63,229-239; FM:190-191,335-336; CM:7,49; OD:9,22 (`/control/blade`) |
| L-03 | Ultrasonic sensors (HC-SR04 ×3) | HOV:559-571; CL:15-17; PI:34-41,57; FM:83; CM:7; `docs/ultrasonic-wiring-guide.md` (referenced, not read). Owner target of four JSN-SR04T is open (GR:44) |
| L-04 | 24 V servo power (ASMC-04B, 12→24 V boost converter) | HOV:256-259,271-300. Marked superseded at TP:18 and PI:46 |
| L-05 | Superseded 7-actuator Craftsman set (steering, gas pedal, clutch, gear) | HOV:306-313; FM:212-219 ("mid-rework") |
| L-06 | LiFePO4 30 Ah battery, BMS, 4–12 h runtime, SSD1306 OLED on the RoboHAT, Coral USB, ZED-F9P USB, high-gain WiFi adapter | SH:27,47-53,150,160-162; HOV:186-198,341-354; FM:42,126,145-156,250 |
| L-07 | **Solar** | `docs/operator-dashboard.md:11` "set home/sun markers"; `docs/hardware-feature-matrix.md:323` "Smaller battery/panel"; `CON:102` "return-to-charging-station" (the 5.0.0 replacement for return-to-solar-waypoint; no charging station exists in the tractor docs). Outside the read list: `README.md:106` names a "Victron 25.6V LiFePO4" battery. A grep for `solar\|victron\|sun_spot` over `backend/src`, `frontend/src`, `tests`, `scripts`, `systemd` returned nothing |
| L-08 | Legacy differential-era API surface listed as complete | FM:491-557 (RoboHATService, MotorService, endpoint counts, WebSocket topics) |

## D. Open owner decisions that block a feature

| ID | Decision needed | Blocks | Source |
|---|---|---|---|
| D-01 | Mower serial number and Kawasaki FR691V engine suffix, to pick the wiring revision; engine-kill contact form | ENG-08, RLY-02, any engine OFF control | EM:169,183-184; SI:66-69; BA:24 |
| D-02 | Whether the virtual ignition and START controls are built before the electrical interface is verified | ENG-04, ENG-05 | ID:39-45; SI:63 |
| D-03 | PTO intent: permit-only, or autonomous engagement. Plus the second PTO contact (inspect the relay harness, or buy one) | PTO-01, PTO-04, the meaning of BLADE ON | PS:49; BA:25; PF:60,64 |
| D-04 | Seat / operator-presence circuit: satisfy or bypass | Empty-seat autonomy, ENG-11, SCH-01 | TP:107-117 |
| D-05 | Wording and logging of the operator-attestation gate (no document defines the dialog) | PTO-03, MIS-05 | CON:82 |
| D-06 | Starter retry lockout: 5 s requested, 15 s enforced | ENG-06 | SI:81-83 |
| D-07 | Bench check of lever self-centring; if they do not self-centre, the failsafe must be redesigned | SAF-04, DRV-06 | TP:121-128 |
| D-08 | Engine-running signal source | ENG-05, ENG-07, PTO-02 | SI:58 |
| D-09 | Intercontroller transport: HaLow or Ethernet | DCF-10 | ETH:48; ID:13 |
| D-10 | 5 V relay supply and MG995 supply | RLY-04, THR-05 | ID:35-36; BA:26 |
| D-11 | RTK base receiver and host; confirm the owned receivers | GNS-05 | RB:3-7; BA:30; TT:40 |
| D-12 | Alta: temporary replacement or permanent second perception node | CAM-06 | TT:39 |
| D-13 | Four JSN-SR04T ultrasonics: pin plan or a microcontroller | OBS-02 | GR:44; PI:41 |
| D-14 | Rename the code paths that still call the battery "channel 1" | PWR-01 | CON:28-35,54-55,181-185 |
| D-15 | Authentication on or off | REM-01, SAF-11 | GR:20 |
| D-16 | Reconcile the constitution with the 10-30 owner decisions (C-02, C-10, C-15), by amendment or by restoring the failsafe | SAF-04, SAF-05, constitutional compliance of any tractor deployment (CON:93) | CON:91,93,136-138 |
| D-17 | Which mower model governs (C-01) | DRV-09 and every figure taken from the manual | BP:31; TP:140-145 |

---

## E. What was read, and what was not

**Read in full:** CON; `docs/constitution.md` (7 lines, a pointer); OD; TP; EM; ID; PB; FD; ETH; PF; SI; OH;
BA; BP; `2026-10-30-photo-intake-manifest.md`; GR; RM; PI; TT; RB; HI; HOV; FM; CR; all four `config/*.yaml`;
`spec/hardware.yaml`; `spec/agent_rules.md`; HS (off-branch, 96 lines).

**Read in part:**
- `docs/gps-ntrip-setup.md` (1123 lines): lines 16-31, 112-136, 356-400, 444-530, 1046-1100, plus a keyword pass.
  The u-center steps and the caster catalogue (about 137-355, 530-1045) were not read line by line.
- `docs/autonomy-toolchain-matrix.md` (428 lines): 1-226 read; 227-428 keyword pass only (synthetic data, GR00T, Cosmos).
- `hardware/halow/alta-pi/README.md` (2656 lines): 1-140, 2327-2360, 2500-2656 read, plus a keyword pass over 141-2326.
- `hardware/halow/alta-pi/GOAL-halow-uplink.md` (789 lines): 1-80, 201-254 read; the rest keyword pass only.
- FU, PS, HO: read through a 300–420 character line cut. Lines quoted here (FU:10,12; PS:26,37,48,49; HO:44,46,50) were re-read or are short enough to be whole.
- TC, TA, `throttle-servo-3d-revision.md`, `throttle-right-steering-offset.md`: keyword pass only (mechanical CAD scope).
- `CLAUDE.md`: keyword pass with line numbers.

**Not present in this worktree:**
- `docs/tractor-acceptance-criteria.md` — deleted ("retired"), still cited (C-22).
- `.specify/` contains no specs or plans: only `memory/`, `templates/`, `scripts/`, `out/`.
- `hardware/halow/alta-pi/GOAL-halow-stable-mow-link.md` — exists only untracked in the sibling worktree `/home/kp/thordrive/lawnberry-pi`; rows citing HS are off-branch.

**Not read (outside the list, but cited by documents in it):** `PRODUCT.md`, `hardware.md`, `README.md` (one line checked),
`docs/OPERATIONS.md`, `docs/INTERCHANGEABLE_SBC_ARCHITECTURE.md`, `docs/ai-architecture.md`, `docs/remote-access-setup.md`,
`docs/authentication-config.md`, `docs/lets-encrypt.md`, `docs/field-validation-protocol.md`, `docs/ultrasonic-wiring-guide.md`,
`docs/servo-hat-pins.md`, `hardware/mounts/TORO_77502_LINKAGE.md`, `.specify/memory/AGENT_JOURNAL.md` (excluded by the brief).
Remote access, TLS, weather thresholds and OTA are therefore thin in this register (REM, WX, DEP).

No code was read. Nothing here says whether a requirement is implemented.
