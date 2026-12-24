<!--
Sync Impact Report:
Version: 8.0.0 → 8.1.0 (Minor: one MUST is added, the IMU-loss safe state; the rest of this
  amendment restates what the text claims about what exists. No MUST of 8.0.0 is withdrawn, so
  this is not major by the 3.0.0 to 8.0.0 precedent: the starter's withdrawal was 8.0.0's, and
  its actuator-count wording is brought into line here.)
Owner decisions applied (plan/2026-11-22-alignment/00-decisions.md; PRs on main):
  R4 (software cannot crank; #34), R14/R23 (engine-kill relay GPIO 20, blade PTO GPIO 26; #34),
  R19 (engine-running mark; #34), R17 (operator attestation gate built; #44), R20 (direct
  Ethernet link between the Pi 5 and the Alta; #35, #49), R29 (IMU loss is one of the seven
  injected faults of the field acceptance; the code cites R29 for the IMU-loss behaviour, whose
  wording `00-decisions.md` does not record: revoke and stop, no E-stop latch, authorise again;
  #29), and the owner's instruction of 2026-12-07 that the Sense HAT sits on the Libre Alta (#29).
Modified:
  - Principle V: the actuator set is four (left lever, right lever, throttle, blade PTO) plus the
    engine-kill relay, not five: R4 removed the starter and #34 removed it from the code.
  - Principle VI (relay actuators): the example list reads "blade PTO, engine kill", not
    "blade PTO, starter".
  - Principle VI (new paragraph, Pi-Alta link): the direct Ethernet link of R20 and the three
    authenticated streams it carries. The 8.0.0 report listed this under Principle VIII and a
    peer-failsafe acceptance row that names the link; neither reached the text. They are in the
    text now, under Principle VI, where the heartbeat is defined.
  - Principle VI, "Open gaps": restated from what the code and the bench show on 2026-12-07.
    Closed since 7.0.0: the IMU is fitted (on the Alta) and the Pi reads it; the Alta side of
    the heartbeat exists and runs. Not closed: see the list in the text.
  - Acceptance Criteria: the peer-failsafe row names the link; an IMU-loss row is added; the
    watchdog row states what is wired.
Added:
  - Principle VI (new paragraph, IMU host and IMU loss): where the IMU is, how a stale sample
    is treated, and what the mower does when the reading is lost (#29, R29).
Templates (.specify/templates/*.md): plan-template.md, spec-template.md, tasks-template.md and
  agent-file-template.md hold no rule these changes touch. No change needed.
docs/constitution.md (the pointer summary) is updated in step.
Follow-up: nothing is proven on the mower. The acceptance criteria need the machine, and the
  items under "Open gaps" wait on the owner or on the bench.
-->

# LawnBerry Pi Constitution

## Core Principles

### I. Platform Exclusivity
The LawnBerry Pi system MUST operate on 64-bit ARM Linux as deployed: Ubuntu 24.04 on the Raspberry Pi 5 (primary controller; Pi 4B compatible) with the Python 3.12 runtime as deployed (the package's supported range is Python >=3.11,<3.13). The Libre Alta is the backup controller (Principle VI). No cross-platform dependencies, alternate interpreters, or non-ARM64 Linux distributions are permitted. All development, testing, and deployment MUST assume this target platform exclusively.

### II. Package Isolation (NON-NEGOTIABLE)
AI acceleration dependencies MUST maintain strict isolation: `pycoral`/`edgetpu` are BANNED from the main environment and MUST use dedicated venv-coral. Coral USB acceleration operates in complete isolation from the main system. Hardware acceleration follows constitutional hierarchy: Coral USB (isolated venv-coral) → Hailo-8L (M.2 on PCIe; the accelerator installed on the deployed Pi 5, HEFs compiled for `hailo8l`) → CPU fallback (TFLite/OpenCV). Package management via uv with committed lock files ensures reproducible builds.

### III. Test-First Development (NON-NEGOTIABLE)
TDD methodology is mandatory: Tests written → User approved → Tests fail → Implementation begins. Red-Green-Refactor cycle strictly enforced. Every feature starts with failing tests that define expected behavior. No implementation code without corresponding test coverage. Hardware simulation (SIM_MODE=1) MUST provide complete test coverage for CI execution without physical hardware dependencies. Mock drivers MUST replicate hardware behavior including latency, failure modes, and state transitions for comprehensive testing without physical hardware.

### IV. Hardware Resource Coordination
Hardware interfaces are single-owner resources requiring explicit coordination. Camera access is brokered exclusively through `camera-stream.service`; other services MUST subscribe to feeds via IPC and NEVER open the device directly. Sensors, motor controllers, and communication buses require coordination mechanisms (locks, IPC queues, or dedicated daemons) to prevent concurrent access conflicts. Resource ownership must be clearly defined and enforced. Motor control commands MUST pass through safety interlock validation before hardware execution. Emergency stop (E-stop) signals override all other commands with <100ms latency requirement (see Principle VI for per-actuator-class latency tiers).

### V. Constitutional Hardware Compliance
Hardware configuration MUST align with `spec/hardware.yaml` requirements. INA3221 power monitoring uses fixed channel assignments: Channel 1 (Unused), Channel 2 (Unused), Channel 3 (Battery). GPS is the Quectel LC29H-DA on UART with NTRIP corrections, as configured in `config/hardware.yaml`. Actuation is the four-actuator set of the recognized platform below (left lever, right lever and throttle on PCA9685 PWM boards; blade PTO on a GPIO relay) plus the energise-to-run engine-kill relay (R14, R23); there is no starter (R4). The earlier push-mower drive controller, motor drivers, blade H-bridge and ultrasonic obstacle sensors are removed (owner decision D4; listed by name in the 6.0.0 change log) and are not recognized hardware; code that still refers to them is scheduled for deletion. The u-blox Neo-8M (UART, non-RTK) remains an optional alternative GPS in `spec/hardware.yaml`.

**Recognized platform**: The system is deployed as a conversion of the Toro TimeCutter MAX Havoc MyRIDE 60 in zero-turn mower, model 77603 (gas engine, twin-lever hydrostatic drive, four discrete actuators and an engine-kill relay, a Raspberry Pi 5 primary controller and a Libre Alta backup controller — see `docs/tractor-platform.md`). The differential-drive push-mower platform recognized by 3.0.0 through 5.0.0 is removed by 6.0.0; exactly one platform is recognized. `config/tractor.yaml`'s `enabled: true` flag is constitutionally meaningful, not a cosmetic toggle: it is valid only when `spec/hardware.yaml` carries a complete `tractor:` section for the deployed hardware AND `scripts/check_hardware_pin_conflicts.py` passes with zero conflicts across the merged pin/address registry. A deployment running `enabled: true` while that check fails is a constitutional violation, not merely a failing CI job.

### VI. Safety-First Engineering (NON-NEGOTIABLE)
Safety is the paramount concern in all system operations. Motion MUST only occur when the software safety chain (E-stop path, watchdog, and the peer-controller heartbeat described below) is operational and verified. System MUST default to OFF state on startup; motion requires explicit operator authorization. All safety violations MUST be logged with timestamps and require operator acknowledgement for recovery.

**Blade interlocks (7.0.0; replaces "Safety interlocks MUST prevent blade operation when drive motors are active")**: the software engages and disengages the blades (PTO). Blade engagement MUST be refused unless the motors are authorized, the engine is running, the mower is not in reverse, and the operator-attestation gate below has been passed. Reverse is **both** drive levers negative; one lever negative is a pivot turn, not reverse. Entering reverse MUST disengage the blade. The blade runs while the mower drives forward and pivots, because that is how a ride-on mower cuts; the replaced rule was written for the removed push-mower. Whether the OEM Reverse Operation System also cuts the blade is measured, not assumed (`docs/tractor-acceptance-criteria.md`, section 9).

**Human-proximity / ROPS risk tier**: The ride-on zero-turn mower platform (Principle V) is a risk class a small autonomous push-mower is not — a person may be seated on, or standing near, a powered machine with a running gas engine. Software cannot physically verify a human is clear of the machine or its blade. The system MUST therefore require an explicit **operator-attestation gate** — a deliberate, logged operator action affirming the seat/area is clear — before (a) blade/PTO engagement and (b) the start of any autonomous motion, in addition to (never in place of) the existing authorization and interlock requirements. This is a policy control, not a substitute for a sensor that does not exist.

**Tiered emergency-stop latency (replaces the prior blanket "100ms for all motors" rule)**: one latency number is dishonest across actuator classes with materially different physics. E-stop latency is defined per actuator class:
- **GPIO relay actuators** (e.g., blade PTO, engine kill): MUST de-energize within 100ms of the E-stop signal. This is the original mower-era requirement and is unchanged for this actuator class.
- **Positional actuators — command issuance** (e.g., left drive lever, right drive lever, throttle, over PCA9685 or equivalent PWM transport): the commanded safe value (idle throttle, both drive levers at neutral) MUST be *issued* within 100ms of the E-stop signal.
- **Positional actuators — physical settle**: the actuator MUST *physically reach* its commanded safe position within 500ms of the E-stop signal, accounting for real mechanical travel time. This is an observed, measured outcome, not an inferred one — a passing `state.field == value` unit test does not, by itself, satisfy this requirement. The measurement is defined per actuator in `docs/tractor-acceptance-criteria.md` (sections 2 and 4).

**Effect of E-stop on the engine (6.0.0)**: an E-stop disengages the blades (PTO), returns both drive levers to neutral and idles the throttle. The engine keeps running at idle. The engine is shut off only on a controller fault (loss of the peer controller's heartbeat, below). Levers at neutral give hydrostatic braking only; the parking brake (levers outboard to PARK) is a manual action.

**Engine start (8.0.0)**: the starter is manual-key only (R4). Software cannot crank the engine: there is no starter relay, no crank endpoint, no keepalive and no crank state in the code or the dashboard. A person starts the engine at the mower with the key, because the OEM interlock requires the levers in PARK, which the drive linkage cannot reach. There is no autonomous start. The engine-running mark is the charging voltage on the INA3221 (R19): a threshold measured on the mower, never an assumed value, and before that measurement the state is reported as unknown, not as running and not as off.

IMU tilt detection MUST trigger blade cutoff within 200ms. Watchdog timer enforcement is mandatory for all control loops; software watchdog heartbeat MUST be enforced for all motor control operations with automatic emergency stop on timeout.

**IMU host and IMU loss (8.1.0; #29, R29)**: the IMU is the Sense HAT's LSM9DS1 on the Libre Alta, not on the Pi. The Alta's `lawnberry-imu` service owns the chip, runs the tilt filter and sends the gravity direction, the acceleration and the relative yaw 50 times a second over the Pi-Alta link below; the Pi's IMU driver (`imu.transport: remote-udp`) accepts them under that link's rules. A sample older than `imu.stale_after_s` (0.2 s) is no reading. When the tractor platform is enabled and a reading that was present is lost, the tractor safety monitor (it checks every 50 ms) MUST revoke authorisation and run the safe stop: blade off, levers neutral, throttle idle, a running mission paused and the AI drive loop cancelled (neither restarts by itself). It MUST NOT latch the E-stop: a silent IMU is not a rollover, so an operator authorises again once the IMU reads. While no fresh reading exists, the `imu_reading` interlock refuses blade-on, lever commands beyond neutral, throttle above idle and authorise; neutral, idle, blade-off and the E-stop clear are always accepted. A monitor that has never had a reading revokes nothing and holds the same interlock. (`backend/src/safety/tractor_safety_monitor.py`, `backend/src/services/tractor_gates.py`, `docs/imu-on-the-alta.md`.)

**Failsafe is software-only (6.0.0; replaces the NON-NEGOTIABLE independent bus-fault failsafe)**: the Raspberry Pi 5 and the Libre Alta monitor each other by heartbeat, and the surviving controller revokes authorization and commands its own outputs to stop. There is no external hardware watchdog and no added physical E-stop. **Residual risk**: the software stop path is the only stop path. A controller that hangs but stays powered is caught only by its peer. A PCA9685 holds its last pulse if its host or the I2C bus fails, and a surviving controller cannot neutralize a peer's frozen outputs; engine-off and PTO-off do not by themselves return the levers to neutral. Loss of both controllers, shared power loss, stuck relays and a jammed linkage are not covered and MUST NOT be reported as handled.

Peer-failure detection and the stop it triggers MUST be verified by fault injection, with the physical outcome and the time to a safe state observed and measured on the mower rather than credited from a software command (`docs/tractor-acceptance-criteria.md`, section 1). That verifies the software path only; it is not a hardware failsafe, and no deployment may be described as fail-safe.

**Pi-Alta link (8.1.0; R20, #35, #49)**: the Pi 5 and the Libre Alta are joined by one direct Ethernet cable on its own /30 (Pi 10.73.56.1, Alta 10.73.56.2), with no gateway and no DNS (`systemd/controller-link/`, `docs/controller-link-setup.md`). It is the transport for the controller heartbeat (UDP 47800), the Alta's IMU stream (47801) and the Alta's detector results (47802). Each datagram is sealed with HMAC-SHA256 under one shared link key and is accepted only from the configured peer, at its exact length, with a newer sequence number; a restarted sender is a new session and the old one is retired. The detector results are advisory (Principle VI, AI is advisory): nothing in the stop path reads them.

**Open gaps (restated 2026-12-07; named explicitly, not left implicit)**:
- Where the safety chain runs: `config/tractor.yaml` ships `enabled: false` and the deployed Pi runs it that way. While the platform is disabled the tractor watchdog, the actuation self-check, the tilt monitor and the IMU-loss rule do not start (`backend/src/main.py`), so none of them protects anything on the deployed Pi.
- IMU tilt cutoff (200 ms): the Pi reads the Alta's stream (on the bench `source: real` with a sample age of 0.016 to 0.019 s). The cutoff and the IMU-loss rule are tested in simulation only. The time from a threshold breach to the blade stopping is not measured end to end, and the 0.2 s freshness window equals the 200 ms budget rather than being a measurement of this link. The mounting matrix is the identity placeholder until the Sense HAT is on the mower.
- Motor watchdog: wired by `start_tractor_safety` (two heartbeats, the actuation self-check every 200 ms and the tilt monitor, `watchdog_timeout_ms` 600) and exercised in simulation and unit tests only. A backend that hangs or dies is covered by a second process, `lawnberry-outputs-guard.service`, and by systemd: on the Pi 5, in simulation, the safe outputs were written at most 559 ms after a hang and 88 ms after a kill (`docs/tractor-acceptance-criteria.md`, section 1). When backend and guard hang together it took 758 ms on the development machine, over the 700 ms that R25 leaves. None of it has been fault-injected on the mower.
- Peer failsafe: both programs exist and run over the link on the bench (the Pi reported the Alta's agent lost 404 to 735 ms after it was stopped; each side's fault latch survives a restart; both sides need a re-arm), and losing the Alta stops the mower on the Pi's own outputs (owner ruling R36, `config/tractor.yaml` `interlocks.stop_on_peer_loss: true`): the authorisation is revoked, and it is refused until the Alta is heard and a person re-arms. The Alta has no outputs (its relay pins and I2C bus are undecided), so it only detects and reports, and a controller cannot stop its peer's actuators. Against R25 (detection at most 0.7 s, safe state at most 1.2 s) only simulation has been measured: in 200 cable pulls over loopback both sides detected the loss within 0.61 s, and the Pi's simulated outputs were safe within 0.61 s. Nothing has been measured on the mower.
- Engine kill (R14, R23): the relay is configured on GPIO 20, but nothing energises it and the kill lead has not been inspected. The stop paths drop it, the E-stop and the shutdown park included; once something energises it, an E-stop would then shut the engine, contrary to "the engine keeps running at idle" above. That has to be settled with the harness inspection. Only the Pi has such a relay; R14 asks for one per controller.
- Blade engagement (C1, R5): the owner ruled a parallel engaging contact; its electrical design is not approved, and nothing engages the PTO from software.
- Engine-running mark (R19) and operator attestation (R17): both are built and both are inert until the owner supplies numbers. `engine_running_voltage` and `engine_running_sustain_s` are null, so the `engine_running` interlock refuses blade-on and a mission start ("signal not calibrated"); `attestation_clear_distance_m` is null, so no attestation can be given and blade-on and every autonomous start are refused.
- Blade-interlock wording (C-12): the Blade interlocks paragraph above is the 7.0.0 integration's text. The owner chose to overrule it on 2026-12-04 and has not stated a replacement rule, so it stays pending.
- Battery (R13): 11.5 V sustained for 10 s latches the low-battery interlock, which refuses a start and ends whatever drives by itself (a mission, a return to base, the AI loop, the Thor's plan) with its reason, the engine left running (`backend/src/services/navigation_guards.py`; in simulation only); 12.0 V only logs a warning (`backend/src/safety/live_triggers.py`). The acceptance row below reads "each sustained"; the code sustains the critical level only.
- Every item in `docs/tractor-acceptance-criteria.md` is unchecked; the bench procedures are in `docs/runbooks/safety-acceptance.md`.

No deployment may be represented as constitutionally compliant while these gaps remain open.

### VII. Modular Architecture
System architecture follows strict modular boundaries aligned with Engineering Plan phases. Core modules include: `drivers/` (hardware shims for motors, blade, IMU, ToF, environmental sensors, power, GPS), `safety/` (interlocks, triggers, watchdog, E-stop coordination), `fusion/` (sensor fusion and state estimation), `nav/` (geofencing, path planner, controller), `api/` (REST + WebSocket), `ui/` (retro-neon frontend), `scheduler/` (calendar, weather integration), and `tools/` (CLIs, analyzers, calibration utilities). Each module exposes defined contracts and MUST NOT bypass interfaces to access implementation internals. Drivers MUST be hardware-agnostic with clean adapter interfaces to enable simulation, testing, and future hardware substitution.

### VIII. Navigation & Geofencing (MANDATORY)
Autonomous navigation MUST respect geofence boundaries with zero tolerance for incursions. GPS localization with optional RTK corrections provides primary positioning; odometry provides secondary dead-reckoning between GPS updates. Geofence violations MUST trigger immediate motor stop and operator notification. Waypoint navigation follows parallel-line coverage patterns with configurable overlap. Navigation mode manager coordinates state transitions between MANUAL, AUTONOMOUS, EMERGENCY_STOP, CALIBRATION, and IDLE modes. Missing or degraded GPS MUST NOT compromise safety; system reverts to MANUAL mode with restricted operation. All navigation commands are subject to safety interlock validation before motor execution.

### IX. Scheduling & Autonomy
Autonomous mowing operations execute via calendar-based scheduling with weather-aware postponement logic. Jobs MUST NOT start during rain, high wind, or low battery conditions. Mowing schedules respect user-defined operating windows and geofence boundaries. Job execution state machine tracks IDLE → SCHEDULED → RUNNING → PAUSED → COMPLETED → FAILED transitions with audit logging. Autonomous operations MUST verify all safety systems operational before commencing; any safety fault aborts the job and requires operator intervention. The return-to-home behavior is mandatory for safe parking. The mower is petrol-engined; there is no charging station. A scheduled job cannot start the engine: starting needs a person at the mower (Principle VI, engine start), so a job begins only on an engine a person has started and handed over. Operation with nobody in the seat waits on the open seat/operator-presence decision (register D-04, `docs/tractor-platform.md`, "Open decisions"); until it is decided, a schedule MUST NOT be represented as unattended mowing.

### X. Observability & Debuggability
System MUST maintain comprehensive structured logging (JSON format) with configurable log levels and rotating file management. All safety events, motor commands, navigation decisions, and operator interactions are logged with microsecond-precision timestamps. Real-time telemetry streaming via WebSocket provides live system state visibility at 5Hz minimum. Diagnostic CLI tools enable live sensor testing, motor calibration, and fault analysis without UI dependency. Fault injection capabilities support reliability testing and operator training. Log bundles aggregate system state, sensor data, and audit trails for incident analysis. Metrics exposure via `/metrics` endpoint (Prometheus format) is recommended for production deployments. Dashboard visualizations present key performance indicators including battery state, coverage progress, safety system status, and environmental conditions.

## Technology Stack Requirements

All system components must use approved technologies and interfaces: Picamera2 + GStreamer for camera handling, python-periphery + lgpio for GPIO control, pyserial for UART communication, and systemd for service management. Backend API uses FastAPI with asyncio for concurrent operations. Frontend implements Vue.js 3 with retro 1980s cyberpunk aesthetic (Orbitron fonts, neon color palette: #00ffff, #ff00ff, #ffff00). Real-time communication via WebSocket telemetry streaming at 5Hz minimum. No frameworks or libraries outside the approved stack without constitutional amendment and compelling technical justification. All dependencies MUST be ARM64-compatible; x86-only dependencies are BANNED.

## Development Workflow

Every code change MUST update `/docs` and `/spec` documentation with CI validation preventing drift. No TODOs are permitted unless formatted as `TODO(v3):` with linked GitHub issue for future version planning. All services operate as managed systemd units with automatic startup, monitoring, and graceful shutdown. Service coordination respects camera ownership and hardware resource management protocols. Development follows phased approach: Phase 0 (Foundation & Tooling) → Phase 1 (Core Abstractions) → Phase 2 (Safety & Motor Control) → Phase 3 (Sensors & Extended Safety) → Phase 4 (Navigation Core) → Phase 5 (Web UI & Remote Access) → Phase 6 (Scheduling & Autonomy) → Phase 7 (Reliability & Polish). Feature branches MUST NOT skip phases; dependencies must be satisfied before advancing.

AI agents MUST maintain an `AGENT_JOURNAL.md` file in the `.specify/memory/` folder, documenting progress, changes made, decisions taken, and any information necessary for seamless handoff to other agents or developers. The journal MUST include timestamps, rationale for major decisions, and current project state to ensure continuity across development sessions. Safety-critical changes (E-stop, motor control, blade interlocks, geofencing) require explicit constitutional compliance verification in commit messages.

After completing assigned tasks for a session, the responsible agent MUST execute the repository workflows defined in `.github/workflows/`. Upon successful completion of these workflows, the agent MUST commit any resulting changes (generated artifacts, updated docs/specs, version bumps) to the current working branch with a clear, conventional commit message referencing the workflows run. If workflows fail, the agent MUST document failures and remediation steps in `AGENT_JOURNAL.md` and refrain from committing broken artifacts.

Agent execution rules (MANDATORY):
- Apply code changes directly in the repository.
- If tests or linting are needed, run them in the terminal on Linux/ARM64 (Ubuntu 24.04, as deployed). Do NOT add Windows/macOS-only dependencies or instructions.
- If any dependency is not available on ARM64, STOP and propose a Pi-compatible alternative in `AGENT_JOURNAL.md` (and PR description, if applicable) before proceeding.
- When done, summarize the changes and update `.specify/memory/AGENT_JOURNAL.md` with outcomes, rationale, and next steps.
  
Workspace editing and local context (STRICT):
- Always edit files directly in the local workspace. Do NOT download or fetch files via remote content APIs/tools to modify them. Locate and open files from the checked-out repository tree.
- Prefer local codebase search (editor search, ripgrep) to discover files and symbols. Use repository-aware tools before any remote content fetchers. If a remote fetch is ever necessary, justify it in the journal.

Git operations (OPTIONS):
- You MAY use MCP GitHub tools for commits and PRs if available and part of the workflow.
- You MAY alternatively use the GitHub CLI (`gh`) for git operations when it is installed and authenticated in the workspace. Choose one method per session and document which was used in `AGENT_JOURNAL.md`.
- All PRs MUST use `.github/pull_request_template.md` and include a brief note confirming constitutional compliance.

- For teams using MCP GitHub tools, use `#mcp_github_add_comment_to_pending_review` to perform the push/commit step in accordance with the established review flow after successful workflow completion. If using GitHub CLI, use `gh pr create` with the repository template.

## Governance

This constitution supersedes all other development practices and requirements. Constitutional amendments require formal documentation, approval process, and migration plan for affected systems. All pull requests and code reviews MUST verify constitutional compliance before approval. Complexity deviations require explicit justification with simpler alternatives documented. Development teams MUST use `spec/agent_rules.md` for runtime development guidance and implementation constraints.

**Acceptance Criteria (Core Safety Requirements)**: the bench procedure, the measurements and the sign-off table for each criterion are in `docs/tractor-acceptance-criteria.md`. None is met by simulation or unit-test evidence alone.
- Emergency stop latency — relay actuators: <100ms from signal to de-energize
- Emergency stop latency — positional actuators, command issuance: <100ms from signal to safe-value command
- Emergency stop latency — positional actuators, physical settle: <500ms from signal to physically-observed safe position
- Software-only peer failsafe: the Pi 5 and the Libre Alta, over the direct Ethernet link (Principle VI, 8.1.0), each detect loss of the other's heartbeat and command their own outputs to stop; verified by fault injection with the physical outcome and the time to a safe state measured. No hardware watchdog or physical E-stop is provided, so a hold-last-value transport (e.g., PCA9685) is NOT made safe by this criterion (Principle VI, 6.0.0)
- E-stop effect on the engine: blades off, levers neutral, throttle idle; the engine keeps running and is shut off only on a controller fault
- Engine start: by hand at the mower with the key; software cannot crank and MUST NOT offer to; the engine-running mark is the charging voltage on the INA3221 and reads unknown until its threshold is measured; no autonomous start (8.0.0, R4/R19)
- Blade interlocks: blade engagement refused unless authorized, engine running, not in reverse and attested; entering reverse (both levers negative) disengages the blade; a one-lever pivot does not (Principle VI, 7.0.0)
- Operator-attestation gate: required before blade/PTO engagement and before autonomous-motion start on human-proximity/ROPS-tier platforms
- IMU tilt cutoff latency: <200ms from threshold breach to blade stop
- IMU loss: a lost IMU reading revokes authorisation and runs the safe stop without latching the E-stop, and the `imu_reading` interlock holds blade-on, lever motion, throttle above idle and authorise until a fresh reading returns (Principle VI, 8.1.0; #29, R29)
- UI telemetry update rate: 5Hz minimum (at most 200ms between updates) (7.0.0; replaces "≤1s (1Hz minimum, 5Hz target)")
- Battery: low at 12.0 V, critical at 11.5 V, each sustained 10 s, read from the live INA3221 (8.0.0, R13; replaces 10.0 / 9.5 V)
- Navigation geofence incursions: 0 tolerance (immediate stop)
- Graceful degradation: Missing GPS → Manual mode remains safe
- Watchdog timeout enforcement: Mandatory for all motor operations (mower platform: wired by `start_tractor_safety` and exercised in simulation only; not running on the deployed Pi while the platform is disabled; not verified on the mower; see "Open gaps")

**Version**: 8.1.0 | **Ratified**: 2025-09-25 | **Last Amended**: 2026-12-07

---

## Constitutional Change Log

### 8.1.0 (2026-12-07) - Minor: the IMU Moves to the Alta, the Link Is Written Down, IMU Loss Is a Safe State, Open Gaps Restated
**Added**:
- Principle VI, IMU host and IMU loss: the IMU is on the Libre Alta and streams to the Pi; a sample
  older than 0.2 s is no reading; losing a reading revokes authorisation and runs the safe stop
  (blade off, levers neutral, throttle idle, mission paused, AI loop cancelled) without latching the
  E-stop; the `imu_reading` interlock refuses blade-on, lever motion, throttle above idle and
  authorise until a reading returns. Source: #29. The code cites owner ruling R29 for the
  behaviour; `plan/2026-11-22-alignment/00-decisions.md` records R29 as the fault list only.
- Principle VI, Pi-Alta link: the direct Ethernet link of R20 (#35, #49), its /30, and the three
  sealed streams it carries. This puts into the text what 8.0.0's report said it had changed.
- Acceptance Criteria: an IMU-loss row.
**Modified**:
- Principle V: four actuators and the engine-kill relay in place of five actuators. R4 removed the
  starter in 8.0.0 and #34 removed it from the code; the count was left behind.
- Principle VI: the relay-actuator example reads "blade PTO, engine kill".
- Principle VI, "Open gaps": rewritten as a list from the code and the bench. Closed since 7.0.0:
  the IMU is fitted on the Alta and read by the Pi, and the Alta's half of the heartbeat exists.
  Still open: the platform is disabled on the deployed Pi so no safety monitor runs there; the
  tilt cutoff and the watchdog are simulation-tested only; the heartbeat acts on nothing; the engine-kill
  relay is never energised and the stop paths drop it; the blade engaging contact is not designed;
  the engine-running voltage and the attestation distance are null; C-12 is pending; the battery
  warning at 12.0 V is not sustained; every acceptance item is unchecked.
- Acceptance Criteria: the peer-failsafe row names the link; the watchdog row states what is wired.
**Unchanged**: the software-only failsafe and its residual-risk statement, the tiered latencies,
  the E-stop effect on the engine, engine start by hand, the blade interlocks, the attestation
  requirement, the one recognized platform.
**Rationale**: three statements in the text no longer matched what exists (the actuator count,
  the IMU being absent from the Pi, a heartbeat with no Alta side), one owner ruling had no
  paragraph (IMU loss), and 8.0.0's report named edits that the body never received. Nothing that
  an existing MUST requires is withdrawn, so the bump is minor.
**Migration plan**: documentation only. Code and bench work are unchanged by this amendment:
  every item under "Open gaps".

### 8.0.0 (2026-12-07) - Major: Software Cannot Crank; the Engine-Running Mark, Battery and Transport Reconciled
**Modified**:
- Principle VI (engine start): the press-and-hold starter is **withdrawn** (R4, supersedes D6; D-06
  moot). The starter relay, its endpoints and keepalive, the crank state and the dashboard control
  are removed from the code. A person starts the engine at the mower with the key; software cannot
  crank, and an autonomous run requires the engine to be marked running first.
- Principle VI (engine-running signal, R19): the mark is the charging voltage on the INA3221. The
  threshold is a measurement on the mower; until it is measured the state is **unknown**, and
  nothing may treat unknown as running or as off.
- Principle VI (E-stop effect, R14): the engine keeps idling on an E-stop; on a controller fault
  one energise-to-run kill contact per controller de-energises. The 2026-10-31 "no engine kill
  interface" note is withdrawn.
- Principle VI (AI is advisory): the Alta's NPU detector may be absent (the deployed kernel has no
  `rknpu` driver). Its absence MUST be reported as absence; a missing detections stream MUST NOT
  read as "all clear".
- Principle VIII (transport, R20): the Pi-Alta transport is a direct Ethernet cable, one /30, no
  gateway, no DNS, carrying the heartbeat, the IMU stream and the detector stream.
- Acceptance Criteria: the engine-start row and the battery row are restated as above; the peer
  failsafe row names the direct link.
**Added**: the battery thresholds as a criterion (R13: 12.0 V low, 11.5 V critical, each sustained
  10 s, from the live INA3221) in place of the 10.0 / 9.5 V pair on a starting battery.
**Unchanged (nothing here is proven on the mower)**: every criterion still needs the machine; the
  NPU cannot run on the deployed kernel, and that is recorded, not papered over.

### 7.0.0 (2026-12-04) - Major: Blade Interlock, Telemetry Rate and Runtime Reconciled; Acceptance Criteria Restored
**Modified**:
- Principle VI (contradiction C-12): "Safety interlocks MUST prevent blade operation when drive
  motors are active" is replaced. The blade is engaged and disengaged by software (owner decision
  D2); engagement needs authorization, a running engine, not-reverse and the operator attestation;
  entering reverse (both levers negative) disengages it. The replaced sentence came from the
  push-mower, which 6.0.0 removed; on a ride-on mower it would forbid mowing.
- Principle VI: the physical-settle tier, the failsafe verification paragraph and the Acceptance
  Criteria cite `docs/tractor-acceptance-criteria.md` again. That file is restored: its first
  section is now the Pi-Alta software heartbeat failsafe with a measured time to a safe state, in
  place of the hardware bus-fault failsafe that 6.0.0 removed.
- Principle VI, "Open gaps": restated to what is known on 2026-12-04 (observe-only peer
  heartbeat, no IMU reading off simulation, blade engaging contact not designed, acceptance
  criteria unchecked). Nothing is closed.
- Principle I (C-10): runtime Python 3.12 as deployed (was 3.11); supported range unchanged.
- Principle II (C-23): "Hailo HAT (optional)" becomes the Hailo-8L installed on the Pi 5.
- Principle IX (C-21): scheduled jobs cannot start the engine; unattended mowing waits on D-04.
- Principle X, Technology Stack, Acceptance Criteria (C-07): telemetry 5 Hz minimum everywhere;
  the "1Hz minimum, 5Hz target" bullet is replaced.
- Acceptance Criteria: a blade-interlock bullet is added.

**Not changed**: the software-only failsafe and its residual-risk statement (D3), the E-stop
effect on the engine (D5), engine start (D6), the one recognized platform (D1, D4), the attestation
gate, the tiered latencies and the tilt-cutoff latency.

**Open owner decisions this amendment does not take** (register §D in
`plan/2026-11-22-alignment/01-requirements-register.md`): D-04 seat circuit, D-05 attestation
wording and logging, D-06 starter retry lockout, D-07 lever self-centring, D-08 engine-running
signal, D-01 engine-kill contact, D-03 PTO engaging contact, D-09 heartbeat transport, D-15
authentication.

**Rationale**: three MUSTs disagreed with each other or with the owner's decisions (C-07, C-10,
C-12), and the criteria the constitution relies on for "measured, not inferred" had no document.
Changing what an existing MUST requires is major by the precedent of 3.0.0 to 6.0.0. Approval:
owner decisions D1-D8 and register item D-16 (reconcile the constitution by amendment).

**Migration plan**: documentation is aligned in the same pass. Code follow-ups (not done here):
the WebSocket cadence floor (1 Hz today) and the ~1 Hz controllers topic against the 5 Hz minimum;
the blade-on refusal for not-attested; every bench item in `docs/tractor-acceptance-criteria.md`.

### 6.0.0 (2026-11-22) - Major: Failsafe Becomes Software-Only; Platform Aligned to the Owner's Decisions
**Removed**:
- Principle VI, "Bus-fault failsafe (NON-NEGOTIABLE)": the requirement that any actuation
  transport that holds its last commanded value on bus or host loss (the PCA9685) be paired with
  an independent failsafe — a hardware watchdog on the driver's output-enable line, or
  spring-return actuator hardware — verified by fault injection. The opening precondition that
  motion needs "hard and soft safety failsafes" and the Acceptance Criteria wording "independent
  of software E-stop" go with it.
- Principle V: the differential-drive push-mower as a second recognized platform; the RoboHAT
  RP2040 / Cytron MDDRC10 / L298N drive; the "HAT stacking (RoboHAT + Hailo HAT)" prohibition;
  ZED-F9P as the GPS (replaced by the LC29H-DA, as configured).
- Principles VII and IX: "charge management" and "return-to-charging-station" (the mower is
  petrol; there is no charging station). Return-to-home remains.
- Principles I and Development Workflow: "Raspberry Pi OS Bookworm exclusively"; the deployed
  Ubuntu 24.04 with Python 3.11 is the target.
- The citations of `docs/tractor-acceptance-criteria.md`. That file does not exist; acceptance
  criteria are not yet written and are an open item in `docs/tractor-platform.md`.

**Modified / Added**:
- Principle VI: the failsafe is software-only (the Pi 5 and the Libre Alta monitor each other by
  heartbeat). Added: effect of E-stop on the engine (engine keeps running; shut off only on a
  controller fault) and engine start (press-and-hold, maximum crank time, stops on release or link
  loss, a person at the mower, no autonomous start). The tilt-cutoff and watchdog gaps are
  carried forward under "Open gaps".
- Principle V: one recognized platform, the Toro TimeCutter MAX Havoc MyRIDE 60 in, model 77603
  (was 50 in, model 77502).
- Principle VI: the human-proximity paragraph is reworded only because the push-mower platform is
  removed; the operator-attestation requirement is unchanged. The physical-settle bullet loses its
  citation of the missing acceptance-criteria file. Two Acceptance Criteria bullets are added (the
  E-stop effect on the engine and engine start) and the peer-failsafe bullet replaces the
  bus-fault bullet.
- Principle VI, retained from 5.0.0 and retargeted (not part of the owner's decision text): the
  requirement that the failsafe be verified by fault injection and not assumed now applies to
  peer-failure detection; the statement that no deployment may be called fail-safe is new
  wording that records the residual risk.

**Owner decision**: failsafe is software-only. As recorded for this amendment: the Pi and
the Alta monitor each other by heartbeat; no external hardware watchdog and no added physical
E-stop. The request was first recorded on 2026-10-30
(`docs/2026-10-30-integrated-hardware-and-control-decisions.md`) and ruled final in the alignment
of 2026-11-21 (decision D3, `plan/2026-11-22-alignment/00-decisions.md`). The same ruling set
the other changes above (D1, D2, D4, D5, D6, D7).

**Residual risk, in plain words**: the software stop path is the only stop path. A controller that
hangs but stays powered is caught only by its peer. A PCA9685 holds its last pulse if its host or
the I2C bus fails, and the surviving controller cannot neutralize a peer's frozen outputs. Engine-off
and PTO-off do not return the levers to neutral. If both controllers fail, if power is shared and
lost, if a relay sticks or if a linkage jams, nothing in this design stops the mower. None of this
has been validated on the mower.

**Rationale**: the 5.0.0 text required an independent hardware failsafe; the owner's decision
provides none. Leaving the NON-NEGOTIABLE paragraph in place would make every
deployment a standing violation, so the requirement is removed and its absence is stated as a
risk rather than hidden. This is major by the logic of 3.0.0, 4.0.0 and 5.0.0: a mandatory
capability is removed, so a deployment that was compliant under 5.0.0's text is described
differently under 6.0.0's. Approval: the owner decisions quoted above.

**Migration plan**: documents are aligned in the same pass (`docs/constitution.md`,
`spec/hardware.yaml`, `spec/agent_rules.md`, `docs/tractor-platform.md` and the hardware
documents). Work for other phases, not done here: `.github/workflows/hardware-guard.yml` must stop
requiring the removed entries in `spec/hardware.yaml`; `config/tractor.yaml` (throttle host,
blade relay, relay pins) must match `docs/tractor-platform.md`; the heartbeat,
tilt-cutoff and watchdog are to be implemented and fault-injected on the mower; the electrical
design for engaging the PTO from software (conflict C1) is open. Until then no deployment may be
called constitutionally compliant.

### 5.0.0 (2026-11-22) - Major: Solar Charging Capability Removed
**Modified Principles**:
- Principle V: Rewrote the INA3221 fixed channel assignments from "Channel 1 (Battery),
  Channel 2 (Unused), Channel 3 (Solar Input)" to "Channel 1 (Unused), Channel 2 (Unused),
  Channel 3 (Battery)". The solar input no longer exists; the battery is measured on
  channel 3 through a 50 A / 75 mV shunt (0.0015 ohm, `shunt_ohms_ch3`), which is what
  `backend/src/drivers/sensors/ina3221_driver.py` and `config/hardware.yaml` read.
- Principle IX: Removed the requirement that solar charge management integrate with
  scheduling, and replaced the mandatory "return-to-solar-waypoint" behavior with
  "return-to-charging-station". Return-to-home, the low-battery start prohibition and the
  job state machine are unchanged.

**Rationale**: The owner ordered "delete all hardware and references for anything solar"
with "full removal". The solar panel, the Victron SmartSolar charge-controller driver, the
solar/load telemetry keys and the sun-spot map markers were removed from code, config and
docs, and the principle text was edited to match — but without the formal amendment the
Governance section requires. This entry is that amendment. It is a major bump by the logic
of 3.0.0 and 4.0.0: a capability the constitution made mandatory (solar charge management,
return-to-solar-waypoint) and a fixed hardware assignment (channel 3 = solar input) are
removed, so a deployment that was compliant under 4.0.0's text is described differently
under 5.0.0's. The battery-channel correction rides along because the 4.0.0 text
("Channel 1 (Battery)") did not match the deployed wiring or the driver. Approval: the owner
instruction quoted above. Migration plan: no hardware migration (the solar hardware is
already removed and the battery shunt already sits on channel 3); the remaining work is
naming only — `backend/src/models/hardware_baseline.py`, `backend/src/models/power_management.py`,
`backend/src/models/telemetry_exchange.py` and the telemetry export column `ina3221_ch1` in
`backend/src/api/routers/telemetry.py` still label the battery as channel 1 and are left for
the owner to decide. The open tractor-platform gaps tracked since 3.0.0 (IMU tilt-cutoff,
motor watchdog, bus-fault failsafe) are not touched by this amendment and remain open.

### 4.0.0 (2026-09-01) - Major: Zero-Turn Mower Platform Swap
**Modified Principles**:
- Principle V: Replaced the "Recognized platforms" paragraph's description of platform (b)
  — from a Craftsman-class Ackermann-steered ride-on tractor (seven discrete actuators) to
  a 50" Toro TimeCutter zero-turn mower conversion (gas engine, twin-lever hydrostatic
  drive, five discrete actuators: `left_lever`, `throttle`, `right_lever`, `starter`,
  `blade_pto`). The constitutional gating mechanism (`config/tractor.yaml`'s `enabled: true`
  valid only with a complete `spec/hardware.yaml` `tractor:` section and zero conflicts per
  `scripts/check_hardware_pin_conflicts.py`) is unchanged.
- Principle VI: Updated the positional-actuator-class example list and the physical-settle
  safe-value parenthetical from the superseded five-actuator set (steering, throttle, gas
  pedal, clutch, gear) to the current three positional actuators (left lever, right lever,
  throttle). The human-proximity/ROPS risk tier, operator-attestation gate, and
  bus-fault-failsafe requirement are platform-agnostic and unchanged.

**Rationale**: Before physical bring-up began, the tractor platform's actual hardware target
changed from a Craftsman-class Ackermann ride-on tractor conversion to a 50" Toro TimeCutter
zero-turn mower with twin-lever hydrostatic drive — keeping the mower's gas engine and
hydrostatic transaxles stock, with two servos pushing/pulling the existing drive levers over
the same PCA9685 transport, instead of building steering/gas-pedal/clutch/gear linkages from
scratch. The superseded Craftsman-class description was never physically deployed, but
constitutional recognition is a textual/governance fact, not a deployment fact: a platform
description valid under 3.0.0's text is being replaced, not merely extended, so this is a
major bump by the same logic that made 3.0.0 major for adding it in the first place — and
under-bumping a platform swap would repeat, in miniature, the exact "engineering changed,
governance didn't track it" failure that made the 3.0.0 amendment necessary. This amendment
does not close, reopen, or otherwise alter the two implementation gaps (IMU tilt-cutoff,
motor watchdog) tracked since 3.0.0, nor the bus-fault-failsafe requirement — those remain
fully in force, unchanged, for whichever platform (b) hardware is deployed. As with the
3.0.0 platform introduction, this documentation/governance update lands ahead of the
corresponding `config/tractor.yaml` and backend actuator-code rework, which are owned by a
parallel workstream.

### 3.0.0 (2026-07-08) - Major: Ride-On Tractor Platform Constitutional Recognition
**Modified Principles**:
- Principle V: Formally recognized two constitutionally-valid platforms (differential-drive mower, Craftsman-class Ackermann ride-on tractor); made `config/tractor.yaml`'s `enabled` flag constitutionally gated on a complete `spec/hardware.yaml` `tractor:` section passing `scripts/check_hardware_pin_conflicts.py` with zero conflicts.
- Principle VI: Added a human-proximity/ROPS risk tier and an operator-attestation gate for blade/PTO engagement and autonomous-motion start; replaced the blanket "100ms for all motors" E-stop rule with three actuator-class latency tiers (GPIO relay / positional-command-issuance / positional-physical-settle); added an explicit, fault-injection-verified bus-fault-failsafe requirement; named and tracked two pre-existing gaps where this constitution's own text was silently unmet (IMU tilt-cutoff and motor watchdog not wired to `tractor_service.py`).
- Reconciled the document's closing "Acceptance Criteria (Core Safety Requirements)" bullets with the new tiered Principle VI language so the two sections no longer contradict each other.

**Rationale**: The ride-on tractor platform (`d2cb1ae`, 2026-06-26) shipped a materially different risk profile — a human-proximity, ROPS-relevant, gas-engine ride-on vehicle — into a constitution written entirely for a small autonomous push-mower, more than eight months after the prior amendment and without ever being ratified into this document. Two requirements this constitution already imposed on "all motor control operations" (tilt-cutoff, watchdog) were silently unmet by the new platform's code. The planned actuation-transport swap to PCA9685 introduces a new hold-last-value bus-fault hazard that the prior blanket E-stop language did not address. This amendment closes the documentation/governance gap and converts both the pre-existing gaps and the new hazard into explicit, tracked, enforceable requirements instead of implicit assumptions.

### 2.0.0 (2025-10-02) - Major: Engineering Plan Alignment
**Added Principles**:
- Principle VI: Safety-First Engineering - Codifies E-stop latency, watchdog enforcement, safety interlock requirements
- Principle VII: Modular Architecture - Defines system decomposition aligned with Engineering Plan module map
- Principle VIII: Navigation & Geofencing - Establishes zero-tolerance geofence policy and GPS degradation behavior
- Principle IX: Scheduling & Autonomy - Mandates weather-aware job execution and charge management integration
- Principle X: Observability & Debuggability - Requires structured logging, telemetry streaming, and diagnostic tooling

**Enhanced Principles**:
- Principle III: Added hardware simulation mock driver requirements for CI testing
- Principle IV: Expanded with motor control safety interlock mandates and E-stop override priority

**Rationale**: Project analysis revealed gaps between Engineering Plan safety requirements (Phases 2-7) and constitutional governance. Safety-first mandate was implicit but not constitutionally enforced. Navigation, scheduling, and observability principles were absent despite significant implementation. This amendment brings constitutional authority in line with engineering requirements and current system capabilities.

### 1.4.0 (2025-09-26) - Minor: Agent Execution Rules
**Changes**: Clarified mandatory local workspace editing, added GitHub CLI option for git operations
**Rationale**: Standardize agent workspace interaction patterns

### 1.3.0 (2025-09-25) - Minor: Initial Ratification
**Changes**: Established foundational principles I-V
**Rationale**: Bootstrap constitutional governance for LawnBerry Pi project