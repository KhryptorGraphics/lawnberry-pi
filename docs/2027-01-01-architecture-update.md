# LawnBerry Pi v3 — Architecture Change Implementation Guide

**Created:** 2027-01-01  
**Status:** Living coding-agent handoff; requirements review in progress.  
**Baseline:** [MASTER_ARCHITECTURE.md](MASTER_ARCHITECTURE.md), dated 2027-01-01 (documented baseline `d4593775`).

## 0. Instructions to the implementing coding agent

This is the change specification to implement against LawnBerry Pi v3 after the owner completes and approves the architecture review. It is not merely meeting notes. The owner-confirmed requirements below are the intended target architecture; the master architecture describes what exists today. Do not mistake existing implementation limitations for intended requirements.

1. Read this entire guide, `AGENTS.md`, `.specify/memory/constitution.md`, and the current master architecture before editing. Inspect actual code, configuration, existing hardware documents, and tests. Use the repository-required GitNexus impact and change analysis where applicable.
2. Resolve conflicting historical owner rulings and governing documents through the explicit owner-confirmed decisions here, following repository amendment procedures; do not silently override unrelated safety rules.
3. Implement confirmed requirements only. Recommendations and unresolved questions are not approval to implement them. If physical hardware details or recovery semantics are uncertain, expose the blocker and leave the affected capability disabled pending verification.
4. Work test-first, use simulation and fault-injection tests, preserve the existing OEM protective interlocks and disabled-by-default tractor configuration, and do not actuate or deploy to the real mower from development work.
5. Keep the master architecture, current-state and target-state descriptions, hardware registry/configuration, API/UI contracts, safety documentation, acceptance criteria, and agent journal consistent with completed work. Do not label untested physical behavior as implemented or verified.

## 1. Target controller architecture — confirmed requirements

### CR-01 — Primary and redundant actuation control

The Raspberry Pi 5 remains the primary controller during healthy operation. The Libre Alta is a **fully capable redundant actuator controller**, not observe-only.

- Both SBCs must have independent capability to control steering, throttle, and blade PTO ON/OFF. The normal primary is the Pi 5. Actuator authority must be exclusive: no competing steering, throttle or blade-engagement commands.
- Each controller must monitor the other's health over their direct Ethernet link.
- Failure of the Pi 5 must cause the Alta to independently stop mower movement, return throttle to idle, and disengage the blade, without depending on the failed Pi's backend, GPIO, acknowledgements, or command processing.
- Failure of the Alta must cause the Pi 5 to independently stop mower movement, return throttle to idle, and disengage the blade, without depending on the failed Alta.
- Loss of either controller is a safe-stop condition; the requirement is redundant safe shutdown, not single-controller continuation of the mowing job.
- Do not claim either controller has independently stopped the machine on the basis of a heartbeat, software acknowledgement, or a commanded pulse alone.

### CR-02 — Automatic recovery from a recovered peer-controller fault

The owner explicitly requires **no manual reauthorization solely because of a recovered controller fault**. After CR-01 stops motion, returns throttle to idle, and disengages the blades, the system must automatically restore the peer-fault authorization when both controllers have recovered and the recovery checks are satisfied.

Do not implement a mandatory operator rearm button or manual confirmation for the peer-controller recovery itself. Propose and validate health freshness, synchronized fault status, confirmed safe outputs, exclusive normal control authority, and applicable safety interlocks as recovery prerequisites. Keep peer-controller recovery separate from unrelated emergency-stop and safety inhibits; do not silently clear them.

The owner has not yet specified whether the interrupted mowing mission should automatically resume movement or re-engage the blade. Do not interpret automatic peer-fault reauthorization as permission for unexpected hazardous motion. Resolve the resume policy separately before implementing it.

### CR-03 — Full operational software-stack redundancy

The owner confirmed that redundancy means the **full operational software stack runs correctly on each onboard computer**, not merely duplicated actuator drivers or a heartbeat-only backup service. Both the Pi 5 and Libre Alta must execute their operational software concurrently; the Pi 5 is the normal primary for physical actuation. The Alta is a continuously operating redundant controller, not a cold standby, observe-only agent, or process that must boot the operational stack after a Pi failure.

- Establish functional parity of the control, mission/navigation, safety/interlock, monitoring, telemetry, and recovery software on both controllers, including independently evaluated decisions and locally maintained state. Do not substitute a remote call to the Pi's operational backend for the Alta's own functioning stack.
- Use shared, consistent control/safety behavior with board-specific hardware and runtime adapters where needed. The Pi 5 and Alta have different accelerators, operating environments and attached peripherals; equal software functions are not a claim of identical physical hardware, inference throughput or identical sensor coverage. Retain existing accelerator-specific capabilities and account for hardware dependency gaps rather than fabricating equivalent readings.
- Both continuously monitor each other's operational health, not just network presence. Keep required mission, configuration, authorization and fault information coherent while retaining independently evaluated safety and local availability of the logic needed to stop. Define and test state reconciliation after restarts.
- Both may compute and evaluate commands concurrently, but normal physical command ownership remains exclusively with the Pi 5. CR-01 still requires either survivor to stop motion, idle throttle and disengage the blade after a peer failure; parallel computation is **not** permission to continue mowing on only one controller.
- Audit each operational service and sensor/actuator dependency for the ability to operate on either computer. The actual implementation currently gives some devices/services (e.g., camera service and Hailo, RTK, IMU) to one owner; identify and explicitly resolve which data/function paths need independent access or board-specific implementations. Do not assume two software instances eliminate single points of failure in physical sensors or power.
- No dependency on the failed peer, HaLow base stations, Thor, browser, or cloud may prevent local safe-stop execution. If required inputs are unavailable, fail closed, report the missing dependency and do not claim healthy redundancy.
- Maintain software parity through common versioned interfaces, tests and deployment/recovery procedures. Preserve independent operator safety inhibits and the existing physical-disabled default.

**Related owner-approved change:** both controllers must have redundant throttle control and independently return the throttle to idle on a peer fault. The current master document reserves throttle for the Pi (R6); reconcile that owner ruling as well as R36. Engine cranking and ignition/engine-kill policy have not been changed.

### Required behavior matrix

| Condition | Target behavior |
|---|---|
| Both healthy | Both run their complete operational stacks concurrently; Pi 5 exclusively owns normal actuation; Alta independently evaluates control and safety. |
| Pi fails | Alta independently requests/achieves safe motion stop, throttle idle and PTO disengagement; no continued mowing. |
| Alta fails | Pi independently requests/achieves safe motion stop, throttle idle and PTO disengagement; no continued mowing. |
| Both recover after peer fault | Automatically restore peer-fault authorization when validated; no manual reauthorization for that fault. |
| Link partition or ambiguous authority | Implement a fail-closed policy that avoids competing writers; verify with fault injection before use. |
| Other active stop/inhibit | Do not clear independent stop conditions as a side effect of peer recovery. |
| Both fail | Do not claim the two software controllers provide protection against simultaneous/common-cause failure. |

**Existing-implementation conflict:** The master document, `AGENTS.md`, and `controller_agent/` currently describe Alta as observe-only and the peer-link path requires human rearming (R36). These are specific change targets, not additional constraints on the new target. Reconcile R6, R36, the Alta-side observe-only and backend ownership assumptions, and associated constitutional language through the project's documented amendment process when implementing CR-01 through CR-03.

## 2. Implementation work packages — confirmed scope

### WP-01 — Audit the existing authority and safety paths

Inspect the actual code and trace every path that commands steering, throttle, PTO and peer-fault behavior. Starting points:

- `controller_agent/` and `controller_agent/agent.py` — Alta heartbeat, persisted peer fault and current observe-only authority.
- `backend/src/services/controller_link_service.py` and its peer protocol module — heartbeat reception, peer health, fault handling and recovery.
- `backend/src/services/tractor_service.py`, `tractor_gates.py`, `tractor_stop.py`, `tractor_supervision.py` — primary output ownership, interlocks, stop sequencing and verification.
- `backend/src/drivers/actuators/`, `backend/src/cli/outputs_guard.py`, `backend/src/safety/` — actual output mechanisms, guard, E-stop and watchdog behavior.
- `config/tractor.yaml`, `config/controllers.yaml`, `config/hardware.yaml`, `spec/hardware.yaml`, controller-link systemd units and existing dual-controller hardware documents — actual interfaces, hardware mapping and deployment assumptions.

Produce a pre-change impact summary with named owners, inputs, outputs, failure modes, and unresolved hardware questions. Verify file names and symbols against the current checkout. Do not infer a physical circuit from an interface name.

### WP-02 — Implement the exclusive authority model and independent stop capability

- Define explicit healthy, peer-failed, stopped, recovering and ready states with unambiguous actuation authority; keep coherent status across both controllers.
- Replace Alta's observe-only assumption with an independently testable actuator-control abstraction meeting CR-01, including redundant throttle authority. Reconcile its existing standalone programs and Python/dependency boundaries with the full-stack target in CR-03; do not simply proxy control to Pi.
- Preserve a single normal-motion authority. Verify that each controller can bring its controlled outputs to the specified safe state even if the other process or computer is unavailable.
- Reconcile the actual installed steering/throttle servo multiplexers, independent PTO paths, power behavior and output feedback with this design. Do not specify unverified pin mappings or energized hardware states; a qualified hardware review and bench verification are prerequisites for physical enablement.
- Keep the Pi's primary local command chokepoint and existing safety gates; safe-direction shutdown must not depend on remote permission or an unavailable peer.
- Establish measurable safe-state evidence and fault-response timing. Distinguish a requested stop, received command, and independently observed physical safe state. A failure to verify a stop must remain a fault, not a success.

### WP-02A — Run the operational software stack redundantly (CR-03)

- Inventory the backend's services, drivers, safety logic, navigation/planning, mission stores, perception integration, network and telemetry interfaces, configuration, persistence, and service lifecycles; classify each by board-independent logic, board-specific implementation, physical resource owner and critical dependencies. Map coverage on both computers, including present gaps from the Alta-only programs.
- Starting points: `backend/src/main.py` and the backend's `services/`, `safety/`, `nav/`, `drivers/`, `core/`, and API packages; Alta's `controller_agent/`, `alta_imu/`, `alta_npu/`, and `stereo_relay/`; controller-link protocols, `config/`, and systemd installation manifests. Verify against working repository. Prefer extracting shared logic or otherwise keeping a single behavior specification and tests over divergent copies.
- Provide two fully operating onboard stacks with independent local lifecycle, health monitoring, mission/navigation computation, interlock evaluation and available hardware access. Resolve runtime/dependency compatibility and board-specific adapters. Preserve the single owner of each physical camera/device while addressing data availability, sensor failures and any necessary hardware changes through explicitly verified design.
- Define a versioned, authenticated state exchange and independent local persistence/fault handling. Synchronize required mission and controller state with freshness and ownership checks; no single network service or peer process is the only source of stop authority. Verify safe behavior if synchronization is lost or peers disagree. Avoid duplicate mission execution at physical outputs.
- Provide startup, restart, service-health reporting, monitoring and deployment validation for both boards. Demonstrate each can independently make its safe-stop decision without accessing the other board's backend. Do not assume synchronized storage, sensor streams or health flags are trustworthy when their owner is unavailable.
- Keep Pi 5 normal actuator authority separate from parallel computation; no single-board autonomous mowing after peer failure. Any physical dependency gap, incompatible board feature or unavailable source must be reported and resolved or kept disabled, not silently approximated.

### WP-03 — Implement automatic controller-fault recovery

- Update the peer state machine and recovery behavior on both controllers; remove the old requirement for operator rearm solely on peer recovery.
- Require current authenticated peer health evidence, validated ownership, and resolved relevant fault conditions before restoring the peer authorization gate. Reject stale/replayed heartbeat data and ambiguous state.
- Separate peer-fault recovery from explicit E-stop and other stop reasons, including persistence and restart behavior. Never globally clear a safety latch merely because the peer is back.
- Report peer fault, recovery in progress, blocked recovery, and automatic authorization restoration accurately through relevant API, telemetry and UI. Starting points: `backend/src/api/routers/controllers.py`, controller telemetry, and frontend controller-related stores/views. Do not remove other safety controls or conflate readiness with a blade or motion command.
- Leave automatic mission resumption and blade re-engagement unimplemented until its policy is separately resolved and validated.

### WP-04 — Verification and deliverables

Use repository-native tests in `tests/unit/`, `tests/integration/`, `tests/contract/`, appropriate Alta-side tests, and frontend tests. Add cases for unsafe failure paths, not just success.

| Test | Minimum acceptable outcome |
|---|---|
| Healthy pair | Both onboard stacks run concurrently and independently evaluate control and safety; Pi is the sole normal physical actuation authority. |
| Pi process unavailable / complete Pi health loss | Alta independently requests safe stop, throttle idle and PTO OFF without waiting for Pi. |
| Alta unavailable | Pi independently requests safe stop, throttle idle and PTO OFF without waiting for Alta. |
| Redundant stack parity / independent process failure | Both stacks execute required control, navigation, safety, and monitoring logic on their respective boards; loss of either backend does not prevent the other's safe-stop decision. |
| Peer-only sensor or mission-state source unavailable | Missing input is reported; no fabricated data, false readiness or dependence on the failed peer for safe stop. |
| Stale mission/authorization state or disagreement | No competing physical actuation; recovery does not restore authority until validated. |
| Both alive but Ethernet link partitioned | Neither side continues autonomous mowing; no conflicting commands. |
| Stale, replayed, invalid or missing heartbeat | No false healthy state or false recovery. |
| Stop output write fails or physical safe state is unknown | Fault remains visible; no false safe confirmation or motion permission. |
| Peer returns healthy | Peer-fault authorization restores automatically after checks; no manual reauthorization required. |
| Operator E-stop or independent fault active during peer recovery | Independent inhibit is not cleared by peer recovery. |
| Repeated peer flapping / reboot / out-of-order messages | No unauthorized motion, competing command ownership or premature permission. |
| Both controllers fail / common power failure | Document uncovered risks; do not label software-only behavior as independently protected. |
| Disabled platform / simulation | No commands go to the real mower; disabled-by-default behavior preserved. |

Simulation and software tests do not prove physical stopping or blade disengagement. Qualified bench and hardware acceptance work must explicitly demonstrate actual lever/motion, throttle-idle and PTO safe states, timing, failure responses, and safe power-loss behavior with validated protective mechanisms before enabling a physical mower. Use measured values rather than invented thresholds.

**Delivery:** provide the code changes, tests and results, revised master architecture and related rules/contracts, updated hardware registry where applicable, operator-visible state explanation, documented blockers and residual risks, and a precise list of what remains physically unverified. Append the relevant change to `memory/agent_journal.md`. Follow the project's CI rules. Do not deploy to live boards.

## 3. Remaining architectural review — proposals, not implementation instructions

These items will be converted to requirements and work packages only after the owner's decisions.

| ID | Area | Proposal / unresolved design |
|---|---|---|
| AR-01 | Redundant actuation | Throttle redundancy is confirmed; validate steering/throttle servo multiplexer arbitration, independent PTO control and physical feedback with the hardware review. |
| AR-02 | Physical safeguards | Revisit common-cause failure, independent hardware watchdog and physical emergency stop; existing owner decisions remain unchanged until explicitly revised. Preserve OEM interlocks. |
| AR-08 | Redundant stack dependencies | Full software-stack redundancy is confirmed; review exact sensor access, accelerator-specific capabilities, resource ownership, and remaining hardware single points of failure. |
| AR-03 | Recovery | Clarify whether a mission can resume automatically, when a new motion/PTO command is permissible, and which faults require separate handling. |
| AR-04 | Perception | Evaluate independent outdoor obstacle sensing, ground/cut-line models, blind zones and local multisensor protection; keep current detectors advisory until validated. |
| AR-05 | Navigation | Evaluate wheel-speed and steering feedback, heading and sensor fusion, measured stopping distance and geofence margins. |
| AR-06 | Communications | Evaluate MM8108 upgrades at both radio endpoints, separate channels, traffic priority, actual link capacity and stereo relay budget. |
| AR-07 | Cybersecurity | Evaluate network isolation and authentication; existing owner authentication rule remains unchanged pending decision. |

## 4. Confirmed requirements log

| Date | Requirement |
|---|---|
| 2027-01-01 | CR-01: Pi 5 primary; Pi and Alta both capable of steering, throttle, and blade PTO control. Either must independently stop movement, idle throttle, and disengage blades when the other fails. |
| 2027-01-01 | CR-02: No manual reauthorization required solely for a recovered peer-controller fault. Automatic restart of motion/blades is a separate unresolved question. |
| 2027-01-01 | CR-03: The owner confirms both onboard computers must run the full operational software stack correctly, with independent control and safety execution. The Pi 5 remains the primary physical actuator authority during healthy operation. |

Continue adding owner-confirmed changes as numbered requirements, implementation work packages, and measurable acceptance criteria. Do not convert speculative recommendations into implementation requirements. Keep the original master architecture unchanged until the review is complete and the authorized changes are implemented and verified.
