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

- Both SBCs must have independent capability to control steering and blade PTO ON/OFF. The normal primary is the Pi 5. Actuator authority must be exclusive: no competing steering or blade-engagement commands.
- Each controller must monitor the other's health over their direct Ethernet link.
- Failure of the Pi 5 must cause the Alta to independently stop mower movement and disengage the blade, without depending on the failed Pi's backend, GPIO, acknowledgements, or command processing.
- Failure of the Alta must cause the Pi 5 to independently stop mower movement and disengage the blade, without depending on the failed Alta.
- Loss of either controller is a safe-stop condition; the requirement is redundant safe shutdown, not single-controller continuation of the mowing job.
- Do not claim either controller has independently stopped the machine on the basis of a heartbeat, software acknowledgement, or a commanded pulse alone.

### CR-02 — Automatic recovery from a recovered peer-controller fault

The owner explicitly requires **no manual reauthorization solely because of a recovered controller fault**. After CR-01 stops motion and blades, the system must automatically restore the peer-fault authorization when both controllers have recovered and the recovery checks are satisfied.

Do not implement a mandatory operator rearm button or manual confirmation for the peer-controller recovery itself. Propose and validate health freshness, synchronized fault status, confirmed safe outputs, exclusive normal control authority, and applicable safety interlocks as recovery prerequisites. Keep peer-controller recovery separate from unrelated emergency-stop and safety inhibits; do not silently clear them.

The owner has not yet specified whether the interrupted mowing mission should automatically resume movement or re-engage the blade. Do not interpret automatic peer-fault reauthorization as permission for unexpected hazardous motion. Resolve the resume policy separately before implementing it.

### Required behavior matrix

| Condition | Target behavior |
|---|---|
| Both healthy | Pi 5 owns normal actuation authority; Alta monitors and is independently capable of actuator control. |
| Pi fails | Alta independently requests/achieves safe motion stop and PTO disengagement; no continued mowing. |
| Alta fails | Pi independently requests/achieves safe motion stop and PTO disengagement; no continued mowing. |
| Both recover after peer fault | Automatically restore peer-fault authorization when validated; no manual reauthorization for that fault. |
| Link partition or ambiguous authority | Implement a fail-closed policy that avoids competing writers; verify with fault injection before use. |
| Other active stop/inhibit | Do not clear independent stop conditions as a side effect of peer recovery. |
| Both fail | Do not claim the two software controllers provide protection against simultaneous/common-cause failure. |

**Existing-implementation conflict:** The master document, `AGENTS.md`, and `controller_agent/` currently describe Alta as observe-only and the peer-link path requires human rearming (R36). These are specific change targets, not additional constraints on the new target. Reconcile R36 and any associated constitutional language through the project's documented amendment process when implementing CR-01 and CR-02.

## 2. Implementation work packages — confirmed scope

### WP-01 — Audit the existing authority and safety paths

Inspect the actual code and trace every path that commands steering, PTO and peer-fault behavior. Starting points:

- `controller_agent/` and `controller_agent/agent.py` — Alta heartbeat, persisted peer fault and current observe-only authority.
- `backend/src/services/controller_link_service.py` and its peer protocol module — heartbeat reception, peer health, fault handling and recovery.
- `backend/src/services/tractor_service.py`, `tractor_gates.py`, `tractor_stop.py`, `tractor_supervision.py` — primary output ownership, interlocks, stop sequencing and verification.
- `backend/src/drivers/actuators/`, `backend/src/cli/outputs_guard.py`, `backend/src/safety/` — actual output mechanisms, guard, E-stop and watchdog behavior.
- `config/tractor.yaml`, `config/controllers.yaml`, `config/hardware.yaml`, `spec/hardware.yaml`, controller-link systemd units and existing dual-controller hardware documents — actual interfaces, hardware mapping and deployment assumptions.

Produce a pre-change impact summary with named owners, inputs, outputs, failure modes, and unresolved hardware questions. Verify file names and symbols against the current checkout. Do not infer a physical circuit from an interface name.

### WP-02 — Implement the exclusive authority model and independent stop capability

- Define explicit healthy, peer-failed, stopped, recovering and ready states with unambiguous actuation authority; keep coherent status across both controllers.
- Replace Alta's observe-only assumption with a standalone, independently testable actuator-control abstraction meeting CR-01. Retain the Alta programs' own Python compatibility and dependency boundaries.
- Preserve a single normal-motion authority. Verify that each controller can bring its controlled outputs to the specified safe state even if the other process or computer is unavailable.
- Reconcile the actual installed servo multiplexers, independent PTO paths, power behavior and output feedback with this design. Do not specify unverified pin mappings or energized hardware states; a qualified hardware review and bench verification are prerequisites for physical enablement.
- Keep the Pi's primary local command chokepoint and existing safety gates; safe-direction shutdown must not depend on remote permission or an unavailable peer.
- Establish measurable safe-state evidence and fault-response timing. Distinguish a requested stop, received command, and independently observed physical safe state. A failure to verify a stop must remain a fault, not a success.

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
| Healthy pair | Pi is the sole normal actuation authority; Alta monitors while retaining independent stop capability. |
| Pi process unavailable / complete Pi health loss | Alta independently requests safe stop and PTO OFF without waiting for Pi. |
| Alta unavailable | Pi independently requests safe stop and PTO OFF without waiting for Alta. |
| Both alive but Ethernet link partitioned | Neither side continues autonomous mowing; no conflicting commands. |
| Stale, replayed, invalid or missing heartbeat | No false healthy state or false recovery. |
| Stop output write fails or physical safe state is unknown | Fault remains visible; no false safe confirmation or motion permission. |
| Peer returns healthy | Peer-fault authorization restores automatically after checks; no manual reauthorization required. |
| Operator E-stop or independent fault active during peer recovery | Independent inhibit is not cleared by peer recovery. |
| Repeated peer flapping / reboot / out-of-order messages | No unauthorized motion, competing command ownership or premature permission. |
| Both controllers fail / common power failure | Document uncovered risks; do not label software-only behavior as independently protected. |
| Disabled platform / simulation | No commands go to the real mower; disabled-by-default behavior preserved. |

Simulation and software tests do not prove physical stopping or blade disengagement. Qualified bench and hardware acceptance work must explicitly demonstrate actual lever/motion and PTO safe states, timing, failure responses, and safe power-loss behavior with validated protective mechanisms before enabling a physical mower. Use measured values rather than invented thresholds.

**Delivery:** provide the code changes, tests and results, revised master architecture and related rules/contracts, updated hardware registry where applicable, operator-visible state explanation, documented blockers and residual risks, and a precise list of what remains physically unverified. Append the relevant change to `memory/agent_journal.md`. Follow the project's CI rules. Do not deploy to live boards.

## 3. Remaining architectural review — proposals, not implementation instructions

These items will be converted to requirements and work packages only after the owner's decisions.

| ID | Area | Proposal / unresolved design |
|---|---|---|
| AR-01 | Redundant actuation | Confirm independent throttle authority, servo multiplexer arbitration, independent PTO control and physical feedback with the owner and hardware review. |
| AR-02 | Physical safeguards | Revisit common-cause failure, independent hardware watchdog and physical emergency stop; existing owner decisions remain unchanged until explicitly revised. Preserve OEM interlocks. |
| AR-03 | Recovery | Clarify whether a mission can resume automatically, when a new motion/PTO command is permissible, and which faults require separate handling. |
| AR-04 | Perception | Evaluate independent outdoor obstacle sensing, ground/cut-line models, blind zones and local multisensor protection; keep current detectors advisory until validated. |
| AR-05 | Navigation | Evaluate wheel-speed and steering feedback, heading and sensor fusion, measured stopping distance and geofence margins. |
| AR-06 | Communications | Evaluate MM8108 upgrades at both radio endpoints, separate channels, traffic priority, actual link capacity and stereo relay budget. |
| AR-07 | Cybersecurity | Evaluate network isolation and authentication; existing owner authentication rule remains unchanged pending decision. |

## 4. Confirmed requirements log

| Date | Requirement |
|---|---|
| 2027-01-01 | CR-01: Pi 5 primary; Pi and Alta both capable of steering and blade PTO control. Either must independently stop movement and disengage blades when the other fails. |
| 2027-01-01 | CR-02: No manual reauthorization required solely for a recovered peer-controller fault. Automatic restart of motion/blades is a separate unresolved question. |

Continue adding owner-confirmed changes as numbered requirements, implementation work packages, and measurable acceptance criteria. Do not convert speculative recommendations into implementation requirements. Keep the original master architecture unchanged until the review is complete and the authorized changes are implemented and verified.
