# LawnBerry Pi v3 — Architecture Update (living review)

**Opened:** 2027-01-01  
**Status:** Working decision record; not an implementation claim or deployment authorization.  
**Baseline:** [MASTER_ARCHITECTURE.md](MASTER_ARCHITECTURE.md), dated 2027-01-01 (documented baseline `d4593775`).

This document records owner-confirmed corrections and separately tracks recommendations and questions raised during the architecture review. Update it as decisions are made. The master architecture, code, configuration, and governing rules must subsequently be reconciled with approved requirements. The real mower remains disabled; no wiring, firmware, configuration, or live actuation was changed by this record.

## 1. Owner-confirmed changes

### AU-001 — Mutually redundant actuator control (confirmed)

The Raspberry Pi 5 is the normal primary controller. The Libre Alta is a **redundant controller with its own actuation capability**, not an observe-only monitoring computer.

- Both controllers must be capable of controlling the steering actuators and the blade PTO ON/OFF function, with a defined, exclusive normal-control authority.
- Both controllers continuously monitor one another over their direct Ethernet link.
- If the Pi 5 fails, the Alta must independently stop mower movement and disengage the blade, without requiring any response or mediation from the failed Pi.
- If the Alta fails, the Pi 5 must independently stop mower movement and disengage the blade, without requiring any response or mediation from the failed Alta.
- Loss of either controller is a stop condition, not permission for the survivor to continue mowing alone.
- Independent shutdown ability must be demonstrated at the physical outputs, not inferred from a heartbeat, a software acknowledgement, or a commanded PWM value.

**Conflict with current architecture:** The master document currently calls the Alta observe-only, and `controller_agent/` has no actuation authority. The existing architecture documentation describes the Pi as the sole actuator owner and human rearming after peer faults. These statements describe the current implementation, rather than the owner's intended architecture. Retain the distinction until the implementation is validated.

### AU-002 — Automatic peer-fault recovery (confirmed)

The owner explicitly rejected mandatory manual reauthorization following a recovered controller fault. A peer-controller fault must first stop movement and disengage the blade as specified in AU-001. Once both controllers recover, the system shall support automatic restoration of peer-fault authorization, without an operator having to manually reauthorize solely because of that peer fault.

**Safety design and open semantics:** Proposed recovery prerequisites are fresh authenticated health reports from both controllers, confirmed safe physical outputs, verified exclusive control ownership, and all applicable interlocks satisfied. Recovery must not silently override independent operator E-stop, active safety faults, or other unresolved inhibits. Whether a previously interrupted mission may automatically restart motion and re-engage the blades after recovery is a separate policy question not yet resolved in this conversation; no assumption or implementation of automatic hazardous motion is authorized by this record.

**Conflict with current architecture:** The master document, `AGENTS.md`, and current peer-link behavior require human rearming following controller loss/restart (existing R36). Update the applicable owner ruling and reconcile the peer-fault state machine with the separate persistent emergency-stop state before changing code.

### Controller state/authority summary

| Condition | Required response | Status |
|---|---|---|
| Pi 5 and Alta healthy | Pi 5 has normal primary control; Alta has the same independent steering and blade-PTO actuation capabilities needed for redundant control and monitors the Pi. | Owner-confirmed |
| Pi 5 fails | Alta independently stops movement and disengages the PTO; the failed Pi is not needed to issue or complete the stop. | Owner-confirmed |
| Alta fails | Pi 5 independently stops movement and disengages the PTO; the failed Alta is not needed to issue or complete the stop. | Owner-confirmed |
| Both controllers healthy again after peer fault | Restore peer-fault authorization automatically once recovery is verified; no manual reauthorization solely for this fault. | Owner-confirmed; recovery verification design pending |
| Controllers lose contact while both remain powered | Design for a safe stop without competing motor/actuator commands; validate this case explicitly. | Proposed implementation requirement |
| Unrelated emergency-stop or other active safety inhibit | Keep this separate from automatic peer-fault recovery. | Proposed safety boundary |
| Both controllers fail | No protection from the two software controllers can be assumed; evaluate independent protective measures. | Known gap |

The controller capability requirement concerns actuator access and safe shutdown, not an assumption that the Pi 5 and Alta have identical compute or sensor hardware. Whether independent throttle authority is also required and exactly how the existing servo multiplexers arbitrate the controllers remain discussion items.

## 2. Architecture review recommendations — not yet owner-approved

| ID | Area | Recommendation / issue to evaluate |
|---|---|---|
| AR-001 | Actuator ownership | Define deterministic arbitration, safe takeover, output feedback, and independent PTO shutdown paths. Verify that the existing servo multiplexer and relay design can meet the mutual-redundancy requirement, including link partition and unpowered controller cases. |
| AR-002 | Physical safeguards | Review common-cause failure of the Pi and local outputs guard, independent safety shutdown hardware and physical emergency stop. Existing owner decisions against an added watchdog/physical E-stop remain unchanged unless explicitly revised. Preserve OEM interlocks. |
| AR-003 | Recovery semantics | Separate peer-fault recovery from other safety latches and test recovery, stale messages, link partitions, reboot, and prevention of unintended motion. |
| AR-004 | Perception | Keep Hailo and Alta inference local, Thor as tertiary compute. Evaluate outdoor-rated independent obstacle sensing, ground segmentation, blind areas and unknown-object detection; current detectors remain advisory. |
| AR-005 | Navigation | Evaluate wheel speed, steering feedback, multi-sensor position/heading fusion, and measured stopping distance. |
| AR-006 | Networking | Evaluate MM8108 upgrades at both ends of a link, channel separation, control/telemetry priority, site throughput testing, antenna authorization, and the existing stereo relay budget. |
| AR-007 | Cybersecurity | Evaluate control network isolation and authentication; current owner rule disables operator authentication on the mower. |

## 3. Implementation and acceptance work (future; no change made)

- Reconcile the owner rulings, master architecture, constitution, hardware registry, tractor configuration, peer-link docs, and acceptance criteria before implementation.
- Review the Pi actuator service, output guard, Alta controller agent, controller link, and fault state machines. Define one explicit authority model and two independent safe-stop paths, without competing actuator writers.
- Define evidence and timing for loss-of-peer detection and verified physical safe state. Establish a safe response to link partition, stale/invalid messages, frozen outputs, power failure, stuck contacts, and simultaneous loss. Do not claim simultaneous-failure protection without hardware evidence.
- Document what recovery authorizes, and when; demonstrate safe state, healthy ownership and interlock handling before enabling any motion or PTO. Keep the existing manual engine-start rule unless changed explicitly.
- Perform simulation, fault-injection, qualified hardware bench validation, and measured stopping/actuator tests before enabling the physical mower. Do not bypass manufacturer interlocks.

## 4. Decision log

| Date | Decision |
|---|---|
| 2027-01-01 | AU-001: Owner specifies true dual-controller actuator and shutdown redundancy. Pi 5 primary; Alta must independently stop the mower and disengage the blade on Pi failure; Pi must do the same on Alta failure. |
| 2027-01-01 | AU-002: Owner corrects the recovery requirement — no manual reauthorization required solely for a recovered peer-controller fault. Automatic mission restart policy remains to be clarified. |

## 5. Next discussion

Continue reviewing the architecture, beginning with actuator ownership and recovery semantics. Append each explicit owner decision here and distinguish it from proposals, unresolved questions, and current implemented behavior.
