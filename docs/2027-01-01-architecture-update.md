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

The owner subsequently confirmed conditional automatic mission resumption following recovered controller/communication faults (CR-08). Keep peer-fault reauthorization distinct from the fresh, validated Thor resume command; recovery alone cannot energize motion or blades.

### CR-03 — Full operational software-stack redundancy

The owner confirmed that redundancy means the **full operational software stack runs correctly on each onboard computer**, not merely duplicated actuator drivers or a heartbeat-only backup service. Both the Pi 5 and Libre Alta must execute their operational software concurrently; the Pi 5 is the normal primary for physical actuation. The Alta is a continuously operating redundant controller, not a cold standby, observe-only agent, or process that must boot the operational stack after a Pi failure.

- Establish functional parity of the control, mission/navigation, safety/interlock, monitoring, telemetry, and recovery software on both controllers, including independently evaluated decisions and locally maintained state. Do not substitute a remote call to the Pi's operational backend for the Alta's own functioning stack.
- Use shared, consistent control/safety behavior with board-specific hardware and runtime adapters where needed. The Pi 5 and Alta have different accelerators, operating environments and attached peripherals; equal software functions are not a claim of identical physical hardware, inference throughput or identical sensor coverage. Retain existing accelerator-specific capabilities and account for hardware dependency gaps rather than fabricating equivalent readings.
- Both continuously monitor each other's operational health, not just network presence. Keep required mission, configuration, authorization and fault information coherent while retaining independently evaluated safety and local availability of the logic needed to stop. Define and test state reconciliation after restarts.
- Both may compute and evaluate commands concurrently, but normal physical command ownership remains exclusively with the Pi 5. CR-01 still requires either survivor to stop motion, idle throttle and disengage the blade after a peer failure; parallel computation is **not** permission to continue mowing on only one controller.
- Audit each operational service and sensor/actuator dependency for the ability to operate on either computer. The actual implementation currently gives some devices/services (e.g., camera service and Hailo, RTK, IMU) to one owner; identify and explicitly resolve which data/function paths need independent access or board-specific implementations. Do not assume two software instances eliminate single points of failure in physical sensors or power.
- No dependency on the failed peer, HaLow base stations, Thor, browser, or cloud may prevent local safe-stop execution. If required inputs are unavailable, fail closed, report the missing dependency and do not claim healthy redundancy.
- Maintain software parity through common versioned interfaces, tests and deployment/recovery procedures. Preserve independent operator safety inhibits and the existing physical-disabled default.

**Related owner-approved change:** both controllers must have redundant throttle control and independently return the throttle to idle on a peer fault. The current master document reserves throttle for the Pi (R6); reconcile that owner ruling as well as R36. Automatic engine restart is subsequently authorized under CR-13; CR-14 confirms independent critical-fault engine shutdown authority for both controllers.

### CR-04 — Physical sensor and acquisition redundancy

The owner confirmed that redundancy must extend to physical sensors, not just duplicated software. Both onboard computers independently process sensor data and evaluate sensor-dependent control and safety conditions. Provide each controller with its own locally accessible IMU for independent tilt and orientation monitoring; the current single Sense HAT on the Alta is not sufficient for that target.

- Inventory the mower's physical sensors and data-acquisition paths, including IMU, RTK GNSS, cameras, obstacle/proximity sensing, power/engine monitoring, and actuator position or motion feedback. For each required control/safety function identify independent physical sensor sources, direct acquisition paths, cross-controller data sharing, and current common dependencies.
- The target is physical redundancy for required sensor functions, not just two copies of a packet from a single sensor. Sharing observations is useful for comparison and fusion but does not by itself provide redundancy against loss of the originating sensor or controller.
- Use direct local acquisition and board-appropriate drivers for each independent source, exchange time-stamped observations and health/quality metadata, and let each software stack independently evaluate the available inputs. Define and validate mounting, calibration, time synchronization, freshness and units; do not equate missing or invalid measurements with safe/zero measurements.
- Detect failed, stale, uncalibrated, disagreeing or unavailable sources; treat uncertainty in required safety inputs as an inhibit or safe-stop condition according to the verified safety policy. Neither controller may treat a peer's reported sensor health as its only independent safety check.
- Keep CR-01's mandated stop on either controller failure. Redundant sensors improve independent monitoring and fault diagnosis; they are not authorization to mow with one controller.
- Identify the exact remaining duplicated sensor types, interfaces and hardware purchases required before changing the hardware registry or enabling the physical system. Do not assume that duplicate RTK receivers, cameras or other hardware are already installed. Confirm the detailed hardware inventory, electrical compatibility and acceptance plan with the owner before purchasing or modifying hardware. Document unresolved acquisition or common-power dependencies as blockers to a claim of physical redundancy.

The current architecture locates the IMU exclusively on the Alta and RTK/cameras primarily on the Pi. Reconcile the hardware, driver, network and deployment documents with this new target. Keep one owner per physical camera while providing independent physical sensors where redundant acquisition is required.

### CR-05 — NVIDIA Thor is the supervisory mower command controller

The owner confirmed that Thor has full supervisory control over the mower within the supported operational command set. Thor is **not merely a tertiary advisory detector**. It exercises command authority by routing commands through the onboard Pi 5 (primary execution path) and/or Libre Alta (redundant execution path). Both onboard computers continue running their full operational stacks under CR-03. Thor does not directly access physical actuators; the onboard controllers remain responsible for validated local actuation and safety.

- Support Thor-originated navigation/mission, steering, throttle and blade-PTO commands through the onboard command interface, subject to local authorization, current state, interlocks, exclusive physical actuator ownership and the existing supported engine-control policy. Automatic engine restart is separately authorized by CR-13, subject to qualified validation and all OEM interlocks; this general command requirement does not itself authorize unrestricted engine starts.
- Route ordinary commands primarily through the Pi 5. Define a redundant Alta ingress path for Thor commands without allowing simultaneous or conflicting physical writers. Preserve CR-01: failure of either onboard controller must stop movement, idle throttle and disengage PTO; the Alta's redundant command path is not permission to continue mowing alone after a peer failure.
- If Thor perceives a problem requiring a stop, it must be able to issue a protective/emergency-stop request that stops mower movement and disengages the blade via the Pi 5, the Alta, or both. Either receiving controller must be able to initiate its independent safe-stop path; the receiver must not require the other computer's response before issuing the stop. Duplicate delivery must not cause unsafe behavior. Apply the appropriate existing safe-stop/latch semantics; do not invent a bypass around the local safety chain.
- Thor may request a stop but may not directly override an onboard safety veto, authorize motion against an active inhibit, or silently clear unrelated emergency-stop conditions. Distinguish Thor's supervisory command authority from local physical ownership and independent local safety authority.
- Define authenticated, freshness-checked command and stop delivery on both paths, command identity/deduplication, priority of safe-direction commands, acknowledgement versus verified physical outcome, and reporting of unavailable routes. A receipt or network acknowledgement is not proof that the mower or blade has stopped.
- Keep basic independent onboard safe-stop capability functional if Thor or the external radio link is unavailable. The owner subsequently confirmed the mandatory loss-of-Thor stop policy (CR-06). Do not continue mowing while supervision is lost. Conditional resumption after verified restoration is governed by CR-08.

**Existing-implementation conflict:** The master architecture treats Thor primarily as off-mower perception/training compute, with an optional planner/link service and advisory stereo results rather than a full operational command authority with two independently reachable onboard command paths. Update the architecture, interfaces, tests, and deployment plan accordingly. The owner subsequently confirmed independent protective-stop authority for all three AI tiers (CR-09), contingent on validation. Current advisory detectors must not be represented as validated protection merely because Thor has supervisory command authority.

### CR-06 — Mandatory stop on loss of Thor communication

The owner confirmed that if the mower loses its HaLow communication with Thor, even while both onboard computers remain healthy, it must **stop movement and disengage the blades**. Continued onboard-autonomous mowing without Thor supervision is not an authorized mode.

- Both onboard operational stacks must independently evaluate whether valid supervisory communication with Thor is available. Loss of required communication must inhibit further motion and blade engagement and initiate local safe-stop action without depending on a message from the unreachable Thor.
- Use explicit, authenticated, fresh supervision/link-health evidence rather than merely observing Wi-Fi association or a one-time connection. Define and validate the detection deadline and actual stopping response against measured machine behavior and network conditions; do not assume a heartbeat timeout is an independently validated stopping time.
- Prevent cached or stale Thor motion/PTO commands from continuing or restarting movement after supervision is lost.
- Keep this fault distinct from a Pi–Alta peer fault and unrelated manual E-stop/safety inhibits. CR-02's automatic peer-fault reauthorization remains unchanged; conditional Thor reconnection/mission resumption is governed by CR-08 and may not override independent safety inhibits.
- **Existing network mapping:** onboard Pi 5 → Orange Pi 4 Pro HaLow AP; onboard Alta → Pi Zero 2 W HaLow AP (also RTK base); both access the house network/Thor, with the Pi–Alta direct Ethernet link separate. Loss of supervisory communication with Thor is a mandatory stop condition. The owner subsequently confirmed that loss of either required HaLow base-station link is also a mandatory stop condition even if the other path still reaches Thor (CR-07).

### CR-07 — Mandatory stop on loss of either HaLow base station

The owner confirmed that loss of just one required HaLow base station/link must stop mower movement and disengage the blade, even when the other base station remains operational and Thor is still reachable. Both independent communication paths are required for operating authorization.

- Preserve the intended mapping: Pi 5 to the Orange Pi 4 Pro base station, Alta to the Pi Zero 2 W base station. The direct Pi–Alta Ethernet monitoring link is separate; it does not replace either required HaLow path for the healthy-operation criterion.
- Monitor each assigned path independently. A healthy alternate route or successful access to Thor through the other controller must not mask the loss of the required primary path or falsely report both links healthy.
- On verified loss of either required path, independently initiate local motion stop and PTO OFF and inhibit continued mowing even if Thor remains reachable. The remaining communications path may carry stop requests, status, and diagnostics; it does not authorize continued motion or PTO engagement.
- Define and validate path health, per-path observation freshness, loss detection, and fault/stop response timing. Report the failed base station/path, overall Thor supervision, and Pi–Alta direct link separately. Avoid interpreting one lost packet as proof of base-station failure or inventing an unvalidated timeout.
- Distinguish path failure from total Thor communication loss (CR-06) and onboard controller failure (CR-01). A restored radio path alone must not silently erase unrelated stops or permit unexpected motion. The owner subsequently confirmed conditional automatic restoration/resumption under CR-08; CR-02's confirmed peer-controller recovery rule is unchanged.

Existing fallback connectivity, where present, may preserve supervisory communication/reporting, but must not be treated as permission to continue mowing if an independently required base-station path is lost.

### CR-08 — Conditional automatic mission resumption after recovered controller/communication faults

The owner confirmed that when all required onboard controllers, both required HaLow paths and Thor supervision are restored and applicable safety checks pass, Thor should automatically resume the interrupted mowing mission without requiring operator intervention or manual reauthorization solely for that recovered controller/communication fault. This requirement does not authorize operation while a fault is present.

- Distinguish automatic restoration of communication/peer authorization (CR-02, CR-06, CR-07) from a new Thor supervisory decision and command to resume a valid interrupted mission. An old motion or PTO command, reconnect event, clearing a single fault, or peer heartbeat alone is not authority to move or re-engage blades.
- Treat the stop, recovery validation, ready state and subsequent fresh mission-resume decision as distinct states. Only consider resumption after both full onboard stacks, direct peer link, both assigned HaLow paths, current authenticated Thor control, reconciled mission/ownership state, required sensor inputs, and all applicable independent safety conditions have been verified healthy.
- Verify actual safe output state and current surroundings/obstacle protection before re-engagement, and satisfy the relevant mission, geofence, pose, actuation, engine and protective interlocks. Validate the safe restart/resumption process against the physical mower and foreseeable changes while stopped; do not assume a previously clear area remains clear. Existing advisory-only perception does not constitute validated protective coverage.
- Never automatically clear an operator E-stop, intrusion/obstacle or other independently active safety inhibit simply because communication recovers. An explicit mission cancellation, unrelated stop, invalid mission, unresolved fault, unverified safety input or unavailable protective function must block automatic resumption. Existing operator attestation/authorization rules applicable to PTO/mission start require explicit reconciliation with this owner decision; do not bypass them or claim safe automatic restart without validated safeguards. If the safety or hardware prerequisites cannot be met, automatic restart remains blocked and the coding agent reports the reason.
- Resume only through Thor's fresh authenticated supervisory command, processed by the authorized onboard controller and normal safety gates. Preserve and reconcile interrupted mission progress rather than blindly replaying stale actuator commands. If the engine has stopped, any automatic restart must separately satisfy CR-13; an ordinary motion/PTO resume command must never itself energize the starter.
- Show accurate fault, recovering, ready, blocked, resume-requested and actual operational status. Validate automatic recovery/resumption in simulation and qualified controlled hardware acceptance; no physical activation during development.

This is an owner-confirmed target behavior, not a present safety claim or permission to enable the mower. Any unresolved automatic restart safety evidence must be called out as a blocker.

### CR-09 — Independent protective-stop authority for all three AI tiers

The owner confirmed that **any one of the three validated AI perception systems** (Pi 5 Hailo-8L, Libre Alta NPU, or NVIDIA Thor) must independently be able to trigger a protective stop when it detects a hazard requiring a stop. No two-of-three vote, three-way consensus, remote approval, or agreement from a second detector is required.

- Route qualifying Hailo and Alta hazard/stop requests directly through their respective onboard safety/control stacks; retain Thor's dual-route protective-stop capability under CR-05. An independently valid stop request must take priority over normal commanded motion and blade engagement, including when Thor is otherwise commanding continuation.
- Treat each validated stop source as a safety veto: another detector reporting clear, silent or different classifications cannot cancel or outvote an active hazard stop. Respect independent local safety interlocks, explicit emergency-stop and stop-latch policy. Do not confuse independent stop authority with permission for any AI model to independently authorize motion or PTO re-engagement.
- Use the existing verified local safe-stop mechanisms to stop mower movement and disengage the blade when a hazard requires a protective stop. Preserve the ability to stop on each onboard controller without depending on an off-mower processor or the other controller's approval. Handle duplicate or concurrent stop requests without competing actuator writes.
- Incorporate model/source identity, observation freshness, camera/sensor health, hazard status, stop reason, and requested versus confirmed safe output status in telemetry and diagnostics. Do not treat silence, invalid inference, stale/obscured input, or absent results as evidence of a clear environment.
- Current installed Hailo/Alta detector models are advisory only and the documented stop-grade gate is not satisfied. Do not promote them to physical safety-critical detection without completing the established validation/release criteria and qualifying the full protective system, including independent sensors, measured stopping behavior, environmental/coverage limitations and fault responses. Implement the command routing and independent veto contract under simulation/qualified acceptance first; unvalidated detection remains advisory and the real mower stays disabled.
- The owner subsequently confirmed mandatory stop on loss or unreliable operation of any one AI perception tier (CR-10). Hazard-clear automatic mission resumption is subsequently confirmed under CR-11; post-perception-fault resumption remains a separate decision.

**Existing-implementation conflict:** The current architecture describes Hailo and Alta as advisory-only and Thor stereo vision as a non-authoritative vision source in the obstacle protection path. This is the desired validated target, not a claim that the currently installed models or obstacle-sensing stack meet it. Preserve other authoritative protective sensors and safety gates; never weaken the current safety path to add AI authority.

### CR-10 — Mandatory stop on failure or unreliable operation of any AI tier

The owner confirmed that autonomous mowing requires all three AI perception systems (Hailo-8L, Alta NPU and Thor) to remain operational and reliable within their validated operating limits. If any one fails, stops producing usable results, or cannot establish valid required perception health, the mower must stop movement and disengage the blades even when the other two still operate. Do not continue autonomous mowing in a two-of-three degraded-perception mode.

- Monitor the health of each independent inference tier, its relevant input acquisition and processing pipeline, model eligibility, and validity/freshness of outputs. A live computer, active process, fresh heartbeat, empty detection list, or healthy radio link alone does not establish that perception is functioning reliably. Distinguish a valid empty observation from an unavailable, stale, obscured, corrupt or otherwise invalid observation.
- Define per-tier health/failure criteria and measured detection/stop response budgets based on the validated model and protective system; do not invent a confidence threshold or assume reliability from model execution alone. Expose current health and the cause of loss/invalidity in telemetry.
- A verified required-tier failure must invoke the local protective safe-stop path and inhibit further autonomous motion/PTO engagement. The two remaining AI tiers cannot vote away the missing/unreliable tier. Do not wait for the failed tier or depend on it to issue its own stop request.
- Keep CR-09's any-one-validated-hazard veto independently effective. Preserve existing physical obstacle protection, explicit E-stop and other safeguards. Model eligibility and full physical safety acceptance remain prerequisites to operational use.
- A perception-tier restart or valid inference returning does not itself clear unrelated hazard/stop reasons. CR-08 covers recovered controller and communication faults, and CR-11 covers validated clearance of a physical hazard. Automatic mission resumption after an inference-only fault remains to be confirmed separately.

### CR-11 — Automatic resumption after independently verified hazard clearance

The owner confirmed that after a hazard-triggered protective stop, Thor should automatically resume the interrupted mission without requiring operator intervention **only after the area has been reliably verified safe**. This is distinct from an operator emergency stop or a loss-of-perception fault. It is a target behavior subject to qualified protective-system validation, not permission to deploy automatic restart using the current advisory detectors.

- Keep motion stopped and the blade disengaged while the hazard is present, clearance is uncertain, a required perception tier is unhealthy, or a protective sensor cannot verify its required area. A missing detection, disappearance from one camera view, short period without a box, elapsed time alone, or majority of models reporting no object is insufficient evidence of clearance.
- Define and qualify a positive hazard-clearance policy that covers the relevant protective area, sensor coverage/occlusions and foreseeable movements of people and animals, the mower's actual pose and measured stopping/restart behavior. Use independently validated protective sensing and current observations; do not infer that a previously tracked object is safely away just because it is no longer visible. If safe clearance cannot be established, remain stopped.
- Preserve CR-09's independent hazard veto and CR-10's requirement that all three validated perception tiers be healthy. A hazard veto must not be outvoted by another detector. Release only the particular resolved protective-stop reason under the verified clearance policy; do not clear unrelated active faults, a manually requested emergency stop, or a cancelled mission.
- The fresh Thor supervisory resume decision must also satisfy the CR-08 recovery/resume prerequisites: both operational controllers and required HaLow paths healthy, authenticated Thor supervision, valid current mission/pose, exclusive actuation authority, relevant interlocks and verified safe outputs. Recheck current protective conditions before blade engagement and motion; treat renewed hazards as immediate stop requests.
- Existing operator E-stop/reset and attestation rules remain independently applicable. Reconcile any conflict through the documented governance process and a qualified safeguarding review; no bypass or physical auto-restart until adequate protection is validated. If the existing physical/AI protection cannot verify safe clearance, expose the blocker instead of enabling automatic resumption.

**Design references for qualified review:** ISO 13850:2015, [Safety of machinery — Emergency stop function](https://www.iso.org/standard/13850), and ISO 18497-2:2024, [Design principles for obstacle protection systems](https://www.iso.org/standard/82686.html). Determine the actual standards applicable to this specific mower conversion with a qualified reviewer. Do not claim compliance from this document or the mere existence of a software stop function.

### CR-12 — Engine idles during recoverable protective stops

The owner confirmed that in a recoverable fault or protective stop, the intended safe operating state is stopped mower movement, throttle at idle, and blades disengaged, while the engine remains running at idle when safe and permitted. This supports conditional Thor-led mission resumption without an engine restart.

- Apply this normal recoverable-stop behavior to the previously approved controller/communication/perception stop conditions and recoverable hazard stops, while maintaining the independently validated safe-stop and interlock requirements. The surviving controller must be able to request throttle idle as part of CR-01. A commanded idle value is not proof of achieved throttle/engine state.
- This requirement does not authorize keeping the engine running during a condition in which that would be unsafe, bypassing OEM interlocks, or clearing an emergency-stop latch. Independent critical-fault engine shutdown authority is confirmed by CR-14 and takes precedence over the recoverable idle policy. Conditional automatic engine restart following eligible recoverable interruptions is governed by CR-13.
- If engine operation ceases or cannot be verified, inhibit motion/PTO until the validated engine and protective conditions are met. Conditional automatic engine restart is under CR-13; mission resumption remains governed by CR-08 and CR-11.

### CR-13 — Conditional automatic engine restart

The owner explicitly corrected the previous manual-restart restriction: the mower must be capable of automatically restarting its engine without a person having to turn the key. This changes the previous no-software-cranking ruling (R4) as it applies to automatic restart after a recoverable interruption. Do not treat this as a requirement for arbitrary unattended cold starting or automatic recovery from a critical/nonrecoverable emergency; those policies have not been confirmed.

- Define a separate authorized engine-restart operation within the Thor-supervised, redundant onboard control architecture. The normal physical command owner is Pi 5. Determine and validate redundant access/authority to the engine controls without parallel or competing starter commands. Keep the starter distinct from ordinary navigation, throttle, PTO and resume commands.
- The Toro TimeCutter model 77603 operator's manual (document 3473-450C, [Toro official manual](https://www.toro.com/getpub/267906), sections 4–4/4–5 and 4–11) specifies PTO disengagement and both motion-control levers in their mechanical PARK positions as starting interlocks, and requires intact safety switches. Verify the correct serial-specific manual, actual mechanical PARK-capability and feedback, blade disengagement, engine stopped/running feedback, all other OEM protections, and validated safeguarding conditions. Fore/aft neutral alone is not a confirmed mechanical PARK state. No simulated seat/park switch, jumper, bypass or defeat of an OEM interlock is permitted.
- Review the actual tractor configuration, starter/ignition interfaces, power architecture and mechanical ability to attain/verify PARK with a qualified hardware reviewer and manufacturer-compatible design. The current system has no verified automatic starter path, and the documented throttle/steering actuation does not establish control of all mechanical start prerequisites. Keep physical automatic restart disabled until those blockers are resolved.
- Design a bounded, fail-closed restart state machine with explicit current authorization, verified engine stopped, confirmed safe stationary/PTO-off state, eligible recoverable fault resolved, whole-system/correct supervisor health, qualified clearance of the protected area, prevention of unexpected motion, and preserved manual E-stop/other inhibits. Enforce the correct OEM starter engagement and cooldown limits, prevent simultaneous/repeated or stuck starter commands, and verify actual engine-running state by validated feedback; report failed attempts and inhibit further restart if conditions are not verified. Do not fabricate a live wiring or ignition circuit from a software description.
- A successful engine restart is not motion or blade-engagement approval. CR-08 and CR-11 mission resumption and verified safety conditions still apply. Do not automatically restart after explicit operator E-stop, cancelled mission, unresolved fault or a severe engine shutdown without separately approved and validated policy. Independent critical-fault engine shutdown authority is confirmed by CR-14; eligibility for restarting after that class of shutdown has not been authorized.

**Existing-implementation conflict:** Current master architecture, R4, AGENTS.md, hardware configuration and APIs describe no software starter/engine-start function. Reconcile these references using the repository amendment process when implementing CR-13. This is an owner-confirmed capability target, not approval to actuate the real starter before qualified safeguarding and hardware acceptance.

### CR-14 — Independent critical-emergency engine shutdown authority

The owner confirms that both Raspberry Pi 5 and Libre Alta must independently possess the authority to shut down the engine completely in a critical emergency. This is in addition to each controller's independent motion-stop, throttle-idle and PTO-off authority (CR-01). Either controller's critical shutdown decision must take precedence over normal command ownership, Thor commands and the recoverable-idle policy (CR-12).

- Define a critical shutdown class distinct from a recoverable protective stop. A valid critical shutdown request from either onboard controller must not require agreement, permission from Thor, or availability of the peer. Maintain external and OEM safety protections independently of the software command path.
- Specify the required safe state as stopped movement, disengaged blades and engine stopped, with starter, motion and blade commands inhibited. A qualified machinery safety review must determine fault classification, safe shutdown behavior, physical implementation, and timing, including situations in which loss of engine power affects other stopping functions. An engine-off request alone is not proof that movement or blades have stopped.
- Record the shutdown cause and observed machine state; distinguish issued commands from verified outcomes. An unavailable or unverified engine-off path must produce a persistent fault, not a successful stop confirmation.
- Preserve exclusive normal output ownership, make concurrent shutdown requests idempotent, and prevent any start/continue command from overriding a critical shutdown. Preserve the OEM start/stop interlocks and independent emergency-stop protections; do not implement an interlock bypass.
- Critical shutdown remains inhibited across recovery, reconnection and reboot until a separately approved and qualified reset/restart policy applies. CR-13 authorizes conditional automatic restart for eligible recoverable interruptions, not automatic restart after a critical emergency or manual E-stop. Do not enable physical engine shutdown or restart paths until qualified design review and safeguarded hardware acceptance establish that the requested behavior is actually achievable.

**Existing-implementation conflict:** The current engine shutdown path is not verified, and the master architecture does not establish independent physical engine-stop capability on both boards. Treat this as a required design and verification change, not evidence that the installed hardware already supports it. No software-only dual-computer design can claim coverage of shared power, actuator or common-cause failure without independent physical safeguards.

### Required behavior matrix

| Condition | Target behavior |
|---|---|
| Both healthy | Both run their complete operational stacks concurrently; Pi 5 exclusively owns normal actuation; Alta independently evaluates control and safety. Thor may control the mower through the validated onboard command interface, primarily the Pi. |
| Thor detects a condition requiring stop | Thor can request protective stop through Pi 5, Alta, or both; onboard safe-stop paths stop motion and disengage PTO. Receiving a duplicate stop must not cause conflicting output commands. |
| Any single validated Hailo, Alta or Thor AI tier detects a qualifying hazard | That tier can independently trigger the protective stop; no requirement for agreement by another AI. |
| Validated stop source reports a hazard while another detector reports clear | Stop veto takes precedence; do not vote away the stop. |
| Hazard no longer detected but clearance uncertain or protective region not verified | Remain stopped with PTO OFF; absence of an AI box is not verified clearance. |
| Protective-stop hazard cleared by independently validated policy; all required conditions healthy | Thor automatically requests a fresh mission resume through the local interlocks, without operator intervention solely for the resolved protective hazard. |
| Any one required AI tier fails or produces unreliable/invalid required perception | Initiate a local safe stop and PTO disengagement; inhibit continued autonomous mowing despite two other healthy tiers. |
| Thor command conflicts with local safety inhibit | Local safety wins; no unauthorized motion/PTO and no bypass of an independent stop. |
| Thor supervision lost, including external link loss that makes Thor unreachable | Onboard controllers initiate local motion stop and PTO disengagement without a remote command; no continued mowing. |
| One required HaLow base station/path unavailable but another still provides verified Thor supervision | Initiate local motion stop and PTO disengagement; inhibit continued mowing. Preserve remaining path for stop/status/diagnostics only as applicable. |
| Pi fails | Alta independently requests/achieves safe motion stop, throttle idle and PTO disengagement; no continued mowing. |
| Alta fails | Pi independently requests/achieves safe motion stop, throttle idle and PTO disengagement; no continued mowing. |
| Recoverable fault / protective stop, engine safely running | Motion stopped, throttle idle, blade disengaged; leave engine idling if permitted by verified safeguards. |
| Either Pi or Alta independently declares critical emergency | CR-14 takes priority: request and verify safe motion stop, PTO disengagement and complete engine shutdown; inhibit starter, motion and PTO; no peer or Thor permission required. |
| Critical shutdown active; peer/Thor recovers or sends a restart/continue command | Preserve shutdown inhibit; no automatic engine or mission restart under the existing recoverable-fault policies. |
| Engine stopped after a recoverable interruption; validated restart prerequisites satisfied | Thor may initiate a fresh authorized automatic engine restart under CR-13; blade and motion remain inhibited until the separate full mission-resume checks are satisfied. |
| PARK or PTO-off unverified, unsafe area, E-stop/unresolved fault, engine state unknown | No automatic engine restart; report blocked prerequisites. |
| Both recover after peer fault | Automatically restore peer-fault authorization when validated; no manual reauthorization for that fault. CR-08 additionally permits Thor to initiate a fresh mission resume only once all required links/controllers and safeguards are verified. |
| Thor and both required AP paths return healthy after interruption | Restore the relevant communication authorization after checks; Thor automatically issues a new mission-resume command if all CR-08 conditions pass. |
| Independent active stop, unsafe surroundings or unverified safety state after recovery | Keep motion/PTO inhibited; automatic mission resumption must remain blocked. |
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

### WP-02B — Implement redundant physical sensing and independent sensor processing (CR-04)

- Produce a sensor coverage and dependency matrix for both boards from `spec/hardware.yaml`, `config/hardware.yaml`, local configuration overlays, the master architecture, `backend/src/drivers/sensors/`, `backend/src/services/sensor_manager.py`, navigation and safety sensor consumers, and `alta_imu/`. Identify device ownership, connected interfaces, calibration, health/freshness rules, and what is lost if either computer or individual sensor fails.
- Support a separate local IMU on each controller with a compatible driver and verified configuration. Continue allowing authenticated, time-stamped peer observations for comparison, while each stack can independently evaluate tilt and orientation from its own source. Preserve existing validated safety thresholds; do not invent mounting transforms, limits or measurements.
- Design the remaining redundant sensor acquisition architecture against the coverage matrix, including RTK positioning, cameras, obstacle sensing and physical output/actuation feedback where required. Record the proposed duplicate hardware, bus/pin/address needs, power and common dependencies; obtain qualified hardware review and owner confirmation of the exact equipment. Do not treat one shared physical device as independent redundant hardware.
- Implement consistent sensor validity, calibration, timestamps, status and discrepancy handling across both stacks, including independent local safety evaluation. Distinguish physical device failure, stale peer data, and conflicting sensor reports in telemetry. Do not automatically average or dismiss inconsistent safety-relevant inputs without a validated policy.
- Add board-specific driver and sensor-fusion tests, cross-controller data exchange tests, independent-sensor loss and disagreement tests, and a measured hardware acceptance checklist. Update the hardware registry and relevant configuration/documentation with verified hardware details only. Keep unverified capabilities disabled.

### WP-02C — Implement Thor supervisory command and dual-path stop delivery (CR-05)

- Inspect `backend/src/services/thor_link_service.py`, `config/thor_link.yaml`, the navigation/mission services and Thor strategist, `thor/` services and stereo result integration, the existing controller-link protocol and Alta program boundaries, the tractor command chokepoint and safety stop paths. Verify actual paths and interfaces against the checked-out source. Identify what is currently advisory, what routes accepted commands, and which external paths are only configured for one controller.
- Design one shared, supported supervisory command contract with validation, authentication, command identity, freshness, command ownership, mode/authorization, safe-direction handling, acknowledgement and outcome reporting. Implement both onboard ingress paths, with Pi prioritized for normal execution and Alta capable of directly initiating safe shutdown. Define ordinary-command handling during unhealthy/ambiguous authority states so CR-01 cannot be circumvented.
- Route Thor commands through each controller's validated local operational stack and existing safety gates; retain exclusive primary actuator ownership in healthy operation. Reject unsafe or stale motion/PTO commands, conflicting authority, and unsupported operations. Ensure a Thor stop can use either or both controller routes and does not get blocked behind ordinary traffic or require a remote peer to complete the local safe-stop request.
- Expose Thor connectivity, current command owner, accepted/rejected commands, stop request delivery, and independently verified stop outcome using the existing telemetry/API conventions. Keep the emergency-stop and other independent safety inhibits intact; preserve the existing remote-access/security rules unless separately amended. Review authenticated network exposure as part of the design.
- Add simulated integration, route-loss, duplicate-delivery, stale/replayed command, local safety-veto, and peer-fault tests. Validate command/stop priority and measured latency using the supported network topology before physical enablement. Do not claim the remote path is a guaranteed protective mechanism; preserve local independent stops and keep the mower disabled pending physical acceptance.

### WP-02D — Implement mandatory loss-of-Thor supervision stop (CR-06)

- Implement independent supervision-health evaluation on both onboard stacks using the validated Thor command/link contract, not simply network carrier or AP association. Ensure absence or expiry of required supervision causes local safe-stop initiation and inhibits motion and blade engagement, including autonomous mission commands.
- Reconcile the Thor connectivity service, local command gates, mission/navigation stop mechanisms, peer-link protocol, HaLow services and telemetry. Trace the actual network topology and provide a clear state for Thor unavailable versus individual AP/path unavailable. Do not conflate peer-link loss with external supervision loss.
- Define measurable, validated loss-detection, safe-stop and acknowledgement/outcome behavior. Prioritize local stop execution without waiting for failed external connectivity. Reject stale or replayed supervisory commands after a supervision interruption.
- Test Thor service/process loss, network outage, delayed/stale supervision and link interruption while both onboard controllers remain otherwise healthy. Verify motion stop and PTO OFF requests, physical safe-state evidence in hardware acceptance, and no autonomous continuation. Test both network paths and distinguish the pending individual-path policy from total supervision loss.
- Implement conditional automatic resumption under CR-08 only after the full recovery/safety checks are satisfied and verified; reconnection alone cannot restart movement or blades.

### WP-02E — Implement individual HaLow path fault gating (CR-07)

- Audit existing HaLow link monitoring, both onboard network services, Orange Pi 4 Pro and Pi Zero 2 W AP configurations and status interfaces, route/failover services, `backend/src/services/halow_link_service.py` (verify actual source path), Thor supervision health, and controller-link telemetry. Identify how the assigned links can be evaluated individually even when another route remains usable.
- Implement per-path health and identity in both operational stacks, with distinct states for each required AP, direct peer link and overall Thor supervisory path. Detect loss according to validated criteria; neither routing failover nor a successful ping through a different AP may clear the failed-path inhibit.
- Connect individual path failure to the validated local stop and PTO-off mechanisms, independently of whether the remaining path can reach Thor. Inhibit all ongoing mission motion and blade engagement until relevant faults are resolved. Keep local safety-stop delivery possible through either available command path; do not disable useful status or diagnostics solely because one route failed.
- Test loss of the Orange Pi AP while the Pi Zero route still reaches Thor, loss of the Pi Zero AP while the Orange Pi route still reaches Thor, both APs lost, fallback routing masking path failure, delayed/replayed health, and recovery/link flapping. Verify no single-link autonomous mowing, no false dual-link healthy state, no unapproved restart, and accurate per-path fault telemetry. Validate link detection and physical safe-stop latency with measured bench evidence, not invented thresholds.

### WP-03 — Implement automatic controller-fault recovery

- Update the peer state machine and recovery behavior on both controllers; remove the old requirement for operator rearm solely on peer recovery.
- Require current authenticated peer health evidence, validated ownership, and resolved relevant fault conditions before restoring the peer authorization gate. Reject stale/replayed heartbeat data and ambiguous state.
- Separate peer-fault recovery from explicit E-stop and other stop reasons, including persistence and restart behavior. Never globally clear a safety latch merely because the peer is back.
- Report peer fault, recovery in progress, blocked recovery, and automatic authorization restoration accurately through relevant API, telemetry and UI. Starting points: `backend/src/api/routers/controllers.py`, controller telemetry, and frontend controller-related stores/views. Do not remove other safety controls or conflate readiness with a blade or motion command.
- Implement CR-08 conditional automatic mission resumption as the separate Thor-led recovery operation described in WP-03A, not a side effect of peer-fault clearance.

### WP-03A — Implement conditional automatic mission resumption (CR-08)

- Audit the current mission state machine, Thor command path, navigation/mission service and scheduling/persistence behavior, peer/HaLow/Thor health gates, E-stop, operator attestation and blade authorization checks. Reconcile existing rules with the owner-confirmed target through the repository's governing amendment procedures; report any unresolved protective requirement rather than bypassing it.
- Preserve an interrupted mission and its progress separately from a manual cancellation or an unrelated safety stop. Reconcile a current valid plan and pose on both controllers with Thor before a fresh resume command is considered. Keep readiness distinct from actual physical motion and PTO.
- Implement recovery checks across both onboard stacks, both assigned HaLow paths, Thor supervision, exclusive actuator ownership and required safety mechanisms. Do not treat unknown, stale or disagreement states as recovery success. Ensure independent stop reasons remain effective, including a new fault arising during recovery.
- Establish how Thor requests a fresh resume of the interrupted mission only when all verified safety gates pass; no operator reauthorization solely for the recovered controller/communication fault. The authorized onboard stack still evaluates the local interlocks. Never replay pre-fault motion or PTO commands. If the engine has stopped, use the separately validated CR-13 engine-restart operation only when eligible.
- Implement a fail-closed blocked-resume state with observable reasons, including insufficient protective coverage, changed surroundings, invalid mission/pose, active other stops and unresolved operator attestation/safety requirements. Do not weaken existing physical safety mechanisms to achieve automatic restart. Leave real-machine automatic resumption disabled until qualified hardware and safeguarding validation is complete.
- Add recovery/resume state tests across Thor, both controllers and both physical radio paths. Exercise positive conditional resumption in simulation, transitional fault/recovery cases, renewed obstruction, explicit E-stop or mission cancellation, stale commands, invalid mission and incomplete physical safety evidence. Record blocking conditions and required hardware acceptance evidence.

### WP-03B — Implement independent AI hazard-stop requests and validation gates (CR-09)

- Audit current detection flow from `backend/src/services/camera_stream_service.py`, Hailo driver/decoder and detection service, `alta_npu/` and peer detector service, `thor/stereo_sense/`, Thor ingestion/vision obstacle guard, `backend/src/safety/obstacle_stop.py`, safety triggers and tractor stop/gate services. Verify actual names and paths against the checkout. Identify existing advisory contracts, authoritative obstacle sensors, source health/freshness rules, and safety-related release criteria.
- Define an independent validated hazard-stop request interface for each of the three AI tiers, with source and model identity, hazard classification/condition, freshness and reason, supported by shared contract tests. Route local Hailo/Alta stop requests through their own safety stacks and remote Thor requests through its validated Pi and/or Alta control path.
- Integrate qualifying requests into the local protective stop pipeline with veto precedence over normal commands, not majority voting or averaging away a hazard. Keep physical command ownership coherent and ensure duplicate/concurrent requests are handled safely. Do not provide an AI route for clearing an independent stop or bypassing the safety gates.
- Preserve advisory versus validated/eligible source distinction, and the existing non-AI protective safeguards. The coding agent must not change model confidence thresholds, force a release pass, infer clearance from no detections, or claim the installed model is stop-grade without evidence. Keep any hardware/real-operation safety authority disabled until qualifying validation, including the existing `experiments/release/RULE.md` where applicable, and an independent protective-system hardware acceptance review.
- Report detector availability, model/source qualification, hazard stop request, active stop reason and actual safe-state evidence separately. Implement the confirmed mandatory tier-health stop rule in CR-10 and independently verified hazard clearance/resumption policy under CR-11; treat perception-only fault recovery/resume as unresolved rather than assuming automatic clearance or degraded operation.
- Exercise independent stop injection for each source in isolation with the others healthy/clear, concurrent/duplicate stop requests, stale/invalid advisory messages, network loss, and a Thor continuation command during a local stop. Demonstrate local safety vetoes and no unauthorized restart. Software simulations do not establish physical protection; record remaining model, hardware and safeguarding validation blockers.

### WP-03C — Implement required AI-tier health gates (CR-10)

- Audit and extend per-tier health reporting in the Hailo camera/inference service, Alta NPU service and peer detection receiver, Thor perception/service link and the local safety/tractor gates; trace input validity, actual processing activity, model qualification, output freshness and monitoring independent of the failed service. Verify names and paths in the current checkout.
- Define a common tier-health contract preserving source identity, model qualification, input/output validity, freshness, and fault reason. Assess and validate per-tier health and response criteria; distinguish valid no-object frames from absent/invalid data. Do not require an unvalidated model to furnish a false safety health signal.
- Require independently verified operational/valid status of all three required perception tiers for healthy autonomous-operation permission. Feed loss/unreliability of any one required tier into the local stop/inhibit mechanism on the onboard controllers, irrespective of the other tiers' results; preserve the independent physical-stop and communication-loss rules.
- Report tier-specific faults and separate hazard stop reasons, healthy/degraded readiness and physical stop outcome. Add fault-injection cases for stopped inference, healthy process with stalled output, missing/obscured input, stale/replayed data, failed model load, loss of eligibility, and Thor inference failure despite a healthy Thor network connection.
- Keep perception-only fault recovery separate from CR-08 until the owner confirms those additional resume rules. Hazard-triggered protective-stop recovery is specified in CR-11. Do not automatically clear or resume merely because a failed tier restarts. Keep unverified physical protection disabled; use simulation and qualified bench/field validation to establish coverage and measured safe response.

### WP-03D — Implement validated protective-hazard clearance and automatic mission resume (CR-11)

- Audit the protective-stop source/reason representation, obstacle and perception services, local interlocks, persistent safety state, Thor supervisor and mission-resume flow (WP-03A through WP-03C). Determine how to distinguish a protective-hazard stop from a manual E-stop, an unrelated fault, and a mission cancellation without weakening any existing safeguard.
- Write a qualified protective-clearance validation plan before permitting real-machine automatic resumption. Cover positive safe-area evidence, blind/occluded regions, tracked objects disappearing or reappearing, current protective sensor availability, safe movement and blade re-engagement conditions, and machine-specific measured protective coverage and stopping behavior. Do not implement a timeout or no-detection shortcut as clearance.
- Model the protective-hazard stop, blocked/uncertain clearance, verified clearance, and fresh Thor-led resume request as distinct state transitions. Permit removal only of the resolved protective-hazard inhibit according to the validated policy; preserve other inhibits, independent vetoes, manual E-stop state and cancellation. Ensure renewed hazards stop the mower during recovery as well as operation.
- Gate automatic resumption on all CR-08 and CR-11 prerequisites: healthy required controllers, links and perception systems, qualified current clearance, supported mission state, all relevant interlocks and a fresh valid Thor resume command. Do not restart based on disappearance of an object, raw detector confidence, reconnect, or generic clear-stop command alone.
- Add isolated simulation tests and qualified controlled hardware acceptance criteria. Use nonhuman test fixtures and established safeguarded procedures for physical verification, not exposure of people or animals to the running machine. Explicitly report validation gaps and keep actual autonomous restart disabled until adequate protection is demonstrated.

### WP-03E — Apply recoverable-stop engine/throttle policy (CR-12)

- Review tractor stop/actuator services, redundant throttle path, engine-running indication, relay configuration, existing OEM interlocks and engine-control rulings. Define a recoverable-stop command/state distinct from an engine shutdown or severe protective fault.
- Make recoverable-stop paths consistently request neutral/safe motion, throttle idle and PTO OFF while preserving safe permitted engine idle. Report actual output/engine evidence and keep unresolved conditions inhibited. Do not invent engine-running thresholds or use a command as physical-state proof.
- Preserve all independent emergency/engine shutdown safeguards. Automatic engine restart is governed separately by CR-13; do not assume the engine-kill relay or starter path is operational. CR-14 confirms both boards' independent critical shutdown authority; verify the actual physical engine-stop path before claiming support.
- Test recoverable controller, radio, Thor, perception and hazard stop paths for throttle-idle and blade-off requests; simulate an engine that stalls, engine-state uncertainty, and independent severe-fault overrides. No unqualified automatic cranking or commanded motion/PTO against safety interlocks. Verify actual safe states in qualified hardware acceptance before enabling the physical mower.

### WP-03F — Design and implement qualified automatic engine restart (CR-13)

- Review `config/tractor.yaml`, `spec/hardware.yaml`, actual engine/relay/actuator drivers, the tractor control service and gates, Thor command path, operator UI and safety documentation, existing R4/manual-start assumptions and prior start/stop feasibility documents. Identify absent starter actuation, PARK motion capability and safe-state feedback before making implementation assumptions.
- Establish a manufacturer-compatible restart hardware and safety design with qualified review. Verify normal OEM interlock behavior according to the correct Toro manual; do not bypass or simulate safety switches. Confirm actual mechanical PARK and PTO-off evidence, engine-state feedback, start command authority, protected-area clearance and foreseeable failure behavior. Unresolved hardware or safeguarding conditions block any physical engine restart.
- Implement a separate simulated restart command/state machine and control contract with explicit eligibility, exclusive authorized output ownership, OEM-defined limits and fault reporting. Require all relevant engine, actuation, recovery and protective interlocks before issuing a restart request; reject stale/duplicate commands, already-running engine, uncertain conditions, active independent fault, or interrupted authorization. Do not equate starter acknowledgement with successful engine operation.
- Maintain motion/PTO inhibition during restart and until separate fresh mission-resume authorization under CR-08/CR-11. Test simulated restart success, failed attempt, uncertain engine feedback, invalid physical PARK/PTO state, stale/replayed commands, interrupted supervision, failed controller, and independent E-stop/critical fault. Derive hardware acceptance from the verified OEM documentation and qualified safeguarding design; do not energize the real starter in development or enable remote restart before acceptance.

### WP-03G — Engineer independent critical-emergency engine shutdown (CR-14)

- Audit the actual engine-stop and ignition-related interfaces, power domains, existing OEM interlocks, independent stop mechanisms, current control gates, and board-specific access. Identify whether the two computers can actually achieve the required safe state when either peer is unavailable, and document any common-cause or shared-output limitations.
- Establish a qualified machinery safety design and documented fault-classification policy covering critical engine shutdown, recoverable idle, verified feedback, shutdown priority and safe response if engine power loss affects other stopping functions. Preserve OEM protections, and do not infer live wiring or override existing safety switches.
- Model separate critical shutdown and latched inhibit states across both redundant software stacks, with independent requests, idempotent handling, persistent fault reporting, and exclusion of starter/motion/PTO commands. Make the critical shutdown decision independent of Thor and the peer. Do not clear the inhibit through ordinary recovery or restart logic.
- Add simulated fault-injection tests for each controller declaring shutdown with its peer unavailable, simultaneous shutdown, concurrent start/continue requests, loss of shutdown feedback, reboot/reconnection, and shared failures. Require qualified safeguarded hardware acceptance before enabling physical output; verify actual machine/engine safe state and timing, not merely acknowledged commands. Critical-emergency reset/restart policy remains pending.

### WP-04 — Verification and deliverables

Use repository-native tests in `tests/unit/`, `tests/integration/`, `tests/contract/`, appropriate Alta-side tests, and frontend tests. Add cases for unsafe failure paths, not just success.

| Test | Minimum acceptable outcome |
|---|---|
| Healthy pair | Both onboard stacks run concurrently and independently evaluate control and safety; Pi is the sole normal physical actuation authority. |
| Pi process unavailable / complete Pi health loss | Alta independently requests safe stop, throttle idle and PTO OFF without waiting for Pi. |
| Alta unavailable | Pi independently requests safe stop, throttle idle and PTO OFF without waiting for Alta. |
| Redundant stack parity / independent process failure | Both stacks execute required control, navigation, safety, and monitoring logic on their respective boards; loss of either backend does not prevent the other's safe-stop decision. |
| Independent local IMU on each board | Each controller obtains and evaluates its own calibrated IMU data without relying on the peer; independent source loss is reported and handled according to the verified safety policy. |
| Sensor redundancy and disagreement | Sensor sources and acquisition paths are genuinely independent for the claimed function; loss, stale data or conflicting measurements do not produce false safe/healthy state. |
| Peer-only sensor or mission-state source unavailable | Missing input is reported; no fabricated data, false readiness or dependence on the failed peer for safe stop. |
| Stale mission/authorization state or disagreement | No competing physical actuation; recovery does not restore authority until validated. |
| Thor normal command through primary / alternate ingress | Only the authorized onboard controller executes physical motion; the redundant ingress does not permit competing writes or bypass local gates. |
| Thor stop through Pi only, Alta only, and both | Each supported path independently requests stop and PTO OFF; duplicate requests are safe and actual stop outcome is not inferred from network ACK. |
| Validated Hailo alone detects qualifying hazard | Independent local stop and PTO OFF request; no vote or Thor confirmation needed. |
| Validated Alta NPU alone detects qualifying hazard | Independent local stop and PTO OFF request; no vote or Pi/Thor permission needed. |
| Validated Thor alone detects qualifying hazard | Can request stop via Pi, Alta, or both; local safety execution remains independent. |
| One detector hazards, another reports clear / Thor requests continuation | Valid hazard veto prevails; no model votes or clears the unrelated stop. |
| Detector unvalidated, input stale/unknown, or obscured sensor | No false claim of stop-grade protection or verified clearance; apply the required-tier health inhibit/stop when operation is not valid. |
| Hailo inference fails while Alta and Thor remain healthy | Stop motion and disengage PTO; do not continue mowing using the surviving models. |
| Alta NPU inference fails while Hailo and Thor remain healthy | Same mandatory stop; no degraded two-tier permission. |
| Thor inference fails but supervisory connection and both onboard models remain healthy | Same mandatory stop; network availability does not establish perception health. |
| Process alive but inference output stalls / camera input invalid | Detect validated tier-health failure; stop and report cause; never infer clear from missing or stale results. |
| Failed inference tier recovers while independent hazard/stop remains | Do not clear the independent stop or restart merely because the tier is healthy again. |
| Hazard goes out of view / camera obstructed / protective area unclear | Stay stopped; no restart or blade engagement based on missing detections or elapsed time. |
| Protective hazard independently verified clear and all validated restart safeguards pass | Thor automatically requests fresh mission resumption; no operator intervention solely for the resolved protective hazard. |
| Hazard returns during resume, required sensor becomes invalid, or separate stop remains active | Preserve or renew protective stop; inhibit motion/PTO. |
| Independent operator E-stop or cancelled mission persists after verified hazard clearance | Never automatically clear that stop or restart the cancelled mission. |
| Thor delayed, duplicated, stale or invalid command | No unauthorized actuation or clearing of safety inhibits; ordinary command replay cannot undo an active stop. |
| Orange Pi HaLow AP/path unavailable, Pi Zero route healthy | Mower requests local motion stop and PTO OFF; alternate Thor reachability does not authorize continued mowing. |
| Pi Zero HaLow AP/path unavailable, Orange Pi route healthy | Same safe-stop response; report failed AP/path separately from the still-healthy Thor route. |
| Fallback routing / intermittent path recovery | No false healthy-pair state, silent clearance of separate inhibits, or unapproved motion restart. |
| Thor connection unavailable with both onboard controllers healthy | Independent onboard loss detection initiates motion stop and blade disengagement; no local-autonomous continuation. |
| Stale supervisory command after loss of Thor | Motion remains inhibited and PTO OFF until the appropriate recovery policy and interlocks are satisfied; stale commands cannot restart the machine. |
| Both alive but Ethernet link partitioned | Neither side continues autonomous mowing; no conflicting commands. |
| Stale, replayed, invalid or missing heartbeat | No false healthy state or false recovery. |
| Stop output write fails or physical safe state is unknown | Fault remains visible; no false safe confirmation or motion permission. |
| Peer returns healthy | Peer-fault authorization restores automatically after checks; no manual reauthorization required. |
| All controllers/links/Thor recovered, interrupted mission remains valid and all verified safety/restart checks pass | Thor automatically initiates a fresh mission-resume command through the authorized onboard stack; no operator intervention solely for the recovered controller/communication fault. |
| Reconnection alone, missing/uncertain sensor or safety evidence, person/obstacle, active independent stop, or new fault | No automatic motion or blade re-engagement; blocked recovery/resumption reason reported. |
| Operator cancels mission or issues E-stop during fault/recovery | Never automatically restart that cancelled or independently stopped mission merely because communication returns. |
| Operator E-stop or independent fault active during peer recovery | Independent inhibit is not cleared by peer recovery. |
| Repeated peer flapping / reboot / out-of-order messages | No unauthorized motion, competing command ownership or premature permission. |
| Both controllers fail / common power failure | Document uncovered risks; do not label software-only behavior as independently protected. |
| Recoverable stop with engine running | Request/verify stopped motion, idle throttle and PTO OFF; engine stays idling only where safe and permitted. |
| Engine stalls during recoverable stop and verified restart prerequisites pass | Authorized CR-13 automatic restart may be requested; keep motion/PTO inhibited during restart. |
| Engine state uncertain, PARK/PTO not verified, unsafe area or active independent stop | Block automatic engine restart; report the missing prerequisite and maintain movement/PTO inhibits. |
| Failed or duplicate engine restart request / unverified engine-running feedback | Bound attempts to verified OEM limits, avoid competing or repeated starter activity, and do not falsely report engine-running state or resume mowing. |
| Pi alone declares a critical shutdown / Alta unavailable | Independent CR-14 shutdown request; motion/PTO/starter inhibits persist and actual engine-off and stopped conditions require verification. |
| Alta alone declares a critical shutdown / Pi unavailable | Same independent CR-14 shutdown capability; no Pi or Thor permission needed. |
| Duplicate/simultaneous critical shutdown requests, competing start/continue command | Shutdown veto wins; no competing output ownership, starter activation or blade engagement. |
| Critical shutdown output/feedback failure or reboot/reconnection | Retain critical inhibit; report uncertainty or failed safe-state verification; no automatic restart. |
| Disabled platform / simulation | No commands go to the real mower; disabled-by-default behavior preserved. |

Simulation and software tests do not prove physical stopping or blade disengagement. Qualified bench and hardware acceptance work must explicitly demonstrate actual lever/motion, throttle-idle, PTO and critical engine-shutdown safe states, timing, failure responses, and safe power-loss behavior with validated protective mechanisms before enabling a physical mower. Use measured values rather than invented thresholds.

**Delivery:** provide the code changes, tests and results, revised master architecture and related rules/contracts, updated hardware registry where applicable, operator-visible state explanation, documented blockers and residual risks, and a precise list of what remains physically unverified. Append the relevant change to `memory/agent_journal.md`. Follow the project's CI rules. Do not deploy to live boards.

## 3. Remaining architectural review — proposals, not implementation instructions

These items will be converted to requirements and work packages only after the owner's decisions.

| ID | Area | Proposal / unresolved design |
|---|---|---|
| AR-01 | Redundant actuation | Throttle redundancy is confirmed; validate steering/throttle servo multiplexer arbitration, independent PTO control and physical feedback with the hardware review. |
| AR-02 | Physical safeguards | CR-14 confirms independent critical-emergency engine shutdown authority on both controllers; qualify fault classes, physical stop paths and safe-state feedback. Revisit common-cause failure, independent hardware watchdog and physical emergency stop; existing owner decisions on these mechanisms remain unchanged until explicitly revised. Preserve OEM interlocks. |
| AR-08 | Redundant stack dependencies | Full software-stack and physical sensor redundancy are confirmed (including independent local IMUs); finalize exact sensor inventory, duplicate devices, accelerator-specific capabilities, resource ownership, and remaining hardware single points of failure. |
| AR-09 | Thor link-loss policy | Loss of Thor supervision (CR-06) and either required AP/link (CR-07) require stop and PTO OFF even if an alternate route survives. Conditional automatic mission resumption is confirmed by CR-08; validate link-health and stop timing and recovery/safeguarding evidence. |
| AR-03 | Recovery | CR-08 confirms automatic mission resumption by Thor after controller/communication restoration and passed safety checks. Resolve implementation verification, existing attestation/authorization conflicts, perception-only fault recovery, and separately approved critical shutdown reset/restart eligibility; do not bypass safeguards. |
| AR-04 | Perception | Thor supervisory control and independent AI veto authority across all three tiers are confirmed (CR-05, CR-09). Evaluate independent outdoor obstacle sensing, ground/cut-line models, blind zones and local multisensor protection. Keep current detectors advisory until validated. All three tier-health requirements and mandatory stop on individual failure are confirmed by CR-10; CR-11 confirms automatic resumption after independently verified hazard clearance; clarify perception-only fault recovery/resume policy and validate protective clearance coverage. |
| AR-05 | Navigation | Evaluate wheel-speed and steering feedback, heading and sensor fusion, measured stopping distance and geofence margins. |
| AR-06 | Communications | Evaluate MM8108 upgrades at both radio endpoints, separate channels, traffic priority, actual link capacity and stereo relay budget. |
| AR-07 | Cybersecurity | Evaluate network isolation and authentication; existing owner authentication rule remains unchanged pending decision. |

## 4. Confirmed requirements log

| Date | Requirement |
|---|---|
| 2027-01-01 | CR-01: Pi 5 primary; Pi and Alta both capable of steering, throttle, and blade PTO control. Either must independently stop movement, idle throttle, and disengage blades when the other fails. |
| 2027-01-01 | CR-02: No manual reauthorization required solely for a recovered peer-controller fault. Conditional mission resumption is addressed by CR-08. |
| 2027-01-01 | CR-03: The owner confirms both onboard computers must run the full operational software stack correctly, with independent control and safety execution. The Pi 5 remains the primary physical actuator authority during healthy operation. |
| 2027-01-01 | CR-04: Owner confirms extending redundancy to physical sensors, including independent local IMUs on both onboard computers, independent processing of sensor data, and design review of the remaining redundant sensor hardware/acquisition paths. |
| 2027-01-01 | CR-05: Thor has full supervisory command authority routed through Pi 5 primarily and/or the Alta; if Thor detects a problem it must be able to request motion stop and blade disengagement through either or both onboard controllers. Local safety vetoes and exclusive physical actuator ownership remain in force. |
| 2027-01-01 | CR-06: Owner requires motion stop and blade disengagement on loss of communication with Thor even when Pi and Alta remain healthy. See CR-07 and CR-08 for single-path loss and recovery. |
| 2027-01-01 | CR-07: Owner confirms loss of either required HaLow base station/link must stop motion and disengage blades, even if the other link still provides communication with Thor. |
| 2027-01-01 | CR-08: Owner confirms Thor should automatically resume an interrupted mowing mission after all required controllers and connections recover and safety checks pass, without operator intervention solely for that recovered controller/communication fault. |
| 2027-01-01 | CR-09: Owner confirms Hailo-8L, Alta NPU and Thor should each independently trigger a protective stop on a qualifying hazard, without consensus or approval from the other AI tiers, following validation. |
| 2027-01-01 | CR-10: Owner confirms that failure or unreliable operation of any one required AI perception tier must stop the mower and disengage blades, even if the other two tiers remain operational. |
| 2027-01-01 | CR-11: Owner confirms Thor should automatically resume following a hazard-triggered protective stop only when the area is reliably verified safe and all recovery conditions pass; no manual intervention solely for the resolved protective hazard. |
| 2027-01-01 | CR-12: Owner confirms the engine should remain safely idling during recoverable stops, with mower movement stopped and blades disengaged, to support resumption without an engine restart. Automatic engine restart is subsequently addressed by CR-13. |
| 2027-01-01 | CR-13: Owner rejects the manual-only engine restart restriction and requires automatic engine restart capability. Severe-fault engine shutdown authority subsequently confirmed by CR-14; restart eligibility after critical shutdown remains a separate pending decision. |

Continue adding owner-confirmed changes as numbered requirements, implementation work packages, and measurable acceptance criteria. Do not convert speculative recommendations into implementation requirements. Keep the original master architecture unchanged until the review is complete and the authorized changes are implemented and verified.
| 2027-01-01 | CR-14: Owner confirms Pi 5 and Libre Alta must each independently have complete engine shutdown authority in a critical emergency, alongside motion stop and blade disengagement. Critical shutdown overrides the recoverable-idle and restart policies; physical qualification and separate critical reset/restart policy remain required. |
