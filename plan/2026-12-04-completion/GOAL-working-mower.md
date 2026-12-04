<!-- BEGIN GOAL PROMPT -->
# GOAL — LawnBerry Pi: from the merged trunk to a working, signed-off autonomous mower

## How to use this file

Paste this entire file into a fresh agent session as the goal prompt. It is self-contained: the
starting state, what "done" means, the order of work, the acceptance criteria, and the rules.
Do not edit it during execution. Record every result in
`plan/2026-12-04-completion/RESULTS.md` (append-only; create it on the first step).

Work from a fresh worktree off the latest `origin/main`, for example
`git worktree add ../lawnberry-pi-goal -b goal/<package> origin/main`. The main checkout,
`/home/kp/thordrive/lawnberry-pi`, carries other sessions' branches and uncommitted work: never
reset, stash or commit it.

## Starting state (2026-12-04)

- `main` is `3cce1b8` (PR #22). It holds one trunk: the alignment work, the HaLow link monitor,
  the RTK base tooling, the #19/#20 features ported under owner decisions D1-D8, the base-station
  CAD and the mount set. #19 and #20 are closed as superseded.
- **Everything is SIM- and CAD-verified only.** Nothing has been driven, printed, deployed or
  measured on hardware.
- **Read first, in full:**
  - `plan/2026-12-04-completion/STATUS.md`: what landed, open owner decisions, found-not-fixed
    items, and what needs the machine;
  - `plan/2026-11-22-alignment/00-decisions.md` and `01-requirements-register.md`;
  - `.specify/memory/constitution.md` (7.0.0);
  - `docs/tractor-acceptance-criteria.md` and `docs/production-readiness-validation.md`.
- **The deployed Pi** (`/apps/lawnberry-pi`, systemd) is at `8547cb1` with 16 uncommitted local
  changes (issue #15). Category B of that issue (ultrasonic disabled for a GPIO conflict) is moot
  under D4, which removed the ultrasonics, but this has not been confirmed on the device.
- **SSH hosts:** `pi` (192.168.1.31) and `192.168.5.63` are configured. Neither answered on
  2026-12-04.
- **Known gaps:**
  - The rover's correction unit (`rtk-corrections.service`, `str2str` from the RTK2GO caster)
    exists only on the Pi.
  - The base-station mast is calculated only up to the dock for a 35 m/s gust; the box-to-clamp
    interface and the post clamp are unchecked for its 41 N m twist. Until step 1.2 closes that,
    the mast comes down ahead of high winds.
  - **The deployed Pi cannot reach its I2C devices.** `/boot/firmware/config.txt` has
    `dtparam=i2c_arm=off` because GPIO3 (SCL1) is the HaLow card's WAKE line, so there is no
    `/dev/i2c-1`. The PCA9685 servo board (0x41), the INA3221 (0x40), the ToF sensors and the BME280
    are configured on bus 1 and unreachable; the backend reports the `servo_bus` interlock and
    refuses lever and throttle commands (`docs/tractor-platform.md`, open decision 17).
  - **Header pins already taken or doubled** (`spec/hardware.yaml`, enforced by
    `scripts/check_hardware_pin_conflicts.py`): the HaLow card owns GPIO 3, 4, 5 (its RESET line,
    the old starter-relay placeholder), 9, 10, 11 and 25. GPIO12 is both the right ToF interrupt and
    UART4 TXD for the BNO085 (open decision 16). The relay pins are unassigned, so the backend keeps
    the tractor platform disabled (open decision 5).
  - Detector HEF compile and deployment gate are pending on the workshop box; the Cosmos models
    return HF 403.

## Objective: what "completed and working" means

The project is complete when all of the following hold, each with recorded evidence:

1. **Decisions:** every owner decision that blocks acceptance has an answer recorded in
   `00-decisions.md`. Code, config, constitution and dashboard all match those answers, through a
   merged PR.
2. **Deployment:**
   - the mower Pi (and the Libre Alta) runs a tagged `main` from a clean tree;
   - issue #15 is resolved with evidence;
   - every service is healthy;
   - the rover correction unit is in the repository.
3. **Readiness:** `docs/production-readiness-validation.md` §1-10 are checked on the device, with
   evidence for every item.
4. **Safety:** `docs/tractor-acceptance-criteria.md` items 1-12 are signed off in its Sign-off
   table, each with date, operator and **measured values**. Each passes against a threshold the
   owner set before the measurement was taken.
5. **RTK and radio:**
   - the rover reads GGA fix quality 4 (RTK fixed) at every corner of the mowing area, from the
     correction source the owner chose;
   - the HaLow link meets the acceptance in
     `hardware/halow/alta-pi/GOAL-halow-stable-mow-link.md`: ≥500 kbit/s UDP both ways, 10 Hz
     ping with 0 % loss, RTT < 500 ms at 300-400 m.
6. **Base station:** the base station is printed, installed on the 3¾ in square post and
   verified (fit, hinges, clips, dock), and the RTK base is surveyed, locked and publishing.
7. **Perception:** the obstacle detector is deployed on the Hailo-8L after passing the deployment
   gate in `docs/ai-training-pipeline.md`, with on-device latency and detection results measured.
8. **Field:** supervised field trials pass the owner's field acceptance. The minimum, set in
   Phase 0: a full autonomous mow of the agreed area at or above the agreed coverage, zero
   boundary or exclusion-zone breaches, and every injected fault reaching a safe state within the
   signed-off time.
9. **Release:**
   - CI is green and the release is tagged;
   - operator documentation matches the shipped behaviour;
   - `STATUS.md` lists no open blocker, except items the owner explicitly deferred in writing.

## Non-negotiable rules

- **Measured, not inferred.** No acceptance item passes on simulation, unit-test or reasoning
  evidence. Record the measured values, not only pass/fail. Never change a threshold, a test or a
  limit to make a result pass. A failed safety item stops forward progress: record it, fix the
  root cause, and re-run from that item.
- **Never guess an owner decision.** Ask with the `ask` tool: concrete options, each option's
  consequence, and your recommendation preselected. Record the answer and its date in
  `00-decisions.md` before acting on it. Until a decision is made, the dashboard shows the
  feature as "not decided" or "not fitted".
- **Physical steps are the operator's.** For each one, prepare a runbook: preconditions,
  commands, the expected observation, and a blank results row. Then wait for the operator's
  report and record exactly what they measured. Never fabricate output, timings or photos.
- **Mower safety for every powered test:**
  - an operator at the OEM controls, with the E-stop in reach;
  - the OEM controls always override software;
  - no blade in reverse;
  - nobody in the mowing area during autonomous runs, and nobody in line with the deck discharge
    whenever the blade can turn.
- **Escalation ladder.** Every powered test names its stage, and a stage starts only after the
  previous stage's results for the same item are recorded and pass. A failure drops back to the
  stage where it can be reproduced safely.
  1. **Stage 1, engine off:** drive wheels lifted clear on rated stands; blade disconnected.
     Electrical and command paths only.
  2. **Stage 2, engine idling:** drive wheels still lifted clear on rated stands (blocking them is
     not enough once a lever leaves neutral); blade disconnected.
  3. **Stage 3, fault injection under load:** engine running, levers off neutral, throttle above
     idle, drive wheels still lifted clear. The blade is engaged only where the owner-approved
     electrical path of acceptance §12 exists, with the deck guarded and nobody in the discharge
     zone. Otherwise it stays disconnected and the result says so.
  4. **Stage 4, open ground:** only after the stage 3 result for the same item passes.
- **Code workflow:**
  - one branch per work package, from the current `main`;
  - tests first for every behaviour change;
  - `SIM_MODE=1` for all pytest, and only the exact value `1` means simulation;
  - `ruff check .` and `ruff format --check .` clean (never black);
  - frontend `type-check`, `vitest` and Playwright e2e green;
  - TODOs in the form `TODO(vX): ... - Issue #NNN`;
  - Conventional Commits;
  - a PR to `main`, merged only on green CI.
- **Graph checks:**
  - Run GitNexus `impact` before editing any symbol.
  - `detect-changes` does not terminate on this index (one changed symbol runs past 180 s).
    Gate PRs instead on per-symbol `impact --uid --summary-only` for every changed function,
    method and class, as recorded in the PR #22 comment. Review every HIGH or CRITICAL symbol
    against its tests.
- **Workstation limits:**
  - a 64 GB Strata model server runs on this machine: cap Node heaps (≤20 GB) and never touch it;
  - run Vitest in only one worktree at a time (the `node_modules` symlink is shared);
  - never push to `main` directly.
- **Device changes:**
  - Before changing anything on a device, capture its state: git status, diff, unit files,
    configs. Commit that to an evidence branch or under `verification_artifacts/`.
  - Run `systemd/install_services.sh --dry-run` before any install.
  - Deploy only a tagged commit.
- **Delegation:**
  - Use subagents for independent work packages, each owning disjoint files.
  - One integrator merges and runs the full backend and frontend suites at each join.
  - Subagents never push, merge or deploy.

## Phases

Work the phases in order. A phase starts only when the previous phase's acceptance is met.
Within a phase, run independent steps in parallel.

### Phase 0 — Owner decision gate (blocking)

| Step | Action | Acceptance |
|---|---|---|
| 0.1 | **Ratify the constitution.** Ask the owner to ratify or overrule C-12 (the replacement blade interlocks), C-07 (one telemetry rate, 5 Hz minimum) and C-10 (Python 3.12). Amend the constitution per its own procedure, with a version bump and a sync report. | Answers recorded; constitution amended; pending-ratification note removed. |
| 0.2 | **Software scope decisions.** Ask for: D-15 (authentication on/off; finish rows F54-F60); the starter (D6 press-and-hold vs the 2026-10-31 manual-key-only scope); PTO wiring conflict C1 (software engage per D2 vs permit-only contacts); throttle host on a dead Pi (the Alta cannot write the Pi's PCA9685); `RETURN_HOME` executor (finish F32); SD-3 (resume after a Thor link blip); `apply_to_manual` stand-down of a command already in force; obstacle hold in reverse; PCA9685 brown-out recovery; RTK policy (require a known-fresh correction age, or only reject a known-stale one); battery thresholds (C-29). | One recorded answer per item. |
| 0.3 | **Hardware decisions.** Ask for register items D-01 and D-03..D-10: engine-kill contact; PTO second contact; seat/operator-presence circuit; attestation wording; starter lockout; lever self-centring; engine-running signal; Pi-Alta transport; relay and MG995 supply. Also: converter makes, and the mower's serial number. | One recorded answer per item, or a named owner action with a date. |
| 0.4 | **Bus and pin plan** (blocks Phase 3). I2C1 is off on the deployed Pi and several header pins are taken or doubled (see Known gaps). First work out the feasible options against the pin registry: another Pi 5 I2C controller on free pins; the Libre Alta's I2C bus (this also bears on the dead-Pi throttle decision in 0.2); a USB-I2C bridge; moving the HaLow WAKE line. Then ask where the PCA9685 servo board and the I2C sensors (INA3221, ToF, BME280) will live, giving each option's consequence. Also ask for the relay GPIO pins and a single role for GPIO12 (open decisions 5 and 16). | Answers recorded; the pin plan passes `scripts/check_hardware_pin_conflicts.py` with no waiver left on any pin in use. |
| 0.5 | **Acceptance thresholds**, set before any measurement: the software-failsafe fault-to-safe-state time (acceptance §1); the per-actuator latency limits (§4); the field acceptance (mowing area, minimum coverage %, maximum position error, which faults are injected); the RTK correction source (own base vs RTK2GO). | Thresholds recorded in `tractor-acceptance-criteria.md` and `RESULTS.md`. |
| 0.6 | **Encode every answer** in code, config, docs and the dashboard; pin each one with a test. | PR merged with green CI; `STATUS.md` updated. |

### Phase 1 — Software completion for the decided scope

| Step | Action | Acceptance |
|---|---|---|
| 1.1 | **Implement what Phase 0 decided.** Possible items: auth gating (F54-F60) if auth is on; the starter relay path or its removal; the Alta throttle host; the F32 return-home executor; brown-out re-init; the SD-3 resume policy; the `apply_to_manual` stand-down. | Each has a test that failed before the change and passes after; CI green. |
| 1.2 | **Close the found-not-fixed items in `STATUS.md`:** compare the Thor link geofence with the saved map boundary; add a REST route for Thor link status; apply `rtk_max_correction_age_s` without a restart, or document the restart; check the box-to-clamp interface and the post clamp for the mast's 41 N m wind twist, with a calculated margin of at least 2 (the dock's own rule) or a redesign through the probes. | Each closed with evidence, or deferred by the owner in writing. |
| 1.3 | **Write the field runbooks** (operator procedures with result rows) for Phases 3-7. Base them on the acceptance documents; never weaken them. Every runbook names its escalation-ladder stage and the earlier recorded result it depends on. | Runbooks committed under `docs/runbooks/`. |
| 1.4 | **Encode the bus and pin plan from 0.4:** bus numbers and addresses in config, `spec/hardware.yaml`, the boot overlays in the deployment guide, and the relay pins in `config/tractor.yaml`. | The pin checker passes with no waiver on a used pin; a test shows the `servo_bus` interlock clears when the chosen bus exists and stays raised when it does not. |

### Phase 2 — Device state and deployment

| Step | Action | Acceptance |
|---|---|---|
| 2.1 | **Reach the Pi.** Ask the operator for the current address, or for console access. Read-only: capture `git status`, the diff, the systemd units (including `rtk-corrections.service`), `/boot/firmware/config.txt` and the loaded overlays, `config/` and `.env` key names (never values). Then capture the Alta, the HaLow AP and the RTK base the same way. | Evidence committed; the rover correction unit added to `systemd/` as captured. |
| 2.2 | **Resolve issue #15.** Category A is superseded by `main`. Confirm category B is moot under D4 on the device (no ultrasonic hardware, no GPIO claim). | Issue #15 closed with evidence. |
| 2.3 | **Deploy a tagged `main`.** Back up `/boot/firmware/config.txt`, then apply the boot changes of the 0.4 bus plan with a cold power cycle. Run `install_services.sh --dry-run` first; install the backend and UI server units together (trusted-proxy settings); production readiness §1 (dependencies) and §2 (services). | The Pi runs the tag from a clean tree; every unit is active; health endpoints pass. |
| 2.4 | **Security and TLS:** production readiness §3 (as D-15 decided) and §7 (ACME/TLS; needs a domain and DNS from the owner). | §3 and §7 checked with evidence, or §7 deferred by the owner. |

### Phase 3 — Bench bring-up (ladder stages 1-2: drive wheels lifted, blade disconnected)

| Step | Action | Acceptance |
|---|---|---|
| 3.1 | **Hardware control paths** (readiness §4). Precondition: the 0.4 bus is live on the device (the PCA9685 and the INA3221 answer at their addresses) and the `servo_bus` interlock is clear. Then: PCA9685 read-back; servo endpoint calibration (`config/tractor.yaml`); the relays; the command deadman; the watchdog's two sources. | §4 checked; calibration values committed. |
| 3.2 | **Sensors and fusion** (readiness §5), with the I2C sensors on the 0.4 bus: GNSS (LC29H-DA), BNO085 IMU, VL53L0X ToF, INA3221 power, BME280. Then the EKF fusion. | §5 checked with live values recorded. |
| 3.3 | **Camera and Hailo** (readiness §6): camera ownership by `camera-stream.service`; Hailo-8L inference. | §6 checked with on-device latency recorded. |
| 3.4 | **Controller link and HaLow:** the Pi 5-Alta link; the HaLow monitor reporting the true state on the dashboard (readiness §9 frontend integration). | Dashboard states match the device. |

### Phase 4 — Safety acceptance (`docs/tractor-acceptance-criteria.md`)

Run each item at the lowest ladder stage that meets its stated conditions. Acceptance §1's fault
injection (engine running, levers off neutral, throttle above idle, blade engaged where §12
allows) is stage 3, with the drive wheels lifted clear. Repeat it on open ground (stage 4) only
after the stage 3 results pass.

| Step | Action | Acceptance |
|---|---|---|
| 4.1 | **Item 10, lever self-centring,** first: it gates what item 1 may credit. | Measured and signed off. |
| 4.2 | **Item 1, the Pi-Alta software heartbeat failsafe** (stage 3), with instrumentation. Measure the fault-to-safe-state time for each fault class. | Every measurement ≤ the Phase 0 threshold; values recorded. |
| 4.3 | **Items 2-9, 11 and 12:** E-stop effects; I2C fault injection; per-actuator latency; interlocked-path-only; the attestation gate; tilt cutoff and watchdog; seat/OPC; blade interlocks and reverse; press-and-hold start; software blade engage and disengage (per Phase 0). | Sign-off table complete: date, operator, measured values, pass. |

### Phase 5 — Infrastructure: RTK base, radio and mounts

| Step | Action | Acceptance |
|---|---|---|
| 5.1 | **Base station prints**, per `hardware/base_station/README.md` and `POST_MOUNT.md`: coupon and saddle test piece first; then enclosure, post clamp, mast and dock. Check hinges free off the printer, clip retention, the lid port with a water test, the dock latch, and the fit on the 3¾ in post. Until step 1.2 closes, the mast comes down ahead of high winds; the install notes say so. | Print checks recorded with photos; any CAD fix goes through the probes and a PR. |
| 5.2 | **RTK base**, per `docs/rtk-base-station-lc29h-bs.md`: survey-in, lock (`rtk-base-configure`), publish. Then the rover cutover, if the owner chose the own base. The locked position holds only while the antenna is where it was surveyed: after the mast comes down and goes back up, verify or re-survey it before its corrections are used. | Rover reads fix quality 4 at every corner of the mowing area; correction age recorded. |
| 5.3 | **HaLow:** complete Track A of `hardware/halow/alta-pi/GOAL-halow-stable-mow-link.md`, and Track B if the Alta radio is used. | Gate A6 passes at 300-400 m. |
| 5.4 | **Mounts**, per `hardware/mounts/INSTALL.md`: fit gauges first, then the carrier, camera tower, servo adapters and pushrods. | Every fit gauge passes; installed photos and measurements recorded. |

### Phase 6 — Perception

| Step | Action | Acceptance |
|---|---|---|
| 6.1 | **Train or select the detector** per `docs/ai-training-pipeline.md`, on the workshop/Thor box. Resolve the Cosmos HF 403 (get access, or the owner picks an alternative). | Model and dataset provenance recorded. |
| 6.2 | **HEF compile and deployment gate**; then on-device inference with recall, false-positive rate and latency measured in the mowing area. | The gate passes; measured values recorded. |

### Phase 7 — Supervised field trials (ladder stage 4; operator at the controls and E-stop, every run logged)

| Step | Action | Acceptance |
|---|---|---|
| 7.1 | **Manual teleoperation** from the dashboard in an open area: levers, throttle, hold-to-run, and the deadman on link loss. | Behaviour matches the runbook; latencies recorded. |
| 7.2 | **Teach the boundary and exclusion zones** by driving; check them against RTK ground truth. | Boundary error ≤ the Phase 0 threshold. |
| 7.3 | **Autonomous transit, blade disconnected.** Inject faults: GNSS loss, stale corrections, IMU loss, obstacle, HaLow loss, Pi-Alta link loss, E-stop. | Every fault reaches a safe state within the signed-off time; zero breaches. |
| 7.4 | **Coverage with the blade** in a small zone, then the full agreed area (readiness §8). | Coverage ≥ the Phase 0 threshold; zero breaches; mission logs archived. |

### Phase 8 — Endurance and release

| Step | Action | Acceptance |
|---|---|---|
| 8.1 | **Endurance and rollback** (readiness §10): a multi-hour soak, a power-cycle recovery, and a rollback to the previous tag. | §10 checked with evidence. |
| 8.2 | **Documentation:** the operator manual, the dashboard guide, the deployment guide and `STATUS.md` match what shipped. | The docs-drift check is green; `sync_code_structure.py --check` exits 0. |
| 8.3 | **Release:** tag it, then close the remaining issues and PRs as merged or explicitly deferred. | Release published; `STATUS.md` shows no open blocker. |

## Stop conditions and escalation

- **A safety item fails, or an injected fault does not reach a safe state:** stop field work,
  record the result, fix the root cause through a PR, and re-run from the failed item.
- **An owner decision or a physical step is outstanding:** finish every other reachable step.
  Then ask once with a complete form, and end the turn without polling.
- **The same thing fails three times in a row:** stop, record what was tried and the evidence,
  and ask the owner how to proceed.
- **Done:** every Objective item has evidence in `RESULTS.md`, and the owner confirms the field
  acceptance.

## Reference files

- **Status and decisions:** `plan/2026-12-04-completion/STATUS.md`,
  `plan/2026-11-22-alignment/00-decisions.md`, `plan/2026-11-22-alignment/01-requirements-register.md`.
- **Governance and acceptance:** `.specify/memory/constitution.md`,
  `docs/tractor-acceptance-criteria.md`, `docs/production-readiness-validation.md`.
- **Platform and navigation:** `docs/tractor-platform.md`, `docs/heading-and-fix-rules.md`,
  `docs/operator-dashboard.md`, `docs/autonomy-toolchain-matrix.md`.
- **Deployment and testing:** `docs/deployment-guide.md`, `docs/TESTING.md`,
  `systemd/install_services.sh`.
- **RTK:** `docs/rtk-base-station-lc29h-bs.md`, `docs/gps-ntrip-setup.md`.
- **Hardware:** `hardware/base_station/README.md`, `hardware/base_station/POST_MOUNT.md`,
  `hardware/mounts/INSTALL.md`, `hardware/halow/alta-pi/GOAL-halow-stable-mow-link.md`.
- **Perception:** `docs/ai-training-pipeline.md`.
- **Config:** `config/tractor.yaml`, `config/limits.yaml`, `config/thor_link.yaml`,
  `spec/hardware.yaml`.
<!-- END GOAL PROMPT -->
