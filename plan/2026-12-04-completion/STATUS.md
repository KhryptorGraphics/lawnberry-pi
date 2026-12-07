# Completion status: 2026-12-04 integration

One trunk, `integration/2026-12-04`, replaces the parallel development lines. The owner chose
`feat/project-alignment` as the trunk (decisions D1-D8 in `plan/2026-11-22-alignment/00-decisions.md`).
Everything below ran in `SIM_MODE` or as CAD/mesh checks. **Nothing was driven, printed, deployed
or measured on hardware.**

## What the trunk now contains

| Source | How it arrived | Notes |
|---|---|---|
| `feat/project-alignment` (+ review 5 nav fixes) | trunk base, then merged | coverage latching, fence margin with stopping distance, unknown-accuracy rules, return-home fix gate, teach margin warning, `websocket_hub` split |
| `origin/main` (Oct 31 / Nov 7 docs) | merged | starter scope contradiction kept open (see owner decisions) |
| `feat/halow-reconnect-resilience` | merged | HaLow link monitor + API, dashboard wiring, USB-verified RTK base tooling, stereo camera tower CAD |
| `docs/reconcile-2026-12-04` | merged | constitution 7.0.0, `docs/tractor-acceptance-criteria.md` restored (software heartbeat failsafe), legacy hardware moved to labelled sections |
| PR #19/#20 finish stack | ported feature by feature (`local` manifest: 41 PORT, 19 ALREADY, 9 DROP, 7 NEEDS-DECISION) | WP1 actuation/E-stop, WP2 nav and sensing guards, WP3 Thor link (default off), WP4 network edge, WP5 deploy/CI/tooling, F08 two-source watchdog; RoboHAT/IBT-4/JSN (D4) and hardwired-E-stop gates (D3) dropped |
| `hardware/mounts` | regenerated from the merged SCAD | carrier_77603 + integrated camera tower; all clearance/contact gates pass |
| `feat/2026-10-30-throttle-dual-controller-hardware` | merged | base station: loosened print-in-place hinges, flush lid clips, drained lid antenna port, two-piece post clamp, 90 degree mast, floor-rail mast dock clear of every hinge knuckle |
| Fixes at the join | integrator and follow-up branches | `/api/v2/ws/status` bounded like the other sockets; one tractor-command bucket per peer (state polling cannot starve driving); an obstacle hold no longer ends AI mode, and an AI run no longer keeps driving at speed 0 after its first hold; one RTK correction-age limit for the accuracy figure and the autonomy gate; flaky nav and tractor-page tests made deterministic |

PR #19 and #20 are superseded by this port and are closed when it merges. PR #17 (agent bridge, tooling only) and #16
are not merged (not requested).

**Behaviour change:** a Thor plan that drops out, pauses or goes stale leaves the mower neutral with
authorisation revoked. An operator authorises again before anything moves; nothing from the Thor
authorises, clears a latch or bypasses a gate.

## Owner decisions still open

Features gated on these are shown as "not decided" / "not fitted"; nothing guesses them.

| Decision | Blocks |
|---|---|
| Constitution 7.0.0 changes made while reconciling, not by owner ruling: C-12 (the replacement blade interlocks), C-07 (one telemetry rate, 5 Hz minimum), C-10 (Python 3.12) | stand until confirmed or overruled |
| SD-3: does resuming after a short Thor link blip need an operator? (today: yes, re-authorise) | Thor resume behaviour |
| With `apply_to_manual: true`, should an obstacle hold also stand down an operator command already in force? (today: only the operator's next command is capped or held; the one in force runs until the command deadman) | obstacle behaviour under manual driving |
| D-15 authentication on or off (finish rows F54-F60 not ported: route gating incl. `/control/emergency_clear`, credential hardening, WebSocket tickets) | REM-01, SAF-11 |
| Starter: D6 press-and-hold (2026-11-22) vs the 2026-10-31 manual-key-only scope on `origin/main` | ENG-04..08, relay pin assignment |
| Blade PTO wiring (conflict C1): software engage (D2) vs the carrier's permit-only contacts | PTO-01/04, the meaning of BLADE ON |
| Peer failsafe pass/fail fault-to-safe-state time (acceptance criteria section 1) | software failsafe acceptance |
| Throttle on a dead Pi: the Alta cannot write the Pi's PCA9685 (recorded "not safe") | throttle host (Alta I2C bus/address) |
| RTK autonomy needs a known-fresh correction age, or only rejects a known-stale one (trunk: rejects known-stale > 30 s; a GGA without field 13 still passes) | needs a rover NMEA capture from the LC29H-DA |
| Obstacle hold neutralises reverse too (stricter than the guard's own `limit_pair`) | obstacle behaviour in reverse |
| PCA9685 brown-out: E-stop stays latched until a backend restart; no automatic re-init | recovery policy |
| `RETURN_HOME` mode after `return_to_base` with nothing executing it (finish F32 not ported) | return-to-base |
| Battery thresholds 10.0 / 9.5 V for a starting battery (C-29) | low-battery behaviour |
| Register D-01, D-03..D-10 (engine-kill contact, PTO second contact, seat/OPC circuit, attestation wording, starter lockout, lever self-centring, engine-running signal, Pi-Alta transport, relay/MG995 supply) | see `plan/2026-11-22-alignment/01-requirements-register.md` section D |

## Needs the machine, the bench or the field

- `docs/production-readiness-validation.md` sections 1-10 and `docs/tractor-acceptance-criteria.md` (all bench measurements).
- Issue #15 (the deployed Pi's 16 uncommitted local changes, ultrasonic disabled) is closed: on 2026-12-04 the Pi runs `main` (`eaf88e0`) with no tracked changes, its later camera work was ported in #24 first, and category B is moot under D4 (`RESULTS.md`, goal step 2.2).
- GPIO conflicts recorded in `spec/hardware.yaml` `known_conflicts`: the Sense HAT shares GPIO3 (the HaLow card's WAKE line, also SCL1), GPIO8 and GPIO25 with the HaLow card, and GPIO23 with the ToF right shutdown (open decision 18). The relay pins of ruling R23 (GPIO26, GPIO20) are not encoded yet (`config/tractor.yaml` has `gpio: null`).
- The new backend unit (`--http backend.src.core.uvicorn_protocol:...`, trusted-proxy settings) and the UI server unit must be installed together (`systemd/install_services.sh --dry-run` first).
- PCA9685 read-back/RESTART checked only against a fake bus.
- Detector HEF compile and deployment gate on the workshop box; Cosmos models HF 403.
- Prints: base-station coupon and saddle test piece first, then the post clamp, mast and dock; mounts per `hardware/mounts/INSTALL.md`.
- HaLow: second access point; recovery stays with the root `halow-link` unit (`HALOW_ENABLE_RECOVERY=0`).

## Found, not fixed

- The rover's correction units are in the repository since #24 (`systemd/rtk-rover/`, as deployed,
  the caster login left out); `install_services.sh` does not install them. The rover takes
  corrections from RTK2go `WardFontaine` (about 8 km away) until the own base (ruling R30) is
  installed; the base publishes raw RTCM3 on TCP 5017 for that cutover.
- Base-station mast: the 35 m/s gust is calculated only as far as the dock. The box-to-clamp
  interface and the post clamp were not checked for the 41 N m twist; take the mast down ahead of
  high winds. The dock has no separate test print.
- Thor: the link's `geofence` and the saved map boundary are two fences that nothing compares;
  link status has no REST route.
- A changed `rtk_max_correction_age_s` reaches the GPS driver's accuracy figure only after a
  restart (the navigation service already behaves the same way).
- `tests/integration/test_connection_guard_e2e.py` (socket-flood timing) failed once under heavy
  parallel load and passed on rerun; it does not touch the tractor code.
- Frontend tests: worktrees that share one symlinked `node_modules` can fail with a foreign
  checkout's path when two of them run vitest at the same time. Run them one at a time.
- `AIInferenceService._postprocess` still gates on the deleted ultrasonic array (D4). Nothing fills
  `MowerDataFrame.ultrasonic`, so it reads 0 cm: every prediction reports `obstacle_detected` and
  `safety_override` with throttle 0, on the simulated and the Hailo path alike, and the model's
  three ultrasonic inputs are fed 0 cm. Reproduced 2026-12-04 in SIM on a default frame (throttle
  0.0; 0.61 with 500 cm filled in). The fields stayed as the dataset format
  (`plan/2026-11-22-alignment/04-backend-removed-surface.md`, section 7). What replaces the check
  (the lever chokepoint's ToF obstacle guard alone, or the ToF readings in the AI check) and what
  the model's three inputs carry is an owner and training decision.
- After a reader stall or a reopened bus, the Sense HAT's yaw comes back only once the gyro
  offset is learned again, which needs a still second; whether an idling engine allows one is
  not measured. Until then there is no `yaw_relative`, so no fused heading and no pivot by the
  IMU. Keeping the learned offset across a short gap would bring the yaw back at once (under
  its new reference); not done.

## 2026-12-07 bench session (this branch's work)

Everything below ran on the three boards, not in simulation. Where a number is quoted, it was
measured; where it is not, the row says so.

| Item | State | Where the evidence is |
|---|---|---|
| Direct Ethernet link between the Pi 5 and the Alta (R20) | **up** — `10.73.56.1`/`.2`, 0% loss both ways, 0.53 ms Alta→Pi | `systemd/controller-link/`, `RESULTS.md` WP1 |
| IMU on the Alta, streamed over that link | **streaming** — 80-byte sealed frames at 50 Hz, seen on the Pi's `eth0` | `docs/imu-on-the-alta.md`, `RESULTS.md` WP2 |
| Pi backend on that stream | **not yet deployed** — the Pi runs `main`; the change merges then tags | PR #29, `RESULTS.md` WP2 |
| Starter removed (R4/R19), kill relay (R14/R23), battery from live readings (R13) | **merged** | PRs #31, #34 |
| Alta NPU | **node enabled, cannot run** — no `rknpu` in this vendor kernel, so no `/dev/rknpu`; the detector reports `absent` | `docs/npu-detector.md`, `verification_artifacts/2026-12-07-alta-npu/` |
| Constitution | **8.0.0** — R4/R19/R13/R14/R18/R20 written in; acceptance rows restated | `.specify/memory/constitution.md`, `docs/constitution.md` |
| HaLow | **radio works, monitor reports the truth**: the Pi associates with the Orange Pi's `orangepi4pro-halow0` (0% loss, 3.7–12.2 ms over `halow0`), and AP1 (`192.168.1.235`) is unreachable. AP2 is a proxy-ARP AP handing out house-LAN addresses and carries only `192.168.1.61/32`, so the shipped peer `10.41.254.1` can never answer; the monitor now says `peer traffic not using halow0 (route dev=wlan0)` — which is true | `RESULTS.md` WP11, this table's note below |

**Open on the bench:** an address for AP2 in the HaLow subnet (or a device-bound probe), which needs
either the owner's decision on what "the link is up" should mean here, or `sudo` on AP2 (it now asks
for a password). The Pi's monitor was pointed at the reachable AP (`HALOW_PEER_ADDR=192.168.1.61`);
a dead peer is no longer probed.
