# LawnBerry Pi - Release Notes

Newest first.

## v3.1.0 (not yet installed)

The changes since `v3.0.1`. There is no `v3.1.0` tag yet, so nothing is installed as `v3.1.0`: since
2026-12-27 the Pi 5 runs the release candidate `v3.1.0-rc4` and the Libre Alta `v3.1.0-rc3`
(`plan/2026-12-04-completion/RESULTS.md`). The mower platform still ships `enabled: false`.

### What is new

- An outputs guard (`lawnberry-outputs-guard.service`): a backend that hangs or dies leaves the levers
  neutral, the throttle idle and the blade and engine-kill relays off.
- One guard for everything that drives by itself: missions, taught paths, return to base, the AI loop
  and the Thor's plan. It checks engine, battery, interlocks, movement, position and heading before the
  start and on every tick.
- Return to the Home saved on the map, round the exclusions, with the blade off, on one attestation
  (button on Mission Planner). The map editor saves exclusions and mowing zones.
- A lever calibration (`docs/runbooks/bench-bring-up.md`, step 5).
- An operations page. Its recorder writes each frame to disk as it goes.
- A mission that waits says why, how far away the obstacle is and since when, on every page that shows
  the mission.
- Backup and restore (`docs/disaster_recovery.md`): the restore works on a new card, saves what it
  replaces, `.env` included, and starts only the services that were on.
- Stereo camera: fixed picture controls on every open and a relative depth view.
- Perception: one list of 61 classes; the code for a yard detector on the Pi, the Alta and the Thor;
  stereo depth from the Thor behind a vision guard; a cut-line view from the Alta's NPU (advisory).
- Radio and RTK: the link check also asks behind the access point and then reports `degraded`; a moved
  RTK base can take its position from the rover.
- A second mower on another property (`docs/second-mower.md`): one file on each machine,
  `/etc/lawnberry/site.env`, holds that property's addresses and names, and the dashboard calls the GPU
  machine by its name there. Recordings, uploads and captured frames carry the mower's name.
- Two kinds of GPU machine: every part that needs a graphics card installs on an NVIDIA Thor and on a
  server with a Tesla V100 (`python3 -m gpu_host`, `docs/gpu-machines.md`). The stereo detector there runs
  on the card, about seven times as fast as on the Thor's processors, and leaves it when somebody else needs it.
- A netpanel dashboard for the base station; a one-piece base-station box; `scripts/capture_yard_frames.py`.
- netpanel on an access point without an RTK base (`--network-only`), as the Orange Pi has run it since
  2026-12-11, and the way to set up such a board from an empty system (`docs/netpanel.md`).

### What behaves differently

- **A lost Libre Alta stops the mower** (owner ruling R36). Silent for 600 ms, restarted or reporting a
  fault: authorisation revoked, blade and kill relays dropped, levers neutral, throttle idle, a mission
  paused.
- **A person re-arms after every restart** of the Pi's backend or the Alta's agent, a deploy included:
  on the Controllers page, and `python3 -m controller_agent --rearm` on the Alta
  (`docs/controller-link-setup.md`). Authorise is refused until then.
- **The levers need a calibration.** Without `config/tractor.local.yaml` the platform stays off on real
  hardware.
- **The fence holds the whole machine**, not the GPS antenna. Until the antenna's place is measured the
  antenna stays 3.2 m from every edge standing and 3.6 m at 0.4 m/s, and a 20 x 16 m lawn is only 37 %
  mown (86 % once measured; `docs/coverage-and-fence.md`).
- The tilt monitor runs with the platform disabled too: a tilt past 30 deg latches the E-stop.
- A start or resume is refused, with the reason, while a distance sensor the obstacle stop needs gives
  no data. An obstacle in front of the mower refuses nothing: the mission starts and waits.
- Air temperature of 80 C for 10 s refuses a start and ends a run.
- The stereo guard gives no verdict until the mower's front edge is measured. A detector picture older
  than 0.5 s is refused.
- The Pi's GNSS bridge answers the Pi only; its ports are no longer open to the network.
- What is measured on a mower goes into files a deploy keeps: `config/limits.local.yaml` (size and
  antenna), `config/stereo.local.yaml` and `config/thor_link.local.yaml` (camera mount; written by
  `scripts/stereo_geometry.py`). A `limits.local.yaml` that holds anything else keeps the mower platform
  off and says why. Values measured into the tracked files before must be moved there before the
  deploy; the other measured limits are entered again after it (`docs/runbooks/deploy.md`).
- The RTK base finds its receiver by the USB chip's type; with two such chips plugged in it does not
  start and says so. Its port is open to private addresses on the house network and the radio.
- netpanel shows the name of the house Wi-Fi and judges it only when the site file has `LAN_SSID`. It
  shows a station at the address its relay serves; a controller's end of the cable to the other
  controller could take that place and made the relay look incomplete. altapanel no longer reads
  `/etc/altapanel/devices.json`.
- The calibration check on the operations page says "ready" only when detections would go up to the GPU
  machine; it also said so for a camera geometry that is refused or only half measured.
- The unit installer creates the groups `gpio`, `i2c` and `spi` where the system has none.
- The hardware self-test opens no serial port and can run at any time.
- Both camera calibrations (`scripts/stereo_calibrate.py`, `scripts/camera_calibrate.py`) refuse a
  sweep with too little tilt. They accepted focal lengths that were many times too long.
- The emergency stop from a shell is `python -m backend.src.cli.safety_commands stop`
  (`docs/OPERATIONS.md`). `control_commands`, which is gone, reported a stop that never reached the
  running backend.
- **With the login on** (it ships off, D-15) every command that starts, changes or clears something
  needs a session: also clearing the E-stop, missions, maps, recording and live telemetry. Every stop
  works without one. The manual unlock asks for the real password; it took any. Nobody can log in with a
  credential that is not set, published or shorter than 12 characters. Only `0`, `false`, `no` and `off`
  switch the login off.

### When installing

- Pi 5: follow `docs/runbooks/deploy.md`. Install the backend, outputs-guard and frontend units
  together with the code (the backend now reports ready to systemd), and rebuild the frontend. Four
  Python libraries are declared now (`aiohttp`, `lz4`, `msgpack`, `msgpack-numpy`): run
  `.venv/bin/pip install -e .` (`deploy.md`, section 2). Without the last one a recording holds no
  pictures, and it was missing on the Pi on 2026-12-24. No npm dependency changed. A checkout overwrites
  local edits to the tracked files in `config/`.
- Before switching the login on, set a credential of at least 12 characters
  (`docs/authentication-config.md`); with a shorter one nobody can log in.
- Libre Alta: follow `docs/runbooks/deploy-alta.md` from the same tag. The installer keeps
  `/etc/lawnberry/npu.json`; keep the COCO model there, as no yard model exists yet. The cut line is off
  until `cutline_model` names its model.
- The HaLow monitor's access point comes from `/etc/default/halow-routing`
  (`scripts/install_halow_routing.sh`) or from `.env`.
- netpanel on the Orange Pi: its running unit already has `--network-only`, which older copies of the
  panel in this repository refuse; from this release on it is understood.
- The Thor's stereo depth service, its relay on the Alta and the recording receiver are optional and
  have their own installers (`scripts/install_thor_stereo.sh`, `install_stereo_relay_alta.sh`,
  `install_thor_receiver.sh`).
- Re-arm both sides. Before the platform is enabled: calibrate the levers and run the stop-time bench
  (`deploy.md`, section 7).

### Not proven

- Nothing here has driven a mower. No stop time is measured on the machine, the levers' travel is not
  measured, and no test moved a blade or a motor.
- Backend and outputs guard hung at the same moment: 758 ms on the development machine, over the 700 ms
  limit (`docs/tractor-acceptance-criteria.md`, section 1).
- The Alta loss was measured with 200 pulled cables over loopback (safe within 604 ms), not between the
  boards.
- Coverage of 97 % (R27) and position error of 0.10 m and 0.25 m (R28) are targets, not field results.
- The antenna's place, the front edge, the camera mounts and the stereo pair are not measured. The yard
  detector is not trained yet, and the cut-line model has not learned this lawn.

## v3.0.1 (2026-12-08)

- The VLA reads the USB stereo camera's left eye instead of the Pi Camera, which stays the Alta
  detector's input. There is no trained VLA model.
- From `v3.0.0`: check out the tag and restart the backend. No frontend, unit or dependency change.
- The rest of the tag is records.

## v3.0.0 (2026-12-07)

The completion plan of 2026-12-07 on `main` (`1681f3ef`), deployed to the Pi 5 the same day.

### What is new

- The mower platform is the Toro TimeCutter 77603 zero-turn conversion; it ships `enabled: false`.
- The IMU (Sense HAT) is on the Libre Alta. A direct Ethernet cable joins the Alta to the Pi and
  carries the IMU, a heartbeat and the Alta's advisory detector.
- Return to base through every gate; the admin panels pi5panel, altapanel and netpanel; the stereo
  camera feeds the Pi's detector; an own RTK base can feed the rover.

### What behaves differently

- Software cannot crank the engine: a person starts it with the key.
- Login is off on the deployed Pi (`OPERATOR_AUTH_REQUIRED=0`): anyone who can reach the mower's network
  can authorise and drive. `admin`/`admin` is no longer a login.
- Blade-on and autonomous starts are refused until the attestation distance and the engine-running
  voltage are set.
- A Thor plan that drops out, pauses or goes stale leaves the mower neutral and unauthorised.

### When installing

- `docs/runbooks/deploy.md`; the direct cable (`docs/runbooks/direct-link.md`) and the same link key on
  both boards (`docs/controller-link-setup.md`); the Pi's I2C devices on the software bus, GPIO22/23
  (`dtoverlay=i2c-gpio` line in `config.txt`, one reboot).

### Not proven

- Nothing was driven, cut or measured on the mower.

## v2.0.0 (2025-09-27)

This release replaces version 1 with a unified v2 backend and frontend, contract-tested APIs, and on-device readiness for Raspberry Pi (ARM64, Bookworm). The dated entries below were added after it; `v3.0.0` contains them all.

### Fixes (2026-12-07)

- `GET /api/v2/settings/system` answers `304 Not Modified` to a conditional request when no settings profile has been saved yet. It used to report the current time as `Last-Modified`, so a request one second later was told the page had changed.

### Fixes (2026-11-25)

- Apply `camera.primary` dimensions/rate as camera-service startup defaults; pass typed stereo settings to `SensorManager`, including its disabled flag and stable by-id device path.
- Stereo capture honors YAML `framerate` and opens only the configured by-id image node; it no longer scans video nodes.
- Report the active Picamera2 model from camera metadata instead of a fixed version label.
- Stereo depth remains unavailable until camera intrinsics, extrinsics, and baseline are calibrated; current capture provides the synchronized left/right image pair.


### Maintenance (2025-10-22)

- Hardened backend authentication by switching to a direct bcrypt-based password manager that safely handles operator credentials longer than 72 bytes.
- Secrets manager now self-generates a persistent `JWT_SECRET` when missing, avoiding startup failures on fresh installs.

### Enhancements (2025-10-25)

- Manual control camera feed now streams via `/api/v2/camera/stream.mjpeg` with automatic snapshot fallback, reducing perceived latency on the WebUI.
- Drive commands carry the operator speed slider as `max_speed_limit`, ensuring forward throttle reaches the RoboHAT controller while preserving safety clamps.
- Motor safety logging correctly reports safety violations instead of raising attribute errors, improving diagnostics when commands are rejected.
- Camera API endpoints now include dedicated rate-limit allowances and the WebUI identifies itself via `X-Client-Id`, eliminating `429 Too Many Requests` errors during streaming fallback.
- WebUI detects unavailable MJPEG streams, switches to snapshot mode automatically, and suppresses repetitive console errors for smoother diagnostics.
- MJPEG snapshot fallback now auto-retries the primary stream after short cooldowns, so camera feeds recover without manual refreshes.
- Joystick drive commands are coalesced and dispatched at a higher cadence, cutting manual control input lag while staying within rate limits.

### Fixes (2025-10-26)

- RoboHAT USB watchdog now detects firmware timeouts and reasserts `rc=disable`, ensuring manual joystick drive commands continue to reach the motor controller after idle periods.
- Added backend unit coverage for RoboHAT USB control keep-alive logic to prevent regressions in manual movement.
- RoboHAT PWM handshake now waits for explicit firmware acknowledgement before issuing keep-alives or drive commands, eliminating `[USB] Invalid command: pwm` spam and restoring manual joystick responsiveness.

### Fixes (2025-10-27)

- Manual drive endpoints retry RoboHAT USB takeover with adaptive timeouts and surface firmware errors in responses, eliminating silent command drops when RC passthrough lingers.
- Control WebUI now highlights motor-controller health, blocks dispatch when the USB link is offline, and raises toasts when the controller disconnects or recovers.
- Camera JPEG encoder respects explicit colour-space hints from PiCamera2 frames, preventing the magenta tint seen in MJPEG streams after the migration to RGB888 capture.
- Added regression tests for RoboHAT USB acquisition retries, manual unlock TOTP window tolerance, and camera colour encoding to prevent future regressions.

### Feature (2026-06-26)

- Added ride-on lawn tractor actuation platform (`d2cb1ae`) — this entry is retroactive; the commit predated this changelog entry and should have been logged at merge time per this document's own convention. The target mower is a converted Craftsman-class ride-on tractor (Ackermann steering, gas engine), not a differential-drive robot. Adds a second, constitutionally-recognized actuation subsystem (steering, throttle, ground-speed pedal, clutch, gear, starter, blade PTO) alongside the original differential-drive platform:
  - `models/tractor_control.py` (Transmission F/N/R, `TractorCommand`, `TractorState`)
  - `drivers/actuators/` (`ServoActuator`, `GearActuator`, `RelayActuator` — SIM-safe GPIO + momentary starter pulse)
  - `services/tractor_service.py` — steering/throttle/ground-speed/clutch/gear via RoboHAT RC-PWM plus starter/blade-PTO GPIO relays, with standard lawn-tractor interlocks (start requires authorized+neutral+clutch+blade-off; blade engages only with the engine running and not in reverse; reverse auto-disengages the blade; emergency stop disengages drive+blade and brakes while the engine keeps running)
  - `config/tractor.yaml`; 14 new REST endpoints under `/api/v2/tractor`
  - `ActionPrediction.to_tractor_command()`; the autonomous AI loop drives the tractor when `tractor.enabled`, the differential path otherwise
  - Frontend `TractorControlView` (`/tractor`) + API client + nav entry
  - `docs/tractor-platform.md`; 13 new unit tests

**Real-hardware readiness note (added 2026-07-08 with the v3.0.0 constitutional amendment)**: this commit implements the actuation *logic* only. The RC-PWM transport underneath the five positional actuators is not functional on real hardware as shipped (only the two GPIO relays work today); the service is never started at boot; and the navigation e-stop path does not yet reach the tractor. See `docs/tractor-acceptance-criteria.md` for what must be verified on real hardware before unsupervised use.

**Superseded 2026-09-01** — the Craftsman/Ackermann target described above was never physically built and has been replaced by the zero-turn platform below. The entry is kept as a historical record of what shipped at `d2cb1ae`, not as a description of the current system.

### Feature (2026-09-01)

- Tractor platform retargeted from a Craftsman-class Ackermann ride-on to a **50" Toro TimeCutter gas-engine zero-turn mower** with twin-lever hydrostatic drive (Constitution **v3.0.0 → v4.0.0**). The mower's engine and hydrostatic transaxles stay stock; two high-torque servos physically actuate the existing twin drive levers over the same PCA9685 PWM transport. The actuator set drops from seven to five:
  - `models/tractor_control.py` — `Transmission` (F/N/R) and the `steering`/`gas_pedal`/`clutch`/`ground_speed` fields deleted; `left_lever`/`right_lever` (−1 reverse ‥ 0 neutral ‥ +1 forward) added, plus a `reversing` computed field. **Reverse is defined as *both* levers negative** — a single negative lever is a routine zero-radius pivot turn and must not trip the blade interlock mid-mow.
  - `services/tractor_service.py` — `set_levers()` is the single interlock chokepoint; engine start now requires both levers neutral + blade off (no clutch condition); `emergency_stop()` goes from 5 effects to 3 (blade off first/unconditional, both levers to neutral, throttle idle), retaining per-step fault isolation so one bad PCA9685 write cannot abort the rest of the safing sequence.
  - `services/navigation_service.py` — the Ackermann heading-error→steering branch is gone. Left/right speeds are now computed **once, unconditionally**, and the platform branch only selects the actuator sink; this is the same differential math the push-mower already used. Also fixed a real pre-existing bug: `go_to_waypoint()` issued an ungated `robohat.send_blade_command()` that fired even when the tractor platform was active, so two blade paths could fight.
  - `drivers/actuators/` — `GearActuator`/`GearCalibration` removed; `ServoActuator`/`RelayActuator` reused unchanged. Stale docstrings claiming a RoboHAT RC-PWM transport corrected to PCA9685 (that transport swap had already happened and was never documented).
  - `ActionPrediction.to_tractor_command()` now reuses `to_motor_commands()`' arcade mix rather than duplicating control math — one control model drives both platforms.
  - REST: `/tractor/{steering,speed,clutch,gear}` replaced by `/tractor/{left-lever,right-lever}`; all other endpoints unchanged. Frontend drivetrain UI replaced with two lever sliders plus a both-to-neutral control.
  - Docs: `tractor-platform.md` and `tractor-acceptance-criteria.md` rewritten (checklist 7 → 9 items); `field-validation-protocol.md` Test 6 corrected — it had instructed operators to verify a clutch and gear selector this platform does not have.

**Hardware/power note**: lever servos run at **24V** off a 12V→24V boost converter, not the 12V rail directly. This is a safety-driven choice, not a preference — Constitution Principle VI requires positional actuators to *physically reach* their safe position within 500ms of an E-stop, and at 12V the servo's 1.0s/60° rate leaves that budget no margin under worst-case both-lever load. 24V must **not** be fed to the PCA9685's `V+` terminal (rated 10–16V); servo power goes direct from the converter with only the signal wire on the PCA9685 header and a common ground.

**Readiness**: as with the superseded entry, this is the software/config layer only — `config/tractor.yaml` still ships `enabled: false`. No acceptance-criteria item is satisfied by this work. The bus-fault failsafe (PCA9685 holds its last commanded value on I2C/host loss) remains unbuilt and is still the top-priority blocker, and the IMU tilt-cutoff and motor-watchdog gaps carried forward from v3.0.0 are still open.

### Highlights

- Hardware telemetry behind SIM_MODE (T102, T110)
  - Default simulation mode (SIM_MODE=1) keeps CI/dev safe
  - Set `SIM_MODE=0` on the Pi to lazily initialize sensors via SensorManager and publish hardware-backed telemetry over WebSocket
  - Graceful fallback to simulated data on hardware errors

- Docs Hub polish (T099)
  - Backend serves markdown/text with `ETag`, `Last-Modified`, and `Cache-Control`
  - Frontend renders markdown safely using markdown-it + DOMPurify (sanitization tests included)

- Stability & health
  - Liveness/readiness endpoints verified
  - WebSocket telemetry with cadence control and reconnection
  - Privacy guard + log rotation retained

### Validation

- Backend: pytest – PASS (contract + integration tests green)
- Frontend: vitest – PASS (UI/composables + markdown sanitization green)
- Frontend build: Type-check + Vite production build – PASS
- Lint: Warnings only (types tightening optionally tracked)

### Deployment Notes

- Systemd services under `systemd/` can be used to run backend and related services
- To enable hardware telemetry on the device:
  - Ensure the `pi` user is in required groups (e.g., `i2c`, `dialout`)
  - Export `SIM_MODE=0` in the backend service environment
- Docs Hub available via `/docs` route in the WebUI; content served from `docs/` directory

### Breaking Changes

- API endpoints are under `/api/v2/*`; WebSocket at `/api/v2/ws/telemetry`
- Configuration and persistence aligned with v2 schema (migration tests included)

### Next Steps

- Add calibrated battery percentage mapping per chemistry
- Extend SensorManager coverage and readiness checks when `SIM_MODE=0`
- Optional TS type tightening to reduce `any` usage in frontend composables
