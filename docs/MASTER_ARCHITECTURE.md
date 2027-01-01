# LawnBerry Pi v3 — Master Architecture

**Scope.** This is the single reference for how the whole LawnBerry Pi system is put together: the physical
platform, the controllers and their link, the backend and its services, the safety chain, perception and models, the
operator surfaces, data and persistence, the training/release toolchain, and the deployment/CI model. It is written
from the code and documents in this repository at `main` (`d4593775`, 1 January 2027). Where any other document
disagrees with the code, the code wins and this file should be corrected in the same change.

**Read this first — the short version.** LawnBerry Pi v3 is the control software for one autonomous conversion: a
Toro TimeCutter 77603 (60 in) zero-turn mower. A Raspberry Pi 5 is the primary controller (FastAPI backend, camera
owner, Hailo-8L detector, servo and relay drivers); a Libre Alta is a backup controller that carries the IMU (Sense
HAT), a small NPU detector, the cut-line segmenter and a stereo relay, linked to the Pi by a direct Ethernet cable.
A Vue 3 dashboard and three stdlib admin panels are the operator surface. The mower platform is shipped **dormant**
(`config/tractor.yaml enabled: false`); nothing has been driven, cut or measured on the mower. The faultsafe is
software-only: no physical E-stop, no hardware watchdog. Every stop goes through one in-process E-stop latch that is
persisted across restarts. Every actuation command goes through one chokepoint (`TractorControlService`) whose
interlocks are a single rule list. A yard detector is installed on the Pi's Hailo as an **advisory** detector — it
stops nothing.

---

## 1. What the system is (product view)

| Aspect | Fact |
|---|---|
| Platform | Toro TimeCutter MAX Havoc MyRIDE 60 in, model 77603, gas engine, twin-lever hydrostatic drive — the one recognised platform (`spec/hardware.yaml`, `docs/tractor-platform.md`) |
| Conversion | Two servos push/pull the existing drive levers (plus throttle) on a PCA9685; the blade PTO and engine kill are GPIO relays; the engine starts with a key (no starter relay, ruling R4) |
| Success | The mower plans and executes a mowing job inside a user-drawn boundary safely, with the operator able to watch, intervene and trust the safety chain |
| Users | Single owner-operator; authentication is off on the mower (`OPERATOR_AUTH_REQUIRED=0`, owner ruling R3) |
| Mower state | Never driven or cut; platform dormant (`enabled: false`); bench acceptance (`docs/tractor-acceptance-criteria.md`) not met |
| Safety posture | Software-only failsafe (constitution 8.1.0, Principle VI); the E-stop latch is the only stop path; a hung controller is caught only by its peer |

The system has **three controller-tier roles** (all in `AGENTS.md`):

1. **Pi 5 — primary controller.** FastAPI backend (Python `>=3.11,<3.13`, the Pi runs 3.12), the sole camera and
   Hailo owner (`lawnberry-camera` service), RTK GPS, stereo camera, PCA9685 servo board, two GPIO relays.
2. **Libre Alta — backup controller.** Standalone stdlib Python 3.10 programs that import nothing from `backend/`:
   `alta_imu/` (Sense HAT IMU stream), `controller_agent/` (heartbeat half), `alta_npu/` (NPU detector and cut-line
   segmenter, own Python 3.11 root), `stereo_relay/` (stereo MJPEG to the Thor). It commands no output.
3. **Operator surface.** Vue 3 + TypeScript dashboard in `frontend/` (Express static server + proxy on :3000) and
   three standard-library admin panels in `panels/` (`altapanel` on the Alta, `netpanel` on the HaLow access-point
   boards, `pi5panel` on the Pi 5).

Plus **off-mower build/training hosts** (not on the runtime safety path): an NVIDIA Thor (aarch64, CUDA 13) and a
V100 server (x86-64, Tesla V100 32 GB). Both are governed by ruling R38 (`gpu_host/`).

---

## 2. Hardware and the physical wiring

### 2.1 Boards and network

| Board | Role | Links |
|---|---|---|
| Raspberry Pi 5 | Primary controller | `10.73.56.1/30` direct Ethernet to the Alta; HaLow station of the Orange Pi 4 Pro AP; house LAN |
| Libre Alta (Amlogic A311D) | Backup controller, IMU host, NPU | `10.73.56.2/30` to the Pi; HaLow station of the Pi Zero 2 W AP (fallback: Orange Pi AP) |
| Orange Pi 4 Pro (`192.168.1.36`) | HaLow AP for the Pi 5 | `orangepi4pro-halow0`, bridged to house LAN, runs `netpanel` |
| Pi Zero 2 W (`192.168.1.16`) | HaLow AP for the Alta + RTK base | `pizero-halow`, LC29H(BS) base serving RTCM3 on TCP :5017 |
| Thor (`192.168.1.64`) | Tier-3 perception / training | HaLow/radio, `thor-stereo-sense`, dataset receiver :15454 |
| V100 server | Training + Hailo compile (x86-64 only) | — |

### 2.2 Pi 5 pins and buses (`spec/hardware.yaml`)

- **I2C bus 3** is a software bus (`dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=22,i2c_gpio_scl=23`); the header's I2C1
  stays off because GPIO3 is the HaLow card's WAKE. Addresses on bus 3: VL53L0X Left `0x29`, VL53L0X Right `0x30`,
  SSD1306 OLED `0x3C` (no driver), INA3221 `0x40`, BME280 `0x76`, PCA9685 `0x41` (A0 jumper bridged; `0x40` is the
  INA3221's).
- **Relays** (`config/tractor.yaml relays.*.gpio`, ruling R23): blade PTO GPIO26, engine kill GPIO20 (energise to
  run). Never GPIO5 (HaLow RESET). While a relay pin is `null` the platform will not enable.
- **ToF XSHUT**: GPIO17 (left) / GPIO27 (right); sensors not fitted (`tof_config.fitted: false`).
- **HaLow card** on the Pi 5: GPIO 3, 4, 5, 8, 9, 10, 11, 25 (GPIO 5 RESET — never assigned to anything else).
- **GPS**: UART0 `/dev/ttyAMA0` 115200 (LC29H-DA); `rtk-gps-bridge` feeds NMEA on TCP 5015 and accepts corrections
  on 5016.
- **Serial UART4** reserved for the alternative BNO085 (not fitted; the IMU is the Sense HAT on the Alta).
- **`scripts/check_hardware_pin_conflicts.py`** cross-checks `spec/hardware.yaml`, `config/tractor.yaml` and
  `config/hardware.yaml`; CI runs it (`hardware-guard.yml`). Any pin/address change edits the registry in the same
  PR.

### 2.3 Mower actuation (`config/tractor.yaml`)

| Output | Device | Channel / pin | Safe state | Notes |
|---|---|---|---|---|
| Left drive lever | Servo (bidirectional −1..+1) | PCA9685 ch 0, 1000/1500/2000 µs | neutral 1500 µs | through the servo multiplexer |
| Throttle | MG995 | PCA9685 ch 1, 1100/1900 µs | idle 1100 µs | stays on the Pi's board (ruling R6) |
| Right drive lever | Servo (bidirectional) | PCA9685 ch 2, 1000/1500/2000 µs | neutral 1500 µs | |
| Blade PTO | Relay | GPIO26 active high | off | latching; no engaging contact designed yet (conflict C1) |
| Engine kill | Relay | GPIO20 active high | off (de-energised) | energise-to-run; nothing asserts it yet |

Timing constants: `safing_write_timeout_s 0.5`, stop retry 1 s for up to 120 s, `command_deadman`
(default hold 500 ms, max 2000 ms), `actuation_supervision.interval_ms 200`.

Interlocks in config: `require_engine_running_for_blade: true`, `disengage_blade_in_reverse: true`,
`stop_on_peer_loss: true` (ruling R36).

---

## 3. Process and system architecture

```
 operator browser ──HTTP/WS──► frontend/server.mjs (Express static + proxy, :3000, SocketGuard reserve)
                                    │  /api → 127.0.0.1:8081, /api/v2/ws/telemetry
                                    ▼
 ┌──────────────────────────── Raspberry Pi 5 + Hailo-8L (systemd, /apps/lawnberry-pi) ───────────────┐
 │ backend.src.main:app (uvicorn, --workers 1, :8081, custom LawnBerryHttpProtocol)                    │
 │   middleware (body limit, correlation, rate limit, security, input validation)                      │
 │     └► api/ + api/routers/  ──► services/ ──► drivers/ (GPIO, I2C, UART, USB)                       │
 │            │                     ├► safety/ (one E-stop latch, watchdog, interlocks, triggers)      │
 │            │                     ├► nav/ (pure algorithms: coverage, fence, planner, path follower)  │
 │            │                     ├► core/ (config, globals, persistence SQLite, simulation, health)  │
 │            │                     └► websocket_hub → WS topics (telemetry.*, system.*, jobs.progress)│
 │   lawnberry-camera.service (sole camera + Hailo owner) ◄── unix socket ── camera_ipc_client         │
 │   lawnberry-outputs-guard.service (kills a hung backend, writes safe outputs)                        │
 └───────┬────────────────────────────────────────────────┬─────────────────────────────────────────────┘
         │ direct Ethernet 10.73.56.0/30                   │ HaLow (house LAN over radio) / WiFi
         │ 47800 heartbeat (both ways, 52 B LBHB)          │ thor_link_service (UDP JSON, off unless configured)
         │ 47801 IMU Alta→Pi (80 B LBIM, 50 Hz)            ▼
         │ 47802 detections Alta→Pi (LBDT, 5 Hz)     NVIDIA Thor: stereo_sense (SGBM depth + obstacle + YOLO ONNX)
         │ 47803 cut line Alta→Pi (LBCL)             dataset_receiver :15454 (training uploads)
         ▼                                                + off-mower: workshop/ training, gpu_host/ leases
   Libre Alta (backup controller, observe-only)
     controller_agent  alta_imu  alta_npu  stereo_relay  altapanel
```

### 3.1 Startup order (`backend/src/main.py` `lifespan`)

The order is deliberate; a change to it is a safety change.

1. `observability.start_writing()`, network posture logged.
2. `ConfigLoader()` → `app.state.{config_loader, hardware_config, safety_limits}`; `websocket_hub.bind_app_state`.
3. `warm_up_latch_writer()`; **`restore_latch()`** — a persisted E-stop comes up latched.
4. OpenAPI pre-built (`bulk.run(app.openapi)`).
5. VL53L0X XSHUT pair addressing (real hardware only, lazy import).
6. `GPSDegradationMonitor` start.
7. `HaLowLinkService` start (unconditional; reports UNKNOWN without a radio).
8. `validate_on_start(loader)` → `app.state.safety_validation`.
9. Safety monitor (`get_safety_monitor()`) + event bridge (`set_safety_event_handler`).
10. **Tractor setup:** `tractor = get_tractor_service()`; tilt limit, attestation arming
    (`arm_attestation(attestation_clear_distance_m)`), engine-running voltage thresholds, navigation hooks
    (`attach_blade_permit`, `attach_motion_limiter(obstacle_limiter)`). Then:
    - If `tractor.enabled`: `record_outputs()`; `GuardLink` to the outputs guard (real hardware or guard socket
      set); sensor manager warm-up; `await tractor.initialize()`; **`start_tractor_safety(...)`** (two-source
      watchdog + actuation self-check + tilt monitor; fails closed).
    - Else: `TractorSafetyMonitor` alone (tilt monitor only — the tilt cutoff runs even with the platform off; a
      tilt over the limit latches the E-stop).
11. `ObstacleStopMonitor` (ToF guard sampled at 20 Hz; `LiveSafetyTriggers` for battery/temperature;
    `CompositeObstacleGuard` = ToF + `VisionObstacleGuard`).
12. `start_thor_link_for_app` (off unless `config/thor_link.yaml`), Thor uploader (`THOR_UPLOAD_ENABLED=1`).
13. `get_controller_link_service().start()` (no socket until configured; never in SIM).
14. `get_peer_detector_service().start()` (Alta detections, no-op without key/addresses).
15. `get_cutline_service().start()` (Alta cut line, same).
16. Embedded camera in `SIM_MODE=1` only; schedules runner, history recorder, teach service.
17. `websocket_hub.start_telemetry_loop()`, systemd beat, outputs guard beat.

### 3.2 The single process model

State lives in process memory (one E-stop latch, one tractor service, one websocket hub), so the backend **must run
with `--workers 1`**. It is supervised by systemd (`Type=notify`, `WatchdogSec=600ms`) and by the separate
`lawnberry-outputs-guard` process, which holds a local socket and kills + writes safe outputs if the backend's beats
stop (`backend/src/cli/outputs_guard.py`).

---

## 4. Safety architecture

### 4.1 The one E-stop latch (`backend/src/safety/estop_handler.py`)

- The latch is the flag `core.globals._safety_state["emergency_stop_active"]`. `RobotState.navigation_mode` and
  `TractorState.emergency_stop_active` are derived views.
- **Every stop entry point funnels through it**: legacy and v2 emergency routes, the tractor route, navigation mode,
  geofence breach, watchdog, obstacle stop, the tractor service. `latch_estop(reason)` sets the flag first (before
  any `await`), halts autonomy (pauses running missions, cancels the AI drive loop), sets the RobotState label, and
  starts the database write off the event loop (latch row + `estop.latch` audit row).
- **Persistence**: `PersistenceLayer.save_estop_latch` (system_config row 2), restored at startup by `restore_latch`;
  an unreadable row comes up latched. Writes go through one dedicated writer thread (`warm_up_latch_writer`).
- **Clear**: `clear_emergency_stop(cleared_by, note)` refuses (`EstopClearRefused`) while any stop-class interlock is
  active (`clear_blockers()` from `safety_triggers`) or while a stop is still driving the outputs (`stop_in_flight()`).
  The clear writes an `estop.clear` audit row and returns the tractor's `clear_emergency()` result
  (`blade_hold` says what was not released until a fresh level tilt reading).
- **The latch never silently drops**: a restart comes up latched; only an operator clear releases it.
- `run_to_completion()` runs a stop in its own task so the caller's cancellation cannot interrupt the safing sequence.

### 4.2 Watchdog (`backend/src/safety/watchdog.py`)

Two independent heartbeat **sources**, both required:

- `ACTUATION_SOURCE` — fed by the tractor's actuation self-check (`supervise_once`) after reading the PCA9685
  back: outputs as written, chip running, no write fault, deadman running, a latched stop really safe.
- `SAFETY_MONITOR_SOURCE` — fed by `TractorSafetyMonitor` after a *completed* tilt cycle (50 ms poll, 20 Hz).

On a trip: latch the shared E-stop, revoke authorisation, await `on_timeout` (the tractor's `emergency_stop`), await
`latch_durable`. It repeats the stop every `retrip_interval_s` while a source stays silent (so a neutral write that
failed is retried), and re-arms by itself once all sources are fresh again; the latch stays until an operator clear.
It runs in the event loop it supervises, so a blocked loop is caught by the outputs guard instead.

### 4.3 The actuation chokepoint (`TractorControlService` + `tractor_gates.py`)

Every command (manual, navigation, mission, AI) goes through `TractorControlService`. One rule list,
`build_gates(svc)` in `backend/src/services/tractor_gates.py`, is both what refuses commands (`_blocker`) and what
the dashboard shows as `interlocks`. List order = refusal reporting order:

| # | Gate id | Blocks | Met when |
|---|---|---|---|
| 1 | `platform_enabled` | all commands | `tractor.enabled` is true (enforced by routes too; direct callers like missions bypass it) |
| 2 | `estop_clear` | levers, throttle, blade_on, authorize | no E-stop latched |
| 3 | `authorized` | motion beyond neutral, throttle above idle, blade_on | `state.authorized` |
| 4 | `stop_confirmed` | levers, throttle, blade_on | no stop running/unconfirmed (`stop_pending` false) |
| 5 | `engine_running` | blade_on | charging voltage says engine runs (active only when `require_engine_running_for_blade`) |
| 6 | `not_reversing` | blade_on | both levers not negative (`disengage_blade_in_reverse`) |
| 7 | `tilt` | clear_emergency, authorize | no `tilt_detected`; active when tilt protection active or tripped |
| 8 | `imu_reading` | blade_on, levers, throttle, authorize | IMU fresh (`tilt_protection_active`) |
| 9 | `tilt_verified` | blade_on | last E-stop clear was on a fresh level reading (`blade_hold is None`) |
| 10 | `blade_permit` | blade_on | navigation holds no blade veto (`_blade_permits`) |
| 11 | `attested` | blade_on | operator attestation valid (`tractor_attestation`, ruling R17) |
| 12 | `obstacle` | clear_emergency, authorize | no `obstacle_detected` |
| 13 | `interlock_state` | clear_emergency, authorize | stop interlocks readable |
| 14 | `peer_link` | levers, throttle, blade_on, authorize | second controller's heartbeat heard (active when `stop_on_peer_loss`; ruling R36) |
| 15 | `relay_pins` | motion/authorize or blade_on | relay pins assigned and read back |
| 16 | `calibrated` | levers, throttle, authorize | lever/throttle pulses measured |
| 17 | `servo_bus` | levers, throttle, authorize | PCA9685 bus reachable |
| 18 | `actuation_verified` | levers, throttle, blade_on, authorize | actuation self-check clean |

Safe-direction commands (neutral, idle, blade-off) are **always** accepted (`_blocker` lets them through). Gates that
are inactive in config show as `GateState.INACTIVE` (dashed in the UI), never as met.

**Stop machinery** (`tractor_stop.py`, mixed into the service): `_begin_stop()` supersedes any queued motion pulse
and puts neutral/idle on the three channels; `_end_stop(failed)` records what could not be confirmed and a background
retry re-asserts every `stop_retry_interval_s`; `stop_pending` keeps motion refused until neutral has landed.
`emergency_stop` latches the shared E-stop first, drops both relays, then centres servos in its own task.

### 4.4 Triggers, fault injection and fail-closed rules

- `safety/safety_triggers.py` — `SafetyTriggerManager` holds stop-class interlocks (`tilt_detected`,
  `obstacle_detected`, `interlock_state_unavailable`, …). `clear_blockers()` reads them for the E-stop clear.
- `safety/live_triggers.py` — battery low/critical (sustained for `battery_sustain_s`) and high-temperature triggers
  raised from the obstacle monitor's sensor loop.
- `safety/tractor_safety_monitor.py` — tilt monitor (50 ms poll; cutoff 200 ms to blade stop) and `start_tractor_safety`
  wiring. IMU loss is **not** an E-stop (ruling R29): `_imu_lost` revokes authorisation once; the `imu_reading` gate
  refuses motion until a reading returns; neutral/idle/blade-off still accepted.
- **Fail closed** throughout: no reading is "no reading", never zero. An unmeasured threshold is `null` and refuses
  (`engine_running_voltage: null`, `attestation_clear_distance_m: null` refuse blade-on and mission start).
- `safety/obstacle_stop.py` — `ObstacleStopMonitor` samples the cached ToF guard at 20 Hz, publishes holds, stands
  autonomous runs down; `CompositeObstacleGuard` takes the stricter of ToF and the vision guard; the ToF chain is
  authoritative — a vision "clear" can only lower a cap, never raise one, and the vision guard fails open.
- `safety/stopping_distance.py`, `safety/loop_delay.py`, `safety/safety_validator.py`, `safety/motor_authorization.py`.

### 4.5 What the safety chain does **not** do (by owner ruling)

- No external hardware watchdog and no added physical E-stop (D3): a blocked loop or dead process is caught only by
  the outputs guard / peer heartbeat / systemd.
- Software cannot crank the engine (R4) and cannot stop it either yet: engine kill relay GPIO20 exists but nothing
  asserts it; the engine mark comes from the INA3221 charging voltage, whose thresholds are `null` until measured.
- With `tractor.enabled: false` (shipped): watchdog, actuation self-check and the stops on lost IMU/Alta do not run.
  The tilt monitor does and a tilt over the limit latches the E-stop.
- Every tractor command route answers 503 when the platform is disabled at start (emergency stop, revoke,
  stop-engine still answer).

---

## 5. Backend (FastAPI)

### 5.1 Layout (`backend/src/`)

| Package | Role |
|---|---|
| `main.py` | App assembly, lifespan (see §3.1), router mounting, middleware |
| `api/` | Legacy modules (`rest.py` monolith `/api/v2`, `rest_v1.py` `/api/v1`, `mission.py`, `navigation.py`, `fusion.py`, `dashboard.py`, `health.py`, `status.py`, `metrics.py`, `safety.py`) and current `api/routers/*.py` (25 modules) |
| `services/` | Domain layer, one long-lived service per concern (62 modules) |
| `drivers/` | `actuators/` (PCA9685, tractor servos/relays), `sensors/` (GPS, IMU, ToF, INA3221, BME280, stereo), `ai/` (Hailo, YOLO26 decode, VLA) |
| `safety/` | E-stop, watchdog, triggers, tractor safety monitor, obstacle stop (high risk) |
| `nav/` | Pure algorithms: coverage planner/rows/patterns, geofence/fence limits, fix limits, odometry, path follower/planner, heading estimator, thor_strategist, pose tracker |
| `core/` | `config_loader`, `globals` (shared mutable dicts), `persistence` (SQLite, schema v4), `simulation` (the one SIM_MODE reader), `health`, `observability`, `site` (property config), `network_posture`, `credential_policy`, `ws_policy`, `connection_guard`, `uvicorn_protocol` |
| `middleware/` | Body limit, correlation id, global rate limiting, security, input validation, API-key auth, emergency-path exemption |
| `models/` | Pydantic v2 shared models |
| `cli/` | `outputs_guard`, `safe_outputs`, `safety_commands`, `sensor_commands`, `lever_calibration`, `camera_picture`, `secrets_cli`, `remote_access_daemon`, `acme_renew` |
| `compat_stubs/` | Test-only stand-ins; never imported by production code |

### 5.2 Conventions a developer must not break

- **API mounting:** current routers are added in `main.py` with `prefix="/api/v2"`; legacy modules are mounted without
  a prefix and write `/api/v2/...` in their decorators. Never mix the styles — the path doubles. Do not grow `rest.py`
  or `rest_v1.py`.
- **Auth:** write endpoints use `Depends(require_operator_auth)` (`api/deps.py`), which accepts a bearer token from
  `/api/v2/auth/login` or a manual-control `X-Session-Id` from `POST /api/v2/control/manual-unlock`. It returns at
  once unless `OPERATOR_AUTH_REQUIRED=1`. The **code default is 1**; the systemd unit and the test suite set `0`
  (ruling R3). On the mower `admin`/`admin` is not a login (in SIM_MODE any non-empty password logs in).
- **Simulation check:** call `core.simulation.is_simulation_mode()`; only the value `1` means simulation.
  `tests/unit/test_simulation_mode_parser.py` fails on any other read of `SIM_MODE` in `backend/src`.
- **Never assume hardware:** import hardware libraries inside functions and return early in simulation (reference
  `drivers/sensors/bme280_driver.py`).
- **Service access:** module singleton + accessor (`get_tractor_service()`); call the accessor each time.
  DI is direct accessor calls, except where tests override (`get_mission_service`, `require_operator_auth`).
- **Shared mutable state:** mutate the dicts in `core/globals.py`; rebinding a scalar imported from there changes
  only the importing module's copy.
- **Async/I-O:** blocking serial/I2C via `asyncio.to_thread` or a dedicated writer thread (PCA9685 has one).
  Background loops: `asyncio.create_task` + `while` with `CancelledError` handling; idempotent start/stop.
- **Errors:** `HTTPException` in routes; `JSONResponse` 403/423 for safety blocks; domain exceptions subclass
  `RuntimeError`.
- **Config:** read `app.state.hardware_config` / `safety_limits`; local overlays exist (`hardware.local.yaml`,
  `limits.local.yaml`, `tractor.local.yaml`, `stereo.local.yaml`, `thor_link.local.yaml`); path overrides via
  `LAWNBERRY_{CONFIG,LOG,DATA}_DIR`, `LAWN_{SECRETS_PATH,HARDWARE_LOCAL_PATH}`; secrets via
  `core/secrets_manager.py` and `.env`.
- **Logging:** `logging.getLogger(__name__)`; structured events via `core/observability.py`.
- **Style:** ruff (0.15.19), line length 100, rules `E,F,I,UP,B`, target py311. `controller_agent/` and `panels/` carry
  their own `ruff.toml`. Never black.

### 5.3 API surface

- `/api/v2/...` — the current surface. Mounted routers: `rest` (map zones/locations, emergency, docs), `auth`,
  `telemetry` (WS `/api/v2/ws/telemetry`, SSE, export), `sensors`, `maintenance`, `recording`, `camera`, `ai`
  (`/api/v2/ai`), `thor`, `maps`, `map_imagery`, `autonomy`, `tractor`, `controllers`, `capture`, `halow`, `rtk`,
  `settings`, `teach`, `weather`, `planning`, `schedules`, `history`, `coverage`, `diagnostics`, `ops`
  (`/api/v2/ops`), `safety`, plus legacy-prefixed `mission`, `navigation`, `fusion`, `dashboard`, `health`, `status`,
  `metrics`; `rest_v1` on `/api/v1`.
- Health: `/health`, `/healthz`, `/api/v2/health` (liveness/readiness in `maintenance`).
- **Emergency paths** (`middleware/emergency_paths.py`) are the only state-changing routes needing no credential and
  the only ones no rate limiter may refuse (descriptor-exhaustion defence: `connection_guard`, `uvicorn_protocol`).
- Manual drive: `session_id` from `POST /api/v2/control/manual-unlock`; tractor routes in `api/routers/tractor.py`
  (levers, throttle, blade, stop-engine, authorize, revoke, emergency-stop, clear, attestation).
- Controllers routes (`api/routers/controllers.py`) command nothing; they report the link and re-arm.

### 5.4 Telemetry

```
drivers/sensors/* → services/sensor_manager.py (SensorManager.read_all_sensors)
  → services/websocket_hub.py (_telemetry_loop; topics in websocket_topics.py, payloads in websocket_telemetry.py)
  → WS /api/v2/ws/telemetry  ({event:"telemetry.data", topic, data})
  → frontend/src/services/websocket.ts (useWebSocket().subscribe) → Pinia stores and views
```

- **Topics:** `telemetry.{power,navigation,sensors,environmental,tof,stereo_camera,motors,system,weather,tractor,controllers,detections}`,
  `system.{health,performance,connectivity,safety}`, `jobs.progress`.
- **Cadence:** rate floor 5 Hz (ruling R1); the hub clamps a client's cadence to 5–10 Hz; `telemetry.controllers` and
  `telemetry.detections` run every 0.2 s (5 Hz, matching the peer heartbeat and the Alta inference rate).
- **WS policy** (`core/ws_policy.py`): per-client socket budgets, handshake limiter, message budget, valid topics.
- **Snapshot read:** `dashboard_telemetry` and `websocket_hub.current_telemetry(max_age_s=0.5)`.

### 5.5 Persistence

- SQLite `data/lawnberry.db` via `core/persistence.py` (`PersistenceLayer`, `SCHEMA_VERSION = 4`, four migrations):
  `system_config` (E-stop latch row 2), `planning_jobs`, `telemetry_snapshots`, `hardware_telemetry_streams`,
  `map_zones`, `map_config`, `audit_logs`, `schema_version`.
- Plus JSON/YAML files under `config/` and `LAWNBERRY_DATA_DIR` (missions, schedules, teach recordings, job history,
  recordings, telemetry streams, remote-access config/status).
- `lawnberry-database.service` runs migrations before the backend (`Before=`).

### 5.6 Navigation, missions, autonomy

- `services/navigation_service.py` with mixins `navigation_{ai,feed,fix,guards,home,mission,obstacle,pose,support}.py`;
  `mission_service.py`, `autonomy_service.py`; pure algorithms in `nav/`.
- **Every autonomous leg goes through the tractor chokepoint**, so every gate applies.
- Position/fix rules (`config/limits.yaml`): `position_max_accuracy_m 2.0`, `autonomy_min_fix rtk_fixed`,
  `rtk_max_correction_age_s 30.0`, `sensor_loss_grace_s 2.0`, `heading_max_age_s 1.0`, `position_max_age_s 2.0`,
  `fix_holdoff_s 3.0`, `fix_loss_window_s 30.0`. A non-RTK fix, a fix with unknown correction age (R12), or one over
  the accuracy cap is treated as a missing position; per-tick containment (`geofence_buffer_meters 0.5`) latches the
  E-stop if any part of the machine nears a boundary/exclusion.
- Attestation (R17): one operator attestation (nobody within N m, on the page) is good for one blade engagement or
  one autonomous start; void after E-stop, revoke or 60 s unused; `N` is `null` until the owner sets it, so blade-on
  and autonomous start are refused.
- Teach-and-repeat (`teach_service.py` + `teach_*.py`, `api/routers/teach.py`): records a driven path (GPS only, never
  drives), reviews/simplifies, saves as a path; a recording left active comes back paused.
- Capture (`services/capture_service.py`, `capture_integrity.py`): teleop capture sessions with per-stream JSONL
  (gps/imu/commands/camera), monotonic clock, integrity gate on stop.
- Schedules, job history, coverage preview, weather, remote access, ACME — read-mostly services.

### 5.7 Camera and IPC

- **One owner:** only `python -m backend.src.services.camera_stream_service` (unit `lawnberry-camera`) opens the
  cameras and the Hailo. The backend calls it over a Unix socket (`services/camera_ipc_client.py`): `get_frame`,
  `get_stereo_frame`, `get_stereo_jpegs`, `get_stereo_depth`, `get_detections`, `detector_status`, `stereo_status`,
  `load_vla`, `infer_vla`, `vla_status`, and `frame_stream` (async generator).
- **Hailo driver** `drivers/ai/hailo_driver.py` (HailoRT 4.24 VDevice/InferVStreams, network group, no scheduler);
  **decoder** `drivers/ai/yolo26.py` (sidecar spec `lawnberry-detector/1..4`: `logit_offset`, `class_conf_thresholds`,
  `middle_look`; letterbox; NMS-free top-k decode to source pixels; `looks`, `join_looks`, `decode_looks`).
- **Blind lens** (`yard_perception/blind.py`): a picture with nothing to see is not analysed; after 20 such pictures
  the detector state is `stale` (no "no boxes" from a covered lens).
- Detections reach the API/WS via `services/hailo_detections.py` (entry `hailo` in `/api/v2/ai/detectors` and
  `telemetry.detections`).

---

## 6. Drivers and sensors (Pi side)

| Device | Driver | Bus/address | Fitted today | Notes |
|---|---|---|---|---|
| GPS/RTK Quectel LC29H-DA | `drivers/sensors/gps_driver.py` + `nmea_feed.py` | UART `/dev/ttyAMA0` 115200 (or `GPS_DEVICE`) | yes (on the Pi) | `NmeaFeed` single reader; `EpochAssembler` per-epoch fix; GGA/RMC/GST parsing, checksum, correction age |
| IMU — Sense HAT LSM9DS1 on the Alta | `drivers/sensors/bno085_driver.py` (`_RemoteUdpSource`, transport `remote-udp`) + `bno085_rvc.py` (`lsm9ds1.py` tilt filter) | UDP 47801 from `10.73.56.2`; `stale_after_s 0.2`; mounting unverified placeholder | yes (on the Alta) | one HMAC-sealed datagram per 20 ms; frames from any other address dropped; key `LAWNBERRY_CONTROLLER_LINK_KEY` |
| ToF VL53L0X ×2 | `drivers/sensors/vl53l0x_driver.py` | I2C bus 3, `0x29`/`0x30`; XSHUT GPIO17/27 | not fitted (`tof_config.fitted: false`) | XSHUT pair addressing at startup (real HW only) |
| INA3221 power monitor | `drivers/sensors/ina3221_driver.py` | I2C bus 3, `0x40`; ch3 battery (50 A/75 mV shunt) | fitted? gives no reading | channels 1,2 unused; engine mark = charging voltage threshold (null until measured) |
| BME280 | `drivers/sensors/bme280_driver.py` | I2C bus 3, `0x76` | not fitted | returns `not_fitted` |
| Stereo USB camera ELP-USB960P2CAM-V90 | camera service (V4L2) | USB | yes | left eye feeds the Hailo detector |
| Pi Camera v2 | camera service (picamera) | CSI | yes | the Alta's detector/cut-line frames come from `GET /api/v2/camera/npu-frame` |
| PCA9685 | `drivers/actuators/pca9685_driver.py` (writer thread, `hold`, read-back `verify_outputs`) | I2C bus 3, `0x41` | bench only | positional servos `tractor_actuators.py`; relay driver via lgpio (read-back) |
| SSD1306 OLED | none in backend | I2C bus 3, `0x3C` | — | listed so nothing else takes its address |

Driver abstraction (`drivers/base.py` `HardwareDriver`): `initialize()/start()/stop()/health_check()`, simulation
fallback in SIM_MODE, `DriverRegistry` builds instances from `config/hardware.yaml`.

---

## 7. Pi–Alta link and the Alta programs

### 7.1 The direct Ethernet link (`10.73.56.0/30`)

Netplan files `systemd/controller-link/60-lawnberry-controller-link.{pi5,alta}.yaml`; reload with `netplan generate &&
networkctl reload && networkctl reconfigure eth0` — **never `netplan apply`**.

| Port | Direction | Protocol | Period | Sender → receiver |
|---|---|---|---|---|
| 47800 | both ways | `LBHB` v1, 52 B (20 B body + HMAC-SHA256) | 200 ms | `controller_agent/agent.py` ↔ `services/controller_link_service.py` |
| 47801 | Alta → Pi | `LBIM` v1, 80 B (magic/version/flags/reserved/boot_id/seq/yaw_epoch/up/accel/yaw + MAC) | 50 Hz | `alta_imu/stream.py` → `BNO085Driver` remote-udp |
| 47802 | Alta → Pi | `LBDT` v1, `28+10·count+32` B, ≤16 dets | 5 Hz | `alta_npu/stream.py` → `services/peer_detector_service.py` |
| 47803 | Alta → Pi | `LBCL` v1, `32+ceil(rows·cols/2)+32` B, ≤64×64, ≤2048 cells | on frame | `alta_npu/cutline_stream.py` → `services/cutline_service.py` |
| 8081 HTTP | Alta → Pi | `GET /api/v2/camera/npu-frame?size=320`, `/camera/stream.mjpeg`, `POST /api/v2/ai/thor/stereo` | 5 Hz | `alta_npu/feed.py`, `stereo_relay` |

Every datagram is HMAC-SHA256 sealed with `LAWNBERRY_CONTROLLER_LINK_KEY` (64 hex chars; Alta `/etc/lawnberry/link.env`,
Pi `/apps/lawnberry-pi/.env`, never in git, never printed). Receivers check: source address = configured peer, exact
length, magic+version, valid MAC (`compare_digest`), `boot_id != 0`, reserved bits zero, RFC-1982-newer `seq`, new
`boot_id` retires the old session. Freshness is judged by the receiver's monotonic clock.

### 7.2 Alta-side programs (standalone, no `backend/` imports)

| Program | Python | Purpose | Unit |
|---|---|---|---|
| `controller_agent/` | 3.10 stdlib | Backup heartbeat half; **observe-only** (`AUTHORITY = "observe"`, no GPIO/I2C imports); latched fault in `/var/lib/lawnberry-controller-agent/fault-latch.json` | `lawnberry-controller-agent.service` |
| `alta_imu/` | 3.10 stdlib | Owns `/dev/i2c-1` Sense HAT (LSM9DS1 @0x6a, FIFO 119 Hz → `TiltFilter`), samples, streams 50 Hz, panel API on `/run/lawnberry-imu/api.sock` | `lawnberry-imu.service` + `alta-i2c-ao.service` |
| `alta_npu/` | 3.11 in `/opt/lawnberry-npu/rootfs` (tflite-runtime 2.14, numpy, Pillow, Mesa Teflon delegate 25.0.7) | Advisory detector (LBDT) + cut-line segmenter (LBCL); fetches NPU frames at 5 fps; also loads `yard_perception/` | `systemd/alta-npu/lawnberry-npu.service` + overlay |
| `stereo_relay/` | 3.10 stdlib | Pi stereo MJPEG → Thor (HTTP :8090); signs Thor results back to the Pi (`X-Link-Signature`); 1.5 Mbit/s budget | `stereo-relay.service` |
| `panels/altapanel` | 3.10 stdlib | Alta admin panel :1337; reads IMU via unix socket | `altapanel.service` |

### 7.3 Behaviour on loss

- **Alta or link lost** (ruling R36): heartbeat lost at 600 ms (detected ≤ 0.7 s, ruling R25) → `fault_latched`
  `peer_timeout` → authorisation revoked, blade and engine-kill relay dropped, levers neutral, throttle idle;
  `peer_link` gate keeps motion refused until the Alta is heard again **and a person re-arms** on the Controllers page.
  Without a configured heartbeat the platform does not enable. The Alta itself has no outputs and only reports.
- **Re-arming:** each side clears only its own latch; a recovered link never re-arms by itself; a backend restart
  latches both controllers — re-arm both after every deploy.
- **IMU silence:** not an E-stop (R29); `imu_reading` gate refuses motion/authorise; neutral/idle/blade-off accepted.
- **NPU:** int8 graphs run silently wrong on the NPU — only uint8 is valid; model load failure sets
  `detector_problem`/`cutline.problem`, both failing exits 1; 10 consecutive inference failures exit for restart.
  Both detectors are **advisory** (ruling R18); nothing in `safety/`, gates or navigation reads Alta detections.
- **Stereo relay:** no key/port → exit 2; only the Thor address may POST (403); >64 KiB → 413.

---

## 8. Perception and models (three tiers)

### 8.1 Tiers

| Tier | Hardware | Runs today | Code |
|---|---|---|---|
| 1 | Pi 5 Hailo-8L (13 TOPS, HailoRT 4.24) | Yard detector (installed 1 Jan 2027 00:17 CST, advisory) on the stereo left eye | `camera_stream_service.py`, `drivers/ai/{hailo_driver,yolo26}.py` |
| 2 | Libre Alta NPU (VIPNano-QI, Teflon) | Stock SSDLite MobileDet (COCO) at 5 fps; cut-line model not installed | `alta_npu/{feed,detector,stream,service}.py`, `peer_detector_service.py` |
| 3 | Thor / V100 | Code complete, not running (no calibration; front edge unmeasured) | `thor/stereo_sense/*`, `stereo_relay/`, `thor_stereo_service.py`, `vision_obstacle_guard.py` |

### 8.2 Model inventory (state on `main`, 1 Jan 2027)

| Model | Where | State |
|---|---|---|
| Yard detector `real_v3_full_r21_final` (rc2; YOLO26m, 61 classes, 640 px, round 21/60 of `real_v3_full`) | Pi Hailo | **Installed**, setting C (offset 0.39, 0.25, one look): advisory grade; P4 no verdict. 51.0 ms/picture, 14.4 analysed pictures/s live (floor 5) |
| Tuned conversion rc3 `rc3_real_v3_r21_tuned` (same ONNX, level-2 HEF) | Pi Hailo | Candidate; emulation screen passed (mean AP50 0.5241 vs rc2 0.5092; hard-stop 0.758 vs 0.718); chip passes **pending** (2 Jan) |
| Ground-type `ground_v1` (13 ground classes, 640 px → ONNX → HEF) | Pi Hailo | Trained (Thor, 100 rounds, 17.5 h, mIoU 0.72), compiled, scored on chip 1 Jan (no-go→drivable 5.77% vs 6.11% ONNX; 22.0 ms alone; beside rc2 in turn 12.6/12.6/s); **not in service** |
| Alta candidate `lb_alta_md_v1` (uint8 416×416, person+child as one, pet) | Alta NPU | Candidate; export 98/100 at 0.40, 99/100 at 0.25; 93/99 ops on NPU; board test **pending** (after 2 Jan 13:07) |
| Stock SSDLite MobileDet COCO | Alta NPU | Running |
| Cut-line segmenter (LBCL v1) | Alta NPU | Trained, not installed |
| Zoo YOLO26s COCO (`zoo-yolo26s-coco`) | — | The old "stock" baseline for the Pi |
| VLA (`lawnmower_vla.hef`) | Pi Hailo | Code only; **not trained**; AI mode cannot start |
| Trial `real_v4b_paste_v1` (V100) | — | Dropped at round 6 by its rule |

### 8.3 What the installed detector does and does not do

- Scope (owner, 30 Dec): people, children, dogs/cats, yard things; wildlife is out of scope.
- On the chip, vs stock YOLO26s at 0.25 / one look (found of 100): person 80.5 vs 76.6; child 94.7 vs 93.9; pet 79.0
  vs 81.4 (p = 0.110, not behind); small people at camera size 61.3 vs 39.8; small pets 79.7 vs 59.7; lawn frames
  with a stop box 1 vs 2 of 690. At equal false stops (8/690) small people+pets: 83.7 vs 61.2.
- **Advisory only.** No stop reaches the gate (0.98): from confidence 0.05 it finds 0.906 of people, 0.841 of pets,
  0.873 of children; the distance forecast reaches 0.98 at no distance.
- Loose things without a name (hoses): 0 of 23 by name at 0.25 on the old held-out set, 3 of 53 on the new public
  set; wire: 1 of 77 real cords, 73 of 150 drawn (training used related drawings).
- **P4 has no verdict**: a hard-stop class needs 150 labelled boxes; E holds 4 of `wire` (a first wire test set now
  exists: 231 boxes = 4 + 77 real + 150 drawn; chip gate **pending** (2 Jan's third pass)).

### 8.4 Release rule (`experiments/release/RULE.md`, data outside the repo)

- Test sets: **E** 1,164 held-out photos / 3,228 boxes; **L** 690 empty-lawn frames; **S** 1,169 small subjects;
  **P** fair pets set. Stock = YOLO26s COCO at 0.25, one look.
- Settings: **A** offset + second look + per-class limits; **B** offset + two looks 0.25; **C** offset + one look
  0.25 (what rc2 ships); **D2/D1** one stop-class limit set on L so false stops ≤ stock's; M2/M1 information only.
- **P-points:** P1 on board ≤ 200 ms; P2 every number from the chip; P3 better than the stock on E, S, L (sign
  test p < 0.05 and > 1/100; 3c held-out day halves; 3d negative-marked photos); P4 the gate
  (`scripts/eval_detector.py --gate` with the shipped sidecar); P5 card + install/rollback rehearsed; P6 owner
  gates/approach tests.
- **Advisory grade** = P1+P2+P3+P5 with P4 reported; **stop grade** = all six.
- **Chip passes** (`chip_pass.sh`): pass 1 dumps every box from 0.015 with the plain sidecar → `chip_offset.py`
  derives the logit offset; pass 2 with `cand.json`; pass 3 = P4 gate; `p` = fair pets. At most 3 `--go` passes a day.
- **Tuned replacement rule** (31 Dec 22:07): emulation screen first, then on the chip P1–P3; replaces rc2 only if
  it fails nowhere against rc2's chip rows and finds significantly more in ≥ 1 of E person/child/pet, S people/animals.
- **Install:** `install_on_pi.sh <rc>` (dry / `--go`), rollback `install_on_pi.sh rollback --go`; recorded in
  `experiments/release/installed.txt`.

### 8.5 Training pipeline (`workshop/`, `gpu_host/`, `thor/`)

- **Data:** corpora under `~/lawnberry-data/datasets/` — `real_v2` 155,102 photos (COCO + LVIS + Open Images; no
  synthetic), `real_v3n_86f3ee6a3b3d` 208,562 photos (adds Visual Genome, ADE20K, V3Det, 3,908 drawn cords). Ground
  corpus and the Alta view are separate.
- **Tools:** `workshop/build_yard_dataset.py`, `dataset_stats.py`, `ignore_bands.py` (ignore rows beside labels),
  `autolabel.py` (MM Grounding DINO), `label_recordings.py`, `train_detector.py` (flags `--real`, `--sdg`, `--model`,
  `--tag`, `--epochs`, `--imgsz`, `--batch`, `--device`, `--workers`, `--compile`, `--resume`, `--patience`,
  `--ignore-bands`, validates `nms=False`), `export_detector.py {tflite|onnx|check|net|spec|class-limits|reference}`,
  `train_ground.py`, `ground_score.py`, `train_cutline.py`, `detector_eval.py` (class limits, match, summarize).
- **Classes:** `workshop/classes.py` — 61 classes, ids append-only, tiers 1–5 (`RECALL_GATE` 0.98/0.85/0.80/0.70/0.80),
  hard-stop = person, pet, wildlife, child, wire.
- **GPUs (R38):** every card program in `gpu_host/parts.py`; identify a machine with `python3 -m gpu_host track`;
  long jobs via `python3 -m gpu_host run <part>` (leases `needs_mib`, `CUDA_VISIBLE_DEVICES=""` for CPU parts,
  refuses while the owner's router holds the V100). V100 is x86-64 only for Hailo compile (`hailo_compile.sh`).
  Thor: aarch64, CUDA 13 (Isaac Sim 6.2 renders at ~137 s/frame). V100: sm_70, CUDA 12.6, no AVX2/bf16.
- **Data flow to the backend:** detections from Hailo (IPC), Alta (UDP 47802), Thor stereo (relay → `POST
  /api/v2/ai/thor/stereo` → `ThorStereoService.ingest` → `VisionObstacleGuard` → `CompositeObstacleGuard`); Thor
  planner link (`thor_link_service.py`, ≤1200 B, 10 Hz uplink); uploads to the Thor dataset receiver (`THOR_UPLOAD_ENABLED=1`).

---

## 9. Operator surface

### 9.1 Frontend (`frontend/`, Vue 3 + TS + Vite 5 + Pinia + vue-router)

- **Build/serve:** `npm run build` = `vue-tsc --build --force && vite build`; production `frontend/server.mjs`
  (Express :3000, `BACKEND_URL` default `http://127.0.0.1:8081`), unit `lawnberry-frontend.service`.
- **HTTP:** one axios instance `services/api.ts` — bearer token injected, one refresh retry on 401, all paths
  `/api/v2/...`; E-stop endpoints defined once (`EMERGENCY_STOP_ENDPOINT`, `EMERGENCY_CLEAR_ENDPOINT`, 4 s timeout).
- **Realtime:** native `WebSocket` via `services/websocket.ts` (`getSharedSocket`, one per channel); `useWebSocket()`
  with reference-counted topic subscriptions (first listener subscribes, last unsubscribes), reconnect with
  capped backoff (1 s → 15 s, jitter), ping/pong heartbeat, `set_cadence`.
- **Stores (Pinia setup):** `system`, `tractor`, `controllers`, `power`, `mission`, `map`, `schedules`, `teach`,
  `auth`, `confirm`, `preferences`, `toast`. `system.ts` derives `platform` and `dataMode` (`real` only from
  `GET /dashboard/telemetry.simulated === false`).
- **Command queue** (`useCommandSender.ts`): serial per-channel queue, latest value wins, neutral jumps the queue
  and retries; 429 honours `Retry-After`.
- **Routes** (`router/index.ts`): Dashboard, AI, Controllers, Telemetry, Manual Control (`/tractor`, `/control`
  redirects), Settings, Maps, Planning, Mission Planner, Diagnostics, Teach, RTK Diagnostics, Docs Hub, Login, Ops.
  `router/nav.ts` is the single list for nav and command palette.
- **Design system** (`DESIGN.md`): two sanctioned dark dialects — the **Neon Field Terminal** (shell + Dashboard, AI,
  Controllers, Telemetry, Diagnostics, Teach) and the **Ready Room** (Manual Control, Settings, Maps, Planning,
  Mission Planner, RTK Diagnostics, Docs Hub); tokens in `src/assets/theme.css`; Sunlight variant `[data-theme="pro"]`.
  **No data is not zero**: unknown shows as unknown/dashed, simulated carries the SIMULATED marker.
- **Tests:** Vitest specs under `frontend/tests/{unit,integration}`, `vitest.setup.ts` mocks `@/services/api` and
  `@/services/websocket` wholesale (add new named exports there); Playwright e2e against the built `dist/`; `e2e-live`
  is a separate SIM smoke.

### 9.2 Panels (`panels/`, stdlib only)

| Panel | Host : port | Role |
|---|---|---|
| `pi5panel` | Pi 5 :1337 | Overview, network, HaLow, Alta link, GPS/RTK, IMU, vision, mower (read-only), services, devices, system; reads backend over HTTP; runs as root with a `runner` that never uses a shell |
| `netpanel` | Orange Pi 4 Pro and Pi Zero 2 W :1337 | NetworkManager profiles/scan in a checkpoint (rollback unless confirmed), HaLow AP, RTK base workflow, services |
| `altapanel` | Alta :1337 | Alta status, network, HaLow, IMU (over the IMU socket), services, devices |

All three: `serve|passwd` entry point, `ThreadingHTTPServer`, scrypt password store, 12 h idle sessions, 64 KiB body
limit, CSP `default-src 'self'`, `sitefile.py` reading `/etc/lawnberry/site.env`. None imports `backend/`.

### 9.3 The two-property rules (R39)

- No address, network, station name, serial number or measurement of one property is in the code; per-property values
  live in `/etc/lawnberry/site.env` (template `config/site.env.example`; read by `backend/src/core/site.py`,
  `scripts/site_file.sh`, `panels/*/sitefile.py`); per-mower values in `config/*.local.yaml`; secrets/calibration on
  each board are never copied between boards (`docs/second-mower.md`).

---

## 10. Build, test and CI model

### 10.1 Environments

- **Backend:** `uv sync --frozen --all-extras --dev`; `uv.lock` committed for aarch64; `uv lock --locked` in CI.
  `SIM_MODE=1` is the one simulation switch (`core/simulation.py`).
- **Frontend:** Node ≥ 18, npm with `package-lock.json`.
- **Panels:** standard library only (Python 3.10 for altapanel/netpanel, 3.12 for pi5panel).
- **Alta programs:** 3.10 (host), `alta_npu` 3.11 in its own root.
- **Lint:** `uvx ruff@0.15.19 check .` and `format --check .`; `shellcheck` for scripts; `systemd-analyze verify` for units.

### 10.2 Test suites

- `tests/unit/` (323 files): one per service/driver/middleware; construct directly, `monkeypatch` I/O.
- `tests/contract/` (45): one per API surface/sensor.
- `tests/integration/` (39), `tests/hil/`, `tests/soak/`, `tests/fixtures/`.
- `tests/conftest.py` sets `SIM_MODE=1`, `OPERATOR_AUTH_REQUIRED=0`, permissive rate limits; resets auth counters,
  network budgets and the E-stop latch between tests. No global singleton reset beyond that — reset what you touch.
- `frontend/tests/unit` (62 `*.spec.ts` files) + e2e; `panels/*/tests` (altapanel tests are not run by any workflow).

### 10.3 CI gates (`.github/workflows/`)

| Workflow | Fails when |
|---|---|
| `lint.yml` | ruff check or format fails |
| `sim-tests.yml` | pytest (SIM_MODE=1) fails on 3.11 or 3.12; netpanel or pi5panel unittest fails; `/health` smoke fails |
| `webui-build.yml` | Vitest, build or Playwright fails; pi5panel-e2e fails |
| `deps-lock.yml` | lock out of date, or banned platform strings in `pyproject.toml` |
| `docs-drift.yml` | code changed without a docs change, or `docs/code_structure_overview.md` drifted |
| `pr-hygiene.yml` | workflow deleted, or code/docs PR without journal + docs change |
| `todo-policy-check.yml` | TODO/FIXME/XXX/HACK not in `TODO(vN): … - Issue #N` form |
| `config-lint.yml` | yamllint, dotenv-linter, shellcheck, systemd-analyze fail |
| `hardware-guard.yml` | pin/address conflict, missing registry entries, banned terms |
| `secret-scan.yml` | credential-shaped literal in added lines |
| `dep-audit.yml`, `codeql.yml` | advisory |

---

## 11. Deployment and operations

- **Deploy a tag, not a branch** (`docs/runbooks/deploy.md`): Pi — `git checkout -qf "$T"`, build frontend, render
  and diff units with `install_services.sh --destdir`, install changed units, restart, verify, **re-arm both
  controllers**. Alta — `git archive` + rsync to `/opt/lawnberry`, `systemd/alta-npu/install.sh`, restart, re-arm
  (`docs/runbooks/deploy-alta.md`). Never deploy while authorised, blade engaged or engine running.
- **`systemd/install_services.sh`**: templates rendered (`@LB_USER@`, `@LB_ROOT@`), every unit must be listed in
  `INSTALL_UNITS` / `NOT_INSTALLED_UNITS` / `LEGACY_UNITS`; roles `default | rtk-base | rtk-rover`; root scripts go to
  `/usr/local/sbin`; `--root` must be a real checkout; credentials gate when auth is on.
- **Units by host:** Pi 5 — `lawnberry-backend`, `lawnberry-frontend`, `lawnberry-camera`, `lawnberry-outputs-guard`,
  `lawnberry-database`, `lawnberry-health`, `lawnberry-remote-access`, backup/cert timers, `halow-*`, RTK rover bridge
  and corrections. Alta — `lawnberry-controller-agent`, `lawnberry-imu`, `alta-i2c-ao`, `lawnberry-npu` (+ overlay),
  `stereo-relay`. AP boards — `netpanel`, `netpanel-ap@`, `netpanel-relay`, `rtk-base`. Thor — `thor-stereo-sense`,
  `thor-dataset-receiver`.
- **HaLow:** two access points (Orange Pi 4 Pro for the Pi 5, Pi Zero 2 W for the Alta), bridged into the house LAN;
  `halow-link-watch` and the hardware watchdog are **not** installed by owner rule (cold power cycle only);
  `halow_lan_routes.sh`, `halow_dhcp_kick.sh`, `halow_wifi_failover.sh`, `halow_txcap.sh` are timer-driven on the Pi.
- **RTK:** base on the Pi Zero (LC29H(BS), TCP 5017), rover on the Pi 5 (`rtk-gps-bridge` 5015/5016, NTRIP or base).
- **Backup/recovery:** `scripts/backup_system.sh` / `restore_system.sh`, `docs/disaster_recovery.md`,
  `docs/runbooks/recovery.md`.
- **Constitution** (`.specify/memory/constitution.md`, version 8.1.0) rules: ARM64 Linux + Python `>=3.11,<3.13`; the
  camera has one owner; safety defaults off; motion needs authorisation; E-stop overrides everything; limits come
  from `config/limits.yaml`; hardware must match `spec/hardware.yaml`; never actuate a real mower from a development
  change; no secrets/coordinates committed; no library outside the established stack without an amendment.

---

## 12. Invariants and failure modes a newcomer must know

1. **One E-stop latch**, in process memory (`core/globals`), persisted to SQLite; backend runs `--workers 1`; a
   restart comes up latched; only `clear_emergency_stop` releases it, and only when no stop-class interlock is active
   and no stop is in flight.
2. **One actuation chokepoint** with one gate list; safe-direction commands always accepted; every autonomous leg
   goes through it too.
3. **No reading is not zero**: absent sensors read `not_fitted`/offline; unmeasured thresholds are `null` and refuse.
4. **SIM vs real:** `SIM_MODE=1` exactly; hardware imports inside functions; simulation drives no GPIO/servo.
5. **Peer failsafe:** with the platform enabled, losing the Alta stops the mower; the Alta only observes; a person
   re-arms both controllers after any restart.
6. **IMU loss** is not an E-stop: revoke once, refuse motion, accept safe direction.
7. **No engine crank by software** (R4); no engine stop relay asserted yet; engine mark = charging voltage threshold
   (null until measured).
8. **Advisory detectors:** Hailo yard detector, Alta NPU detector, cut line, Thor stereo — none is a stop source.
9. **Sidecar + class list are part of the model:** changing a HEF needs its matching sidecar (`hef_sha256`,
   `logit_offset`, limits, look); class ids append-only; a decoder that doesn't know a schema refuses the model.
   A code update of the camera service needs a `lawnberry-camera` restart.
10. **The link key** (`LAWNBERRY_CONTROLLER_LINK_KEY`) is one 64-hex secret per mower, never in git, never printed.
11. **No address/measurement of one property in code** (R39); per-property values in `/etc/lawnberry/site.env`,
    per-mower in `config/*.local.yaml`.
12. **Never run Hailo compile or detector training on the Thor/Pi's card carelessly** — R38: use `gpu_host`; the V100
    is shared with the owner's language models and must not be pushed off.
13. **`config/controllers.yaml` is all `null`** on purpose and must not be edited on the Pi — set env in `.env`.
14. **Never `netplan apply`** on Pi 5/Alta; **never edit a tracked unit's list without `install_services.sh`**.
15. **Docs travel with code**: a PR touching code needs `docs/` + `memory/agent_journal.md` changes; run
    `scripts/sync_code_structure.py --check --base origin/main`.

---

## 13. Where things stand (state on 1 Jan 2027, `main` `d4593775`)

- **Yard detector** rc2 installed on the Pi (1 Jan 00:17 CST) as an advisory stereo detector; advisory grade, P4 no
  verdict. **Pending, not yet done (written before they run):** tuned conversion rc3's chip passes 1–2; the wire gate
  pass 3; a 53-photo public hose test and a 231-box wire test exist; emulated HAR previews on the wire and hose sets
  only (not chip numbers).
- **Ground model** `ground_v1` trained and compiled; scores accepted on the chip; **not in service** (the camera
  service holds one model); no install/rollback runbook yet.
- **Alta candidate** `lb_alta_md_v1` exported (uint8, 98/100 agreement at 0.40); board test **pending** (after 2 Jan 13:07); install
  is a separate decision; stock SSDLite runs today.
- **Trial** `real_v4b_paste_v1` on the V100 dropped at round 6 by its written rule; the full run `real_v3_full`
  stopped after round 40 by its stop rule (round 21 its best).
- **Mower** dormant, never driven or cut; tilt cutoff runs; no RTK fix at the last board read; IMU fresh.
- **Records** PRs #94 (rc5 + outcomes), #96 (model cards in `docs/models/`), #95 (trainer scoring of the chip head,
  ignore bands) merged.

---

## 14. Directory map

| Path | Purpose |
|---|---|
| `backend/src/` | FastAPI app: `api/`, `services/`, `drivers/`, `safety/`, `nav/`, `core/`, `middleware/`, `models/`, `cli/` |
| `frontend/` | Vue 3 dashboard (`src/{views,components,stores,services,composables,router,types,utils}`), `server.mjs`, tests |
| `panels/{pi5panel,netpanel,altapanel}/` | Stdlib board admin panels with tests and deploy files |
| `alta_imu/`, `controller_agent/`, `alta_npu/`, `stereo_relay/`, `yard_perception/` | Standalone Alta/NPU programs and shared perception code |
| `workshop/`, `gpu_host/`, `thor/`, `gpu_host/requirements/` | Training/data/export tools, GPU host lease manager, Thor services |
| `systemd/` | Unit files, timers, `install_services.sh`, per-role subdirectories |
| `scripts/` | Ops, CI checks, diagnostics, installers (`halow_*`, `check_*`, `eval_detector.py`, `capture_yard_frames.py`) |
| `config/`, `spec/hardware.yaml` | Runtime config (+ `.local.yaml` overlays), canonical hardware registry |
| `tests/{unit,contract,integration,hil,soak,fixtures}` | Backend pytest suites (428 tracked files, 392 `test_*.py`) |
| `docs/` | Architecture, runbooks (`docs/runbooks/`), model cards (`docs/models/`), codemaps, this document |
| `hardware/` | CAD and board files (`mounts/`, `base_station/`, `halow/`, `control/`) |
| `plan/`, `memory/agent_journal.md`, `.specify/` | Plans/results, append-only journal, constitution/templates |
| `~/lawnberry-data/` (outside repo) | Datasets, training runs, release candidates, experiment notes |

---

*Written 1 January 2027 from the repository at `main` `d4593775` (code, docs, three parallel subsystem inspections and
direct reading of `backend/src/main.py`, `safety/`, `services/tractor_gates.py`, `core/persistence.py`, `config/`,
`spec/hardware.yaml`). Update this file in the same change as any architecture change.*
