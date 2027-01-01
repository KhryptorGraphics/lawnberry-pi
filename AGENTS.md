# Repository Guidelines

Verified against `main` at `cca58921` plus the corrections of 2026-12-24 and 2026-12-28. Where a statement here and the code disagree, the code is right: fix this file in the same change.

## Project Overview

LawnBerry Pi v3 is the control software for an autonomous conversion of a Toro TimeCutter 77603 zero-turn mower (the one recognized platform, see `docs/tractor-platform.md`). Three layers:

- **Pi 5 (primary controller).** The FastAPI backend (package `backend.src`, Python `>=3.11,<3.13`; the Pi runs 3.12) drives the RTK GPS, the stereo USB camera and the Pi camera, the VL53L0X ToF pair, INA3221, BME280, the PCA9685 servo board (left lever, right lever, throttle) and two GPIO relays (blade PTO, engine kill); the ToF pair, INA3221 and BME280 are not fitted or give no reading yet. A Hailo-8L on PCIe runs the camera detector. The camera service owns the Hailo and the cameras.
- **Libre Alta (backup controller).** Standalone programs that import nothing from `backend/`: `alta_imu/` owns the Sense HAT and streams the IMU to the Pi, and `controller_agent/` is the Alta half of the heartbeat (both Python 3.10, standard library); `alta_npu/` runs an advisory object detector (and the cut-line segmenter, not installed yet) on the Pi camera's frames, inside its own Debian root (Python 3.11, `tflite-runtime`, NumPy, Pillow), with `yard_perception/`; `stereo_relay/` passes the stereo video to the Thor (not installed yet). They share the direct Ethernet link to the Pi (`10.73.56.0/30`).
- **Operator surface.** A Vue 3 + TypeScript dashboard in `frontend/` (served by `frontend/server.mjs`, an Express static server and proxy). Board admin panels live in `panels/` (`altapanel` on the Alta, `netpanel` on the HaLow access point board, `pi5panel` on the Pi 5), standard library only.

Things that are true now and easy to get wrong:

- `config/tractor.yaml` ships `enabled: false`, and the deployed Pi runs it that way. While it is disabled the tractor watchdog, the actuation self-check and the stops on a lost IMU or a lost Alta do not run; the tilt monitor does, and tilt over the limit latches the E-stop (`docs/deployment-guide.md`, "Tilt on the default platform"). Never set it `true` in a change; the owner does that on the mower.
- Software cannot crank the engine (owner ruling R4): there is no starter relay, route or UI. The engine-running mark comes from the INA3221 charging voltage, whose thresholds in `config/limits.yaml` are `null` until measured.
- The IMU is not on the Pi. The Sense HAT is on the Alta; the Pi's IMU driver reads its sealed stream (`imu.transport: remote-udp` in `config/hardware.yaml`). With the platform enabled, losing it revokes authorisation and stops the mower without an E-stop latch.
- With the platform enabled, losing the Alta stops the mower, and a person re-arms it (owner ruling R36, `interlocks.stop_on_peer_loss`). The Alta itself has no outputs. Its detector stream is advisory and never a stop source; the tilt cutoff acts on its IMU stream.
- Model training happens off the Pi (`workshop/`), on the property's GPU machine: an NVIDIA Thor or a server with a Tesla V100 (`gpu_host/`, `docs/gpu-machines.md`). `thor/` holds the services meant to run on that machine, whichever it is; the Pi runs inference only. Running today: the 61-class yard detector `real_v3_full_r21_final` on the Pi's Hailo-8L since 1 January 2027 (`docs/models/yard-detector.md`: advisory only, advisory grade, P4 no verdict) and SSDLite MobileDet (COCO) on the Alta's NPU (a small candidate waits for its board test, `docs/models/alta-candidate.md`). The ground-type model is compiled and scored on the Pi's chip but not in service (`docs/models/ground-type.md`). There is no VLA model. The old push-mower stack (RoboHAT motor controller, IBT-4 blade driver, ultrasonic sensors) is deleted from `backend/`; `robohat-rp2040-code/` is leftover firmware that nothing in `backend/` imports.
- Some titles still say "v2" (`pyproject.toml`, the FastAPI title, `frontend/package.json`). It is the same codebase.
- The governing rules are `.specify/memory/constitution.md` (version 8.1.0). Read the Open gaps list in its Principle VI before touching anything in `backend/src/safety/` or the tractor service.

## Architecture & Data Flow

`backend/src/main.py` assembles the app and its lifespan. Startup order matters:

1. Network posture is logged, then `ConfigLoader()` puts `config_loader`, `hardware_config` and `safety_limits` on `app.state`; `websocket_hub.bind_app_state`.
2. A persisted E-stop latch is restored (`safety/estop_handler.py`): the mower comes up latched if it went down latched.
3. VL53L0X XSHUT addressing (real hardware only, lazy import), `GPSDegradationMonitor`, `HaLowLinkService`, `validate_on_start()`, then the safety monitor and its event handler, the Thor stereo result service and the obstacle guard (ToF plus the stereo vision guard).
4. The tractor service. When `tractor.enabled`: `initialize()` and `start_tractor_safety` (watchdog, actuation self-check, tilt monitor; it fails closed). Otherwise the tilt monitor alone (`TractorSafetyMonitor` without a watchdog).
5. The obstacle monitor, the Thor link (off unless configured), Thor uploads (`THOR_UPLOAD_ENABLED=1`), the controller heartbeat and the Alta's detection and cut-line receivers (no-ops without `config/controllers.yaml`/env and the link key, never in SIM).
6. An embedded camera, in `SIM_MODE=1` only; schedules, recorder, teach; then `websocket_hub.start_telemetry_loop()` and the beat to systemd and the outputs guard.

Telemetry (the live path):

```
drivers/sensors/*  ->  services/sensor_manager.py (SensorManager.read_all_sensors)
  ->  services/websocket_hub.py (_telemetry_loop; topics in websocket_topics.py, snapshots in websocket_telemetry.py)
  ->  WS /api/v2/ws/telemetry  (api/routers/telemetry.py; topic messages {"event","topic","data"})
  ->  frontend/src/services/websocket.ts (useWebSocket().subscribe)  ->  Pinia stores and views
```

- Topics include `telemetry.{power,navigation,sensors,environmental,tof,stereo_camera,motors,system,weather,tractor,controllers,detections}`, `system.{health,performance,connectivity,safety}` and `jobs.progress`. The telemetry rate floor is 5 Hz (R1): the hub clamps a client's cadence to 5 to 10 Hz and the controllers and detections topics run every 0.2 s. Payload types are `TelemetryTopicPayloadMap` in `frontend/src/types/telemetry.ts`, which does not list every topic yet.
- **Camera.** Only `python -m backend.src.services.camera_stream_service` (unit `lawnberry-camera`) opens the cameras and the Hailo. The backend asks it over a Unix socket (`services/camera_ipc_client.py`): frames, stereo frames, detections, and the VLA (`load_vla`, `infer_vla`).
- **Pi-Alta link.** UDP on `10.73.56.1` (Pi): 47800 heartbeat (`services/controller_link_service.py`, `controller_peer.py`), 47801 IMU (`drivers/sensors/bno085_driver.py`, class `_RemoteUdpSource`), 47802 detections (`services/peer_detector_service.py`), 47803 cut line (`services/cutline_service.py`). Every datagram is HMAC-sealed with `LAWNBERRY_CONTROLLER_LINK_KEY`; the wire formats are in `docs/imu-on-the-alta.md`, `docs/alta-npu-detections.md` and `docs/controller-link-setup.md`. Never print or commit the key.
- **Tractor.** Commands pass through one chokepoint, `services/tractor_service.py` (`TractorControlService`), which asks `services/tractor_gates.py` (`build_gates`) for the interlock list: authorisation, E-stop, tilt, `imu_reading`, `engine_running`, `attested`, servo bus, blade permit and more. Stops are `services/tractor_stop.py`; the self-check is `services/tractor_supervision.py`; actuator I/O is `drivers/actuators/pca9685_driver.py` and `tractor_actuators.py`.
- **E-stop latch.** One latch, owned by `safety/estop_handler.py`, kept in-process in `core/globals.py` and persisted until an operator clears it. State lives in process memory, so the backend must run with `--workers 1`.
- **Persistence.** SQLite through `core/persistence.py` (`PersistenceLayer`, versioned `MIGRATIONS`, default `data/lawnberry.db`) plus JSON and YAML files under `config/` and `LAWNBERRY_DATA_DIR`.
- **Navigation and missions.** `services/navigation_service.py` (with `navigation_*.py` mixins), `mission_service.py`, `autonomy_service.py`; pure algorithms in `nav/`. Every autonomous leg goes through the tractor chokepoint, so every gate applies.

### API surface

- Current endpoints live under `/api/v2`: add a module in `backend/src/api/routers/<name>.py` (`router = APIRouter()`), then mount it in `main.py` with `prefix="/api/v2"`.
- Older modules (`api/mission.py`, `navigation.py`, `fusion.py`, `dashboard.py`, `health.py`, `status.py`, `metrics.py`) are mounted without a prefix and write `/api/v2/...` in their decorators. Never mix the two styles; the path doubles.
- `api/rest.py` is the legacy monolith (ruff carve-outs in `pyproject.toml`) and `api/rest_v1.py` serves `/api/v1`. Do not grow either.
- Auth: write endpoints use `Depends(require_operator_auth)` (`api/deps.py`), which returns at once unless `OPERATOR_AUTH_REQUIRED=1`. The code default is `1`; `systemd/lawnberry-backend.service` and the test suite set `0` (owner ruling R3: authentication off). Login is `/api/v2/auth/login`; on the mower `admin`/`admin` is not a login (under `SIM_MODE=1` any non-empty password logs in). Manual drive endpoints use a `session_id` from `POST /api/v2/control/manual-unlock`.
- With the platform disabled at start, every tractor command route answers 503, neutral, idle and blade-off too; emergency stop, revoke and stop-engine still answer.

## Key Directories

| Path | Purpose |
| --- | --- |
| `backend/src/api/routers/` | Current HTTP and WebSocket route modules |
| `backend/src/services/` | Domain layer, one long-lived service per concern |
| `backend/src/drivers/` | `actuators/` (PCA9685, tractor), `sensors/` (GPS, IMU, ToF, INA3221, BME280, stereo), `ai/` (Hailo); subclass `HardwareDriver` in `drivers/base.py` |
| `backend/src/nav/` | Navigation algorithms (coverage, geofence, planner, odometry, fix limits). The most unit-testable code |
| `backend/src/safety/` | E-stop, watchdog, triggers, live battery/temperature triggers, tractor safety monitor, obstacle stop. High risk |
| `backend/src/core/` | Config loader, persistence, observability, globals, health, `simulation.py` |
| `backend/src/middleware/`, `models/`, `cli/` | Request middleware; shared Pydantic v2 models; operator and maintenance entry points |
| `backend/src/compat_stubs/` | Test-only stand-ins for missing optional packages. Never import from production code |
| `alta_imu/`, `controller_agent/`, `alta_npu/`, `stereo_relay/` | Standalone Libre Alta programs (Python 3.10; `alta_npu/` on 3.11 in its own root); units in `systemd/` |
| `yard_perception/` | Detector decoding and class lists shared by the Alta, the Thor and the backend |
| `gpu_host/` | The two GPU machines (Thor, V100 server): what each can run, installing it, sharing the card |
| `workshop/`, `thor/` | Model training and export; services that run on the GPU machine |
| `panels/{altapanel,netpanel,pi5panel}/` | Board admin panels, standard library, each with `tests/` and `deploy/` |
| `frontend/src/{views,components,stores,services,composables,types,utils,router}` | Vue app |
| `frontend/tests/{unit,integration,e2e,e2e-live}` | Vitest specs and Playwright specs |
| `tests/{unit,contract,integration,hil,soak,fixtures}` | Backend pytest suites |
| `config/` | `hardware.yaml`, `limits.yaml`, `tractor.yaml`, `controllers.yaml`, `default.json`, `logging.yaml`, `nginx.conf` |
| `spec/` | `hardware.yaml` (canonical hardware registry, CI-checked), `agent_rules.md`, `secret_scan_allow.txt` |
| `systemd/` | Units, timers, `install_services.sh`, and per-role subdirectories (`controller-link/`, `alta-npu/`, `rtk-base/`, `rtk-rover/`, `halow-pi5/`) |
| `scripts/` | Ops, CI checks and diagnostics (`halow_*.sh` are installed on the Pi as timer-driven units) |
| `hardware/` | CAD and board files: `mounts/`, `base_station/`, `halow/`, `control/` |
| `docs/` | Operator and developer docs; `docs/runbooks/` has one page per bench or deploy task; `docs/CODEMAPS/` and `docs/code_structure_overview.md` are generated |
| `plan/` | Plans, decisions and results (`plan/2026-12-04-completion/STATUS.md` says where the project stands) |
| `memory/agent_journal.md` | Append-only agent journal |
| `.specify/` | spec-kit templates, scripts and the constitution |

## Development Commands

Run backend commands from the repo root. Importing `backend.src` creates `data/lawnberry.db` and reads `config/` relative to the working directory.

```bash
# Backend environment (matches CI)
uv sync --frozen --all-extras --dev
uv lock                      # required after editing dependencies in pyproject.toml

# Run the API without hardware
SIM_MODE=1 uv run uvicorn backend.src.main:app --host 0.0.0.0 --port 8081 --reload

# Lint and format (CI pins this ruff; uv sync does not install it)
uvx ruff@0.15.19 check .           # add --fix to autofix
uvx ruff@0.15.19 format .          # CI runs: format --check .

# Backend tests
SIM_MODE=1 uv run pytest -q
SIM_MODE=1 uv run pytest tests/unit
SIM_MODE=1 uv run pytest tests/unit/test_imu_remote_udp.py

# Panel tests (standard library)
python3 -m unittest discover -s panels/netpanel/tests -t panels/netpanel
python3 -m unittest discover -s panels/pi5panel/tests -t panels/pi5panel

# Repo checks that CI also runs
bash scripts/check_docs_drift.sh
python3 scripts/sync_code_structure.py --check --base origin/main     # --fix rewrites docs/code_structure_overview.md
python3 scripts/check_hardware_pin_conflicts.py
python3 scripts/check_no_secrets.py --base origin/main
bash scripts/check_constitution.sh

# Frontend (from frontend/)
npm ci
npm run dev                  # Vite on :3000, proxies /api (and its WebSockets) to 127.0.0.1:8081
npm run build                # vue-tsc --build --force && vite build
npm run type-check           # vue-tsc --build --force
npm run lint                 # eslint with --fix: it edits files
npm test                     # vitest run
npm run test:e2e             # build + playwright install + playwright test
```

`SIM_MODE=1` is the one switch that keeps a development machine away from hardware. It is parsed in one place (`core/simulation.py`, `is_simulation_mode()`): only the value `1` means simulation, and any other value, `true` included, means real hardware. Always set `SIM_MODE=1` exactly. The backend port is 8081 everywhere (systemd, `server.mjs`, the Vite proxy, `BACKEND_URL` overrides it).

## Code Conventions & Common Patterns

### Hard rules (constitution: `.specify/memory/constitution.md`)

- **ARM64 Linux, Python `>=3.11,<3.13`.** No x86-only, Windows or macOS dependencies. `deps-lock.yml` fails when `pyproject.toml` mentions `x86_64`, `win32`, `msvc`, `pycoral` or `edgetpu`, even in a comment. `pycoral`/`edgetpu` never enter the main environment.
- **The camera has one owner**, `lawnberry-camera`; everything else uses its socket.
- **Two properties (R39)**: no address, network or station name, serial number or measurement of one property goes into the code. What one property shares is in `/etc/lawnberry/site.env` (`config/site.env.example`, read by `core/site.py`, `scripts/site_file.sh` and each panel's `sitefile.py`; `tests/unit/test_site_file.py` holds them together); what is measured on one mower is in `config/*.local.yaml`. Without them a program behaves as at the first property. `docs/second-mower.md` lists who reads what.
- **Two GPU machines (R38)**: whatever needs a graphics card installs and runs on the Thor (aarch64, CUDA 13) and on the V100 server (x86-64, compute capability 7.0, CUDA 12.6, no bf16, no AVX2). List it in `gpu_host/parts.py` for both, lock its packages for both, recognise a machine with `gpu_host`, never by a card's index or name, and start long jobs with `python3 -m gpu_host run`: the V100 is shared with the owner's language models, which nothing of ours may push out.
- **Safety first**: the system defaults to OFF, motion needs operator authorisation, E-stop overrides everything, the tilt cutoff drops the blade, limits come from `config/limits.yaml`. A commit that touches E-stop, motor, blade or geofence code states constitutional compliance in its message.
- **Hardware must match `spec/hardware.yaml`.** `hardware-guard.yml` runs `scripts/check_hardware_pin_conflicts.py` across it, `config/tractor.yaml` and `config/hardware.yaml` (GPIO pins, I2C buses and addresses). Any pin or address change edits the registry in the same PR.
- Never actuate a real mower from a development change: test tractor behaviour with `SIM_MODE=1` only.
- Never commit a coordinate, a password, a key or a token. `scripts/check_no_secrets.py` scans the lines a PR adds (`docs/secret-scanning.md`); the link key lives only in `.env` files on the boards.
- No library outside the established stack without a constitution amendment.

### Backend patterns

- **Never assume hardware.** Import hardware libraries inside functions and return early in simulation. Reference: `drivers/sensors/bme280_driver.py` (`initialize()` checks `is_simulation_mode()`, then imports `smbus2` inside the method).
- **Simulation check**: call `core.simulation.is_simulation_mode()`; `tests/unit/test_simulation_mode_parser.py` fails on any other read of `SIM_MODE` in `backend/src`.
- **Service access**: a module singleton and an accessor, e.g. `get_tractor_service()` in `services/tractor_service.py`; call the accessor each time. `NavigationService.get_instance()` is the classmethod variant; `websocket_hub` and `persistence` are eager module singletons.
- **Dependency injection** is mostly direct accessor calls. `Depends(...)` is used where tests override it (`get_mission_service`, `require_operator_auth`); keep `# noqa: B008` on those parameters.
- **Shared mutable state**: mutate the dicts in `core/globals.py` (`_safety_state[...] = ...`); rebinding a scalar imported from there changes only the importing module's copy.
- **Async and I/O**: blocking serial and I2C work goes through `asyncio.to_thread` or a dedicated writer thread (`drivers/actuators/pca9685_driver.py` has one). Background loops are `asyncio.create_task` plus `while` with `asyncio.CancelledError` handling and idempotent start/stop.
- **Fail closed**: no reading is "no reading", never zero or a default. An absent sensor reads `not_fitted` or offline, an unmeasured threshold is `null` and refuses, and nothing guesses.
- **Errors**: `raise HTTPException(status_code=..., detail=...)` in routes; `JSONResponse` with 403/423 for safety blocks. Domain exceptions subclass `RuntimeError`.
- **Logging**: `logger = logging.getLogger(__name__)`; structured events through `core/observability.py` (`record_event`, `record_error`).
- **Models**: Pydantic v2 only. Shared models in `backend/src/models/`; route-local request and response models inline in the router. `SafetyInterlock` exists in two model modules (`models/safety_interlock.py` and `models/control_session.py`), so import from the specific one.
- **Config**: read `app.state.hardware_config` and `app.state.safety_limits`; `config/hardware.local.yaml`, when present, overlays `hardware.yaml` (`LAWN_HARDWARE_LOCAL_PATH` moves it), and so do `limits.local.yaml` (measurements only), `stereo.local.yaml` (`mount:` only) and `thor_link.local.yaml`. A deploy replaces the tracked files and keeps the local ones. Path overrides use `LAWNBERRY_{CONFIG,LOG,DATA}_DIR` and `LAWN_{SECRETS_PATH,HARDWARE_LOCAL_PATH}`. Secrets go through `core/secrets_manager.py` and `.env`, never into tracked files.
- **Style**: ruff, line length 100, rules `E,F,I,UP,B`, `target-version = "py311"`. `controller_agent/` and `panels/` carry their own `ruff.toml` (Python 3.10 for the Alta and Orange Pi code; `panels/pi5panel` runs on 3.12). Never use black.
- **New Alta-side or panel code** imports nothing from `backend/`; a wire format shared with the backend gets a parity test (`tests/unit/test_alta_imu_tilt_parity.py` is the pattern).

### Frontend patterns

- SFCs use `<script setup lang="ts">`. Pages are `views/*View.vue`; components are PascalCase in feature folders; composables are `composables/useX.ts`; types in `src/types/`. Import with the `@/` alias.
- **State**: Pinia setup stores, `export const use<Name>Store = defineStore('<id>', () => {...})`.
- **HTTP**: go through `src/services/api.ts` (one axios instance, bearer token from the auth store, one refresh retry on 401) with full `/api/v2/...` paths.
- **Realtime**: a native `WebSocket` through `src/services/websocket.ts` (`useWebSocket()`), not socket.io. One connection per channel, shared by every caller; topics are reference-counted; it reconnects with capped backoff.
- **Formatting**: Prettier (`.prettierrc.json`: no semicolons, single quotes, width 100). ESLint 8 with `.eslintrc.cjs`; unused arguments are prefixed `_`.
- Type-only imports use `import type`.

### Repo conventions

- **TODO format**: `TODO(v3): description - Issue #123`. `FIXME`, `XXX` and `HACK` fail the hook and CI (`scripts/pre-commit-todo-check.sh`, `todo-policy-check.yml`).
- **Commits**: Conventional Commits, `feat(scope): subject`. Branches: `feat/...`, `fix/...`, `docs/...`, `complete/...`. Squash merge to `main`; never push to `main`.
- **Docs travel with code.** A PR that touches `backend/`, `frontend/`, `systemd/`, `scripts/`, `spec/` or `docs/` must also change `memory/agent_journal.md` and a file under `docs/` (`pr-hygiene.yml`). `docs-drift.yml` separately requires a change in `docs/`, `spec/`, `README.md` or `.specify/memory/AGENT_JOURNAL.md` when code changed, and fails when `docs/code_structure_overview.md` has drifted from the changed files (`python3 scripts/sync_code_structure.py --fix`).
- PRs may not delete files under `.github/workflows/`.
- Shell scripts start with `#!/usr/bin/env bash` and `set -euo pipefail` and pass shellcheck; systemd units pass `systemd-analyze verify`; every unit file must be named in one of the lists in `systemd/install_services.sh`, or the installer refuses to run.
- `docs/runbooks/` is the authority for deploying and recovering the boards; read `deploy.md` before changing a unit or `install_services.sh`.

## Important Files

- `backend/src/main.py`: app assembly, lifespan, middleware and router registration.
- `backend/src/core/config_loader.py`, `core/globals.py`, `core/persistence.py`, `core/simulation.py`.
- `backend/src/services/tractor_service.py`, `tractor_gates.py`, `tractor_stop.py`, `tractor_config.py`: the actuation chokepoint and its interlocks.
- `backend/src/safety/estop_handler.py`, `tractor_safety_monitor.py`, `live_triggers.py`, `watchdog.py`.
- `backend/src/services/websocket_hub.py`, `websocket_topics.py`, `sensor_manager.py`, `navigation_service.py`, `mission_service.py`.
- `backend/src/drivers/sensors/bno085_driver.py` (the IMU driver and its `remote-udp` source), `lsm9ds1.py` (the tilt filter).
- `backend/src/api/deps.py` (`require_operator_auth`), `backend/src/api/routers/tractor.py`.
- `frontend/src/services/api.ts`, `frontend/src/services/websocket.ts`, `frontend/src/router/index.ts`, `frontend/server.mjs`, `frontend/tests/vitest.setup.ts`.
- `tests/conftest.py`: suite-wide environment and fixtures.
- `config/limits.yaml`, `config/hardware.yaml`, `config/tractor.yaml`, `spec/hardware.yaml`, `.env.example`.
- `systemd/lawnberry-backend.service`: the canonical production launch line and environment; `systemd/install_services.sh`.
- `.specify/memory/constitution.md`, `docs/tractor-platform.md`, `docs/tractor-acceptance-criteria.md`, `docs/OPERATIONS.md`, `docs/TESTING.md`.
- `plan/2026-12-04-completion/STATUS.md` and `RESULTS.md`: current state and measured results.

## Runtime/Tooling Preferences

- **Python**: `>=3.11,<3.13`; `.python-version` pins 3.11 and CI runs the simulation suite on 3.11 and 3.12 (the Pi runs 3.12). The Alta runs 3.10, so `alta_imu/`, `controller_agent/`, `stereo_relay/`, `panels/altapanel` and `panels/netpanel` must stay 3.10-compatible; `alta_npu/` runs on 3.11 inside its own root.
- **Packages**: `uv` with a committed `uv.lock` resolved for Linux aarch64. CI runs `uv lock --locked`, so dependency edits need `uv lock`. Hardware libraries are in the `[hardware]` extra.
- **Linting**: ruff only, as `uvx ruff@0.15.19`. No mypy or pyright configuration exists.
- **Node**: `>=18`, npm with `package-lock.json` (ESM). Do not add Bun, pnpm or yarn lockfiles. Toolchain: Vite 5, vue-tsc, Vitest 2 (jsdom), Playwright (chromium).
- **No Docker, Makefile or pre-commit framework.** Git hooks come from `scripts/install-hooks.sh`.
- **On the Pi**: units run `backend.src.main:app` with `--workers 1` on :8081 and the UI server on :3000 (`systemd/lawnberry-backend.service`, `lawnberry-frontend.service`), from the checkout the installer was told about (`@LB_ROOT@`, `/apps/lawnberry-pi`), with `SIM_MODE=0`. Deploy a tag, not a branch (`docs/runbooks/deploy.md`).
- Do not run hardware scripts (`scripts/pi_*`, `teleop.py`, `halow_*`) from a development machine, and do not touch the boards without reading the runbook for the task.
- `.gitignore` is broad (`*.spec`, `*.pyi`, `lib/`, `*.db`, `*.log`, `data/lawnberry.db`, `.env`, `config/secrets.json`); check `git status` for files that are silently ignored.

## Testing & QA

### Backend (pytest, `asyncio_mode = "auto"`, 300 s per-test timeout)

- `tests/unit/`: one file per service, driver or middleware. Construct the service directly and `monkeypatch.setattr` its private I/O methods.
- `tests/contract/`: one file per API surface or sensor (`test_rest_api_<area>.py`, `test_websocket_*.py`).
- `tests/integration/`: multi-component flows (auth, telemetry, backups).
- `tests/conftest.py` sets `SIM_MODE=1`, `OPERATOR_AUTH_REQUIRED=0` and permissive rate limits; tests of auth or lockout re-enable them with `monkeypatch.setenv`. It also resets the auth facade's counters, the network budgets and the E-stop latch between tests.
- There is no global singleton reset beyond that. Reset what you touch (`module._service_instance = None`, `observability.reset_events_for_testing()`).
- Test directories are not packages: a new test file must not reuse a basename that exists in another test directory.
- Gated suites: `RUN_PERF_TESTS=1`, `RUN_HW_TESTS=1`, `RUN_8H_SOAK=1`. Markers: `integration`, `perf`, `hil`, `soak`. Some tests `importorskip` optional packages (`shapely`, `cv2`, `PIL`), so a green run with skips may not have exercised them.
- Tractor and safety changes need tests of the unsafe case (an interlock that does not refuse, a stop that does not neutralise), not only the happy path. Hardware measurements are never claimed from a test.
- No coverage tool or threshold is configured. The constitution requires test-first development and full `SIM_MODE=1` coverage of new behaviour.

### Frontend

- Vitest specs live in `frontend/tests/{unit,integration}/**/*.spec.ts`, never under `src/`. Stores are tested with real Pinia (`setActivePinia(createPinia())`); components with `@vue/test-utils`.
- `tests/vitest.setup.ts` mocks `@/services/api` and `@/services/websocket` wholesale. Adding a named export to `services/api.ts` that a mounted view imports means adding it to that mock.
- Playwright serves the built `dist/` on :4173 and uses `MockBackend` (`tests/e2e/utils/mock-backend.ts`); `tests/e2e-live/` is a separate smoke against a SIM backend (`playwright.live.config.ts`) and is never pointed at the mower. Rebuild before running `npx playwright test` directly. On aarch64 set `LB_CHROME_PATH` to a local headless shell (see `docs/TESTING.md`).

### CI gates (`.github/workflows/`)

| Workflow | Fails when |
| --- | --- |
| `lint.yml` | `ruff check` or `ruff format --check` fails |
| `sim-tests.yml` | `SIM_MODE=1 uv run pytest -q` fails on Python 3.11 or 3.12, a panel suite fails, or the `/health` smoke test on :8000 fails |
| `deps-lock.yml` (PR) | `uv.lock` is out of date, or `pyproject.toml` holds banned platform strings |
| `webui-build.yml` (PR) | `npm test`, `npm run build` or Playwright fails (this is where Vitest runs in CI) |
| `docs-drift.yml` | Code changed with no change in `docs/`, `spec/`, `README.md` or the specify journal, or `docs/code_structure_overview.md` has drifted |
| `pr-hygiene.yml` (PR) | A workflow file was deleted, or a PR touching `backend/`, `frontend/`, `systemd/`, `scripts/`, `spec/` or `docs/` lacks a `memory/agent_journal.md` change or a `docs/` change |
| `todo-policy-check.yml` | A TODO-style marker in `backend/src`, `frontend/src` or `frontend/tests/e2e` is not `TODO(v3): ... - Issue #N` |
| `config-lint.yml` (PR) | `shellcheck`, yamllint, dotenv-linter or `systemd-analyze verify` fails |
| `hardware-guard.yml` (PR) | Pin or address conflicts, or `spec/hardware.yaml` lacks required entries (its `ethernet` and `bench_only` keys among them) |
| `secret-scan.yml` | `scripts/check_no_secrets.py` finds a credential-shaped literal in the lines the change adds |
| `dep-audit.yml`, `codeql.yml` | Advisory: `pip-audit` and `npm audit` do not block; CodeQL runs on a schedule |

<!-- gitnexus:start -->
# GitNexus — Code Intelligence

This project is indexed by GitNexus as **lawnberry-pi** (13895 symbols, 26163 relationships, 492 execution flows).

> Index stale? Run `node .gitnexus/run.cjs analyze --index-only` from the project root — it auto-selects an available runner. No `.gitnexus/run.cjs` yet? Bootstrap with `npx`, `bunx`, or `pnpm dlx` — e.g. `bunx gitnexus@latest analyze` (npm 11 npx crash; #1939).
> On query/context/impact/cypher object results, read staleness.status and branch/lastCommit. Re-analyze only for behind or diverged — current is clone HEAD, not main.

## Always Do

- **MUST run impact before editing.** Use `impact({target: "symbolName", direction: "upstream"})` or `node .gitnexus/run.cjs impact "symbolName" --direction upstream --repo .`; report callers, processes, and risk. Never substitute grep for graph analysis.
- **MUST analyze graph changes before committing.** Use `detect_changes({scope: "all"})` (MCP) or `node .gitnexus/run.cjs detect-changes --scope all --repo .` (CLI fallback). `partial: true` or `truncated: true` is not a clean check — a zero means unseen, not unaffected; re-run it. For regression review: `detect_changes({scope: "compare", base_ref: "main"})` or `node .gitnexus/run.cjs detect-changes --scope compare --base-ref "main" --repo .`.
- MUST warn on HIGH/CRITICAL `risk` pre-edit; never use `riskSharedAxes` to waive a HIGH/CRITICAL `risk` warning. Compare File/symbol: MCP File omits axes; Graph-RAG expands File.
- **MUST treat `risk: UNKNOWN` as unresolved, not as low.** An empty caller set is not evidence the symbol is unused — it can also mean the callers are not resolvable by the index (plain-object property access, dynamic dispatch, cross-language calls). `impact` pairs `UNKNOWN` with a `riskNote` saying so. Confirm with a text search before treating the symbol as safe to change or delete; do not proceed on the strength of a zero.
- **MUST use `query({search_query: "concept"})` for concepts/flows, `context({name: "symbolName"})` for a named symbol, or `impact` for blast radius, on read-only callers, dependencies, imports, or execution flow.** Graph first; text search only for empty/`UNKNOWN`/literals.
- For security review, `explain({target: "fileOrSymbol"})` lists taint findings (source→sink flows; needs `analyze --pdg`).

## Never Do

- NEVER edit a function, class, or method before MCP/CLI impact analysis.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis, and never read `UNKNOWN` as an all-clear — it means the walk could not answer, which is the one verdict that requires confirming by other means.
- NEVER rename symbols with find-and-replace — use `rename` which understands the call graph.
- NEVER commit before MCP/CLI graph change analysis.

## Resources

| Resource | Use for |
| --- | --- |
| `gitnexus://repo/lawnberry-pi/context` | Codebase overview, check index freshness |
| `gitnexus://repo/lawnberry-pi/clusters` | All functional areas |
| `gitnexus://repo/lawnberry-pi/processes` | All execution flows |
| `gitnexus://repo/lawnberry-pi/process/{name}` | Step-by-step execution trace |

## CLI

| Task | Read this skill file |
| --- | --- |
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus-cli/SKILL.md` |

<!-- gitnexus:end -->
