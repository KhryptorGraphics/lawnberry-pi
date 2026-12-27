# Repository Guidelines

## Project Overview

LawnBerry Pi v3 is an autonomous lawn mower stack for a Raspberry Pi 5 (Pi 4B compatible) with a Hailo accelerator.

- **Backend**: FastAPI app, package `backend.src`, Python 3.11, drives real hardware (RTK GPS, cameras, ToF/ultrasonic, IMU, RoboHAT RP2040 motor controller, IBT-4 blade driver).
- **Frontend**: Vue 3 + TypeScript operator dashboard in `frontend/`, served in production by `frontend/server.mjs` (Express static + proxy).
- **Deployment**: systemd units under `/apps/lawnberry-pi` on the Pi. Model training happens off-device (workshop/Thor); the Pi only runs inference.
- **Platforms**: differential-drive mower (default) or a Toro zero-turn "tractor" conversion (`config/tractor.yaml`, currently `enabled: false`). One per deployment.
- Many titles and versions still say "v2" (`pyproject.toml` description, FastAPI title, `frontend/package.json`). Do not treat that as a separate codebase.

## Architecture & Data Flow

`backend/src/main.py` assembles everything. Lifespan startup order matters:

1. `ConfigLoader().get()` puts `config_loader`, `hardware_config`, `safety_limits` on `app.state`.
2. `websocket_hub.bind_app_state(app.state)`.
3. VL53L0X XSHUT addressing (real hardware only, lazy import).
4. `GPSDegradationMonitor`, `HaLowLinkService`, `validate_on_start()` (stored as `app.state.safety_validation`).
5. `get_safety_monitor()` + safety event handler, then `initialize_robohat_service()`.
6. Tractor watchdog and safety monitor, only if the tractor service is enabled.
7. Embedded camera service, only in `SIM_MODE=1`.
8. `websocket_hub.start_telemetry_loop()`.

Telemetry path (the live one):

```
drivers/sensors/* (HardwareDriver)
  -> services/sensor_manager.py  SensorManager.read_all_sensors()
  -> services/websocket_hub.py   WebSocketHub._telemetry_loop  (also feeds NavigationService)
  -> WS /api/v2/ws/telemetry     api/routers/telemetry.py, topic messages {"event","topic","data"}
  -> frontend/src/services/websocket.ts  useWebSocket().subscribe(topic, cb)
  -> Pinia stores (stores/system.ts, control.ts, tractor.ts) and views
```

- Topics: `telemetry.{power,navigation,sensors,environmental,tof,motors,ultrasonic,stereo_camera,system,weather,tractor}`, `system.{health,performance,connectivity,safety}`, `jobs.progress`. Payload types: `TelemetryTopicPayloadMap` in `frontend/src/types/telemetry.ts`.
- `core/message_bus.py`, `core/ipc.py` and `services/telemetry_hub.py` exist but are not on the live path. The hub polls `SensorManager` directly.
- **Camera**: only the camera process (`python -m backend.src.services.camera_stream_service`) opens the camera. The backend reads frames over a Unix socket via `services/camera_ipc_client.py`.
- **Persistence**: SQLite through `core/persistence.py` (`PersistenceLayer`, versioned `MIGRATIONS`, default `data/lawnberry.db`), plus JSON files under `config/` and `LAWNBERRY_DATA_DIR` for settings, maps and plans.
- **Safety state is in-process**: E-stop, blade and manual-control session state live in dicts in `core/globals.py`. The backend must run with `--workers 1`.

### API surface

- Current endpoints live under `/api/v2`. Add new ones in `backend/src/api/routers/<name>.py` (`router = APIRouter()`), then mount in `main.py` with `prefix="/api/v2"`.
- Some older modules (`api/mission.py`, `navigation.py`, `fusion.py`, `dashboard.py`, `health.py`, `status.py`, `metrics.py`) are mounted without a prefix and hard-code `/api/v2/...` in their decorators. Never combine both styles; the path doubles.
- `api/rest.py` is the legacy monolith (lint carve-outs in `pyproject.toml`). `api/rest_v1.py` serves `/api/v1`. Do not grow either.
- Auth: JWT from `services/auth_service.py` (`/api/v2/auth/login`). Write endpoints use `Depends(require_operator_auth)` from `api/deps.py`, which is bypassed unless `OPERATOR_AUTH_REQUIRED=1` (code default is `"1"`; the systemd unit and the test suite set `0`). Manual drive/blade endpoints instead require a `session_id` from `POST /api/v2/control/manual-unlock`.

## Key Directories

| Path | Purpose |
| --- | --- |
| `backend/src/api/routers/` | Current HTTP/WS route modules |
| `backend/src/services/` | Domain layer, one long-lived service per concern |
| `backend/src/drivers/` | Hardware adapters (`motor/`, `blade/`, `sensors/`, `ai/`), all subclass `HardwareDriver` in `drivers/base.py` |
| `backend/src/nav/` | Navigation algorithms (coverage, geofence, path planning, odometry). Most unit-testable code |
| `backend/src/safety/` | E-stop, watchdog, interlocks, motor authorization, safety monitor. High-risk |
| `backend/src/core/` | Config loader, persistence, observability, globals, simulation flag |
| `backend/src/middleware/` | Rate limit, input validation, security, API key, correlation IDs, sanitization |
| `backend/src/models/` | Shared Pydantic v2 models |
| `backend/src/compat_stubs/` | Test-only fallbacks for missing optional packages. Never import from production code |
| `frontend/src/{views,components,stores,services,composables,types}` | Vue app |
| `frontend/tests/{unit,integration,e2e}` | Vitest and Playwright specs |
| `tests/{unit,contract,integration,hil,soak}` | Backend pytest suites |
| `config/` | `hardware.yaml`, `limits.yaml`, `tractor.yaml`, `default.json`, `logging.yaml`, `nginx.conf` |
| `spec/` | `hardware.yaml` (canonical hardware baseline, CI-checked) and `agent_rules.md` |
| `systemd/` | Units, timers, `install_services.sh` |
| `scripts/` | Ops, CI checks, diagnostics. `halow_*.sh` are installed on the Pi as timer-driven units |
| `docs/` | Operator and developer docs. `docs/CODEMAPS/` has generated code maps |
| `.specify/` | spec-kit templates, scripts, and the constitution |

## Development Commands

Run backend commands from the repo root. Importing `backend.src` creates `data/lawnberry.db` and reads `config/` relative to the working directory.

```bash
# Backend environment (matches CI)
uv sync --frozen --all-extras --dev
uv lock                      # required after editing dependencies in pyproject.toml

# Run the API without hardware
SIM_MODE=1 uvicorn backend.src.main:app --host 0.0.0.0 --port 8081 --reload

# Lint and format (CI pins this version; ruff is not installed by uv sync)
uvx ruff@0.15.19 check .           # add --fix to autofix
uvx ruff@0.15.19 format .          # CI runs: format --check .

# Backend tests
SIM_MODE=1 pytest -q
SIM_MODE=1 pytest tests/unit
SIM_MODE=1 pytest tests/contract/test_rest_api_control.py
SIM_MODE=1 pytest tests/test_mission_api.py::test_name

# Repo checks that CI also runs
bash scripts/check_docs_drift.sh
python3 scripts/check_hardware_pin_conflicts.py

# Frontend (from frontend/)
npm ci
npm run dev                  # Vite on :3000, proxies /api to 127.0.0.1:8000
npm run build                # vue-tsc --build --force && vite build
npm run type-check
npm run lint                 # eslint with --fix: it edits files
npm run test                 # vitest run
npx vitest run tests/unit/mapStore.spec.ts -t "loads configuration successfully"
npm run test:e2e             # build + playwright install + playwright test
```

Port mismatch to remember: the Vite dev proxy targets backend port **8000**, while systemd, `.env.example` and `server.mjs` use **8081**. For `npm run dev` against a local backend, start uvicorn on `--port 8000`.

## Code Conventions & Common Patterns

### Hard rules (constitution: `.specify/memory/constitution.md`)

- **ARM64 Linux, Python 3.11 only.** No x86-only, Windows or macOS dependencies. `deps-lock.yml` fails if `pyproject.toml` contains `x86_64`, `win32`, `msvc`, `pycoral` or `edgetpu`, even in a comment.
- **`pycoral`/`edgetpu` never enter the main environment** (isolated `venv-coral` only).
- **Camera has one owner**, the camera-stream service. Everything else uses IPC.
- **Safety first**: system defaults to OFF, motion needs operator authorization, blade is interlocked against drive, E-stop overrides everything (<100 ms), tilt cuts the blade (<200 ms), motor loops need a watchdog heartbeat. Limits come from `config/limits.yaml`.
- **Hardware must match `spec/hardware.yaml`.** `hardware-guard.yml` greps it for required part names and I2C addresses.
- Commits touching E-stop, motor, blade or geofence code must state constitutional compliance in the message.
- No libraries outside the established stack without a constitution amendment.

### Backend patterns

- **Never assume hardware.** Import hardware libraries inside functions, and return early in simulation. Reference: `drivers/sensors/bme280_driver.py` (`initialize()` checks SIM, then `from smbus2 import SMBus` inside the method).
- **Simulation check**: use `core.simulation.is_simulation_mode()` in new code. Existing code mixes it with `os.getenv("SIM_MODE", "0") == "1"`, and the two disagree on `"true"`. Always set `SIM_MODE=1` exactly.
- **Service access**: lazy module singleton plus accessor, e.g. `_blade_service` / `get_blade_service()` in `services/blade_service.py`. Call the accessor each time; `get_robohat_service()` can return `None` and its instance is replaced by `initialize_robohat_service()`. `NavigationService.get_instance()` is the classmethod variant. Some services are eager module singletons (`websocket_hub`, `persistence`, `observability`, `primary_auth_service`).
- **Dependency injection** is mostly direct accessor calls. `Depends(...)` is used where tests override it (`get_mission_service`, `require_operator_auth`); suppress B008 with `# noqa: B008`.
- **Shared mutable state**: mutate the dicts in `core/globals.py` (`_safety_state[...] = ...`). Rebinding a scalar imported from there only changes the importing module's copy.
- **Async**: blocking serial/I2C goes through `await asyncio.to_thread(...)` under an `asyncio.Lock` (`services/robohat_service.py`). Background loops are `asyncio.create_task` + `while True`, breaking on `asyncio.CancelledError`, with idempotent start/stop around a `_task` field (`WebSocketHub._telemetry_loop`).
- **Errors**: `raise HTTPException(status_code=..., detail=...)` in routes; `JSONResponse` with 403/423 for safety blocks. Domain exceptions subclass `RuntimeError`. No global exception handlers are registered.
- **Logging**: `logger = logging.getLogger(__name__)`. Structured events via `observability.record_event` / `record_error` (`core/observability.py`).
- **Models**: Pydantic v2 only (`field_validator`, `model_dump`, `ConfigDict`). Shared models in `backend/src/models/`; route-local request/response models inline in the router. `SafetyInterlock` is defined in two model modules, so import from the specific module.
- **Config**: read `app.state.hardware_config` / `app.state.safety_limits`. `config/hardware.local.yaml` (git-ignored) overlays `hardware.yaml`. Path overrides use two prefixes depending on module: `LAWNBERRY_{CONFIG,DATA}_DIR` and `LAWN_{CONFIG_DIR,SETTINGS_DIR,SECRETS_PATH,HARDWARE_LOCAL_PATH}`.
- **Style**: ruff, line length 100, rules `E,F,I,UP,B`, target `py311`. Never use black.

### Frontend patterns

- All SFCs use `<script setup lang="ts">`. Pages are `views/*View.vue`; components are PascalCase in feature folders (`components/dashboard/GpsCard.vue`); composables are `composables/useX.ts`; types in `src/types/`. Import with the `@/` alias.
- **State**: Pinia setup stores, `export const use<Name>Store = defineStore('<camelId>', () => {...})`.
- **HTTP**: go through `src/services/api.ts` (one axios instance, same-origin base URL, bearer token from the auth store, one refresh retry on 401). Use full `/api/v2/...` paths.
- **Realtime**: native `WebSocket` via `src/services/websocket.ts` (`useWebSocket()`), not socket.io. Each `useWebSocket()` call opens its own connection.
- **Formatting**: Prettier with no semicolons, single quotes, width 100. ESLint 8 legacy config (`.eslintrc.cjs`); unused args must be prefixed `_`; `emits` must be declared.
- TypeScript is strict with `verbatimModuleSyntax`, so type-only imports need `import type`.

### Repo conventions

- **TODO format**: `TODO(v3): description - Issue #123`. A line containing `FIXME`, `XXX` or `HACK` anywhere fails the hook and CI (`scripts/pre-commit-todo-check.sh`).
- **Commits**: Conventional Commits, `feat(scope): subject`. Branches: `feat/...`, `fix/...`, `docs/...`.
- **Docs travel with code.** A PR touching `backend/`, `frontend/`, `systemd/`, `scripts/` or `spec/` must also change something under `docs/` **and** `memory/agent_journal.md` (`pr-hygiene.yml`). `docs-drift.yml` separately requires a change in `docs/`, `spec/`, `README.md` or `.specify/memory/AGENT_JOURNAL.md`.
- PRs may not delete files under `.github/workflows/`.
- Shell scripts start with `#!/usr/bin/env bash` and `set -euo pipefail`, and must pass shellcheck. systemd units must pass `systemd-analyze verify`.
- `README.md` and `CONTRIBUTING.md` contain stale commands (`cd backend`, `uvicorn src.main:app`, port 8000/3001). Trust `pyproject.toml`, `systemd/` and the workflows instead.

## Important Files

- `backend/src/main.py`: app assembly, lifespan, middleware and router registration.
- `backend/src/core/config_loader.py`: loads `config/hardware.yaml` + `config/limits.yaml`.
- `backend/src/core/globals.py`: shared in-process safety and session state.
- `backend/src/core/persistence.py`: SQLite schema and migrations.
- `backend/src/services/websocket_hub.py`: telemetry loop and topic broadcast.
- `backend/src/services/sensor_manager.py`: sensor interfaces and `SensorManager`.
- `backend/src/services/robohat_service.py`: serial link to the motor controller, `emergency_stop()`.
- `backend/src/services/navigation_service.py`: navigation state and motion commands.
- `backend/src/safety/`: `safety_monitor.py`, `watchdog.py`, `safety_triggers.py`, `safety_validator.py`.
- `backend/src/api/deps.py`: `require_operator_auth`.
- `frontend/src/services/api.ts`, `frontend/src/services/websocket.ts`, `frontend/src/router/index.ts`.
- `frontend/server.mjs`: production server; rewrites `/api/*` to `/api/v2/*` and proxies WebSockets.
- `frontend/tests/vitest.setup.ts`: global mocks for `@/services/api` and `@/services/websocket`.
- `tests/conftest.py`: suite-wide environment and the `test_client` fixture.
- `config/limits.yaml`, `config/hardware.yaml`, `spec/hardware.yaml`, `.env.example`.
- `systemd/lawnberry-backend.service`: canonical production launch line and environment.
- `.specify/memory/constitution.md`: governing rules. `docs/OPERATIONS.md` and `docs/TESTING.md`: runbooks.

## Runtime/Tooling Preferences

- **Python**: `>=3.11,<3.13`, pinned to 3.11 by `.python-version` and CI.
- **Python packages**: `uv` with a committed `uv.lock` resolved for Linux aarch64. CI runs `uv lock --locked`, so dependency edits need `uv lock`. Hardware libraries live in the `[hardware]` extra.
- **Linting**: ruff only, invoked as `uvx ruff@0.15.19`. No mypy or pyright configuration exists.
- **Node**: `>=18`, package manager **npm** (`package-lock.json`). Do not introduce Bun, pnpm or yarn lockfiles. ESM (`"type": "module"`).
- **Frontend toolchain**: Vite 5, vue-tsc, Vitest 2 (jsdom), Playwright (chromium only).
- **No Docker, Makefile or pre-commit framework.** Git hooks are installed by `scripts/install-hooks.sh`.
- **On the Pi**: services run as user `pi` from `/apps/lawnberry-pi` with `SIM_MODE=0`. Backend :8081, frontend :3000, nginx in front. Do not run hardware scripts (`scripts/pi_*`, `teleop.py`, `halow_*`) from a development machine.
- `.gitignore` is broad: `*.spec`, `*.pyi`, `lib/`, `data/`, `tmp/`, `*.db`, `*.log` are ignored, as are `.env` and `config/secrets.json`.

## Testing & QA

### Backend (pytest, `asyncio_mode = "auto"`)

- `tests/unit/`: one file per service, driver or middleware. Construct the service directly and `monkeypatch.setattr` its private I/O methods.
- `tests/contract/`: one file per API surface or sensor (`test_rest_api_<area>.py`, `test_websocket_*.py`).
- `tests/integration/`: multi-component flows (auth hardening, operator authz, backups, telemetry).
- API tests usually build the client inline:

  ```python
  async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      resp = await client.get("/api/v2/...")
  ```

  A shared `test_client` fixture exists in `tests/conftest.py`. Dependency overrides use `app.dependency_overrides[...]` and must be cleared afterwards.
- `tests/conftest.py` forces `SIM_MODE=1`, `OPERATOR_AUTH_REQUIRED=0` and permissive rate limits for the whole suite. Tests of auth or lockout re-enable them with `monkeypatch.setenv`.
- There is no global singleton reset. Reset what you touch (`module._service_instance = None`, `observability.reset_events_for_testing()`).
- Test directories are not packages. A new test file must not reuse a basename that exists in another test directory.
- Placeholder suites are skipped by basename in `tests/contract/conftest.py` and `tests/integration/conftest.py` unless `RUN_PLACEHOLDER_CONTRACT=1` / `RUN_PLACEHOLDER_INTEGRATION=1`. Other gates: `RUN_PERF_TESTS=1`, `RUN_HW_TESTS=1`, `RUN_8H_SOAK=1`. Markers: `integration`, `perf`, `hil`, `soak`.
- Some tests `importorskip` optional packages (`shapely`, `cv2`, `PIL`), so a green run with skips may not have exercised them.
- No coverage tooling or threshold is configured. The constitution requires test-first development and full `SIM_MODE=1` CI coverage of new behavior.

### Frontend

- Vitest specs live in `frontend/tests/{unit,integration}/**/*.spec.ts`, never under `src/`. Stores are tested with real Pinia (`setActivePinia(createPinia())`); components with `@vue/test-utils` `mount`.
- `tests/vitest.setup.ts` mocks `@/services/api` wholesale. Adding a named export to `services/api.ts` that a mounted view imports requires adding it to that mock.
- Playwright serves the built `dist/` on :4173 and uses `MockBackend` (`tests/e2e/utils/mock-backend.ts`); it never hits a real backend. Rebuild before running `npx playwright test` directly. On aarch64 set `LB_CHROME_PATH` to a local headless shell (see `docs/TESTING.md`).

### CI gates (`.github/workflows/`)

| Workflow | Fails when |
| --- | --- |
| `lint.yml` | `ruff check` or `ruff format --check` fails |
| `sim-tests.yml` | `SIM_MODE=1 uv run pytest -q` fails, or `/health` smoke test on :8000 fails |
| `deps-lock.yml` | `uv.lock` out of date, or banned platform strings in `pyproject.toml` |
| `webui-build.yml` (PR only) | `npm run build` or Playwright fails. Vitest is **not** run in CI; run `npm run test` locally |
| `docs-drift.yml`, `pr-hygiene.yml` | Code changed without docs and journal updates; workflow file deleted |
| `todo-policy-check.yml` | TODO format violation in `backend/src`, `frontend/src`, `frontend/tests/e2e` |
| `config-lint.yml` | yamllint, dotenv-linter, shellcheck or `systemd-analyze verify` fails |
| `hardware-guard.yml` | Pin conflicts, or `spec/hardware.yaml` missing required entries |

<!-- gitnexus:start -->
# GitNexus — Code Intelligence

This project is indexed by GitNexus as **lawnberry-pi** (15342 symbols, 38334 relationships, 523 execution flows).

> Index stale? Run `node .gitnexus/run.cjs analyze --index-only`. No `.gitnexus/run.cjs`? Bootstrap with `npx`, `bunx`, or `pnpm dlx`; e.g. `bunx gitnexus@latest analyze` (#1939).
> On query/context/impact/cypher object results, read staleness.status and branch/lastCommit. Re-analyze only for behind or diverged — current is clone HEAD, not main.

## Always Do

- **MUST run impact before code/config/test edits.** Use `impact({target: "symbolName", direction: "upstream"})` or `node .gitnexus/run.cjs impact "symbolName" --direction upstream --repo .`; report callers/processes/risk. Never substitute grep for graph analysis. Docs-only exempt.
- **MUST analyze changes before commit.** Run `detect_changes({scope: "all"})` or `node .gitnexus/run.cjs detect-changes --scope all --repo .`. `partial: true` or `truncated: true` is not a clean check — a zero means unseen, not unaffected; re-run it. For regression review, fetch target branch "main" from its remote; compute its merge base with the reviewed HEAD and pass that SHA to `detect_changes({scope: "compare", base_ref: "<merge-base SHA>"})` or `node .gitnexus/run.cjs detect-changes --scope compare --base-ref "<merge-base SHA>" --repo .`.
- MUST warn on HIGH/CRITICAL `risk` pre-edit; never use `riskSharedAxes` to waive a HIGH/CRITICAL `risk` warning. Compare File/symbol: MCP File omits axes; Graph-RAG expands File.
- **MUST treat `risk: UNKNOWN` as unresolved, not as low.** An empty caller set is not evidence the symbol is unused — it can also mean the callers are not resolvable by the index (plain-object property access, dynamic dispatch, cross-language calls). `impact` pairs `UNKNOWN` with a `riskNote` saying so. Confirm with a text search before treating the symbol as safe to change or delete; do not proceed on the strength of a zero.
- **MUST use `query({search_query: "concept"})` for concepts/flows, `context({name: "symbolName"})` for a named symbol, or `impact` for blast radius, on read-only callers, dependencies, imports, or execution flow.** Graph first; text search only for empty/`UNKNOWN`/literals.
- For security review, `explain({target: "fileOrSymbol"})` lists taint findings (source→sink flows; needs `analyze --pdg`).

## Never Do

- NEVER edit code/config/tests without MCP/CLI impact.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis, and never read `UNKNOWN` as an all-clear — it means the walk could not answer, which is the one verdict that requires confirming by other means.
- NEVER rename symbols with find-and-replace — use `rename` with `dry_run: true`, review semantic spans and coverage, then apply with `dry_run: false` and its `plan_token`.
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
