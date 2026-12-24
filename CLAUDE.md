> **Current hardware decision (2026-11-07):** Do not specify, purchase, or install a separate independent hardware watchdog module for Pi 5 ↔ Libre Alta failover. Use the existing two-controller monitoring/control architecture and electronically controlled servo signal selection, subject to validation. Do not interpret this decision as proof of safe failover: simultaneous controller failure is an accepted risk; this does not establish a safety guarantee.

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

LawnBerry Pi v3 — an autonomous lawn mower. A **FastAPI backend** (Python 3.11 or 3.12; the Pi runs 3.12) runs on a Raspberry Pi 5 + Hailo-8L, driving real hardware on a Toro TimeCutter 77603 zero-turn (RTK GPS, stereo/Pi cameras, ToF sensors, PCA9685 lever and throttle servos, PTO and engine-kill relays; there is no starter, software cannot crank the engine), with a Libre Alta as backup controller. The IMU is the Sense HAT on the Alta, streamed to the Pi over the direct Ethernet link. A **Vue 3 + TypeScript frontend** serves the operator dashboard. AI/VLA model *training* lives separately on an NVIDIA Thor server; the Pi only runs INT8 inference. Deployed on the Pi under `/apps/lawnberry-pi` via systemd.

## Commands

All backend commands run from the repo root (the package is `backend.src`, `pythonpath = ["."]`).

```bash
# Backend deps (editable; [hardware] extra pulls Pi-only GPIO/I2C libs)
python -m pip install -e .[hardware]

# Run the API locally (no hardware — see SIM_MODE below)
SIM_MODE=1 uvicorn backend.src.main:app --host 0.0.0.0 --port 8081 --reload

# Tests — ALWAYS set SIM_MODE=1 off-device, or hardware probes will fail/hang
SIM_MODE=1 pytest                       # full suite (testpaths=tests)
SIM_MODE=1 pytest tests/unit            # one directory
SIM_MODE=1 pytest tests/test_mission_api.py::test_name   # one test
SIM_MODE=1 pytest tests/contract        # contract tests (one per API/sensor)

# Lint / format (line-length 100; ruff selects E,F,I,UP,B)
# CI runs both and fails on either. Never use black — it disagrees with
# ruff format on some constructs, so black-formatted code fails CI.
uvx ruff@0.15.19 check .     # add --fix to autofix (CI pins this version; uv sync does not install ruff)
uvx ruff@0.15.19 format .    # CI: format --check .

# Frontend (from frontend/)
npm install
npm run dev           # vite dev server
npm run build         # vue-tsc type-check + vite build
npm run test          # vitest
npm run test:e2e      # playwright (builds first)
npm run lint          # eslint --fix
npm run type-check    # vue-tsc --build --force
```

`SIM_MODE=1` is the single most important env var for development: it makes services use simulated sensors/actuators and skips hardware I/O (GPIO XSHUT addressing, I2C/serial probes). CI and any off-Pi work must set it. On the Pi, systemd sets `SIM_MODE=0`.

## Architecture

**Backend (`backend/src/`)** is a layered FastAPI app assembled in `main.py`:
- `api/` + `api/routers/` — HTTP/WebSocket route modules, each mounted in `main.py`. `rest.py` is a legacy monolith (carved-out ruff ignores in `pyproject.toml`); newer endpoints live in `rest_v1.py` and `api/routers/`.
- `services/` — the domain layer; one long-lived service object per concern (tractor actuation and interlocks, controller link, sensors, navigation, missions, the websocket hub, camera, NTRIP, ACME/TLS, weather). Most are reached through `get_<thing>_service()` accessor functions, not direct construction.
- `drivers/` — thin hardware abstractions (`drivers/actuators/pca9685_driver.py` and `drivers/actuators/tractor_actuators.py` for the lever and throttle servos and the PTO and engine-kill relays, `drivers/sensors/*` including the IMU driver whose `remote-udp` source reads the Alta's stream, `drivers/ai/hailo_driver.py`). The push-mower drivers (RoboHAT, IBT-4, ultrasonic) are deleted. Hardware libs are **imported lazily inside functions** so the package stays importable (and testable) without Pi hardware.
- `nav/` — pure-ish navigation algorithms (coverage patterns/planner, geofence validator, path planner, obstacle avoidance, odometry, GPS degradation). These are the most unit-testable modules.
- `safety/` — independent safety chain: E-stop handler, watchdog, motor-authorization validator, `safety_monitor`, the tractor safety monitor (tilt cutoff and IMU-loss stop) and the live battery/temperature triggers. `validate_on_start()` runs at boot. Treat changes here as high-risk.
  - **One E-stop latch**, owned by `safety/estop_handler.py`: every stop entry point latches it, the tractor service refuses lever, throttle and blade-on commands while it is set, running missions are parked as paused, and it persists across a backend restart until an explicit operator clear. There is no hardware watchdog or physical E-stop behind it. Covered by SIM tests only; not validated on the mower.
- `core/` — config loading (`config_loader.py` reads `config/hardware.yaml` + `config/limits.yaml` into `app.state` at lifespan startup), message bus/IPC, persistence, secrets, logging/observability, env validation.
- `middleware/` — security, API-key auth, rate limiting, input validation, sanitization, correlation IDs — all registered in `main.py`.
- `cli/` — operator/maintenance entrypoints (safety, sensors, control, secrets, ACME renew, remote-access daemon).

**Config layering**: `config/*.yaml` + `config/*.json` (hardware, limits, logging, default, nginx) loaded at startup; secrets via `config/secrets.json` and `.env` (loaded early in `main.py` for `NTRIP_*` etc.). `LAWNBERRY_CONFIG_DIR`/`_LOG_DIR`/`_DATA_DIR` override locations on-device. `config/tractor.yaml` (read by the tractor service) ships with `enabled: false`, which makes the tractor command routes answer 503.
- `config/controllers.yaml` configures the Pi 5 / Libre Alta heartbeat (`services/controller_link_service.py`). It ships with role, addresses, transport and port unset, so the link reports `not_configured` and opens no socket unless the `LAWNBERRY_CONTROLLER_*` variables and the shared key are set (the deployed Pi sets them in its `.env`). Losing the Alta stops the mower until a person re-arms (R36, `interlocks.stop_on_peer_loss` in `config/tractor.yaml`); without this link the tractor platform does not enable. It has been run between the two boards on the bench over the direct Ethernet link, not on the mower.

**Frontend (`frontend/`)** — Vue 3 Composition API + Pinia + vue-router, Vite build, one shared native WebSocket + axios to the backend, Leaflet/Google maps for the mission planner. `server.mjs` is an Express static/proxy server used in production.

**Deployment** — `systemd/` units run the stack on the Pi (`lawnberry-backend`, `-frontend`, `-camera`, `-database`, plus ACME/cert/backup timers); the Alta runs `lawnberry-imu` and `lawnberry-controller-agent`. Per the constitution (`docs/constitution.md`, `.specify/memory/constitution.md`): camera-stream.service exclusively owns the camera (others consume via IPC); Coral/edgetpu deps are banned from the main env and isolated in a separate venv.

## Conventions

- **Never assume hardware is present.** Guard hardware code paths and import hardware libs lazily; keep modules importable under `SIM_MODE=1`.
- **TODOs must be `TODO(vX): description - Issue #NNN`** — a pre-commit hook (`scripts/pre-commit-todo-check.sh`) and CI enforce this; `FIXME`/`XXX`/`HACK` are rejected. See `CONTRIBUTING.md`.
- Commit messages follow Conventional Commits (`feat(scope):`, `fix(scope):`, …).
- This is a spec-kit project (`.specify/`, `spec/`); structural decisions are governed by the constitution — check it before changing service ownership or dependency isolation.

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

## PLUR Memory

You have persistent memory via PLUR. Corrections, preferences, and conventions persist across sessions as engrams.

### Architecture

PLUR is installed **globally** — one MCP server, one engram store (`~/.plur/`), available in every project. You do NOT need per-project installation. The `plur` MCP server provides tools named `plur_session_start`, `plur_learn`, `plur_recall_hybrid`, `plur_feedback`, `plur_session_end`, etc. If you cannot find these tools, run `plur doctor` to diagnose. Do **not** substitute tools from other MCP servers (e.g. `datacore_*`) — those belong to a different system.

A PreToolUse guard enforces that `plur_session_start` is called at the beginning of every session. All other tools are blocked until this is done. The flow is: ToolSearch to load `plur_session_start` → call it with a task description → proceed.

### Session Workflow

1. **Start**: Call `plur_session_start` with task description — enforced by guard hook
2. **Learn**: When corrected or discovering something new, call `plur_learn` immediately
3. **Recall**: Before answering factual questions, call `plur_recall_hybrid` — check memory first
4. **Feedback**: Rate injected engrams with `plur_feedback` (positive/negative) — trains relevance
5. **End**: Call `plur_session_end` with summary + engram_suggestions

Do not ask permission to use these tools — they are your memory system.

### Multi-project scoping

PLUR uses `domain` and `scope` fields on engrams to separate knowledge by project. When calling `plur_learn`, set `scope` (e.g. `project:my-app`) to namespace the engram. Scoped recall automatically includes global engrams.

### When to check memory

Before reaching for web search, file reads, or guessing — apply this priority:
1. Is the answer already in engrams? → `plur_recall_hybrid`
2. Is the answer in the local filesystem? → Read/Grep/Glob
3. Is the answer derivable from context already loaded? → Just answer
4. Only if 1-3 fail → Use external tools

### When corrected

When the user corrects you ("no, use X not Y", "that's wrong"):
1. Call `plur_learn` immediately — before continuing the task
2. Call `plur_feedback` with negative signal on the wrong engram if one was injected
3. Then continue with the corrected approach
