# Operator Dashboard (Frontend) — View Reference

The Vue 3 operator dashboard (`frontend/`) talks to the backend over `/api/v2`
REST + WebSocket. There is **no login gate**: the dashboard is a single-operator, LAN-only
deployment and `OPERATOR_AUTH_REQUIRED=0` is a deliberate decision (see `PRODUCT.md`).

This document has two parts. "Routes" lists what each view is for. "Planned in this upgrade"
lists the shell and panels the alignment work intends to add. **Nothing under "Planned" exists
yet, and nothing here has been validated on the mower.** The mower is a Toro TimeCutter 77603
zero-turn with a Raspberry Pi 5 primary controller and a Libre Alta backup controller; open
hardware items are listed once in `tractor-platform.md` ("Open decisions").

## Routes

| Route | View | What it does |
|-------|------|--------------|
| `/` | Dashboard | Live telemetry tiles + map, WebSocket-driven |
| `/tractor` | Tractor Control | Manual actuation of the zero-turn ride-on mower (left lever, right lever, throttle, blade on/off, starter) with live state, via `/api/v2/tractor/*` — see `tractor-platform.md`. After this upgrade it is the only manual-control page. |
| `/control` | (redirect) | **Planned in this upgrade**: redirects to `/tractor`. The push-mower page that was here (joystick drive, blade motor, RoboHAT status) is removed with the push-mower platform; until the frontend phase lands, the old page may still be in the tree and is not a feature. |
| `/maps` | Maps | The polygon editor — draw/edit boundary, exclusion, and mowing zones; set the home marker |
| `/planning` | Planning | Jobs, schedules, and a **Zones** tab that lists the real mowing zones from the saved map configuration (Add/Edit opens the Maps editor) |
| `/ai` | AI & Model Control | Enable/disable autonomous AI, deploy a `.hef` model, live inference metrics, dataset export — all via `/api/v2/ai/*` |
| `/telemetry` | Telemetry | Live RTK/IMU/power/hardware-stream metrics + diagnostic export, from the telemetry stream |
| `/rtk` | RTK Diagnostics | NTRIP throughput + GPS fix quality (`RtkDiagnosticsPanel`) |
| `/settings` | Settings | Hardware/network/telemetry profile, branding |
| `/docs` | Docs Hub | In-app documentation browser |
| `/mission-planner` | Mission Planner | Map-based waypoint mission planning |

## Planned in this upgrade

All items in this section are **planned in this upgrade**, not present today.

### App shell

- **A persistent E-stop** in the app shell, reachable from every route. Today E-stop buttons exist
  only inside the manual-control pages.
- **A live status bar** in the app shell that follows reconnects, so a stale screen is
  distinguishable from a live one.
- `/control` redirects to `/tractor`.

### Panels

Panels that have no data source yet show "not available" or "not fitted" / "not decided" rather
than a guessed value.

| Panel | Shows | Notes |
|-------|-------|-------|
| Controller status, heartbeat, failover | The Pi 5 (primary) and the Libre Alta (backup): role, heartbeat age in each direction, fault state, latched faults | Describes the owner-selected software-only peer heartbeat. The heartbeat is a design, not implemented or validated. It must not present uncovered cases (both controllers lost, shared power loss, stuck relay, jammed linkage) as protected. |
| Servo multiplexer source | Which controller's signal the steering servos are following | The multiplexer (Pololu #2806) is owned; its bench validation is pending and its supply is an open decision. |
| Blade and starter | Blade on/off; starter as a press-and-hold control; the unmet interlock when a command is refused | Starter is press-and-hold with a maximum crank time and stops on release or link loss. It needs a person at the mower (the OEM interlock needs the levers in PARK); there is no autonomous start. Blade on/off is a software control, but no engaging contact is designed (conflict C1, `tractor-platform.md`), so the panel must not imply the hardware can engage the PTO. |
| HaLow link, per controller | Link state and the access point for the Pi 5 and, separately, for the Alta | Each controller has its own HaLow link. Both are on the Pi Zero access point today; a second access point on a different channel is planned. Reads the HaLow link API, which lives on a separate branch, and shows "not available" until that branch is merged. |
| Battery (INA3221) | Voltage and current of the mower's 12 V starting battery, INA3221 channel 3 | Channels 1 and 2 are unused. |
| RTK | Fix state, NTRIP status, satellites, HDOP | Receiver is the LC29H-DA. Already present at `/rtk`; planned to appear in the shell/panels as well. |

On E-stop the engine keeps running (levers neutral, blades off, engine idles); the engine is shut
off only on a controller fault. The UI must say which of the two happened.

## Control surface ↔ backend

- Mower control: `/api/v2/tractor/*` (state, per-actuator setpoints, blade, starter,
  authorize/revoke, emergency-stop/clear). Exact route names are owned by the actuation
  workstream.
- System controls: `POST /api/v2/navigation/{pause,resume,return}` and `/control/mode`.
- AI/model: `GET /api/v2/ai/status|metrics|health|datasets`,
  `POST /api/v2/ai/{enable,disable,model,metrics/reset}`,
  `POST /api/v2/ai/datasets/{id}/export`.
- Zones: `GET/PUT /api/v2/map/configuration` (the Maps view is the editor of
  record; Planning reads the same zones).
- The earlier push-mower manual-control endpoints (`/api/v2/control/{drive,blade}` and
  `/api/v2/hardware/robohat`) are legacy, scheduled for deletion, and not documented as features.

## Build / test

```bash
cd frontend
npm run type-check   # vue-tsc --noEmit
npm run test         # vitest
npm run build        # vue-tsc && vite build
```
