# Operator Dashboard (Frontend) — View Reference

The Vue 3 operator dashboard (`frontend/`) talks to the backend over `/api/v2`
REST + WebSocket. There is **no login gate**: the dashboard is a single-operator, LAN-only
deployment and `OPERATOR_AUTH_REQUIRED=0` is a deliberate decision (see `PRODUCT.md`).

This document describes the dashboard as the code on `feat/project-alignment` has it. **None of it
has been validated on the mower.** It was checked with type-checking, unit tests and Playwright
tests against a mocked backend only: not against a live backend, not on a real touch device, not in
Safari. Where a sentence below describes what the mower does, read it as "what the code is written
to do". The mower is a Toro TimeCutter 77603 zero-turn with a Raspberry Pi 5 primary controller and
a Libre Alta backup controller; open hardware items are listed once in `tractor-platform.md`
("Open decisions").

## Routes

Source: `frontend/src/router/index.ts`. The header navigation and the command palette both render
from one list, `frontend/src/router/nav.ts`.

| Route | View | What it does |
|-------|------|--------------|
| `/` | `DashboardView` | Telemetry cards: status, engine, power, speed, GPS, environment, ToF, IMU calibration, events. The battery percentage is labelled "Estimated from voltage". |
| `/tractor` | `TractorControlView` | The only manual-control page (nav label "Control", page title "Manual Control"). See "Tractor page". |
| `/control` | redirect | Redirects to `/tractor`. The push-mower page that was here is deleted. |
| `/controllers` | `ControllersView` | The Pi 5 and the Libre Alta, the heartbeat between them, failover state, steering source, relays, HaLow and INA3221 channels. See "Controllers page". |
| `/maps` | `MapsView` | Polygon editor (`BoundaryEditor`): boundary, exclusion zones, mowing zones, pins. Aerial imagery panel (download the sharp picture for an area) and the read-only coverage plan preview. See "Maps". |
| `/planning` | `PlanningView` | Jobs, zones, schedules (reminders), finished-run history, the planner's patterns and a weather card. See "Planning". |
| `/mission-planner` | `MissionPlannerView` | Draw waypoints, save them as a mission, start, pause, resume, abort. See "Missions". |
| `/ai` | `AIView` | Enable/disable AI, deployed model, inference metrics, datasets (`/api/v2/ai/*`). |
| `/telemetry` | `TelemetryView` | RTK/GPS diagnostics, IMU calibration, hardware streams; carries the tilt banner. |
| `/rtk` | `RtkDiagnosticsView` | NTRIP and GPS fix diagnostics (`RtkDiagnosticsPanel`). |
| `/settings` | `SettingsView` | Units, security level, remote-access choice, map style and the GPS policy. Each field says whether it applies immediately or is stored only, taken from `GET /api/v2/settings/schema`. Fields no backend code reads were removed. |
| `/diagnostics` | `DiagnosticsView` | Read only: backend version, commit, uptime, SIM flag, service states, the E-stop latch, recent safety events and the backend's log (level filter, search, load older, follow). |
| `/docs` | `DocsHubView` | In-app documentation browser. |
| `/login` | `LoginView` | Still routed and linked as "Sign In"; no route requires it. |

## Shell (`frontend/src/App.vue`)

The shell is the header, the routed page, and a dock fixed to the bottom of the viewport on every
route. The dock holds the status bar and the E-stop and sits above every menu and dialog
(`--z-dock` in `assets/theme.css`).

- **Persistent E-stop** (`components/shell/EStopControl.vue`). The button is never disabled: not
  while busy, disconnected or latched. It calls one store action, which posts
  `/api/v2/tractor/emergency-stop`. States shown:
  - "Sending stop…" while the request is in flight.
  - "Stop not confirmed. The mower did not answer. Press E-STOP again." when the request failed.
    A latch is never shown for a stop the backend did not acknowledge.
  - "E-stop latched. Drive and blades are held off." with a **Clear E-stop** button.
  - "Stop not fully confirmed." with the backend's text when the stop latched but a relay or servo
    write was not confirmed (the backend answers 500 and names the actuators).
  - Clearing asks for confirmation. A refused clear is explained: 503 means the tractor is disabled
    in `config/tractor.yaml`; 409 means a tilt or obstacle interlock is still active, and names it.
  - After a clear the mower stays unauthorised and a paused mission stays paused.
- **Status bar** (`components/shell/StatusBar.vue`), five items:
  - **Link**: Live / Connecting / Down (the WebSocket).
  - **Data**: Simulated / Real hardware / Unknown. This is the simulated-data marker: a filled,
    hatched block for simulated, a plain outline for real, dashed for unknown.
  - **E-stop**: Latched / Clear / Unknown.
  - **Controllers**: the controller-link summary; links to `/controllers`.
  - **Telemetry**: age of the last message on the client's clock. Older than 2 s, or with the link
    down, it reads "Stale" with the age and the page content dims.
  - At 480 px and narrower, items that are nominal fold behind a "Status +N" button. The E-stop and
    Data items never fold, and nothing that is not ok folds.
- **Sunlight theme**. The header's "Sunlight" toggle switches `data-theme` between `retro` and
  `pro`. Both are token sets in `assets/theme.css`; the choice is kept in `localStorage`.
- **One socket**. `services/websocket.ts` keeps one shared connection per channel with
  reference-counted topic subscriptions and reconnect backoff.

## Tractor page (`/tractor`)

Components: `components/tractor/{LeverSlider,StarterHold,InterlockList}.vue`,
`composables/{useCommandSender,useHoldToCrank}.ts`, `stores/tractor.ts`.

- **Banners first**: tilt protection not active; tractor disabled in config; E-stop latched;
  telemetry stale; state unknown.
- **Machine card**: left lever, right lever, throttle, blade, engine, motion, authorisation, E-stop,
  platform flag, link age, the last refusal, and the Authorise / Revoke button. When the engine is
  shown as running the card says it is assumed, not measured.
- **Hold-to-crank starter**. The starter is on only while the button is held. The page calls
  `starter/start` once, then `starter/keepalive` about every 250 ms, and calls `starter/stop` on
  every way the hold can end: release, pointer cancel, sliding off the button, blur, hidden page,
  route change or unmount, a lock (E-stop, revoke, disabled, stale link) and a failed request. The
  backend's own limits (`config/tractor.yaml`: keepalive timeout 0.6 s, maximum crank 5 s, rest
  10 s, a crank under 0.5 s does not mark the engine running) are the backstop. The card shows the
  crank time, the end reason and the rest countdown. Starting needs a person at the mower with
  both levers in PARK; the software cannot park the levers.
- **Interlock list**. The rows are the backend's own list from `/tractor/state` (`interlocks`),
  the same list the service uses to refuse commands. Each row is met, not met or inactive; an
  inactive row stops nothing. The starter card and the blade button list the unmet rows that block
  them.
- **Lever pacing**. Lever and throttle writes go through one serial queue. Only the latest value
  per channel is kept and one goes out at most every 0.65 s. Neutral jumps the queue and goes out
  at once. "Spring to neutral on release" is on by default; Escape sends the focused lever to
  neutral. A refusal is shown beside the control that was refused.
- **Blade confirm**. Engaging asks for confirmation that people, pets and obstacles are clear.
  Disengaging never asks.
- **Locks on the page**. Levers, throttle and blade-on are disabled when there is no state, the
  platform is disabled, telemetry is stale, the E-stop is latched, or the mower is not authorised.
  The backend enforces the last of these too: without authorisation it refuses a lever command
  off neutral, a throttle command above idle, blade-on and the starter. See `tractor-platform.md`
  "Open decisions", item 15.
- **Mark engine off** releases the starter, drops the blade, brings the levers to neutral and the
  throttle to idle, and sets the software engine mark to off. It does not stop the engine.

## Controllers page (`/controllers`)

Reads `GET /api/v2/controllers` and the `telemetry.controllers` topic (1 Hz), and
`GET /api/v2/power/channels`. Components: `components/controllers/*`, `stores/controllers.ts`,
`stores/power.ts`, `utils/controllerView.ts`.

- One card per controller, the heartbeat age, and the failover state, labelled "observe only".
- Banners when the status cannot be read, has stopped updating, or is simulated.
- **Re-arm** asks for confirmation and shows the backend's 409 reason when refused. It clears the
  fault shown by this backend and changes nothing on the mower.
- Panels for the steering source (servo multiplexer), the relays per controller, HaLow per
  controller and the INA3221 channels with the reading's age.

## Missions (`/mission-planner`, and jobs on `/planning`)

Missions live in the backend's memory; a backend restart clears them.

- **Start** is disabled in the dashboard while the E-stop is latched, or while the tractor is
  enabled and the engine is not marked running. The backend applies the same refusals and also
  refuses when the mower's position or heading is unknown, no boundary is saved, a leg leaves the
  saved boundary or crosses an exclusion zone, or another mission or the AI drive loop is active
  (only one thing drives at a time). Refusals are HTTP 409 with a reason.
- **Pause, abort, completion, a revoke and a failed mission all end the same way**: levers
  neutral, blade off, throttle idle. A mission that loses its position or heading pauses itself.
- **An E-stop pauses a running mission.** The backend parks it as paused, cancels its task and
  saves the waypoint. Clearing the E-stop does not restart it.
- **Resume is explicit and confirmed.** It is refused while the E-stop is latched. The backend
  continues at the saved waypoint with the blade off until the mower is back on it, and first
  checks the straight line from the mower's position to that waypoint against the saved zones.
- A paused or failed mission shows the backend's reason when it sends one.
- A mission does not crank the engine.

## Maps (`/maps`, and the map on `/mission-planner`)

- Every map source is free and open (owner decision 2026-11-22): USGS National Map orthoimagery
  and USDA NAIP (public domain), OpenStreetMap and OpenTopoMap. Google Maps and Esri imagery are
  not loaded, even when a Google key is saved. The maps open on aerial imagery; a failed tile is
  reported and the map does not switch itself to a road map.
- **Aerial imagery panel.** The live USGS tiles are about 2 m per pixel. "Download around the
  boundary" or "Download this area" fetches the 0.3 to 0.6 m NAIP picture once
  (`POST /api/v2/map/imagery/download`); it is then served from the mower at `/map-tiles`, with or
  without internet. Limits: one download at a time, about a 1.5 km square, 500 MB in total.
  The picture is a planning aid; the boundary of record is the one from the mower's RTK position.
- **Coverage plan preview.** Read only. Pattern and parameters come from
  `GET /api/v2/coverage/patterns`; `POST /api/v2/coverage/preview` plans the map saved on the
  backend (not unsaved edits) and the path is drawn dashed on the editor. It shows passes, length
  and time for the passes only (moves between passes are shown separately), the area, and whether
  the plan is what a mission would drive. It creates no mission and starts nothing.

## Planning (`/planning`)

- **Schedules remind; they never start the mower.** A schedule is days, a local time, a named
  timezone and a job. When one comes due the backend raises a reminder; a banner under the header
  shows it on every page with Open in Planning, Acknowledge and Skip. The operator starts the job
  with the normal Start button and its normal gates and refusal reasons. A reminder expires after
  the due window (default 60 minutes). A schedule that came due while the backend was down is
  recorded as missed and is not raised late. A time lost to the spring clock change fires an hour
  later; a time repeated in autumn fires once.
- **History** lists finished, aborted and failed runs (`GET /api/v2/history/jobs`), recorded by
  polling mission state every 2 s, so a run shorter than that can be missed.
- **Patterns** lists what the planner really has. **Weather** shows only what the backend reports.

## Not available yet

These are shown in the dashboard as unavailable, not configured, not wired or not active. Each is a
missing backend or hardware capability, not a display fault.

| What the dashboard shows | Where | Why |
|---|---|---|
| "HaLow link status is not available." | `/controllers`, HaLow panel | The HaLow link service is not on this branch (it is on `feat/halow-reconnect-resilience`). The backend reports `unavailable` for both controllers. |
| "Controller link not configured", with the missing settings listed | `/controllers`; status bar Controllers item | `config/controllers.yaml` ships with role, addresses, transport and port unset, and the shared key comes from `LAWNBERRY_CONTROLLER_LINK_KEY`. No socket is opened until all are set. |
| "The software does not yet act on a lost peer." | `/controllers`, failover section | The controller link is observe-only: on peer loss nothing is stopped, switched or driven. |
| Engine "running" is assumed | `/tractor`, machine card | There is no engine-run sensor. The mark is set by a starter hold of at least 0.5 s. |
| "Nothing can stop the engine from software" / "No engine-kill output is wired yet" | `/tractor`, machine and starter cards | There is no engine-kill output. |
| "Tilt protection is not active" | `/tractor`, `/controllers`, `/telemetry` | Off simulation the BNO085 driver does not read the sensor and returns no reading, so the tilt cutoff cannot trip. The interlock row reads inactive. |
| Steering source "Not wired" | `/controllers`, steering source panel | The servo multiplexer's select line cannot be read; its supply and the Alta's I2C bus and address are open decisions. In simulation the value is a simulated one and is labelled so. |
| Relay contact "No read-back"; engine-stop relay "Not wired" | `/controllers`, controller cards | No relay has a contact read-back. Only the blade state this controller last commanded is known; the peer's is unknown, and no engine-stop output exists. |
| Skip-if-raining and skip-if-windy are disabled, with the reason | `/planning`, Scheduling, schedule form | The weather service reports temperature, humidity and pressure only. There is no rain, wind or forecast source, and OpenWeather is never called. |
| "Weather not available" | `/planning`, Scheduling, weather card | No environmental sensor reading. A simulated reading is marked "Simulated". |
| "A pattern recorded from a manual drive is not available yet" | `/planning`, Patterns card | The backend cannot turn a recorded RTK drive into a boundary or a path a mission replays. The coverage planner only generates parallel passes. |
| Pattern "not recorded", distance "not reported" | `/planning`, History | A mission does not store a pattern, and navigation has no per-run distance figure. |
| No "E-stop cleared" events; few "E-stop triggered" events | `/diagnostics`, safety events | Only two of the stop routes write an audit row, without a reason. Clears are not persisted. Interlock events are held in memory and lost on a restart. |
| Services "Not available" | `/diagnostics`, services | The page reads what the backend already holds and never initialises hardware, so a service that was not started reads unknown. |
| GPS policy "does not stop a mission" wording | `/settings`, GPS Policy | The monitor only relabels a navigation mode that missions do not read, and only when that mode was set through `POST /api/v2/nav/mode`, which the dashboard never calls. The setting is saved and re-read every second, but it has no effect on a normal mow. |
| Sharp aerial imagery missing until downloaded; missing in `vite dev` | `/maps`, `/mission-planner` | The USGS live tiles stop at about 2 m per pixel. The 0.3 to 0.6 m NAIP picture is downloaded per area from the Maps page and served by `frontend/server.mjs` only. |
| Second detection model (Libre Alta NPU) not shown | `/ai` | The backend knows one accelerator (Hailo-8L). The two-model design is an owner requirement that is not built. |

Blade on/off is offered as a control and drives the `blade_pto` relay output, but no contact that
engages the PTO is designed on the mower (conflict C1 in `tractor-platform.md`). Whether that
output engages the blade is therefore not established.

On E-stop the engine keeps running (levers neutral, blade off, throttle idle).

## Control surface ↔ backend

- Tractor (`backend/src/api/routers/tractor.py`): `GET /api/v2/tractor/state`;
  `POST /api/v2/tractor/{left-lever,right-lever,throttle,blade,command,authorize,revoke}`;
  `POST /api/v2/tractor/starter/{start,keepalive,stop}`; `POST /api/v2/tractor/stop-engine`;
  `POST /api/v2/tractor/{emergency-stop,clear-emergency}`. Command routes answer 503 while
  `config/tractor.yaml` has `enabled: false`. Emergency stop, revoke, stop-engine, starter stop,
  a neutral lever, an idle throttle, blade off and the state read are always accepted. Authorise
  answers 409 while the E-stop is latched.
- Controllers (`backend/src/api/routers/controllers.py`): `GET /api/v2/controllers`,
  `POST /api/v2/controllers/rearm`, `GET /api/v2/power/channels`.
- Missions (`backend/src/api/mission.py`): `/api/v2/missions/{create,list}` and
  `/api/v2/missions/{id}/{start,pause,resume,abort,status}`.
- Navigation: `POST /api/v2/navigation/{start,stop,pause,resume,return}`,
  `GET /api/v2/navigation/status`, `POST /api/v2/control/mode`.
- Planning: `GET/POST /api/v2/planning/jobs`, `DELETE /api/v2/planning/jobs/{id}`,
  `POST /api/v2/planning/jobs/{id}/{action}`.
- Schedules: `GET/POST /api/v2/schedules`, `GET/PUT/PATCH/DELETE /api/v2/schedules/{id}`,
  `GET /api/v2/schedules/options`, `PUT /api/v2/schedules/settings`, `GET /api/v2/schedules/due`,
  `POST /api/v2/schedules/due/{id}/{acknowledge,skip,started}`. None of them starts a job.
- History: `GET /api/v2/history/jobs`, `GET /api/v2/history/jobs/{id}`.
- Coverage: `GET /api/v2/coverage/patterns`, `POST /api/v2/coverage/preview` (read only).
- Map imagery: `GET /api/v2/map/imagery`, `POST /api/v2/map/imagery/download`.
- Settings: `GET/PUT /api/v2/settings/{system,security,remote-access,maps,gps-policy}`,
  `GET /api/v2/settings/schema`.
- Diagnostics: `GET /api/v2/diagnostics/summary`, `GET /api/v2/diagnostics/logs` (fixed file ids
  only; secrets are redacted by the backend).
- AI/model: `GET /api/v2/ai/{status,metrics,health,datasets}`,
  `POST /api/v2/ai/{enable,disable,model,metrics/reset}`.
- Zones: `GET/PUT /api/v2/map/configuration` (the Maps view is the editor of record; Planning
  reads the same zones).

## Build / test

```bash
cd frontend
npm run type-check   # vue-tsc --build --force
npm run test         # vitest
npm run build        # vue-tsc --build --force && vite build
```
