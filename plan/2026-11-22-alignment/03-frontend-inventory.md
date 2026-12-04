# 03 — Frontend inventory (operator dashboard as it is today)

- Worktree: `/home/kp/thordrive/lawnberry-pi-align`, branch `feat/project-alignment`, HEAD `5c8a4d8` (2026-11-21).
- Scope: `frontend/` (Vue 3 Composition API, TypeScript, Pinia, vue-router, Vite 5.4.20). Read-only audit; nothing under `frontend/` was edited.
- Method: every statement is from reading or grepping the source, or from a command that was run. Anything not directly verified is marked **(inference)**.
- Line counts are `wc -l` of the whole file (template + script + style).

## 0. Headline numbers

| Thing | Count |
|---|---|
| Routes | 12 (11 with a nav link, `/login` reached by a "Sign In" link) |
| Views (`src/views`) | 12 files, 9 418 lines |
| Components (`src/components`) | 27 files, 7 075 lines (plus `App.vue`, 539) |
| Pinia stores | 11 (2 with no consumer in the UI: `autonomy`, `userSettings`) |
| Composables | 3 (1 with no consumer: `useOfflineMaps`) |
| Services | 3 files (`api.ts`, `websocket.ts`, `auth.ts`; `auth.ts` has no consumer) |
| Type files | 6, all hand-written |
| Distinct REST path templates referenced | 75 (69 reachable from the UI, 6 only from helpers that nothing calls) |
| WebSocket topics subscribed | 11 |
| Unit/integration spec files | 23 files, 132 tests, all pass |
| E2E spec files | 6 files, 12 tests, all pass |
| Hex colour literals inside styles | 575 |
| CSS custom properties | 23 defined (all in `assets/theme.css`), 4 of them never used |

## 1. Routes and navigation

Source: `frontend/src/router/index.ts` (84 lines). History mode `createWebHistory()`. All routes are lazy-loaded. No `meta`, no per-route guard, no 404 route.

| Path | Name | View | Nav link in `App.vue` | In `CommandPalette.vue` |
|---|---|---|---|---|
| `/` | Dashboard | `DashboardView.vue` | "Dashboard" | yes |
| `/control` | Control | `ControlView.vue` | "Control", hidden when `platform === 'tractor'` | yes, unconditionally |
| `/tractor` | Tractor | `TractorControlView.vue` | "Tractor", hidden when `platform === 'mower'` | **no** |
| `/maps` | Maps | `MapsView.vue` | "Maps" | yes |
| `/planning` | Planning | `PlanningView.vue` | "Planning" | yes |
| `/mission-planner` | MissionPlanner | `MissionPlannerView.vue` | "Mission Planner" | yes |
| `/ai` | AI | `AIView.vue` | "AI" | yes |
| `/telemetry` | Telemetry | `TelemetryView.vue` | "Telemetry" | yes |
| `/rtk` | RtkDiagnostics | `RtkDiagnosticsView.vue` | "RTK" | **no** |
| `/docs` | DocsHub | `DocsHubView.vue` | "📚 Docs" | yes |
| `/settings` | Settings | `SettingsView.vue` | "Settings" | yes |
| `/login` | Login | `LoginView.vue` | "Sign In" link shown when `authStore.user` is null | no |

Guards: one global `beforeEach` that only starts the `TopProgress` bar and calls `next()`. The router comment states "Auth is not required for this deployment (LAN-only, single operator) -- no login gate, every route is open."

Navigation facts:

- Platform gating is on the two nav links only (`App.vue:29-30`). There is no route guard, so `/control` is reachable by URL or by the command palette on a tractor, and `/tractor` on a mower.
- While `platform === 'unknown'` (boot fetch pending or failed) both links render (deliberate fail-open, documented in `stores/system.ts`).
- 11 top-level links in one row; below 768 px they collapse behind a hamburger button (`App.vue`, `aria-expanded`, `aria-controls`).
- App shell (`App.vue`, 539 lines): header (logo, title "LawnBerry Pi v2", nav, theme toggle, `UserMenu` or "Sign In"), `<main>` with `ToastHost`, `ConfirmDialog`, `CommandPalette`, `<router-view>`, and a footer status bar showing `System: {{ systemStatus }}` and `Connection: {{ connectionStatus }}`.
- The footer status is effectively static: `system.status` only changes inside `updateSystemStatus()`, which has no caller anywhere in `src/`; `connectionStatus` is written once in `initialize()` and on `shutdown()`. It does not follow reconnects.
- There is no emergency stop in the app shell. E-stop buttons exist only inside `ControlView` (behind the unlock gate) and `TractorControlView`.

## 2. Views and components

Legend: REST paths are exact strings from the code; `{id}` marks a template-literal segment. "WS" means a topic subscribed over `/api/v2/ws/telemetry`.

### 2.1 Views (`frontend/src/views/`)

| File | Lines | Purpose and data shown | Controls | Data sources |
|---|---|---|---|---|
| `DashboardView.vue` | 1 330 | "SYSTEM DASHBOARD". Grid of cards: system status (uptime, connection, status, mode, job progress), **Power card or Engine card** (switched on `platform`), velocity, GPS (lat/lon, accuracy, satellites, HDOP, RTK), environment (temp, humidity, pressure, altitude, source), ToF left/right, IMU calibration, client-side event log | Only one: "RUN CALIBRATION" (IMU) | Stores: `system`, `preferences`. REST: `GET /api/v2/dashboard/status`, `GET /api/v2/dashboard/telemetry`, `GET /api/v2/weather/current`, `GET` and `POST /api/v2/maintenance/imu/calibrate`. WS: `telemetry.power`, `telemetry.navigation`, `telemetry.motors`, `telemetry.system`, `telemetry.weather`, `telemetry.environmental`, `telemetry.tof`, `telemetry.sensors`, `jobs.progress`, `telemetry.tractor`. Also sends `set_cadence` |
| `ControlView.vue` | 1 446 | "Manual Control" for the **push-mower drivetrain**. Security gate, then: system status light, stale-telemetry warning, control-session countdown, "Motor controller" health chip, camera feed, joystick with linear/angular readout, speed %, live status | Unlock (password / TOTP / Google / Cloudflare), Lock Control, EMERGENCY STOP, joystick, Stop Motors, speed slider 10–100 %, Start/Stop Mowing (blade), Return to Base, Pause System, Resume System | Stores: `control`, `toast`, `preferences`. Composable: `useCameraFeed`. REST: `GET /api/v2/settings/security`, `POST /api/v2/control/manual-unlock`, `GET /api/v2/control/manual-unlock/status`, `POST /api/v2/control/drive`, `POST /api/v2/control/blade`, `POST /api/v2/control/emergency`, `GET /api/v2/hardware/robohat`, `POST /api/v2/navigation/return`, `POST /api/v2/navigation/pause`, `POST /api/v2/navigation/resume`, camera paths (see `useCameraFeed`). WS: `system.safety` (through the store) |
| `TractorControlView.vue` | 406 | "Tractor Control — Manual actuation of the zero-turn mower". Cards: Status (engine state, Blade (PTO), Moving, Authorized, interlock reason), Drivetrain, Engine & Implement, GPS (status, lat, lon, satellites, HDOP, RTK), camera feed | Authorize/Revoke, Start engine, Stop engine, EMERGENCY STOP, Clear E-stop (only while active), Left Lever slider −1…+1 step 0.05, Right Lever slider, "Both levers to neutral", Throttle slider 0…1, Engage/Disengage blade | Stores: `tractor`, `toast`. Composable: `useCameraFeed`. REST via store: `GET /api/v2/tractor/state`, `POST /api/v2/tractor/{left-lever,right-lever,throttle,blade,starter,stop-engine,emergency-stop,clear-emergency,authorize,revoke}`. WS: `telemetry.tractor` (store), `telemetry.navigation` (view) |
| `MapsView.vue` | 1 185 | "Map Editor". Hosts `BoundaryEditor`; lists pins, mowing zones, exclusion zones, boundary; pin form (name, home flag, icon, lat/lon, time windows, days of week, triggers `needs_charge` / `precipitation` / `manual_override`, description); E2E test harness panel | Add/Edit/Delete pin, pick location on map, edit on map, add time window, Save Pin, Save configuration | Stores: `map`, `toast`, `confirm`, `system`. REST: `GET /api/v2/settings/maps`, plus `map` store paths |
| `PlanningView.vue` | 1 093 | "Mow Planning". Tabs: Current Jobs, Scheduling, Zones, Patterns. Schedule modal | Quick Mow, Schedule Job, Manage Zones, per-job Start/Pause/Resume/Cancel, schedule add/edit/enable/delete, Mow Now per zone, pattern select | Stores: `map`, `confirm`, `toast`, `preferences`. REST: `GET`/`POST /api/v2/planning/jobs`, `POST /api/v2/planning/jobs/{id}/start`, `.../pause`, `.../resume`, `DELETE /api/v2/planning/jobs/{id}`, `GET`/`POST /api/v2/schedules`, `PUT`/`DELETE /api/v2/schedules/{id}`, `POST /api/v2/navigation/start`. WS: `jobs.progress`, `telemetry.weather` |
| `MissionPlannerView.vue` | 267 | "Mission Planner". Leaflet map with waypoints and mower position, waypoint list, mission status and progress % | Follow mower, Recenter, Undo last, Clear all, mission name, Create/Start/Pause/Resume/Abort | Stores: `mission`, `map`, `toast`, `confirm`. REST: `GET /api/v2/dashboard/telemetry` (raw `fetch`), mission store paths. WS: `telemetry.navigation` |
| `AIView.vue` | 411 | "AI & Model Control". Enabled/disabled, mode, model loaded, Hailo accelerator and temperature, safety state, deployed model name/version/acceleration, inference metrics, datasets | Enable AI, Disable AI, Deploy (`.hef` path text field), Reset metrics, Refresh, Export dataset, Retry | Store: `toast`. REST: `GET /api/v2/ai/status`, `/ai/metrics`, `/ai/health`, `/ai/datasets`; `POST /api/v2/ai/enable`, `/ai/disable`, `/ai/model`, `/ai/metrics/reset`, `/ai/datasets/{id}/export` |
| `TelemetryView.vue` | 298 | "Telemetry". Connection label, latency badge (target 250 ms pi5 / 350 ms pi4), RTK/GPS widgets, IMU calibration, table of hardware streams (component, status, latency, updated), embedded `RtkDiagnosticsPanel` | Refresh, Export | Store: `system`. REST via store: `GET /api/v2/telemetry/stream`, `GET /api/v2/telemetry/export` |
| `SettingsView.vue` | 976 | Tabs: System, Security, Remote Access, Maps, GPS Policy, Diagnostics. Fields: device name, timezone, measurement units, authentication level, session timeout, remote access method, Cloudflare tunnel token, ngrok auth token, custom domain, maps provider, Google Maps API key, map style, GPS loss policy, dead-reckoning duration, reduced speed factor, GPS accuracy threshold. Diagnostics tab embeds `RtkDiagnosticsPanel` | One Save button per tab | Stores: `toast`, `preferences`. REST: `GET`/`PUT /api/v2/settings/system`, `/settings/security`, `/settings/remote-access`, `/settings/maps`, `/settings/gps-policy`; `GET /api/v2/system/timezone` |
| `DocsHubView.vue` | 1 709 | "Documentation Hub". Sidebar, search, guides with steps, table of contents. Large hard-coded fallback content (hardware spec, API reference) inside the component; renders markdown with `v-html` through `utils/markdown.ts` (markdown-it + DOMPurify) | Search, Quick Start, Troubleshooting, API Reference, Print, Share, Download, Copy, step navigation | REST: `GET /api/v2/docs/list`, `GET /api/v2/docs/{id}` |
| `RtkDiagnosticsView.vue` | 20 | Wrapper around `RtkDiagnosticsPanel` | none | see panel |
| `LoginView.vue` | 277 | Username/password sign-in | Sign In | Store: `auth`. REST via store: `POST /api/v2/auth/login`. Static: `/branding/LawnBerryPi_icon2.png` |

### 2.2 Components (`frontend/src/components/`)

| File | Lines | Purpose | Inputs and controls | Data source |
|---|---|---|---|---|
| `map/BoundaryEditor.vue` | 1 727 | Leaflet/Google editor for boundary, exclusion zones, mowing zones and markers (Home, Custom); coverage preview; live mower position | Modes View/Boundary/Exclusion/Mowing Zone/Marker, Follow, Recenter, Simplify, Preview Coverage, Snap to Boundary, Save, Clear, Undo, Close, Delete, Retry Original. Props `configId, mapProvider, mapStyle, googleApiKey, pickForPin`; emits `modeChanged, saved, pinPicked` | Stores `map`, `toast`, `confirm`. REST (raw `fetch`): `GET /api/v2/dashboard/telemetry`, `GET /api/v2/nav/coverage-plan?config_id=default&spacing_m=0.6`. WS: `telemetry.navigation`. Static `/LawnBerryPi_Pin.png` |
| `mission/MissionMap.vue` | 297 | Leaflet map for the mission planner | Click to add, drag to move, remove waypoint. Props `waypoints, mowerPosition, followMower` | Stores `map`, `mission`. REST (raw `fetch`): `GET /api/v2/settings/maps` |
| `MissionWaypointList.vue` | 105 | Waypoint list with per-waypoint "Blade On" checkbox and speed % | Undo last, Clear all, Remove | Stores `mission`, `confirm` |
| `RtkDiagnosticsPanel.vue` | 160 | NTRIP (connected, host:port, mountpoint, serial device and baud, GGA, bytes, rate, last forward age) and GPS (mode, RTK status, HDOP, satellites, lat/lon, altitude, accuracy, last NMEA) | Refresh, Auto-refresh checkbox, Show NMEA | REST `GET /api/v2/sensors/gps/rtk/diagnostics` |
| `MetricWidget.vue` | 331 | Generic metric tile (label, value, unit, icon, progress, trend, variant) | none | props only; used by `AIView`, `TelemetryView` |
| `CommandPalette.vue` | 141 | Route jump dialog, 9 hard-coded entries | keyboard, text filter | `useFocusTrap` |
| `UserMenu.vue` | 341 | Avatar, username, role, email, session expiry | Refresh Session, Sign Out | Store `auth` |
| `ToastHost.vue` | 84 | Toast stack | dismiss | Store `toast` |
| `TopProgress.vue` | 53 | Route-change progress bar exposed as `window.__TopProgress` | none | none |
| `ui/ConfirmDialog.vue` | 94 | Modal confirm | Cancel, OK | Store `confirm`, `useFocusTrap` |
| `ui/VirtualJoystick.vue` | 394 | Pointer/keyboard joystick. Props `disabled, radius, springBack, deadZone`; emits `start, end, change` | drag | none |
| `control/CameraFeedCard.vue` | 190 | Camera image, mode, streaming state, FPS, last frame time, client count | Retry | props from `useCameraFeed` |
| `control/LiveStatusCard.vue` | 122 | Battery %, GPS LOCKED/SEARCHING, speed, safety state | none | props; used only by `ControlView` |
| `control/SecurityGateCard.vue` | 284 | "Control Access Required": password, TOTP, Google, Cloudflare Access variants | Unlock Control, Authenticate with Google, Verify Access | props; used only by `ControlView` |
| `dashboard/StatusCard.vue` | 146 | Uptime, connection, status, mode, progress | none | props |
| `dashboard/PowerCard.vue` | 238 | Battery %, voltage, current, power, charge state | none | props (mower branch only) |
| `dashboard/EngineCard.vue` | 113 | Engine badge (off/starting/running/E-STOP), Moving yes/no | none | props (tractor branch only) |
| `dashboard/SpeedCard.vue` | 133 | Velocity and trend | none | props |
| `dashboard/GpsCard.vue` | 177 | Lat, lon, accuracy, satellites, HDOP, RTK | none | props |
| `dashboard/EnvironmentalCard.vue` | 176 | Temp, humidity, pressure, altitude, source | none | props |
| `dashboard/ToFCard.vue` | 163 | ToF left and right distance and status | none | props |
| `dashboard/CalibrationCard.vue` | 214 | IMU calibration status, score `/ 3`, last run | RUN CALIBRATION | props, emits `calibrate` |
| `dashboard/EventsCard.vue` | 135 | "SYSTEM LOG": events generated in the browser by `DashboardView.addLogEntry` | none | props; not backend logs |
| `planning/JobsCard.vue` | 427 | Current/queued jobs and job history | Refresh, Schedule First Job, Start, Pause, Resume, Cancel | props/emits |
| `planning/SchedulesCard.vue` | 344 | Recurring schedules; current weather, mowing recommendation, ground conditions, last rain | Add Schedule, Enable/Disable, Edit, Delete | props/emits |
| `planning/ZonesCard.vue` | 291 | Zones with priority, area, cutting height, last cut | Add Zone, Mow Now, Edit, link to Maps editor | props/emits |
| `planning/PatternsCard.vue` | 195 | Pattern picker with efficiency % and coverage % | select | props/emits |

Placeholder data verified in `PlanningView.vue`:

- `jobs` is seeded with two hard-coded jobs dated 2024-09-28 and replaced by `GET /api/v2/planning/jobs` when that call succeeds. If the call fails the seed data stays on screen.
- `completedJobs` (line 337) and `patterns` (line 420, including the efficiency and coverage percentages) are hard-coded and never loaded from the backend.

## 3. Stores, composables, services

### 3.1 Pinia stores (`frontend/src/stores/`)

| Store | Lines | State | REST / WS | Consumers |
|---|---|---|---|---|
| `system.ts` | 214 | `status`, `connectionStatus`, `telemetryData`, `isLoading`, `error`, `platform` (`'unknown' \| 'mower' \| 'tractor'`), `latencyBadge`, `rtkStatus`, `imuOrientation`, `powerMetrics`, `hardwareStreams` | `GET /api/v2/tractor/state` (platform is `enabled ? 'tractor' : 'mower'`, fetched once at boot), `GET /api/v2/telemetry/stream`, `GET /api/v2/telemetry/export`, `POST /api/v2/telemetry/ping`. Opens a telemetry socket, subscribes to nothing | `App`, `DashboardView`, `MapsView`, `TelemetryView` |
| `tractor.ts` | 192 | `state: TractorState \| null`, `isLoading`, `error`; ordering guard on `last_updated`; 2 000 ms suppress window after a local E-stop or revoke | the ten `/api/v2/tractor/*` paths; WS `telemetry.tractor` | `TractorControlView` |
| `control.ts` | 159 | `lockout`, `lockoutActive`, `lockoutReason`, `lockoutUntil`, `lastEcho`, `lastCommandEcho`, `lastCommandResult`, `remediationLink`, `isLoading`, `commandInProgress`, `robohatStatus`; private map of active interlocks | `POST /api/v2/control/{drive,blade,emergency}`, `GET /api/v2/hardware/robohat`; WS `system.safety` | `ControlView`, `main.ts` test hooks |
| `map.ts` | 857 | `configuration`, `loading`, `isLoading`, `error`, `isDirty`, `selectedZoneId`, `editMode`; getters incl. `homeMarker`. Marker type is `'home' \| 'custom'` | `GET`/`PUT /api/v2/map/configuration?config_id={id}`; localStorage `lawnberry_map_configuration_v2` | `MapsView`, `PlanningView`, `MissionPlannerView`, `BoundaryEditor`, `MissionMap` |
| `mission.ts` | 182 | `waypoints`, `currentMission`, `missionStatus`, `progress` | `POST /api/v2/missions/create`, `POST /api/v2/missions/{id}/{start,pause,resume,abort}`, `GET /api/v2/missions/{id}/status` | `MissionPlannerView`, `MissionMap`, `MissionWaypointList` |
| `auth.ts` | 244 | `user`, `token`, `tokenExpiry`, `isLoading`, `error`, `lastActivity`, `expiryHandled` | `POST /api/v2/auth/login`, `/auth/logout`, `/auth/refresh`, `GET /api/v2/auth/profile`; localStorage `auth_token`, `token_expiry`, `user_data` | `App`, `UserMenu`, `LoginView`, `api.ts` interceptors |
| `preferences.ts` | 115 | `unitSystem`, `initialized`, `syncing` | `GET /api/v2/settings`; localStorage `lb_unit_system` | `App`, `DashboardView`, `ControlView`, `PlanningView`, `SettingsView` |
| `autonomy.ts` | 96 | `mode`, `active`, `completion`, `missionId`, `error` | `POST /api/v2/navigation/{start,stop,pause,resume}`, `GET /api/v2/navigation/status` | **none** (only its own spec) |
| `userSettings.ts` | 107 | `preferences` in localStorage `lawnberry_user_preferences` | none | **none** (only its own spec) |
| `toast.ts` | 31 | toast list | none | many |
| `confirm.ts` | 35 | pending confirm | none | several |

### 3.2 Composables (`frontend/src/composables/`)

| File | Lines | Purpose | REST |
|---|---|---|---|
| `useCameraFeed.ts` | 413 | Camera status, MJPEG stream with snapshot fallback, retry | `GET /api/v2/camera/status`, `POST /api/v2/camera/start`, `GET /api/v2/camera/frame`, `GET /api/v2/camera/stream.mjpeg?...` (as an `<img>` source) |
| `useFocusTrap.ts` | 59 | Focus trap for dialogs | none |
| `useOfflineMaps.ts` | 47 | OSM tile pre-cache helper (`https://a.tile.openstreetmap.org/...`) | no consumer in `src/` |

### 3.3 Services (`frontend/src/services/`)

- `api.ts` (398 lines): one axios instance, `baseURL` empty (same origin), 10 s timeout, `X-Client-Id` header from localStorage `lawnberry-client-id`, bearer token from the auth store, refresh-on-401 logic. Named helper functions plus the default `apiService` with `get/post/put/delete`.
- `websocket.ts` (419 lines): `WebSocketService` class and the `useWebSocket(type)` factory.
  - URLs: `ws(s)://{host}/api/v2/ws/telemetry` and `/api/v2/ws/control`; on failure the class retries an alternate path (`/api/v2/ws/...` rewritten to `/ws/...`). `?access_token=` is appended when localStorage `auth_token` exists.
  - Client messages: `subscribe`, `unsubscribe`, `set_cadence` (`cadence_hz`), `ping`, `list_topics`.
  - Server events handled: `telemetry.data` (dispatched by `topic`), `connection.established`, `subscription.confirmed`, `subscription.error`, `pong`.
  - Ping every 25 s, forced reconnect when no pong for 60 s, resubscribe on reconnect.
  - **Every `useWebSocket()` call constructs a new `WebSocketService`** (`websocket.ts:356`). There are eight call sites (`stores/system`, `stores/control`, `stores/tractor`, `DashboardView`, `PlanningView`, `MissionPlannerView`, `TractorControlView`, `BoundaryEditor`). That each one opens its own socket at runtime is an **inference** from the code; it was not observed in a browser.
  - `useWebSocket('control')` is never called.
- `auth.ts` (22 lines): `authService` wrapper around the auth store; no consumer.

## 4. Types (`frontend/src/types/`)

All six files are hand-written. There is no OpenAPI or code-generation step in `package.json`.

| File | Lines | Content | Relation to backend |
|---|---|---|---|
| `control.ts` | 181 | `ControlResponseV2`, `BladeCommandResponse`, `EmergencyStopResult`, `RoboHATStatus`, autonomy result types, `ControlModeResult`, `EngineState`, `TractorState`, `TractorActuatorResponse`, `TractorAuthResult`, IMU calibration types | Hand copies; header names the backend files they mirror (`rest.py`, `robohat_service.py`, `tractor_service.py`, `models/tractor_control.py`, `autonomy_service.py`, `routers/maintenance.py`) |
| `telemetry.ts` | 325 | REST telemetry-stream types and `TelemetryTopicPayloadMap` for the 11 WS topics | Hand copies of `websocket_hub.py` broadcast shapes and `safety_monitor.py`. `telemetry.tof` is deliberately untyped. `DashboardTelemetry`, `TelemetryExportData`, `TelemetryPingResponse`, `TelemetryStreamResponse` have no importer |
| `rtk.ts` | 59 | `NtripStats`, `GpsReadingDump`, `RtkGpsBlock`, `RtkHardwareBlock`, `RtkDiagnosticsResponse` | Hand copy of `routers/sensors.py get_rtk_diagnostics()` and `ntrip_client.py` |
| `system.ts` | 58 | `SystemStatus`, `ConnectionStatus`, `MowerStatus`, `SafetyStatus`, `Position`, `TelemetryData` | `MowerStatus` is a hand copy of `GET /dashboard/status`. `TelemetryData` has no importer |
| `settings.ts` | 157 | `SettingsProfile`, `HardwareSettings`, `AISettings` (accelerator `'coral_usb' \| 'hailo_hat' \| 'cpu_only'`), `CameraSettings`, documentation types | No importer found for the six type names checked (`SettingsProfile`, `HardwareSettings`, `AISettings`, `CameraSettings`, `DocumentationBundle`, `VerificationArtifact`). `SettingsView` uses untyped refs |
| `auth.ts` | 25 | `User`, `LoginCredentials`, `AuthResponse`, `RefreshResponse` | Hand copy |

Fields in `TractorState` today: `left_lever`, `right_lever`, `throttle`, `blade_engaged`, `engine`, `enabled`, `emergency_stop_active`, `authorized`, `interlock_reason`, `last_updated`, `engine_running`, `moving`, `reversing`. Nothing about controller identity, multiplexer source, relay state or radio link.

## 5. Every API path and WebSocket topic (deduplicated)

All paths are same-origin. `file:line` is the definition site; the caller is named where it differs.

### 5.1 REST paths called from live code

| Method | Path | Defined at | Called by |
|---|---|---|---|
| POST | `/api/v2/auth/login` | `services/api.ts:312` | `stores/auth.ts:44` |
| POST | `/api/v2/auth/logout` | `services/api.ts:314` | `stores/auth.ts:117` |
| POST | `/api/v2/auth/refresh` | `services/api.ts:317` | `stores/auth.ts:144` |
| GET | `/api/v2/auth/profile` | `services/api.ts:318` | `stores/auth.ts:200` |
| GET | `/api/v2/dashboard/status` | `services/api.ts:324` | `DashboardView.vue:760` |
| GET | `/api/v2/dashboard/telemetry` | `services/api.ts:341` | `DashboardView.vue:778`; raw `fetch` at `BoundaryEditor.vue:1124`, `MissionPlannerView.vue:127` |
| GET | `/api/v2/weather/current` (optional `?lat=&lon=`) | `services/api.ts:349` | `DashboardView.vue:843` |
| GET | `/api/v2/maintenance/imu/calibrate` | `services/api.ts:384` | `DashboardView.vue:694` |
| POST | `/api/v2/maintenance/imu/calibrate` | `services/api.ts:368` | `DashboardView.vue:732` |
| GET | `/api/v2/settings` | `services/api.ts:335` | `stores/preferences.ts:95` |
| GET, PUT | `/api/v2/settings/system` | `SettingsView.vue:635`, `:704` | |
| GET, PUT | `/api/v2/settings/security` | `SettingsView.vue:636`, `:708`; GET also `ControlView.vue:575` | |
| GET, PUT | `/api/v2/settings/remote-access` | `SettingsView.vue:637`, `:712` | |
| GET, PUT | `/api/v2/settings/maps` | `SettingsView.vue:638`, `:716`; GET also `MapsView.vue:498`, `MissionMap.vue:201` | |
| GET, PUT | `/api/v2/settings/gps-policy` | `SettingsView.vue:641`, `:720` | |
| GET | `/api/v2/system/timezone` | `SettingsView.vue:689` | |
| POST | `/api/v2/control/manual-unlock` | `ControlView.vue:657` | |
| GET | `/api/v2/control/manual-unlock/status` | `ControlView.vue:732` | |
| POST | `/api/v2/control/drive` | `services/api.ts:19` | `stores/control.ts:67` from `ControlView.vue:841` |
| POST | `/api/v2/control/blade` | `services/api.ts:22` | `ControlView.vue:941` |
| POST | `/api/v2/control/emergency` | `services/api.ts:25` | `ControlView.vue:925` |
| GET | `/api/v2/hardware/robohat` | `services/api.ts:35` | `stores/control.ts:96` from `ControlView.vue:601` |
| POST | `/api/v2/navigation/start` | `services/api.ts:53` | `PlanningView.vue:547` |
| POST | `/api/v2/navigation/pause` | `services/api.ts:65` | `ControlView.vue:978` |
| POST | `/api/v2/navigation/resume` | `services/api.ts:70` | `ControlView.vue:990` |
| POST | `/api/v2/navigation/return` | `services/api.ts:75` | `ControlView.vue:962` |
| GET | `/api/v2/tractor/state` | `services/api.ts:106` | `stores/system.ts` (platform), `stores/tractor.ts` |
| POST | `/api/v2/tractor/left-lever` | `services/api.ts:109` | `stores/tractor.ts` |
| POST | `/api/v2/tractor/right-lever` | `services/api.ts:112` | `stores/tractor.ts` |
| POST | `/api/v2/tractor/throttle` | `services/api.ts:115` | `stores/tractor.ts` |
| POST | `/api/v2/tractor/blade` | `services/api.ts:118` | `stores/tractor.ts` |
| POST | `/api/v2/tractor/starter` | `services/api.ts:121` | `stores/tractor.ts` |
| POST | `/api/v2/tractor/stop-engine` | `services/api.ts:124` | `stores/tractor.ts` |
| POST | `/api/v2/tractor/emergency-stop` | `services/api.ts:127` | `stores/tractor.ts` |
| POST | `/api/v2/tractor/clear-emergency` | `services/api.ts:130` | `stores/tractor.ts` |
| POST | `/api/v2/tractor/authorize` | `services/api.ts:133` | `stores/tractor.ts` |
| POST | `/api/v2/tractor/revoke` | `services/api.ts:133` | `stores/tractor.ts` |
| GET | `/api/v2/telemetry/stream` | `services/api.ts:276` | `stores/system.ts` from `TelemetryView` |
| GET | `/api/v2/telemetry/export` | `services/api.ts:293` | `stores/system.ts` from `TelemetryView` |
| GET, PUT | `/api/v2/map/configuration?config_id={id}` | `stores/map.ts:310`, `:331`, `:371` | |
| GET | `/api/v2/nav/coverage-plan?config_id=default&spacing_m=0.6` | `BoundaryEditor.vue:1254` | |
| POST | `/api/v2/missions/create` | `stores/mission.ts:74` | |
| POST | `/api/v2/missions/{id}/start` | `stores/mission.ts:88` | |
| POST | `/api/v2/missions/{id}/pause` | `stores/mission.ts:101` | |
| POST | `/api/v2/missions/{id}/resume` | `stores/mission.ts:114` | |
| POST | `/api/v2/missions/{id}/abort` | `stores/mission.ts:127` | |
| GET | `/api/v2/missions/{id}/status` | `stores/mission.ts:141` | |
| GET, POST | `/api/v2/planning/jobs` | `PlanningView.vue:609`, `:737` | |
| POST | `/api/v2/planning/jobs/{id}/start` | `PlanningView.vue:629` | |
| POST | `/api/v2/planning/jobs/{id}/pause` | `PlanningView.vue:643` | |
| POST | `/api/v2/planning/jobs/{id}/resume` | `PlanningView.vue:657` | |
| DELETE | `/api/v2/planning/jobs/{id}` | `PlanningView.vue:673` | |
| GET, POST | `/api/v2/schedules` | `PlanningView.vue:618`, `:586` | |
| PUT, DELETE | `/api/v2/schedules/{id}` | `PlanningView.vue:585`/`:688`, `:718` | |
| GET | `/api/v2/sensors/gps/rtk/diagnostics` | `RtkDiagnosticsPanel.vue:77` | |
| GET | `/api/v2/camera/status` | `useCameraFeed.ts:199` | |
| POST | `/api/v2/camera/start` | `useCameraFeed.ts:264` | |
| GET | `/api/v2/camera/frame` | `useCameraFeed.ts:288` | |
| GET (img) | `/api/v2/camera/stream.mjpeg?...` | `useCameraFeed.ts:109` | |
| GET | `/api/v2/ai/status`, `/ai/metrics`, `/ai/health`, `/ai/datasets` | `AIView.vue:221`, `:228`, `:235`, `:242` | |
| POST | `/api/v2/ai/enable`, `/ai/disable`, `/ai/model`, `/ai/metrics/reset` | `AIView.vue:256`, `:268`, `:280`, `:295` | |
| POST | `/api/v2/ai/datasets/{id}/export` | `AIView.vue:307` | |
| GET | `/api/v2/docs/list`, `/api/v2/docs/{id}` | `DocsHubView.vue:715`, `:548` | |

### 5.2 REST paths defined but never called from the UI

Do not count these as live when diffing against the backend.

| Method | Path | Defined at | Why dead |
|---|---|---|---|
| POST | `/api/v2/control/mode` | `services/api.ts:90` (`setControlMode`) | no caller |
| POST | `/api/v2/control/emergency-stop` | `services/api.ts:330` (`controlApi.emergencyStop`) | no caller |
| POST | `/api/v2/planning/jobs/{id}/{start\|pause\|resume\|cancel}` | `services/api.ts:99` (`planningJobAction`) | no caller; `/cancel` is not used anywhere, `PlanningView` cancels with `DELETE` |
| GET, PUT | `/api/v2/map/configuration?config_id=` | `services/api.ts:41`, `:46` | these two helpers have no caller; the path itself is live through `stores/map.ts` |
| POST | `/api/v2/navigation/stop` | `services/api.ts:60` | only `stores/autonomy.ts`, which no component uses |
| GET | `/api/v2/navigation/status` | `services/api.ts:80` | only `stores/autonomy.ts` |
| POST | `/api/v2/telemetry/ping` | `services/api.ts:302` | `system.pingTelemetry` has no caller |

### 5.3 WebSocket

| Item | Where |
|---|---|
| Endpoint `/api/v2/ws/telemetry` (fallback `/ws/telemetry`) | `services/websocket.ts:341`, `:36-39` |
| Endpoint `/api/v2/ws/control` (fallback `/ws/control`) | `services/websocket.ts:343`; never requested |
| `telemetry.power` | `DashboardView.vue:868` |
| `telemetry.navigation` | `DashboardView.vue:873`, `TractorControlView.vue:298`, `MissionPlannerView.vue:117`, `BoundaryEditor.vue:1104` |
| `telemetry.motors` | `DashboardView.vue:906` |
| `telemetry.system` | `DashboardView.vue:913` |
| `telemetry.weather` | `DashboardView.vue:932`, `PlanningView.vue:842` |
| `telemetry.environmental` | `DashboardView.vue:942` |
| `telemetry.tof` | `DashboardView.vue:959` |
| `telemetry.sensors` | `DashboardView.vue:963` |
| `jobs.progress` | `DashboardView.vue:970`, `PlanningView.vue:833` |
| `telemetry.tractor` | `stores/tractor.ts:159`, `DashboardView.vue:983` |
| `system.safety` | `stores/control.ts:122` |

### 5.4 Other URLs

- Static: `/LawnBerryPi_Pin.png` (`BoundaryEditor.vue:1186`), `/branding/LawnBerryPi_icon2.png` (`LoginView.vue:63`), `/lawnberry-icon.svg` and `/manifest.json` (`index.html`).
- Text only, not calls: `DocsHubView.vue:809` documents `POST /api/v2/control/move` in its built-in API reference; no code calls that path.
- External tile hosts: `tile.openstreetmap.org`, `server.arcgisonline.com`, `tile.opentopomap.org` (`utils/mapProviders.ts`), Google Maps through `@googlemaps/js-api-loader`.

## 6. Platform handling

How the platform is decided: `stores/system.ts fetchPlatform()` calls `GET /api/v2/tractor/state` once at boot and sets `platform` to `'tractor'` when `enabled` is true, `'mower'` when false, `'unknown'` on any error. It is not re-fetched.

Where `platform` is read (complete list from grep):

| Location | Effect |
|---|---|
| `App.vue:29-30` | hides the Control link on tractor and the Tractor link on mower |
| `DashboardView.vue:27` | `EngineCard` on tractor, otherwise `PowerCard` (so `'unknown'` shows the battery card) |
| `MapsView.vue:271` | adds the note "This tractor runs on a gas engine; no charging dock applies." under the pin triggers |

Everything else renders identically on both platforms.

`TractorControlView` gaps, verified in the file:

- Sliders are synced from server state only once, in `onMounted` (`syncFromState()`); there is no watcher. After that they show the last value the operator set, not the actual lever position reported by `telemetry.tractor`.
- Controls are disabled by `locked = busy || emergency_stop_active`. `authorized` is not part of the condition, so the sliders stay enabled while unauthorised and rely on the backend to reject.
- No indication of WebSocket staleness or disconnection in this view.
- Lever commands are sent on slider `change` (release), one REST call per lever; there is no joystick or twin-stick input and no hold-to-run.
- "Stop engine" exists (`/tractor/stop-engine`). There is no separate engine-kill relay control or kill-state readout.
- The blade is a single toggle labelled "Blade (PTO)". No PTO-permission or relay state is shown.

Leftover push-mower UI, and UI for hardware that is no longer in the design:

| UI | Where | Status |
|---|---|---|
| RoboHAT motor-controller health chip, messages such as "Waiting for RoboHAT to hand over USB control. Ensure the RC override is off." and "No RoboHAT telemetry received yet." | `ControlView.vue:373-489`, `stores/control.ts`, `types/control.ts RoboHATStatus`, `GET /api/v2/hardware/robohat` | present; `canMove` requires `serialConnected` from this status |
| Differential-drive joystick, linear/angular readout, Stop Motors, speed % | `ControlView.vue`, `ui/VirtualJoystick.vue`, `POST /api/v2/control/drive` | present; only the nav link is hidden on tractor |
| Blade motor Start/Stop Mowing | `ControlView.vue`, `POST /api/v2/control/blade` | present |
| Return to Base | `ControlView.vue:154`, `POST /api/v2/navigation/return` | present |
| Battery power card (level, voltage, current, power, charging/discharging) | `dashboard/PowerCard.vue`, `DashboardView` | present; shown when platform is mower or unknown |
| Battery % in live status | `control/LiveStatusCard.vue` | present |
| `needs_charge` pin trigger | `MapsView.vue` pin form, `stores/map.ts` | present on both platforms, with only a text note on tractor |
| `telemetry.motors` → "Motor status" log lines and mode | `DashboardView.vue:906` | present |
| ToF range card | `dashboard/ToFCard.vue` | present; whether ToF remains in the tractor design is a question for the hardware register, not answered here |
| "Motor Controllers", "Power Management Board", Pi 4B, "Camera Module v2" in the built-in hardware spec text | `DocsHubView.vue:755-777` | present (fallback doc content) |
| `accelerator: 'coral_usb'` option | `types/settings.ts:81` | type only, no UI |
| Cytron | — | 0 hits |
| IBT-4 | — | 0 hits for `ibt` (blade control is generic) |
| Ultrasonic | — | 0 hits |
| Solar | — | 0 hits |
| Sun / shade markers | — | 0 hits; marker types are only `home` and `custom` |

## 7. What is and is not in the UI

Status is **present**, **partial** or **absent**, with the evidence.

| Capability | Status | Evidence |
|---|---|---|
| Dual-controller status (Pi primary / Alta backup, heartbeat, failover) | absent | no match for `alta`, `failover`, `backup controller`, `primary controller`; the only "heartbeat" is the WebSocket ping timer and `RoboHATStatus.watchdog_heartbeat_ms` (type only) |
| Servo multiplexer source | absent | 0 hits for `mux`, `multiplex`, `control_source` |
| Relay / PTO-permission state | absent | "PTO" appears only as the label "Blade (PTO)" in `TractorControlView`; 0 hits for `relay` in UI code |
| HaLow radio link quality | absent | 0 hits for `halow`, `rssi`, `snr`, `link quality` |
| Engine kill | partial | "Stop engine" button → `POST /tractor/stop-engine`; no kill-relay state, no dedicated kill control |
| INA3221 battery detail | absent as such | 0 hits for `ina3221`, `bus_voltage`, `shunt`. A generic single-battery `PowerCard` exists and is switched off on tractor |
| RTK fix / NTRIP status | present | `RtkDiagnosticsPanel` (`/rtk`, Telemetry, Settings → Diagnostics), RTK row in `GpsCard` and `TractorControlView` |
| Camera status | present | `CameraFeedCard` + `useCameraFeed` in Control and Tractor views |
| AI status | partial | `AIView` shows enable state, model, Hailo availability and temperature, metrics, datasets. No detections, no obstacle overlay, no perception output on the camera feed or map |
| Safety interlocks | partial | `system.safety` drives a lockout banner in `ControlView` only; `TractorControlView` shows a single `interlock_reason` string. No interlock list, history or acknowledge flow. `MowerStatus.safety_status` (tilt, obstacle, blade safety, interlock list) is typed but not rendered |
| E-stop state | partial | buttons and state in `ControlView` and `TractorControlView`; `EngineCard` badge on the tractor dashboard. Nothing in the app shell or on other pages |
| Mission / coverage planning | present | `MissionPlannerView` (waypoints), `PlanningView` (jobs, zones, patterns), coverage preview in `BoundaryEditor`. Patterns and job history are hard-coded |
| Schedule | present | `SchedulesCard` with CRUD on `/api/v2/schedules` |
| Weather | partial | current conditions and a mowing recommendation in Planning; temperature source on the dashboard. No forecast |
| Logs / diagnostics | partial | dashboard "SYSTEM LOG" is browser-generated; Telemetry has streams and a JSON export; RTK diagnostics. No backend log viewer, no service health, no fault history |
| Settings completeness | partial | tabs for System, Security, Remote Access, Maps, GPS Policy, Diagnostics. No settings for tractor actuation or calibration, safety limits, camera, AI, NTRIP credentials, radio link, controllers, schedules defaults or notifications |

Also absent (grep, 0 UI hits): `fuel` and `rpm` as data (the only matches are a code comment in `EngineCard.vue:20` stating the card has no fuel/RPM/battery fields, and the slider label "Throttle (engine RPM)" in `TractorControlView.vue:91`), engine hours / hour meter, `brake`, `seat` / operator presence. Servo feedback and servo calibration have no field in `TractorState` and no UI.

Open question for the planner: `LoginView`, `UserMenu`, `SecurityGateCard` and the Settings → Security tab are still present although the router states that no login is required. `ControlView` still runs the manual-unlock flow; `TractorControlView` has no gate and uses Authorize/Revoke instead. The two control pages therefore follow two different access models.

## 8. Design system state

Reference: the repository root has `DESIGN.md` (23 377 bytes) describing two dialects, a cyan "Terminal" look and a mint "Ready Room" look. The code below is compared with what is actually loaded.

**CSS approach**

- Two global sheets imported in `main.ts`: `assets/main.css` (614 lines; reset, typography, `.btn*`, `.card*`, forms, alerts, a Bootstrap-like utility set) and `assets/theme.css` (94 lines; all 23 custom properties plus five global rules).
- All 40 `.vue` files have a `<style scoped>` block; `BoundaryEditor` and `MissionMap` also carry an unscoped block. Style blocks are large: 822 lines in `DocsHubView`, 403 in `App.vue`, 401 in `MapsView`.
- No preprocessor, no CSS modules, no utility framework, no component library.

**Tokens**

- 23 custom properties, all in `theme.css`. `main.css` defines none and uses literal colours.
- Defined but never consumed: `--accent`, `--muted`, `--card-bg`, `--border-color`.
- 575 hex literals inside style blocks. 20 of the 40 `.vue` files never use `var(--…)`: `App.vue` (44 hex), `DashboardView` (25), `LoginView` (26), `MissionPlannerView`, `MetricWidget` (25), `UserMenu` (14), `ToastHost`, `TopProgress`, `CommandPalette`, `ConfirmDialog`, `VirtualJoystick`, `MissionMap`, and eight of the nine `dashboard/*` cards (`CalibrationCard` has one use). `DocsHubView` has 115 hex literals and 5 `var()` uses.
- Views that do use tokens: `MapsView` (48 uses, 0 hex), `PlanningView`, `SettingsView`, the `planning/*` and `control/*` cards.
- Colour drift against `DESIGN.md`: the document lists status red `#ff0040`, yellow `#ffff00`, green `#00ff00`; `theme.css` defines `--danger: #ff4343`, `--warning: #ffc107`. `DESIGN.md` records both sets as belonging to the two dialects.
- No spacing, radius, typography or elevation tokens.

**Theming**

- `data-theme` on `<html>` toggles `retro` and `pro`, stored in localStorage `lb_theme` (`App.vue`). The only CSS selector keyed on it in the whole of `src/` is `[data-theme="pro"]` in `theme.css`; no component style reacts to the theme directly. The `pro` block restates all 23 properties; 11 differ from the default and 12 are identical.
- Because most components use literals, the toggle only affects token-using views and the five global rules at the end of `theme.css` (`body`, `.card`, `.card-header`/`.card-footer`, `.btn-primary`, `.btn-primary:hover`). The header, footer and dashboard keep the neon look in both themes. This follows from the counts above; the visual result was not checked in a browser **(inference)**.
- `main.css` sets a light body (`#f8f9fa` background, `#2c3e50` text) and has a `prefers-color-scheme: dark` block; `theme.css` then overrides `body` with `var(--bg)`. There is no light theme in practice.
- `index.html` sets `theme-color` to `#3498db`, which matches neither theme.

**Typography**

- Five font stacks in use: system sans (`main.css`), `'Courier New', 'Consolas', monospace` (`App.vue` root), `'Courier New', monospace`, `'Orbitron', 'Courier New', monospace` (10 files), plain `monospace`.
- Orbitron is never loaded: no `@font-face`, no font link in `index.html`. The only `@import` in the project is Leaflet's CSS. Those 10 files fall back to Courier New.

**Responsive behaviour**

- Breakpoints in use: 480, 600, 768, 769, 1024 px, written as literals per file.
- 17 of 40 `.vue` files have no `@media` rule: `TractorControlView`, `AIView`, `TelemetryView`, `MissionPlannerView`, `RtkDiagnosticsView`, `RtkDiagnosticsPanel`, `MissionWaypointList`, `MissionMap`, `TopProgress`, `SecurityGateCard`, `CameraFeedCard`, `VirtualJoystick`, `ConfirmDialog`, `EngineCard`, `CalibrationCard`, `StatusCard`, `EventsCard`. They may still reflow through grid/flex; not checked in a browser.
- Navbar is constrained to `max-width: 1400px` with 11 links in one row and `overflow: hidden` on the link container.
- E2E runs use one viewport only, 1280×720.

**Accessibility basics**

- Present: skip link, `<main id="main-content">`, `lang="en"`, hamburger with `aria-expanded`/`aria-controls`, focus traps in `ConfirmDialog`, `CommandPalette` and the Maps/Planning modals, keyboard-navigable tabs in `SettingsView` (24 ARIA attributes), keyboard handling in `VirtualJoystick`, `prefers-reduced-motion` handled in `main.css` and four components.
- Missing or weak:
  - 26 of 40 `.vue` files have no `aria-*` or `role` attribute in the template, including `TractorControlView`, `ControlView`, `DashboardView` and every dashboard card.
  - `TractorControlView`: four `<label>` elements, none with `for`, next to three range inputs; the sliders have no accessible name and no `aria-valuetext`. The E-stop button has no ARIA label beyond its text.
  - Live safety state (E-stop, lockout, interlock) is not announced: `aria-live` / `role="alert"` / `role="status"` appear only in `LoginView`, `SettingsView`, `ToastHost` and `CommandPalette`, not in `ControlView` or `TractorControlView`.
  - 12 `outline: none`/`outline: 0` rules across the source; whether each has a replacement focus style was not checked one by one.
  - Emoji carry meaning in many buttons (`✏️`, `🗑️`, `✖️`, `🛑`).
  - Header animations (`gridPulse`, `gridShift`, `neonSweep`, `logoGlow`, `textGlow`) live in `App.vue`; the global reduced-motion rule in `main.css` was not verified to cover scoped keyframes.
- Contrast was **not measured**.

**Consistency problems**

- Two visual languages side by side: neon monospace cards with `◢ … ◣` uppercase headings (Dashboard, App shell) and plain `.card` + `.btn` pages (Tractor, AI, Telemetry, Settings, Planning, Maps).
- Three parallel button systems: `.btn-*` in `main.css`, `.retro-btn` (described in `DESIGN.md`; in code it is defined locally in `CalibrationCard.vue` and referenced by one rule in `main.css`), and per-view button styles.
- Status colours are redefined per file instead of shared.
- The same GPS formatting logic is duplicated in `DashboardView` and `TractorControlView` (acknowledged in a code comment).
- Raw `fetch()` in three places bypasses the axios client and its auth and error handling (`BoundaryEditor`, `MissionMap`, `MissionPlannerView`).
- Title says "LawnBerry Pi v2" (`App.vue`, `LoginView`, `index.html`, `package.json` 2.0.0) while project docs call it v3.

**Dead CSS and dead code**

- `main.css`: 64 of its 102 class names are referenced nowhere else in `src/` (grid `col-*`, spacing `m-*`/`p-*`/`mt-*`/`mb-*`, `d-*`, `justify-content-*`, `bg-*`, `text-*`, `btn-lg`, `btn-outline`, `emergency-btn`, …). Found by name search; dynamically built class names would not be detected.
- Unused modules: `stores/autonomy.ts`, `stores/userSettings.ts`, `composables/useOfflineMaps.ts`, `services/auth.ts`, most of `types/settings.ts`, four types in `types/telemetry.ts`, `TelemetryData` in `types/system.ts`, the helper functions in section 5.2.
- `package.json` script `test:ui` points at `tests/ui`, which does not exist.
- Dependencies `chart.js`, `vue-chartjs` and `@vueuse/core` have no import anywhere in `src/` (grep). `vue-draggable-next` is used by `MissionWaypointList`.

**Production serving (`frontend/server.mjs`, 3.2 kB)**

- `systemd/lawnberry-frontend.service` runs `/usr/bin/node /apps/lawnberry-pi/frontend/server.mjs` with `PORT=3000`, `BACKEND_URL=http://127.0.0.1:8081`, `NODE_ENV=production`.
- Express app: `morgan('combined')` logging, `compression()`, then in order
  1. `/branding` static from `../branding` (30-day cache) and `GET /LawnBerryPi_Pin.png`;
  2. `/api/v2/ws/telemetry` proxied with WebSocket upgrade;
  3. `/api/v2` proxied to the backend (path re-prefixed);
  4. `/api` proxied, rewriting `/api/x` to `/api/v2/x`;
  5. `/ws` proxied with WebSocket upgrade to `/api/v2/ws/telemetry`;
  6. `dist/` static (1-day cache);
  7. SPA fallback to `dist/index.html` for anything not starting with `/api` or `/ws`.
- Every proxied `/api` request is also written with `console.log`, on top of morgan.
- `/api/v2/ws/control` has no WebSocket proxy rule (only `/api/v2/ws/telemetry` has `ws: true`). The UI never opens it.
- `config/nginx.conf` (optional TLS front): `/` → `:3000`, `/api/` → `:8081` directly, `/ws` → `:3000`, `/api/v2/ws/` → `:8081`.
- Stale or broken serving details:
  - `frontend/public/` does not exist, so `/manifest.json` and `/lawnberry-icon.svg` from `index.html` are not in `dist/`; in production they fall through to the SPA fallback and return `index.html`. `dist/` contains only `index.html` and `assets/`.
  - `index.html` has `preconnect`/`dns-prefetch` to `127.0.0.1:8001`.
  - `vite.config.ts` dev proxy targets `http://127.0.0.1:8000`; `server.mjs` and the systemd unit use `8081`.
  - `branding/` exists at the repo root with `LawnBerryPi_Pin.png` (1.5 MB), `LawnBerryPi_icon2.png` (1.1 MB), `LawnBerryPi_logo.png` (1.6 MB).

## 9. Test coverage

Commands were run from `frontend/` on Node v24.16.0. `node_modules` was missing, so `npm ci` ran first (exit 0; it printed an install-scripts warning for `esbuild` and `vue-demi` postinstall scripts awaiting approval).

| Command | Result |
|---|---|
| `npm run type-check` (`vue-tsc --build --force`) | exit 0, no errors |
| `npm run test -- --run` (vitest 2) | **23 files passed, 132 tests passed, 0 failed**, 6.45 s |
| `npx playwright test` | **12 passed, 0 failed**, 23.3 s |

Notes on the runs:

- Vitest printed stderr noise while passing: "Failed to resolve component: router-link" in `settings.timezone.spec.ts`, "onUnmounted is called when there is no active component instance" in `dashboardUnits.spec.ts` and `powerCard.spec.ts`, plus intentional error-path logs.
- Playwright: `npx playwright --version` reports 1.48.0. `LB_CHROME_PATH` was empty in the environment; I set it for the run to the installed `~/.cache/ms-playwright/chromium_headless_shell-1217/chrome-linux/headless_shell`. The pass/fail figures come from the summary line of the filtered runner output (`PASS (12) FAIL (0)`), not from a per-test listing. The suite runs against `vite preview` of the build with a mocked backend (`tests/e2e/utils/mock-backend.ts`, 597 lines), chromium only, 1280×720.

Vitest specs (`tests/unit`, `tests/integration`; jsdom):

| Spec | Tests | Covers (from the `describe`/`it` titles) |
|---|---|---|
| `mapProviders.spec.ts` | 23 | secure-context check, Google-provider conditions, OSM tile layer |
| `mapStore.spec.ts` | 18 | defaults, load, save with remediation link, error paths |
| `controlStore.spec.ts` | 17 | defaults, `submitCommand`, lockout, errors, `fetchRoboHATStatus` |
| `systemStore.spec.ts` | 10 | initial state, `initialize`, `updateSystemStatus`, `fetchPlatform` |
| `tractorStore.spec.ts` | 7 | REST load, merge of ok responses, no mutation on rejected, out-of-order tick drop, E-stop suppress window |
| `ControlView.unlock.spec.ts` | 7 | manual-unlock fail-closed cases (404, 501, auth failure, Cloudflare) |
| `userSettingsStore.spec.ts` | 7 | a store with no UI consumer |
| `TractorControlView.spec.ts` | 5 | fetch-once and slider sync, authorize/revoke toggle, E-stop reflects immediately, toast on rejected command, GPS from `telemetry.navigation` |
| `planningCards.spec.ts` | 5 | the four Planning tabs render through their cards; starting a job posts to the start endpoint |
| `App.nav.spec.ts` | 4 | fail-open platform gating of the Control and Tractor links |
| `autonomyStore.spec.ts` | 4 | a store with no UI consumer |
| `ControlView.movement.spec.ts` | 3 | drive commands while held, stop button zero vector, MJPEG retry after snapshot fallback |
| `apiClient.spec.ts` | 3 | relative base URL, bearer header with and without token |
| `useOfflineMaps.spec.ts` | 3 | a composable with no UI consumer |
| `integration/auth_routes.spec.ts` | 3 | "auth route guards" (redirect to login, etc.). The spec builds **its own** router and `beforeEach` guard inside the test file; the production router has no such guard, so this does not test shipped behaviour |
| `authStore.spec.ts` | 2 | token refresh scheduling |
| `MissionPlannerView.spec.ts` | 2 | renders, creates a mission |
| `settings.timezone.spec.ts` | 2 | timezone default and detection fallback |
| `dashboardUnits.spec.ts` | 2 | metric/imperial display |
| `markdown.spec.ts` | 2 | render and sanitise |
| `weatherApi.spec.ts`, `powerCard.spec.ts`, `sample.spec.ts` | 1 each | weather fetch; battery card normalisation; scaffold |

Playwright specs (`tests/e2e`):

| Spec | Tests | Covers |
|---|---|---|
| `dashboard.spec.ts` | 3 | WS-driven updates, degraded GPS accuracy, hardware sensor snapshots |
| `manual-control.spec.ts` | 3 | auto-unlock and E-stop, fail-closed unlock, lockout on blocked drive |
| `mission-planner-map.spec.ts` | 3 (2 provider scenarios, OSM and Google, plus 1) | tile rendering, navigation from dashboard |
| `auth.spec.ts` | 1 | login reaches dashboard |
| `maps.spec.ts` | 1 | synthetic zone persists |
| `settings.spec.ts` | 1 | system settings persist |

No reference anywhere under `tests/` (grep of the names): `EngineCard`, `AIView`, `TelemetryView`, `RtkDiagnostics*`, `DocsHub*`, `BoundaryEditor`, `useCameraFeed`, `axe` (no automated accessibility check). The string `/tractor` and the topic `telemetry.tractor` appear only in unit specs and `vitest.setup.ts`, not in `tests/e2e`, so the tractor page has no E2E coverage. `services/websocket` is referenced only where specs mock it; no spec exercises the real reconnect/heartbeat code **(inference from those references being mocks; the five files were not read line by line)**. `SchedulesCard` is rendered by `planningCards.spec.ts`; schedule create/edit/delete is not in any test title. All E2E runs use one viewport, 1280×720.

## 10. Build health

`npm run build` (`vue-tsc --build --force && vite build`): **exit 0**, 306 modules, built in 4.42 s, `dist/` is 2.8 MB. Vite printed **no** chunk-size warning (largest JS chunk is below the 500 kB default limit).

Largest outputs:

| File | Size | gzip |
|---|---|---|
| `assets/logo-*.png` | 1 726.57 kB | not compressed |
| `mapProviders-*.js` | 180.14 kB | 52.60 kB |
| `leaflet-src.esm-*.js` | 149.41 kB | 43.23 kB |
| `DocsHubView-*.js` | 133.44 kB | 61.52 kB |
| `vendor-*.js` (vue, vue-router, pinia) | 94.55 kB | 37.23 kB |
| `MissionPlannerView-*.js` | 54.77 kB | 19.48 kB |
| `index-*.js` (entry) | 49.85 kB | 16.76 kB |
| `MapsView-*.css` | 27.61 kB | 8.84 kB |
| `index-*.css` | 23.01 kB | 5.57 kB |
| `DashboardView-*.css` | 22.78 kB | 3.77 kB |

Observations:

- The 1.7 MB `logo.png` is 61 % of the build and is displayed at 40 px height in the header on every page.
- `DocsHubView` ships 133 kB of JS, most of it embedded documentation text.
- Production source maps are off (`sourcemap: mode !== 'production'`).
- `git status` after all runs shows no new changes from this audit; `dist/` and `node_modules/` are git-ignored. The one modified file (`verification_artifacts/.../telemetry_integration_evidence.json`) was already modified before the audit started.

## 11. Biggest gaps against a dual-controller zero-turn mower (summary)

1. Nothing about the two controllers: no primary/backup indicator, heartbeat age, failover state or multiplexer source anywhere in types, stores or views.
2. No radio-link (HaLow) quality, and the footer connection indicator does not track reconnects, so the operator cannot tell a stale screen from a live one except on `ControlView`.
3. Tractor control is a form with sliders that do not follow actual state, are not gated on authorisation in the UI, and have no deadman, hold-to-run or continuous-drive input.
4. No relay, PTO-permission or kill-relay state; interlocks are one string.
5. E-stop is not global; it lives on two pages, one of which is hidden on the tractor.
6. The dashboard on a tractor shows only engine state and "moving" for the machine itself; no throttle, lever positions, blade state, authorisation, fuel or electrical readings.
7. Platform awareness is three `v-if`s; the push-mower control page, RoboHAT status, battery card and charge trigger all remain.
8. Planning shows hard-coded patterns and job history; settings do not cover the tractor, safety limits, controllers or radio.
9. Types are hand copies with no generation or contract check on the frontend side.
10. Design tokens exist but most of the UI ignores them, so a theme or brand change cannot be made centrally.
