<!-- Updated: 2026-11-22 for feat/project-alignment | First generated: 2026-10-06 | Token estimate: ~650 -->
# Frontend (Vue 3 + TS, Pinia, vue-router, Vite; `frontend/`)

Checked against a mocked backend only (vitest, Playwright). Not run against a live backend, the
mower, a real touch device or Safari. What each route shows is in `docs/operator-dashboard.md`.

## Page tree (src/router/index.ts; nav list in src/router/nav.ts)
```
/                 DashboardView (1355 L)
/tractor          TractorControlView (816 L; the only manual-control page)
/control          redirect to /tractor
/controllers      ControllersView (Pi 5, Libre Alta, heartbeat, relays, HaLow, INA3221 channels)
/maps             MapsView (1172 L; Leaflet/Google, zones, pins)
/mission-planner  MissionPlannerView
/planning         PlanningView (jobs, zones; schedules and patterns say "Not available")
/telemetry        TelemetryView
/rtk              RtkDiagnosticsView
/ai               AIView
/settings         SettingsView
/docs             DocsHubView
/login            LoginView (no route requires it)
```

## Shell (src/App.vue)
Header with the nav and the Sunlight theme toggle; the routed page; a bottom dock that is on every
route and above every dialog, holding `components/shell/StatusBar.vue` (link, data source, E-stop,
controllers, telemetry age) and `components/shell/EStopControl.vue` (persistent E-stop, clear with
confirmation). Also `ToastHost`, `ui/ConfirmDialog`, `CommandPalette`, `TopProgress`, `UserMenu`.

## Components (src/components)
- shell/ (EStopControl, StatusBar)
- tractor/ (LeverSlider, StarterHold, InterlockList)
- controllers/ (ControllerCard, ControllerLinkPanel, NotConfiguredPanel, ServoMuxPanel, HalowLinkPanel, PowerChannelsPanel, PanelCard, StatusBadge)
- dashboard/ (StatusCard, EngineCard, PowerCard, SpeedCard, GpsCard, EnvironmentalCard, ToFCard, CalibrationCard, EventsCard)
- control/ (CameraFeedCard), map/ (BoundaryEditor, 1738 L), mission/ (MissionMap), planning/ (JobsCard, SchedulesCard, ZonesCard, PatternsCard), ui/ (ConfirmDialog)
- top level: TiltWarning, RtkDiagnosticsPanel, MissionWaypointList, MetricWidget, CommandPalette, ToastHost, TopProgress, UserMenu

## State and transport
```
services/api.ts (axios) ──REST──► /api/v2/*
services/websocket.ts ──one shared WebSocket per channel──► /api/v2/ws/{telemetry,control}
        (reference-counted topic subscriptions, reconnect backoff)
        ▼
stores/: tractor, controllers, power, mission, map, system, auth, preferences, toast, confirm
composables/: useHoldToCrank (starter), useCommandSender (lever/throttle queue), useSafetyChain (tilt),
              useCameraFeed (MJPEG /api/v2/camera/stream.mjpeg), useFocusTrap, useMediaQuery
utils/: controllerView, tractorInterlocks, statusBarLayout, freshness, tilt, missionText, apiError,
        mapProviders, markdown
types/: controllers, control, telemetry, system, rtk, auth
assets/: theme.css (design tokens; `[data-theme='pro']` is Sunlight), main.css, terminal.css
```

## Serving
`server.mjs` (Express + http-proxy-middleware + compression) serves `dist/` and proxies `/api` and the WS to the backend on :8081. In dev, the Vite dev server does the same.

## Tests
vitest unit tests (`frontend/tests/unit`) and Playwright e2e (`frontend/tests/e2e`, `npm run test:e2e`; on aarch64 use LB_CHROME_PATH). The e2e tests run against `tests/e2e/utils/mock-backend.ts`.
