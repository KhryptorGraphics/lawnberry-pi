<!-- Updated: 2026-12-24 | First generated: 2026-10-06 | Token estimate: ~700 -->
# Frontend (Vue 3 + TS, Pinia, vue-router, Vite; `frontend/`)

Checked against a mocked backend only (vitest, Playwright). Not run against a live backend, the
mower, a real touch device or Safari. What each route shows is in `docs/operator-dashboard.md`.

## Page tree (src/router/index.ts; nav list in src/router/nav.ts)
```
/                 DashboardView (1362 L)
/tractor          TractorControlView (887 L; the only manual-control page)
/control          redirect to /tractor
/controllers      ControllersView (Pi 5, Libre Alta, heartbeat, relays, HaLow, INA3221 channels)
/maps             MapsView (1185 L; Leaflet, free aerial and map sources, zones, pins)
/teach            TeachView (record a boundary, exclusion zone or path by driving)
/mission-planner  MissionPlannerView
/planning         PlanningView (jobs, zones, schedules as reminders, history, patterns, weather)
/telemetry        TelemetryView
/rtk              RtkDiagnosticsView
/ai               AIView
/diagnostics      DiagnosticsView (read only)
/ops              OpsView (deployed models, datasets, stereo calibration, backup)
/settings         SettingsView
/docs             DocsHubView
/login            LoginView (no route requires it)
```

## Shell (src/App.vue)
Header with the nav and the Sunlight theme toggle; the routed page; a bottom dock that is on every
route and above every dialog, holding `components/shell/StatusBar.vue` (link, data source, E-stop,
controllers, telemetry age) and `components/shell/EStopControl.vue` (persistent E-stop, clear with
confirmation). Also `shell/DueBanner`, `ToastHost`, `ui/ConfirmDialog`, `CommandPalette`, `TopProgress`, `UserMenu`.

## Components (src/components)
- shell/ (EStopControl, StatusBar, DueBanner)
- tractor/ (LeverSlider, AttestationControl, InterlockList, StopUnconfirmedBanner)
- controllers/ (ControllerCard, ControllerLinkPanel, NotConfiguredPanel, ServoMuxPanel, HalowLinkPanel, PowerChannelsPanel, PanelCard, StatusBadge)
- dashboard/ (StatusCard, EngineCard, PowerCard, SpeedCard, GpsCard, EnvironmentalCard, ToFCard, CalibrationCard, EventsCard)
- ai/ (DetectorsCard, CutlineCard, ThorLinkCard), control/ (CameraFeedCard, StereoCameraCard), controls/ (CameraPictureCard), diagnostics/ (LogViewer), teach/ (TeachMap, TeachRecordingList), settings/ (GpsPolicyPanel, StoredSecrets, AppliesNote)
- map/ (BoundaryEditor, 1669 L; CoveragePreviewPanel, ImageryPanel, LocalAerialTiles), mission/ (MissionMap, ReturnHomeCard), planning/ (JobsCard, SchedulesCard, ScheduleForm, DueCard, HistoryCard, ZonesCard, PatternsCard, WeatherCard), ui/ (ConfirmDialog, NotAvailable, PositionTrust)
- top level: TiltWarning, RtkDiagnosticsPanel, RtkBaseCard, ImuSourceCard, MissionWaypointList, MetricWidget, CommandPalette, ToastHost, TopProgress, UserMenu

## State and transport
```
services/api.ts (axios) ──REST──► /api/v2/*
services/websocket.ts ──one shared WebSocket──► /api/v2/ws/telemetry
        (reference-counted topic subscriptions, reconnect backoff)
        ▼
stores/: tractor, controllers, power, mission, map, teach, schedules, system, auth, preferences, toast, confirm
composables/: useBladeHold, useCommandSender (lever/throttle queue), useSafetyChain (tilt),
              useCameraFeed (MJPEG /api/v2/camera/stream.mjpeg), useStereoFeed, useCoveragePreview,
              useDiagnosticsFaults, useLocalImagery, useFocusTrap, useMediaQuery
utils/: controllerView, tractorInterlocks, statusBarLayout, freshness, tilt, missionText, apiError,
        mapProviders, markdown, secrets
types/: controllers, control, telemetry, system, rtk, auth, camera, ops, teach
assets/: theme.css (design tokens; `[data-theme='pro']` is Sunlight), main.css, terminal.css
```

## Serving
`server.mjs` (Express + http-proxy-middleware + compression) serves `dist/` and proxies `/api` and the WS to the backend on :8081. In dev, the Vite dev server does the same.

## Tests
vitest unit tests (`frontend/tests/unit`) and Playwright e2e (`frontend/tests/e2e`, `npm run test:e2e`; on aarch64 use LB_CHROME_PATH). The e2e tests run against `tests/e2e/utils/mock-backend.ts`.
