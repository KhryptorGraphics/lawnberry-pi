# Operator Dashboard (Frontend) — View Reference

The Vue 3 operator dashboard (`frontend/`) talks to the backend over `/api/v2`
REST + WebSocket. There is **no login gate**: the dashboard runs as a single-operator, LAN-only
deployment with `OPERATOR_AUTH_REQUIRED=0` (see `PRODUCT.md`). Whether authentication stays off is
an open owner decision (register D-15).

This document describes the dashboard as the code on `main` has it. **None of it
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
| `/teach` | `TeachView` | Teach-and-repeat: drive the mower by hand while the backend records RTK positions, review the shape, save it as the boundary, an exclusion zone or a path job. See "Teach". |
| `/planning` | `PlanningView` | Jobs, zones, schedules (reminders), finished-run history, the planner's patterns and a weather card. See "Planning". |
| `/mission-planner` | `MissionPlannerView` | Draw waypoints, save them as a mission, start, pause, resume, abort. See "Missions". |
| `/ai` | `AIView` | Enable/disable AI, deployed model (picked from the Ops inventory or typed), inference metrics (`/api/v2/ai/*`); the detectors card (`/api/v2/ai/detectors` and the `telemetry.detections` topic): the Hailo detector (USB stereo camera's left eye, YOLO26s), the Alta NPU detector (Pi Camera v2 stream, with the model and class list the Alta reports) and the Thor stereo layer, each online, offline, never reported or stale with its age, count, model and the backend's reason (the Hailo goes stale or down, and says why, when the left lens sees nothing: covered, too dark or too bright); the Alta's cut-line card (`/api/v2/ai/cutline`, advisory); zero detections is shown as neither healthy nor broken (for the Alta the backend does not say whether the frame was dark); the Thor card: link state, plan age, safe hold and its reason in words, geofence against the saved map, whether detections go up, and the training-upload queue (`/api/v2/thor/{link,uploads}`, read only). |
| `/telemetry` | `TelemetryView` | RTK/GPS diagnostics, IMU calibration, hardware streams; carries the tilt banner. The IMU source card (`GET /api/v2/sensors/imu/status`) says real, simulated or no reading and, from the driver's own answer, where the IMU is read: the Sense HAT on the Alta over Ethernet, with its last frame's age, the sender's counters and the reason when nothing arrives. A backend that does not report the source reads "Not reported", with no age. |
| `/rtk` | `RtkDiagnosticsView` | NTRIP and GPS fix diagnostics (`RtkDiagnosticsPanel`) and the own RTK base's state (`/api/v2/rtk/base`). |
| `/ops` | `OpsView` | The deployed models (`GET /api/v2/ops/inventory`) with a HEF deploy, capture and recording start/stop with the recorded sessions, the stereo calibration check, and backups; "Back up now" works only with `OPS_ALLOW_PRIVILEGED=1`. |
| `/settings` | `SettingsView` | Camera picture controls, units, security level, remote-access choice, map style and the GPS policy: the mission fix gate's accuracy limit and its hold before a pause, used only once it is saved and on (otherwise `config/limits.yaml` applies), which the tab says in its badge. Each field says whether it applies immediately or is stored only, taken from `GET /api/v2/settings/schema`. Fields no backend code reads were removed. |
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
    A latch on the disabled platform (a tilt sets one there) is cleared with
    `POST /api/v2/control/emergency_clear` and `{"confirmation": true}`, not from this button.
  - After a clear the mower stays unauthorised and a paused mission stays paused.
- **Status bar** (`components/shell/StatusBar.vue`), five standing items and two that appear only when needed:
  - **Link**: Live / Connecting / Down (the WebSocket).
  - **Data**: Simulated / Real hardware / Unknown. This is the simulated-data marker: a filled,
    hatched block for simulated, a plain outline for real, dashed for unknown.
  - **E-stop**: Latched / Clear / Unknown.
  - **Controllers**: the controller-link summary; links to `/controllers`.
  - **Telemetry**: age of the last message on the client's clock. Older than 2 s, or with the link
    down, it reads "Stale" with the age and the page content dims.
  - **Mow: Due N** appears only while a mowing reminder is due and links to `/planning`.
    **Diagnostics: N faults** appears only while `GET /api/v2/diagnostics/summary` (read every
    30 s) lists a faulted service, and links to `/diagnostics`. Neither exists when there is
    nothing to say, and neither ever folds.
  - The E-stop item reads **Unconfirmed** while a stop has not landed on every output (the
    tractor state's `stop_unconfirmed`, or its `stop_confirmed` interlock unmet).
  - At 480 px and narrower, items that are nominal fold behind a "Status +N" button. The E-stop and
    Data items never fold, and nothing that is not ok folds.
- **The E-stop is one fixed box.** The dock is `position: fixed`, and the button has a fixed size
  (132 x 56 px; 124 x 56 px at 480 px and narrower) pinned to the dock's bottom-right corner.
  Before this the dock was `position: sticky` and the button was sized by its label, so the
  button moved by a fraction of a pixel with the page length and by a full pixel when the feed
  went stale, and changed width when the display font loaded. `tests/e2e/estop-hammer.spec.ts`
  presses it 60 times on `/maps`, `/mission-planner` and `/planning` at 360x740 (also with the
  page slowed four times) while the page is disturbed, and fails if any press misses, anything
  covers it on any frame, or its box changes.
- **Sunlight theme**. The header's "Sunlight" toggle switches `data-theme` between `retro` and
  `pro`. Both are token sets in `assets/theme.css`; the choice is kept in `localStorage`.
- **One socket**. `services/websocket.ts` keeps one shared connection per channel with
  reference-counted topic subscriptions and reconnect backoff.

## Tractor page (`/tractor`)

Components: `components/tractor/{LeverSlider,AttestationControl,InterlockList,StopUnconfirmedBanner}.vue`,
`composables/{useCommandSender,useBladeHold}.ts`, `stores/tractor.ts`.

- **Banners first**: tilt protection not active; tractor disabled in config; stop not confirmed;
  E-stop latched; the mower switched the blade off; telemetry stale; state unknown.
- **Machine card**: left lever, right lever, throttle, blade, engine, motion, authorisation, E-stop,
  platform flag, link age, the last refusal, and the Authorise / Revoke button. When the engine is
  shown as running the card says it is assumed, not measured. There is no starter (R4): the engine
  is started at the mower with the key.
- **Interlock list**. The rows are the backend's own list from `/tractor/state` (`interlocks`),
  the same list the service uses to refuse commands. Each row is met, not met or inactive; an
  inactive row stops nothing. The blade button lists the unmet rows that block it.
- **Lever pacing**. Lever and throttle writes go through one serial queue. Only the latest value
  per channel is kept and one goes out at most every 0.15 s. Neutral jumps the queue and goes out
  at once. "Spring to neutral on release" is on by default. Letting go means lifting the finger
  or mouse button, or the arrow, Page, Home or End key that moved the slider; leaving the slider
  counts too. Escape sends the focused lever to neutral. A refusal is shown beside the control
  that was refused.
- **Blade confirm**. Engaging asks for confirmation that people, pets and obstacles are clear.
  Disengaging never asks. A blade engaged here stays on only while this page is open, visible and
  connected: about 2 s after its last sign of life the mower drops the blade, and the page says why.
  It stays off until someone engages it again.
- **Attest area clear** (owner ruling R17, under the blade button). The backend's operator
  attestation gate: blade-on and every autonomous start (a mission start or resume, the AI loop, a
  Thor plan run) are refused until the operator attests. The button fetches the sentence from
  `GET /api/v2/tractor/attest` (the page holds no copy of the wording), shows it with the clear
  distance N, asks the operator to type N and posts both to `POST /api/v2/tractor/attest`; a
  refusal is shown in the backend's words. The card says whether an attestation is in force, how
  many seconds it has left (60 s unused) or which run holds it; an E-stop or a revoke voids it. The
  `attested` row in the interlock list and the blade's unmet list say why it is missing. Open: the
  owner has not given N (`config/limits.yaml` `attestation_clear_distance_m: null`), so the button
  answers "attestation distance not set" and the blade stays refused. Attest on this page, then
  start a mission within 60 s. See `tractor-acceptance-criteria.md`, section 6.
- **Locks on the page**. Levers, throttle and blade-on are disabled when there is no state, the
  platform is disabled, telemetry is stale, the E-stop is latched, or the mower is not authorised.
  The backend enforces the last of these too: without authorisation it refuses a lever command
  off neutral, a throttle command above idle and blade-on. See `tractor-platform.md`
  "Open decisions", item 15.
- **Mark engine off** drops the engine-kill relay and the blade, brings the levers to neutral and
  the throttle to idle, and sets the software engine mark to off. Nothing energises that relay yet
  (`tractor-platform.md`, open decision 11), so it does not stop the engine.

### Camera cards on the Tractor page

Two cameras, two cards, each saying which detector reads it:

| Card | Camera | Read by | Source |
|---|---|---|---|
| Pi Camera v2 feed (`CameraFeedCard`, `composables/useCameraFeed.ts`) | Pi Camera v2 (CSI) | the Alta's NPU detector (`alta-npu-detections.md`) | `GET /api/v2/camera/stream.mjpeg`, snapshots from `/frame` when the stream fails |
| Stereo camera (`StereoCameraCard`, `composables/useStereoFeed.ts`) | USB stereo camera (ELP, 2560x960 side by side, 1280x960 per eye) | the Hailo detector (its left eye); nothing reads the depth map, it is a view for the operator | `GET /api/v2/camera/stereo/*` |

The camera service (`lawnberry-camera.service`) alone opens both cameras; the backend relays them
over its Unix socket.

**Stereo camera card.** A **Depth** / Left / Right / Both choice (native radio buttons: arrow keys
move between them), the live picture, and a facts block. The card opens on **Depth**, a colour map
of how far apart the two eyes see each spot (red close, blue far, black no match), with a key and a
note under it that it is relative, not metres: the eyes are not calibrated or rectified
(`docs/stereo-depth.md`). Left, Right and Both are the raw eyes.

- **State** is the camera service's own: `Active`, `Failed: <its error>`, `Disabled: <why>`,
  `Camera service not running`, or `Active, but no fresh frame`. **Frame age**, **Resolution**
  (`2560×960 (1280×960 per eye)`) and, for the raw eyes, the **Brightness** (0-255) of the picture
  on screen follow; for Depth the fact is **Depth matched**, the share of the map that found a
  match.
- **Depth is computed only for a viewer**: the card asks for the depth stream (5 maps/s at most;
  the camera service caps it however many pages ask) only while the camera delivers, the service
  says the depth view is available, and the tab is visible. A hidden tab closes the stream and the
  matching stops; showing the tab asks again.
- **Depth view unavailable** (badge `NO DEPTH`): the camera service cannot make it (it lacks OpenCV,
  or predates the depth view). The card says why and offers **Show the two eyes**.
- **The stream is asked for only while the camera delivers**: the service says `active` and its
  newest frame is at most 2 s old (the service refuses older ones). Status is read every 2 s. When
  frames stop, the picture is removed, not left frozen, and the card says how old the newest frame
  is; when they return, a new stream is opened.
- **Honest states, each with its reason in the card**: reading the status; camera failed (the
  service's error, e.g. "no frame from the stereo camera in 15 reads"); disabled in
  `config/hardware.yaml`; camera service not running; backend not answering; no fresh frame;
  stream refused (it asks again after 3 s). "Check again" re-reads the status.
- **Brightness** is measured in the browser once a second: each eye of the displayed picture is
  drawn down to 32x24 on a canvas and its mean luma (Rec. 709) is shown, `left 2.6 · right 3.1`
  for both eyes. When every eye shown is under 8 of 255 the card says **Dark scene**: the camera
  is delivering and the room is dark, which is not a fault (the Pi's room at night read 2.6). The
  depth map is never called dark: its own brightness says nothing about the room (a dark room shows
  as black, "no match", with a low `Depth matched`).
- Works at 390 px and 1280 px, in both themes (design tokens only), and by keyboard.

Routes (`backend/src/api/routers/camera.py`; no authentication, like the Pi Camera's `/frame` and
`/stream.mjpeg`):

| Route | Answer |
|---|---|
| `GET /api/v2/camera/stereo/status` | The camera service's `stereo_status` as `{"status": "success", "data": {state, error, device_path, frame_count, width, height, eye_width, last_frame_age_s, controls, depth}}`; `controls` is what was written to the camera's picture controls when it was opened (`{applied, failed}`, or null) and `depth` is `{available, error, max_fps, width, height, num_disparities, rectified, valid_fraction}`; `{"status": "unavailable", "available": false, "detail": ...}` when its socket is absent (a state, as with `/status`). |
| `GET /api/v2/camera/stereo/frame?eye=left\|right\|depth&quality=` | `image/jpeg` of the newest frame of one eye, relayed as the service encoded it, or (`depth`) of the colourised disparity map of the newest pair. `quality` 10-95 (default 85); `eye` default `left`. Headers `X-Frame-Age-S`, `X-Frame-Id`, `Cache-Control: no-store`; for `depth` also `X-Depth-Valid-Fraction`. 400 for another `eye` or a `quality` outside 10-95; 503 `{"status": "error", "reason": ...}` when there is no fresh frame (none yet, older than 2 s, camera failed or disabled), the depth map cannot be made (no OpenCV) or the service is not running (`"unavailable": true`). |
| `GET /api/v2/camera/stereo/stream.mjpeg?eye=left\|right\|both\|depth&fps=&quality=` | `multipart/x-mixed-replace`, one JPEG per part, the newest pair, never one already sent. `fps` default 10, clamped to 1-15 (`depth`: default 5, clamped to 1-5). `quality` 10-95 (default 70). `both` is the left eye beside the right in ONE JPEG per part, each eye decoded at half size (1280x480 from 1280x960 eyes). `depth` is the disparity map (480x360), matched by the camera service only while a stream asks for it. Same 400 and 503 as `/frame`, decided before the stream starts, so an `<img>` fails visibly; 503 also when 4 streams are already served. When the camera stops delivering while the stream runs, it asks again after 0.5 s, doubling to 2 s (it neither spins nor drops the connection), and ends after 30 s without a frame. It stops when the client goes. |

Rate limits (`middleware/rate_limiting.py`): status and frame 12/s burst 36 per client, like the
other camera polls; the stream 2/s burst 10 (unlike the Pi Camera's, it is not exempt: it re-encodes
frames on the Pi that runs the mower), and at most 4 run at once.

## Not-available states: one block

`components/ui/NotAvailable.vue` is the one treatment for everything the system cannot read,
cannot do or is only simulating: a tag in words (Not available, Not wired, Not configured, Not
fitted, Simulated), what is missing, the reason, and "What to do". The reason is the backend's
own sentence wherever it sends one (a relay with no GPIO pin assigned, "I2C bus 3 is not enabled
on this computer", the weather reason, a HaLow detail, a coverage pattern's reason), shown as
sent. It is used on `/controllers` (link not configured, bench-test transport, relays, steering
source, HaLow, power channels), the Dashboard (battery, engine-run sensor, engine-kill output),
`/tractor` (engine-run sensor, engine-kill output), `/planning` (weather, patterns), `/maps` and
`/mission-planner` (coverage patterns), `/settings` (simulated GPS reading) and `/teach`.

`components/ui/PositionTrust.vue` (on `/tractor` and `/mission-planner`) reads the position
block's `fix_state`, `age_s`, `stale`, `heading`, `heading_source`, `heading_uncertainty_deg` and
`heading_reason`. A stale or unavailable fix is drawn as no position with its age; a heading shows
its source and uncertainty; no heading shows the estimator's reason, which says what to do
("Drive the mower forward a few metres in a straight line by hand").

## Controllers page (`/controllers`)

Reads `GET /api/v2/controllers` and the `telemetry.controllers` topic (5 Hz, R1), and
`GET /api/v2/power/channels`. Components: `components/controllers/*`, `stores/controllers.ts`,
`stores/power.ts`, `utils/controllerView.ts`.

- One card per controller, the heartbeat age, and the failover state. The label says what a lost peer
  does: "stops the mower" (owner ruling R36), or "stops nothing now" with the reason, for example
  while the platform is not enabled.
- Banners when the status cannot be read, has stopped updating, or is simulated.
- **Re-arm** asks for confirmation and shows the backend's 409 reason when refused. It clears the
  fault shown by this backend and moves nothing. When a lost peer stops the mower, the mower can be
  authorised again only after it.
- Panels for the steering source (servo multiplexer), the relays per controller, HaLow per
  controller and the INA3221 channels with the reading's age.

## Missions (`/mission-planner`, and jobs on `/planning`)

Missions live in the backend's memory; a backend restart clears them.

- **Start** is disabled in the dashboard while the E-stop is latched, or while the tractor is
  enabled and the engine is not marked running. The backend applies the same refusals and also
  refuses when the mower's position or heading is unknown, no boundary is saved, a leg leaves the
  saved boundary or crosses an exclusion zone, or another mission or the AI drive loop is active
  (only one thing drives at a time). Refusals are HTTP 409 with a reason.
- **Without distance sensors nothing drives by itself.** A start or resume of a mission, job,
  taught path, coverage run, Return to Home or the AI loop is refused while a required distance
  sensor does not read, and the message names the sensor. The pair is not fitted yet, so every such
  start is refused today (`tof-commissioning.md`). An obstacle in front refuses nothing.
- **Held by the obstacle stop.** While the obstacle stop holds a run, its state stays Running and
  the page says "Standing still, not finished." with the reason and since when (on this page,
  Planning, the dashboard's status card, the Return to Home card and the AI page). The mower drives
  on by itself once the cause is gone.
- **Pause, abort, completion, a revoke and a failed mission all end the same way**: levers
  neutral, blade off, throttle idle. A mission that loses its position or heading pauses itself.
- **An E-stop pauses a running mission.** The backend parks it as paused, cancels its task and
  saves the waypoint. Clearing the E-stop does not restart it.
- **Resume is explicit and confirmed.** It is refused while the E-stop is latched. The backend
  continues at the saved waypoint with the blade off until the mower is back on it, and first
  checks the straight line from the mower's position to that waypoint against the saved zones.
- A paused or failed mission shows the backend's reason when it sends one.
- **Return to Home** (`components/mission/ReturnHomeCard.vue`, `POST /navigation/return`) asks
  first, then drives to the Home saved on the Maps page with the blade off. The card shows the
  leg, that Home is reached, or why it stopped, and has its own Stop. A refusal is shown in the
  backend's words. Nothing else starts a return: a finished mission, a low battery or rain leave
  the mower where it is.
- A mission does not crank the engine.

## Teach (`/teach`)

The operator drives the mower by hand; the page starts and stops the recorder, not the mower.
`views/TeachView.vue`, `components/teach/TeachMap.vue`, `stores/teach.ts`; routes
`/api/v2/teach/*` (see `plan/2026-11-22-alignment/08-teach-and-repeat.md`).

1. **Start.** Choose boundary, exclusion or path and give it a name. The fix quality is shown
   before starting (RTK state, accuracy against the limit, age). The accuracy limit is a field
   (0.01 to 1 m, default 0.05); the simulator reports about 0.6 m, so in SIM nothing is recorded
   at the default. "Also record RTK float points"
   is off by default and carries a warning.
2. **Record.** The map shows the trace over the aerial imagery, with the saved boundary and
   exclusions for reference. Points, distance and the count of positions not recorded are shown,
   with the reasons in words (no position, stale position, no RTK fix, RTK float, accuracy worse
   than the limit, accuracy not reported). The moment points stop being recorded an alert says
   so. Pause and Resume keep one track. If the backend restarts, the recording comes back
   paused with its points and says so.
3. **Review.** Stop asks first. A slider sets the simplification (0 to 1 m) and the map redraws
   the shape; the page shows points kept, area and perimeter (or length), the gap to the start
   and the closing line. Problems are listed, blocking ones first, with "Show on the map" where
   the backend names a place: too few points, a gap too large to close, a line that crosses
   itself, an area too small, outside the boundary, inside an exclusion, overlapping a zone already
   on the map, no boundary yet. Save
   is locked while a blocking problem exists.
4. **Save or Discard**, each after a confirmation. A boundary or exclusion is added to the map
   as a new zone (an existing boundary is never replaced; one that overlaps it blocks the save);
   a path becomes a planning job (`kind: taught_path`) that carries its waypoints. Saving starts nothing.
   Planning's Start drives a taught path as that path, through the same gated mission start as
   any other job (`POST /planning/jobs/{id}/start` passes its waypoints on); a path job whose
   waypoints are missing, empty or malformed is refused, never mowed as zones.

Everything here was exercised against mocks and SIM only; no track was recorded from a real
drive.

## Maps (`/maps`, and the map on `/mission-planner`)

- Every map source is free and open (owner decision 2026-11-22): USGS National Map orthoimagery
  and USDA NAIP (public domain), OpenStreetMap and OpenTopoMap. Google Maps and Esri imagery are
  not loaded, even when a Google key is saved. The Google map code and its two npm packages
  (`leaflet.gridlayer.googlemutant`, `@googlemaps/js-api-loader`) are removed. The maps open on aerial imagery; a failed tile is
  reported and the map does not switch itself to a road map.
- **Aerial imagery panel.** The live USGS tiles are about 2 m per pixel. "Download around the
  boundary" or "Download this area" fetches the 0.3 to 0.6 m NAIP picture once
  (`POST /api/v2/map/imagery/download`); it is then served from the mower at `/map-tiles`, with or
  without internet. Limits: one download at a time, about a 1.5 km square, 500 MB in total.
  The picture is a planning aid; the boundary of record is the one from the mower's RTK position.
- **Boundary, exclusion and mowing zones.** Exclusion and mowing zones must lie inside the
  boundary. When the mower refuses a save the editor shows why, takes the change back and keeps the
  drawing to be corrected. When the map was changed on the mower meanwhile (a taught zone, another
  browser) the editor loads the current map and asks to save again, so no zone is lost. The map
  shown is the mower's; this browser's own copy is shown, and named as such, only while the mower
  does not answer. A second lawn, for example a taught one, is drawn, kept on every save and can be
  deleted, but only the first is edited here. The rules and answers are in
  [`coverage-and-fence.md`](coverage-and-fence.md).
- **Coverage plan preview.** On `/maps` and on `/mission-planner` (the same component,
  `components/map/CoveragePreviewPanel.vue`). Read only. Pattern and parameters come from
  `GET /api/v2/coverage/patterns`; `POST /api/v2/coverage/preview` plans the map saved on the
  backend (not unsaved edits) and the path is drawn dashed on the editor. It shows passes, length
  and time for the passes only (moves between passes are shown separately), the area, how much of the
  mowable area is mowed and what is left and why, and whether the plan is what a mission would
  drive. It plans the whole yard, one lawn or one mowing zone, and refuses what a mission would be
  refused for. It creates no mission and starts nothing.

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
| "HaLow link status is not available." | `/controllers`, HaLow panel | The HaLow link service did not start in this backend (see the backend log). The peer controller's link is never observable from this side, so its block always reads `unavailable`. |
| "Controller link not configured", with the missing settings listed | `/controllers`; status bar Controllers item | `config/controllers.yaml` ships with role, addresses, transport and port unset, and the shared key comes from `LAWNBERRY_CONTROLLER_LINK_KEY`. No socket is opened until all are set. |
| "A lost peer stops nothing right now." | `/controllers`, failover section | The mower platform is not enabled (`config/tractor.yaml` `enabled: false`, or something it needs is missing), so nothing is driven. The page gives the reason. With the platform enabled it reads "A lost peer stops the mower." |
| Engine "running" is assumed | `/tractor`, machine card; Dashboard engine card | There is no engine-run sensor. The mark comes from the INA3221 charging voltage once `engine_running_voltage` is measured (`config/limits.yaml`, null today), so today it never reads running. |
| Engine-kill output "Not wired": "Nothing can stop the engine from software" | `/tractor`, machine card; Dashboard engine card | The state's `engine_kill_output` is always false: the GPIO 20 kill relay is configured, but nothing energises it (`tractor-platform.md`, open decision 11). |
| "Tilt protection is not active" | `/tractor`, `/controllers`, `/telemetry` | No fresh IMU reading: the Alta's stream is not arriving, or is older than 0.2 s (`imu-on-the-alta.md`). The tilt row reads inactive and the `imu_reading` row is not met. |
| Steering source "Not wired" | `/controllers`, steering source panel | The servo multiplexer's select line cannot be read; its supply and the Alta's I2C bus and address are open decisions. In simulation the value is a simulated one and is labelled so. |
| Relay contact "No read-back"; engine-stop relay "Not wired" | `/controllers`, controller cards | No relay has a contact read-back. Only the blade state this controller last commanded is known; the peer's is unknown. The engine-kill relay (GPIO 20) is in the config, but nothing energises it. |
| Skip-if-raining and skip-if-windy are disabled, with the reason | `/planning`, Scheduling, schedule form | The weather service reports temperature, humidity and pressure only. There is no rain, wind or forecast source, and OpenWeather is never called. |
| "Weather not available" | `/planning`, Scheduling, weather card | No environmental sensor reading. A simulated reading is marked "Simulated". |
| "A pattern recorded from a manual drive is not available yet" | `/planning`, Patterns card | The coverage planner only generates parallel passes. A drive can be recorded on `/teach` and saved as a boundary, an exclusion or a path job, but it is not a coverage pattern. |
| Pattern "not recorded", distance "not reported" | `/planning`, History | A mission does not store a pattern, and navigation has no per-run distance figure. |
| Interlock events only since the last restart | `/diagnostics`, safety events | They come from the safety monitor's in-memory list (the last 100). E-stop latches and clears are audit rows (reason, the entry point, the time, and on a clear how long it was latched) and survive a restart. |
| Services "Not available" | `/diagnostics`, services | The page reads what the backend already holds and never initialises hardware, so a service that was not started reads unknown. |
| Sharp aerial imagery missing until downloaded; missing in `vite dev` | `/maps`, `/mission-planner` | The USGS live tiles stop at about 2 m per pixel. The 0.3 to 0.6 m NAIP picture is downloaded per area from the Maps page and served by `frontend/server.mjs` only. |

Interlock events (an interlock activating or clearing) reach `SafetyMonitor` through the handler
that `main.lifespan` registers with the safety trigger manager, on both platforms. The monitor
keeps the last 100 for `/diagnostics`, records each in observability and broadcasts it on
`system.safety` (the dashboard's safety chain listens, and re-reads `/api/v2/status` every 15 s).
With `tractor.enabled: false` the lifespan also starts the tilt monitor (`TractorSafetyMonitor`),
a different object. In builds from #77 (`8df0369d`) until the two were given separate names in
`lifespan`, the handler called the tilt monitor, which has no such method, so on that platform no
interlock event was listed, recorded or broadcast; the E-stop latch is set before the handler is
called and was not affected.

Blade on/off is offered as a control and drives the `blade_pto` relay output, but no contact that
engages the PTO is designed on the mower (conflict C1 in `tractor-platform.md`). Whether that
output engages the blade is therefore not established.

On E-stop the engine keeps running at idle (levers neutral, blade off, throttle idle; owner decision
D5). The bench checks for the E-stop and every other stop are in `tractor-acceptance-criteria.md`;
none has been run.

## Control surface ↔ backend

- Tractor (`backend/src/api/routers/tractor.py`): `GET /api/v2/tractor/state`;
  `POST /api/v2/tractor/{left-lever,right-lever,throttle,blade,command,authorize,revoke}`;
  `GET/POST /api/v2/tractor/attest`; `POST /api/v2/tractor/stop-engine`;
  `POST /api/v2/tractor/{emergency-stop,clear-emergency}`. Command routes answer 503 while the
  platform is not enabled. Emergency stop, revoke, stop-engine and the state read are always
  accepted; a neutral lever, an idle throttle and blade off only once the outputs have been
  initialised, which `enabled: false` never does. Authorise answers 409 while the E-stop is latched.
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
- AI/model: `GET /api/v2/ai/{status,metrics,health,detectors,cutline}`,
  `GET /api/v2/thor/{link,uploads}`, `POST /api/v2/ai/{enable,disable,model,metrics/reset}`.
- Ops: `GET /api/v2/ops/inventory`, `POST /api/v2/ops/{backup,calibration/check}`,
  `POST /api/v2/capture/{start,stop}`, `POST /api/v2/recording/{start,stop}`,
  `GET /api/v2/recording/sessions`.
- Zones: `GET/PUT /api/v2/map/configuration` (the Maps view is the editor of record; Planning
  reads the same zones).

## Settings: stored secrets

The settings routes never return a stored secret: they answer
`{"configured": true, "hint": "…abcd"}`. `components/settings/StoredSecrets.vue` lists every
such key of a group as "Configured ••••abcd" or "Not configured", with **Replace** (a password
field; the value is sent with the group's next Save and is not shown again), **Remove** and
**Undo**. A secret that was not touched is not sent, and the backend keeps it, so saving other
fields cannot wipe it. The maps `api_key` is listed (nothing reads it) with Remove only: there
is no field to enter a Google key.

## Build / test

```bash
cd frontend
npm run type-check   # vue-tsc --build --force
npm run test         # vitest
npm run build        # vue-tsc --build --force && vite build
```
