# Dashboard features (2026-11-22)

What was added to the dashboard and its backend in this pass, every new route with an example
produced by calling the code, and the owner's instructions received while the work was running.
Everything here was exercised in `SIM_MODE=1` and against mocks. Nothing was validated on the mower.

No feature in this document starts motion, engages the blade, cranks the engine, authorises the
tractor or clears an E-stop. Anything time-triggered only prepares and notifies; the operator starts
a job with the existing confirmed controls, through the existing start routes and their gates.

## 0. Owner instructions received during this pass

| # | Instruction | What was done here | What is left |
|---|---|---|---|
| O1 | Map imagery must be free and open source, whether hosted locally or fetched from an API. | Google Maps and Esri World Imagery are no longer loaded (one choke point: `frontend/src/utils/mapProviders.ts`). Sources are now USGS National Map orthoimagery (public domain), USDA NAIP (public domain), OpenStreetMap and OpenTopoMap. See section 1. | The GoogleMutant code paths in `BoundaryEditor.vue` and `MissionMap.vue` and the two npm packages (`leaflet.gridlayer.googlemutant`, `@googlemaps/js-api-loader`) are now dead code and can be deleted. |
| O2 | Maps and the mission planner show the highest-resolution satellite picture available, not a road map. | Aerial is the default style in the backend default, both map components and the settings page. A failed aerial tile is reported; the map no longer switches itself to a road map. | |
| O3 | The picture must be sharp enough to draw boundaries and plan jobs on. | The operator downloads NAIP (0.3 to 0.6 m per pixel) for an area once; the tiles are cut to zoom 19 and served from the mower. See section 1. | Where NAIP is 0.6 m, or where a county publishes 7 to 15 cm imagery, a county source would be sharper. Section 1.4 lists the options. Whether 0.3 to 0.6 m is good enough on the owner's property is the owner's call after looking at it. |
| O4 | Look for open-source solutions, including open GIS projects on GitHub with data. | Surveyed; section 1.4. | |
| O5 | The first mowing job is driven by hand from the laptop with centimetre-level RTK. The recorded RTK log gives the boundary and the mowing pattern that later jobs follow. | Recorded as the design intent: the RTK recording is the geometry of record, the aerial picture is a planning aid (the imagery panel says so). | **Not built.** `backend/src/services/perimeter_recorder.py` and `/api/v2/recording/*` record multi-sensor frames for model training; nothing turns a recorded drive into a saved boundary or into a path a mission replays, and the coverage planner only generates parallel passes. This needs: (a) a route that reduces a recording session's RTK track to a boundary polygon and to an ordered pass list, (b) a "recorded path" pattern in the coverage registry that replays that pass list, (c) a mission built from it. (b) and (c) touch `mission_service.py` / `autonomy_service.py`, which this pass was not allowed to edit. |
| O6 | Obstacle detection uses two different models: one on the Libre Alta's NPU and one on the Pi 5's Hailo-8L, each the best model for its chip, never the same model, with Thor control as the third layer (the triple stack in the architecture documents). | Recorded as a requirement. | **Not built, and outside this pass's files** (`backend/src/services/ai_*`, `drivers/ai/`, `controller_agent/`). The backend knows one accelerator (Hailo-8L). The AI page must not show a second model until the Alta reports one. Needed: a model selection per NPU with a check that the two differ, the Alta's detections on the controller link, and a fused "obstacle" interlock. |

## 1. Map imagery

### 1.1 What was measured

Measured on 2026-11-22 against a public landmark (not the owner's property):

| Source | Licence | Detail | Speed | Verdict |
|---|---|---|---|---|
| USGS National Map `USGSImageryOnly` cached tiles | Public domain | Tiles exist to zoom 16 only (zoom 17 and deeper answer 404): about 2 m per pixel | Fast | Used as the always-available base layer; too coarse to draw on. |
| USGS `USGSNAIPImagery` image service (WMS and REST export) | Public domain (USDA NAIP) | Native 0.3 m at the test point | 11 to 38 s per request | Unusable as a live tile source. Used for the one-time download: a 1024 px block (16 tiles) took 18 to 25 s. |
| Microsoft Planetary Computer STAC, collection `naip` | Data is USDA NAIP; the STAC record's licence field says `proprietary` and links to the USDA policy page | Cloud-optimised GeoTIFFs; newest items at four test points: 0.3 m (MD 2023, IA 2023, CO 2023), 0.6 m (VA 2023, GA 2023) | Not timed | Not used: reading the GeoTIFFs needs GDAL or rasterio, which this host does not have. A good second source if the USGS service is retired. |
| OpenAerialMap | Open, per image | Nothing at the test point | | Not used: patchy coverage. |
| Google Maps, Esri World Imagery | Proprietary | | | Removed from use. |

The USGS page for NAIP marks it "Public domain"; no other use restriction is stated there.
NAIP detail varies by state and year (0.3 m or 0.6 m), so the dashboard says "0.3 to 0.6 m" and
does not promise 0.3 m.

### 1.2 How it works

- **Base layer, everywhere, no download:** USGS orthoimagery tiles fetched by the browser, enlarged
  beyond zoom 16.
- **Sharp layer, where downloaded:** `POST /api/v2/map/imagery/download` with a box. The backend
  fetches NAIP from the fixed USGS URL in 1024 px blocks, cuts each into sixteen 256 px tiles at
  zoom 19 and writes them to `<LAWNBERRY_DATA_DIR>/map_tiles/naip/19/{x}/{y}.jpg`. The client sends
  numbers only; it cannot name a URL or a file.
- **Serving:** `frontend/server.mjs` serves that directory at `/map-tiles` as static files. Tile
  traffic never reaches the backend process, which also answers the E-stop, and is not subject to
  its rate limiter. The map adds one Leaflet layer per downloaded region, limited to that region's
  box and to zoom 17 and deeper.
- **Limits:** one download at a time, 64 blocks (1024 tiles, about a 1.5 km square) per download,
  500 MB cache. A repeat download of the same area skips blocks already on disk. A black picture
  (no NAIP coverage) fails the job with a sentence.
- Once downloaded the sharp layer needs no internet. The base layer does.

Files: `backend/src/api/routers/map_imagery.py`, `frontend/src/utils/mapProviders.ts`,
`frontend/src/composables/useLocalImagery.ts`, `frontend/src/components/map/ImageryPanel.vue`,
`frontend/src/components/map/LocalAerialTiles.vue`, `frontend/server.mjs`.

Not served in `vite dev` or `vite preview`: `/map-tiles` exists only behind `server.mjs`, so in
those modes the sharp layer answers 404 and the map shows the base layer.

### 1.3 Routes

`GET /api/v2/map/imagery`

```json
{
  "source": {
    "id": "usgs-naip",
    "name": "USDA NAIP aerial imagery (USGS National Map)",
    "attribution": "USDA NAIP, USGS The National Map",
    "licence": "Public domain (US Government work)",
    "host": "imagery.nationalmap.gov",
    "coverage": "United States",
    "ground_sample_m": "0.3 to 0.6",
    "ground_sample_note": "varies by state and year"
  },
  "tile_url_template": "/map-tiles/naip/{z}/{x}/{y}.jpg",
  "zoom": 19,
  "regions": [],
  "cache_bytes": 0,
  "job": {"state": "idle", "blocks_total": 0, "blocks_done": 0, "tiles_written": 0,
          "error": null, "started_at": null, "finished_at": null, "bbox": null},
  "limits": {"max_blocks": 64, "max_tiles": 1024, "max_cache_bytes": 524288000},
  "note": "Imagery is fetched from the USGS server only when a download is asked for, then served from this mower. The picture is a planning aid; the boundary of record is the one recorded or drawn from the mower's RTK position."
}
```

A region, once downloaded: `{"id", "bbox": [west, south, east, north] (the block-aligned box that
is on disk), "requested_bbox", "zoom": 19, "tiles", "bytes", "downloaded_at", "source"}`.

`POST /api/v2/map/imagery/download` (operator auth) with `{"bbox": [-77.036, 38.889, -77.0346, 38.89]}` (the 422 example is `[-77.10, 38.80, -77.00, 38.90]`)

| Code | When | Body |
|---|---|---|
| 202 | started | `{"job": {"state": "running", "blocks_total": 1, ...}}` |
| 422 | not four finite numbers, not a west < east and south < north box, or more than 64 blocks | `{"detail": "The area is too large: 1824 blocks, the limit is 64 (about a 1.5 km square). Download a smaller area.", "errors": [{"field": "bbox", "message": "..."}]}` |
| 409 | a download is running, or the cache holds 500 MB | `{"detail": "An imagery download is already running.", "errors": [...]}` |

Progress is read by polling `GET /api/v2/map/imagery` (`job.state`: `idle`, `running`, `done`,
`failed`; `job.error` carries the sentence).

### 1.4 Open-source options surveyed (owner instruction O4)

| Project or source | What it is | Fit |
|---|---|---|
| USDA NAIP via USGS National Map | Public-domain aerial imagery, whole contiguous US, 0.3 to 0.6 m | **In use.** Verified by downloading a block. |
| County and state orthoimagery programmes | 7 to 15 cm (3 to 6 inch) imagery, published per county, often as WMS | The only route to sharper than NAIP. Licence varies: some are public domain, some (Texas, Utah's 6 inch layer, Georgia) are licensed. Needs the owner's county; not verified. The download code would need one more fixed upstream. |
| Planetary Computer NAIP (STAC + cloud-optimised GeoTIFF) | The same NAIP data as files | Verified reachable and current. Needs GDAL or rasterio on the Pi. |
| TiTiler (developmentseed/titiler, MIT) | FastAPI tile server over cloud-optimised GeoTIFFs | Would replace the block download with on-demand tiles from Planetary Computer. Needs rasterio/GDAL; not installed, not tried. |
| kylebarron/naip-cogeo-mosaic | NAIP mosaic served with TiTiler | Its data bucket is requester-pays and its coverage list ends in 2018 by its own write-up. Not tried. |
| nst-guide/naip | GDAL scripts that tile raw NAIP for a bounding box | Same result as the code here, by a heavier route (GDAL). Not tried. |
| PMTiles (protomaps/PMTiles, BSD) and MBTiles | Single-file tile archives | Tidier than a tile directory, but the Leaflet reader is a new npm dependency, which this pass could not add. A directory of files needs none. |
| OpenAerialMap | Openly licensed drone and aerial imagery | No coverage at the test point. The owner's own drone survey could be published or tiled the same way. |

A drone survey of the property (open tools: OpenDroneMap) would give 2 to 5 cm imagery and is the
only way to a picture as sharp as the RTK position. Not explored further.

## 2. What was built from the original brief

| Item | State | Where |
|---|---|---|
| 1. Schedules | Done. Reminders only. | `backend/src/api/routers/schedules.py`, `scheduler/schedule_rules.py`, `scheduler/schedule_runner.py`, `models/schedule.py`; `frontend/src/components/planning/{SchedulesCard,ScheduleForm,DueCard}.vue`, `components/shell/DueBanner.vue`, `stores/schedules.ts` |
| 2. Coverage-plan preview | Done on Maps; not on the Mission Planner map. | `api/routers/coverage.py`, registry in `nav/coverage_planner.py`; `components/map/CoveragePreviewPanel.vue`, `components/planning/PatternsCard.vue` |
| 3. GPS degradation policy | Done as a setting. It has almost no effect today (see 2.2). | `nav/gps_degradation.py`, `api/routers/settings.py`; `components/settings/GpsPolicyPanel.vue` |
| 4. Settings completeness | Done. | `api/routers/settings.py` (`/settings/schema`, field errors); `views/SettingsView.vue`, `components/settings/*` |
| 5. Job history | Done, by polling. | `scheduler/history_recorder.py`, `api/routers/history.py`; `components/planning/HistoryCard.vue` |
| 6. Diagnostics and logs | Done. | `api/routers/diagnostics.py`, `core/log_redaction.py`; `views/DiagnosticsView.vue`, `components/diagnostics/*` |
| 7. Weather | Done: the backend says `available: false` with a reason; no forecast exists. | `services/weather_service.py`, `api/routers/weather.py`; `components/planning/WeatherCard.vue` |
| 8. Remaining "Not available yet" rows | Partly. The software rows are implemented. The engine-run and engine-kill texts (`EngineCard.vue:12-14`, `TractorControlView.vue:110-113`, `StarterHold.vue:115-117`) are still plain hint text, not the shared "not available" presentation; they were found late and left unchanged. Nothing in the dashboard shows base-station health or the Thor link. | `docs/operator-dashboard.md` |

### 2.1 Rules a client can rely on

- **Schedules never start anything.** `tests/unit/test_schedule_runner.py` patches every start path
  to raise and runs the runner and every due route; a static test checks the new modules import
  none of the tractor, navigation or mission start code. `POST /schedules/due/{id}/started` only
  records a start the operator already made: it answers 409 unless that planning job's stored
  `last_action` is an accepted start.
- **Clock changes.** A wall time inside the spring-forward gap fires shifted forward by the gap
  (02:30 fires at 03:30). A wall time that occurs twice in autumn fires once, at the first.
  The weekday is the local weekday in the schedule's timezone.
- **Missed while down.** On the first evaluation after a start, occurrences between the persisted
  last evaluation and now are recorded as `missed`; no reminder is raised late.
- **Notification.** The WebSocket topic `schedules.due` is published through the hub's existing
  public method, but the hub drops a message nobody is subscribed to, so the dashboard polls
  `GET /schedules/due` every 15 s.
- **Logs.** `file` is one of `current`, `1` to `5`; the server maps it to a name. Anything else is
  422. At most 1 MiB is scanned and 500 lines returned per request. `q` is a substring, never a
  regular expression. `level` means that level and above.

### 2.2 Findings that limit what the dashboard may claim

- **The GPS degradation monitor is nearly inert.** It acts only when `RobotState.navigation_mode`
  is AUTONOMOUS, which only `POST /api/v2/nav/mode` sets and the dashboard never calls; its switch
  to MANUAL is a label that missions do not read; and "fix age" is the age of
  `RobotState.last_updated`, not of a GPS fix. Making the policy stop a mission needs a change in
  `navigation_service.py` (read `load_gps_policy()` where position loss is judged).
- **E-stop history is incomplete.** Only `POST /control/emergency` and `/control/emergency-stop`
  write an audit row, without a reason. Triggers from the tractor route, `/nav/mode`, the watchdog
  and interlocks, and every clear, are written nowhere. Needed in `safety/estop_handler.py`: one
  audit row in `latch_estop` and one in `unlatch_estop`, with the reason.
- **History is polled.** A run shorter than 2 s can be missed. Needed in `mission_service.py`: a
  listener list notified when a mission starts and when it reaches completed, aborted or failed.
- **Distance is null.** Navigation keeps one running total for the whole process.
- **`GET /settings/remote-access` returns earlier saved tokens in clear text.** The tab no longer
  collects them; the old values stay in `settings_remote_access_v2.json` until removed.

## 3. Route examples

Produced on 2026-11-22 by calling the mounted application in `SIM_MODE=1` with an empty data
directory, one saved boundary zone and a two-line log file. Lists are cut to two entries and long
strings are shortened.

`GET /api/v2/schedules/options` answers 200:

```json
{
 "days": [
  "mon",
  "tue",
  "..."
 ],
 "skip_if": {
  "raining": {
   "available": false,
   "reason": "The weather service does not report rain; it reports altitude_m, humidity_percent, pressure_hpa, temperature_c."
  },
  "wind_above_ms": {
   "available": false,
   "reason": "The weather service does not report wind; it reports altitude_m, humidity_percent, pressure_hpa, temperature_c."
  }
 },
 "due_window_minutes": {
  "value": 60,
  "min": 5,
  "max": 720,
  "default": 60
 },
 "default_timezone": "America/Chicago"
}
```

`POST /api/v2/schedules` with `{"name": "Front weekly", "enabled": true, "days": ["mon", "thu"], "time": "09:30", "timezone": "America/Chicago", "job": {"planning_job_id": null, "zones": ["yard"], "pattern": null}}` answers 201:

```json
{
 "name": "Front weekly",
 "enabled": true,
 "days": [
  "mon",
  "thu"
 ],
 "time": "09:30",
 "timezone": "America/Chicago",
 "job": {
  "planning_job_id": null,
  "zones": [
   "yard"
  ],
  "pattern": null
 },
 "skip_if": {
  "raining": false,
  "wind_above_ms": null
 },
 "id": "2ba3e707-8b91-40c0-bfcf-cd0750b94e20",
 "created_at": "2026-11-22T19:59:27.059119+00:00",
 "updated_at": "2026-11-22T19:59:27.059119+00:00",
 "next_run": {
  "utc": "2026-11-23T15:30:00+00:00",
  "local": "2026-11-23T09:30:00-06:00",
  "timezone": "America/Chicago"
 }
}
```

`POST /api/v2/schedules` with `{"name": "", "days": [], "time": "25:00", "job": {"zones": []}}` answers 422:

```json
{
 "detail": "4 fields need attention: name, days, time, job.",
 "errors": [
  {
   "field": "name",
   "message": "Give the schedule a name of 1 to 80 characters."
  },
  {
   "field": "days",
   "message": "Pick at least one day."
  },
  "..."
 ]
}
```

`GET /api/v2/schedules` answers 200:

```json
{
 "schedules": [
  {
   "name": "Front weekly",
   "enabled": true,
   "days": [
    "mon",
    "thu"
   ],
   "time": "09:30",
   "timezone": "America/Chicago",
   "job": {
    "planning_job_id": null,
    "zones": [
     "yard"
    ],
    "pattern": null
   },
   "skip_if": {
    "raining": false,
    "wind_above_ms": null
   },
   "id": "2ba3e707-8b91-40c0-bfcf-cd0750b94e20",
   "created_at": "2026-11-22T19:59:27.059119+00:00",
   "updated_at": "2026-11-22T19:59:27.059119+00:00",
   "next_run": {
    "utc": "2026-11-23T15:30:00+00:00",
    "local": "2026-11-23T09:30:00-06:00",
    "timezone": "America/Chicago"
   }
  }
 ],
 "server_time_utc": "2026-11-22T19:59:27.065342+00:00",
 "default_timezone": "America/Chicago",
 "statement": "Schedules remind; they never start the mower."
}
```

`GET /api/v2/schedules/due` answers 200:

```json
{
 "due": [],
 "history": [],
 "poll_interval_s": 15
}
```

`GET /api/v2/history/jobs?limit=5` answers 200:

```json
{
 "items": [],
 "total": 0,
 "limit": 5,
 "offset": 0,
 "recorder": {
  "running": true,
  "method": "polling",
  "interval_s": 2.0
 }
}
```

`GET /api/v2/coverage/patterns` answers 200:

```json
{
 "patterns": [
  {
   "id": "serpentine",
   "name": "Parallel passes (serpentine)",
   "available": true,
   "used_by_missions": true,
   "previewable": true,
   "parameters": [
    {
     "name": "spacing_m",
     "min": 0.1,
     "max": 5.0,
     "default": 0.54,
     "unit": "m",
     "description": "Distance between passes. When omitted it is swath_m x (1 - overlap)."
    },
    {
     "name": "angle_deg",
     "min": -180.0,
     "max": 180.0,
     "default": 0.0,
     "unit": "deg",
     "description": "Pass direction; 0 runs east-west. The mission pipeline always uses 0."
    },
    "..."
   ]
  },
  {
   "id": "boustrophedon_shapely",
   "name": "Parallel passes (shapely clipping)",
   "available": true,
   "used_by_missions": false,
   "previewable": false,
   "parameters": [
    {
     "name": "swath_width_m",
     "min": 0.1,
     "max": 2.0,
     "default": 0.4,
     "unit": "m",
     "description": "Cutting width (CoverageConfig default)."
    },
    {
     "name": "overlap",
     "min": 0.0,
     "max": 0.9,
     "default": 0.1,
     "unit": "fraction",
     "description": "Overlap between passes."
    },
    "..."
   ]
  }
 ],
 "unsupported_parameters": [
  {
   "name": "headland_passes",
   "reason": "The planner has no headland pass."
  },
  {
   "name": "turn_radius",
   "reason": "Passes are straight lines joined by straight moves; turns are not modelled."
  }
 ],
 "note": "Missions use only the serpentine planner, with spacing = swath x (1 - overlap) at angle 0. Other patterns are listed for completeness and are not used by mis..."
}
```

`POST /api/v2/coverage/preview` with `{"zone_id": "yard", "pattern": "serpentine"}` answers 200:

```json
{
 "ok": true,
 "plan": {
  "zone_ids": [
   "yard"
  ],
  "pattern": "serpentine",
  "parameters": {
   "spacing_m": 0.54,
   "spacing_source": "swath_m x (1 - overlap)",
   "overlap": 0.1,
   "swath_m": 0.6,
   "angle_deg": 0.0,
   "ground_speed_ms": 0.8,
   "max_rows": 2000
  },
  "path": [
   [
    38.889,
    -77.036
   ],
   [
    38.889,
    -77.0357
   ],
   "..."
  ],
  "truncated": false,
  "path_points_total": 84,
  "rows": 42,
  "length_m": 1090.53,
  "travel_length_m": 1112.64,
  "area_m2": 578.74,
  "estimated_time_s": 1363.2,
  "ground_speed_ms": 0.8,
  "matches_mission_path": true,
  "notes": [
   "Exclusions are subtracted as whole polygons: an exclusion counts in full when any corner lies inside the boundary.",
   "length_m and estimated_time_s cover the passes only; the short moves between passes are in travel_length_m."
  ]
 },
 "statement": "This is a plan, not a recording.",
 "generated_at": "2026-11-22T19:59:27.084713+00:00"
}
```

`POST /api/v2/coverage/preview` with `{"zone_id": "nope", "pattern": "serpentine"}` answers 422:

```json
{
 "ok": false,
 "detail": "No boundary zone has the id 'nope'.",
 "errors": [
  {
   "code": "zone_not_found",
   "field": "zone_id",
   "message": "No boundary zone has the id 'nope'."
  }
 ]
}
```

`GET /api/v2/settings/gps-policy` answers 200:

```json
{
 "max_accuracy_m": 5.0,
 "max_fix_age_s": 10.0,
 "enabled": true,
 "limits": {
  "max_accuracy_m": {
   "min": 0.05,
   "max": 50.0,
   "default": 5.0,
   "unit": "m"
  },
  "max_fix_age_s": {
   "min": 1.0,
   "max": 120.0,
   "default": 10.0,
   "unit": "s"
  }
 },
 "applies": "immediately",
 "effect": "Only while the status label navigation_mode is AUTONOMOUS (set by POST /api/v2/nav/mode; starting a mow does not set it), a reading worse than these limits c...",
 "monitor": {
  "check_interval_s": 1.0
 },
 "updated_at": null
}
```

`PUT /api/v2/settings/gps-policy` with `{"max_fix_age_s": 500}` answers 422:

```json
{
 "detail": "max_fix_age_s must be a number from 1.0 to 120.0 s.",
 "errors": [
  {
   "field": "max_fix_age_s",
   "message": "max_fix_age_s must be a number from 1.0 to 120.0 s."
  }
 ]
}
```

`GET /api/v2/settings/schema` answers 200:

```json
{
 "groups": {
  "system": {
   "endpoint": "/api/v2/settings/system",
   "fields": [
    {
     "key": "profile_version",
     "type": "string",
     "applies": "immediately",
     "applies_detail": "PUT /settings compares it with the profile_version it receives (put_settings).",
     "default": "1.0.0"
    },
    {
     "key": "telemetry.cadence_hz",
     "type": "integer",
     "applies": "stored_only",
     "applies_detail": "Shown read-only in SettingsView.vue (profile.telemetry.cadence_hz). The live rate is websocket_hub.telemetry_cadence_hz, changed only by WebSocketHub.set_cad...",
     "min": 1,
     "max": 10,
     "unit": "Hz",
     "default": 5
    },
    "..."
   ]
  },
  "security": {
   "endpoint": "/api/v2/settings/security",
   "fields": [
    {
     "key": "level",
     "type": "enum",
     "applies": "immediately",
     "applies_detail": "get_security_level() (settings.py) reads the store on every call; the login handler in api/routers/auth.py calls it on each login to pick the sign-in method.",
     "choices": [
      "cloudflare_tunnel_auth",
      "google_auth",
      "..."
     ],
     "default": "password_only"
    }
   ]
  },
  "remote_access": {
   "endpoint": "/api/v2/settings/remote-access",
   "fields": [
    {
     "key": "enabled",
     "type": "boolean",
     "applies": "stored_only",
     "applies_detail": "Nothing reads this store: services/remote_access_service.py and cli/remote_access_daemon.py use config/remote_access.json (REMOTE_ACCESS_CONFIG_PATH), so sav...",
     "default": false
    },
    {
     "key": "provider",
     "type": "enum",
     "applies": "stored_only",
     "applies_detail": "Nothing reads this store: services/remote_access_service.py and cli/remote_access_daemon.py use config/remote_access.json (REMOTE_ACCESS_CONFIG_PATH), so sav...",
     "choices": [
      "cloudflare",
      "custom",
      "..."
     ],
     "default": "disabled"
    }
   ]
  },
  "maps": {
   "endpoint": "/api/v2/settings/maps",
   "fields": [
    {
     "key": "provider",
     "type": "enum",
     "applies": "immediately",
     "applies_detail": "frontend/src/components/mission/MissionMap.vue (loadMapsSettings) and frontend/src/views/MapsView.vue (loadSettings) read GET /settings/maps each time the vi...",
     "choices": [
      {
       "value": "osm"
      },
      {
       "value": "google",
       "deprecated": true,
       "note": "Not used: the dashboard only loads open imagery."
      }
     ],
     "default": "osm"
    },
    {
     "key": "style",
     "type": "enum",
     "applies": "immediately",
     "applies_detail": "frontend/src/components/mission/MissionMap.vue (loadMapsSettings) and frontend/src/views/MapsView.vue (loadSettings) read GET /settings/maps each time the vi...",
     "choices": [
      "satellite",
      "standard",
      "..."
     ],
     "default": "satellite"
    },
    "..."
   ]
  },
  "gps_policy": {
   "endpoint": "/api/v2/settings/gps-policy",
   "fields": [
    {
     "key": "max_accuracy_m",
     "type": "number",
     "applies": "immediately",
     "applies_detail": "nav/gps_degradation.py re-reads gps_policy_v2.json on every monitor tick (GPSDegradationMonitor._effective), about once a second, so a change applies without...",
     "unit": "m",
     "min": 0.05,
     "max": 50.0,
     "default": 5.0
    },
    {
     "key": "max_fix_age_s",
     "type": "number",
     "applies": "immediately",
     "applies_detail": "nav/gps_degradation.py re-reads gps_policy_v2.json on every monitor tick (GPSDegradationMonitor._effective), about once a second, so a change applies without...",
     "unit": "s",
     "min": 1.0,
     "max": 120.0,
     "default": 10.0
    },
    "..."
   ]
  }
 },
 "note": "Keys not listed are stored as sent but nothing validates or reads them. applies: immediately = read again without a restart; on_restart = read once at startu..."
}
```

`GET /api/v2/settings/maps` answers 200:

```json
{
 "provider": "osm",
 "style": "satellite",
 "bypass_external": false,
 "api_key": null
}
```

`GET /api/v2/diagnostics/summary` answers 200:

```json
{
 "backend": {
  "version": "2.0.0",
  "version_source": "FastAPI app version (backend/src/main.py)",
  "commit": "5c512134eb4d3f7de2c669590542969837865eb9",
  "uptime_s": 0.3,
  "uptime_source": "api/routers/maintenance.py",
  "sim_mode": true,
  "pid": 4242,
  "python": "3.13.5"
 },
 "services": [
  {
   "id": "camera",
   "name": "Camera",
   "state": "unknown",
   "detail": "The camera service is not running or cannot be reached.",
   "available": false,
   "source": "camera_ipc_client.send_command('get_status')"
  },
  {
   "id": "gps",
   "name": "GPS",
   "state": "online",
   "detail": "gps_mode=lc29h_uart",
   "available": true,
   "source": "sensor_manager.gps"
  },
  "..."
 ],
 "estop": {
  "latched": false,
  "reason": null
 },
 "safety_events": [
  {
   "at": "2026-11-22T19:03:50+00:00",
   "kind": "estop_trigger",
   "reason": null,
   "detail": "audit action control.emergency.triggered (the audit row holds no reason)",
   "source": "audit_log"
  },
  {
   "at": "2026-11-22T19:03:50+00:00",
   "kind": "estop_trigger",
   "reason": null,
   "detail": "audit action control.emergency.triggered (the audit row holds no reason)",
   "source": "audit_log"
  },
  "..."
 ],
 "safety_events_note": "E-stop triggers are listed only when they came through POST /api/v2/control/emergency or /api/v2/control/emergency-stop, the routes that write the audit log;...",
 "generated_at": "2026-11-22T19:59:27.113316+00:00"
}
```

`GET /api/v2/diagnostics/logs?level=WARNING` answers 200:

```json
{
 "file": "current",
 "exists": true,
 "size_bytes": 18015,
 "lines": [
  {
   "offset": 4006,
   "timestamp": "2026-11-22T19:59:26.902860+00:00",
   "level": "ERROR",
   "logger": "backend.src.services.camera_stream_service",
   "message": "Camera service initialization failed: [Errno 2] No such file or directory"
  },
  {
   "offset": 3627,
   "timestamp": "2026-11-22T19:59:26.902783+00:00",
   "level": "ERROR",
   "logger": "backend.src.services.camera_stream_service",
   "message": "Failed to setup IPC server: [Errno 2] No such file or directory"
  },
  "..."
 ],
 "next_before": null,
 "truncated": false,
 "redactions": 1,
 "match": {
  "level": "WARNING",
  "level_match": "at_or_above",
  "q": null
 },
 "limits": {
  "max_lines": 500,
  "max_bytes_scanned": 1048576
 },
 "files": [
  {
   "id": "current",
   "exists": true,
   "size_bytes": 18015
  },
  {
   "id": "1",
   "exists": false,
   "size_bytes": 0
  },
  "..."
 ]
}
```

`GET /api/v2/diagnostics/logs?file=../../etc/passwd` answers 422:

```json
{
 "detail": "file must be one of: current, 1, 2, 3, 4, 5.",
 "errors": [
  {
   "field": "file",
   "message": "file must be one of: current, 1, 2, 3, 4, 5."
  }
 ]
}
```

`GET /api/v2/weather/current` answers 200:

```json
{
 "source": "bme280",
 "temperature_c": 22.1,
 "humidity_percent": 55.2,
 "pressure_hpa": 1013.5,
 "altitude_m": null,
 "timestamp": "2026-11-22T19:59:27.123046+00:00",
 "available": true,
 "reason": null,
 "simulated": true,
 "provides": {
  "temperature": true,
  "humidity": true,
  "pressure": true,
  "rain": false,
  "wind": false,
  "forecast": false
 },
 "provides_note": "No rain, wind or forecast source is configured."
}
```
