# 08. Teach-and-repeat (backend)

Date: 2026-11-22. Scope: backend only (`/api/v2/teach/...`). The dashboard side is built against
this document.

The operator DRIVES the mower by hand along a boundary or a path. The backend records RTK
positions while that happens, then saves the result as a mowing boundary, an exclusion zone or a
repeatable path. **Recording only listens. It never commands the mower, and saving starts
nothing**: no mission, no job run, no mode change, no blade, no engine, no authorisation, no
E-stop clear.

**SIM and mocks only. Nothing in this document was recorded from a real mower.** See
[Unverified](#9-unverified).

Every JSON block below is real output: it was written by
`tests/contract/test_teach_api.py::test_write_the_examples_of_the_plan_document`, which runs the
routes through the FastAPI app in `SIM_MODE=1` and feeds positions with `TeachService.ingest`.
To regenerate:

```bash
TEACH_EXAMPLES_OUT=/tmp/teach_examples.json SIM_MODE=1 python3 -m pytest \
  tests/contract/test_teach_api.py -k examples -p no:cacheprovider -q
```

## 1. Files

| File | What it holds |
|---|---|
| `backend/src/api/routers/teach.py` | the routes |
| `backend/src/models/teach.py` | request models, `PositionSample`, the enums |
| `backend/src/services/teach_service.py` | the recorder: state machine, sampling task, `ingest` |
| `backend/src/services/teach_quality.py` | the quality bar (`judge`), the status payload, the GPS adapter |
| `backend/src/services/teach_library.py` | list / read / review / save / delete of stored recordings |
| `backend/src/services/teach_review.py` | `review_track`: geometry plus problems (pure) |
| `backend/src/services/teach_geometry.py` | plain-Python geometry (pure, no shapely) |
| `backend/src/services/teach_store.py` | recording files; writing a zone into the map and a path into the jobs |
| `backend/src/main.py` | mounts the router; wires the GPS provider; `startup()` / `shutdown()` |

Tests: `tests/unit/test_teach_geometry.py`, `test_teach_service.py`, `test_teach_safety.py`,
`test_teach_recorder_imu.py`, `tests/contract/test_teach_api.py`.

## 2. States

```
idle --start--> recording <--pause/resume--> paused
                    |                           |
                    +----------stop-------------+--> stopped --save--> (saved) --> idle
any of recording / paused / stopped --discard--> idle   (files deleted)
```

- One recording is active at a time. "Active" is recording, paused, or stopped and not yet
  saved. `POST /start` is refused (409) until the active one is saved, discarded or deleted.
- `TeachStatus.state` is `idle | recording | paused | stopped`. A recording row's `state` is
  `recording | paused | stopped | saved`.
- A saved recording stays listed (state `saved`) until it is deleted. Deleting it does not
  remove the zone or job it was saved as.

## 3. Where positions come from

`main.py` gives the service a provider built by `teach_quality.sensor_manager_provider`. It reads
`app.state.sensor_manager.gps.read_gps()` and `.fix_status()` (the public read methods; the
sensor manager is the one the WebSocket hub creates). `read_gps()` already returns `None` for a
missing or stale fix. While there is no sensor manager yet, every sample is "no position".

- The sampling task runs **only while the state is `recording`**: it is started by `start` and
  `resume` and cancelled by `pause`, `stop`, `discard` and shutdown. Period: 0.2 s (5 Hz),
  `TeachService(sample_period_s=...)`.
- While nothing is being recorded, `GET /status` reads the provider once per request, so the
  `fix` block is live even when idle.
- `TeachService.ingest(sample)` is what the task calls for each sample. Tests call it directly.

## 4. Quality rules

A sample is judged by `teach_quality.judge`, first failure wins:

| # | Reason code | When | Settings can relax it? |
|---|---|---|---|
| 1 | `no_position` | no sample; latitude or longitude missing, not finite or out of range; or `fix_state == "unavailable"` | no |
| 2 | `stale` | flagged stale, `fix_state == "stale"`, or `age_s` above 2.0 s | no |
| 3 | `no_fix` | RTK status is neither fixed nor float (single, DGPS, none, unknown word) | no |
| 4 | `rtk_float` | RTK float while `allow_float` is false | `allow_float: true` |
| 5 | `accuracy_unknown` | no accuracy reported (or negative / not finite) | no |
| 6 | `accuracy` | accuracy worse than `max_accuracy_m` (fixed) or `float_max_accuracy_m` (float) | `max_accuracy_m` |

RTK fixed is `RTK_FIXED`, `RTK_FIX` or `FIXED`; RTK float is `RTK_FLOAT` or `FLOAT`; case, spaces
and hyphens do not matter. Any other word is "no fix".

A rejected sample is counted in `rejected.reasons[code]` and described in `last_rejection`. It
is never stored. **A missing value is `null` everywhere (status, files); nothing substitutes a
number for it.**

An accepted sample is stored only when it is at least `min_spacing_m` (great-circle,
`nav.geoutils.haversine_m`) from the last stored point. A closer one is not a rejection: it
increments `skipped_close`.

With `allow_float: true`, an RTK float sample within `float_max_accuracy_m` is stored and flagged
`"float"`; `float_points` counts them and `warning` says so.

If a stored point cannot be written to disk it is not counted; `last_rejection.reason` is then
`"storage"` (not one of the six counters).

### Defaults

| Setting | Default | Range / where |
|---|---|---|
| `allow_float` | `false` | `POST /start` |
| `min_spacing_m` | 0.25 | 0.05 .. 5, `POST /start` |
| `max_accuracy_m` (RTK fixed) | 0.05 | 0.01 .. 1, `POST /start` |
| `float_max_accuracy_m` | 0.20 | `TeachService(float_max_accuracy_m=...)` |
| stale age | 2.0 s | `TeachService(max_age_s=...)`; equals `position_max_age_s` |
| sampling period | 0.2 s (5 Hz) | `TeachService(sample_period_s=...)` |
| `simplify_tolerance_m` | 0.10 | 0 .. 2, review / save body |
| `close` | `true` | review / save body |
| `max_closing_gap_m` | 5.0 | `ReviewLimits` |
| closed-without-segment gap (`close: false`) | 0.5 | `ReviewLimits.closed_gap_m` |
| `min_area_m2` | 4.0 | `ReviewLimits` |
| outlier speed | 5.0 m/s | `ReviewLimits.max_speed_mps` |
| outlier minimum jump | 1.0 m | `ReviewLimits.outlier_min_jump_m` |
| outlier jump without timestamps | 10.0 m | `ReviewLimits.outlier_untimed_jump_m` |
| saved path waypoint | `blade_on: false`, `speed: 50` | `teach_store.PATH_WAYPOINT_SPEED` |

In `SIM_MODE=1` the simulated GPS reports `RTK_FIXED` with accuracy 0.6 m (RTK receiver modes)
or no RTK status with 3.0 m (others). Against the default 0.05 m limit every simulated sample
is rejected (`accuracy` or `no_fix`). To record against the simulator, start with
`"max_accuracy_m": 1` on an RTK receiver mode. The simulated track only oscillates about 2 m.

## 5. Routes

Mutating routes (`POST`, `DELETE`) use `require_operator_auth`, as the settings and maps routes
do (401 when `OPERATOR_AUTH_REQUIRED=1` and there is no valid token or session). `GET` routes
are open.

Status codes common to all: 404 `{"detail": "Recording not found"}` for an unknown id, 409
`{"detail": "<sentence>"}` when the state does not allow the action, 422 for a body or query that
fails validation (FastAPI's standard list), 500 `{"detail": "..."}` when the disk write fails.

### 5.1 `GET /api/v2/teach/status?since=<int, default 0>`

`track` holds the stored points with index >= `since`; `track_from` echoes `since`. Poll with
`since = <number of points already drawn>`.

Idle, no GPS:

```http
GET /api/v2/teach/status
```

HTTP 200:
```json
{
  "state": "idle",
  "recording_id": null,
  "kind": null,
  "name": null,
  "started_at": null,
  "updated_at": null,
  "points": 0,
  "float_points": 0,
  "distance_m": 0.0,
  "skipped_close": 0,
  "rejected": {
    "total": 0,
    "reasons": {
      "no_position": 0,
      "stale": 0,
      "no_fix": 0,
      "rtk_float": 0,
      "accuracy": 0,
      "accuracy_unknown": 0
    }
  },
  "last_rejection": null,
  "fix": {
    "rtk_status": null,
    "fix_state": null,
    "accuracy_m": null,
    "age_s": null,
    "stale": false,
    "quality": "none",
    "detail": "No GPS position: a recording would not store points now."
  },
  "warning": null,
  "settings": {
    "allow_float": false,
    "min_spacing_m": 0.25,
    "max_accuracy_m": 0.05,
    "float_max_accuracy_m": 0.2
  },
  "resumed_after_restart": false,
  "simulated": true,
  "track_from": 0,
  "track": []
}
```

Recording, with one sample skipped as too close and the latest sample rejected as RTK float
(`since=2`):

```http
GET /api/v2/teach/status?since=2
```

HTTP 200:
```json
{
  "state": "recording",
  "recording_id": "20261123T000113-ca2ea5",
  "kind": "boundary",
  "name": "Back lawn",
  "started_at": "2026-11-23T00:01:13.036349+00:00",
  "updated_at": "2026-11-23T00:01:13.043280+00:00",
  "points": 3,
  "float_points": 0,
  "distance_m": 20.0,
  "skipped_close": 1,
  "rejected": {
    "total": 1,
    "reasons": {
      "no_position": 0,
      "stale": 0,
      "no_fix": 0,
      "rtk_float": 1,
      "accuracy": 0,
      "accuracy_unknown": 0
    }
  },
  "last_rejection": {
    "reason": "rtk_float",
    "detail": "RTK float: the point was not recorded.",
    "at": "2026-11-23T00:01:13.043294+00:00"
  },
  "fix": {
    "rtk_status": "RTK_FLOAT",
    "fix_state": "fresh",
    "accuracy_m": 0.14,
    "age_s": 0.1,
    "stale": false,
    "quality": "rejected",
    "detail": "RTK float: points are not being recorded."
  },
  "warning": "RTK float: points are not being recorded. Wait for RTK fixed or stop.",
  "settings": {
    "allow_float": false,
    "min_spacing_m": 0.25,
    "max_accuracy_m": 0.05,
    "float_max_accuracy_m": 0.2
  },
  "resumed_after_restart": false,
  "simulated": false,
  "track_from": 2,
  "track": [
    [
      52.00007194572847,
      5.000175288851155,
      "fixed"
    ]
  ]
}
```

`fix` and `warning` for a stale position (excerpt of a real status):

```http
GET /api/v2/teach/status
```

HTTP 200 (excerpt: state, fix, warning, last_rejection):
```json
{
  "state": "recording",
  "fix": {
    "rtk_status": "RTK_FIXED",
    "fix_state": "fresh",
    "accuracy_m": 0.02,
    "age_s": 4.2,
    "stale": true,
    "quality": "rejected",
    "detail": "The GPS position is stale (4.2 s old): points are not being recorded."
  },
  "warning": "The GPS position is stale (4.2 s old): points are not being recorded. Wait for a better fix or stop.",
  "last_rejection": {
    "reason": "stale",
    "detail": "The GPS position is stale (4.2 s old): the point was not recorded.",
    "at": "2026-11-23T00:01:13.145740+00:00"
  }
}
```

`fix.quality`: `ok` (would be stored), `float` (stored and flagged), `rejected`, `none` (no
position). While idle or paused the sentence ends "a recording would not store points now"
and is judged with the default settings (idle) or the recording's own (paused).

`simulated` is true when the live fix is the simulator's (or, with no fix at all, when
`SIM_MODE=1`).

### 5.2 `POST /api/v2/teach/start`

```http
POST /api/v2/teach/start
{"kind": "boundary", "name": "Back lawn", "allow_float": false, "min_spacing_m": 0.25, "max_accuracy_m": 0.05}
```

HTTP 200:
```json
{
  "state": "recording",
  "recording_id": "20261123T000113-ca2ea5",
  "kind": "boundary",
  "name": "Back lawn",
  "started_at": "2026-11-23T00:01:13.036349+00:00",
  "updated_at": "2026-11-23T00:01:13.036349+00:00",
  "points": 0,
  "float_points": 0,
  "distance_m": 0.0,
  "skipped_close": 0,
  "rejected": {
    "total": 0,
    "reasons": {
      "no_position": 0,
      "stale": 0,
      "no_fix": 0,
      "rtk_float": 0,
      "accuracy": 0,
      "accuracy_unknown": 0
    }
  },
  "last_rejection": null,
  "fix": {
    "rtk_status": null,
    "fix_state": null,
    "accuracy_m": null,
    "age_s": null,
    "stale": false,
    "quality": "none",
    "detail": "No GPS position: points are not being recorded."
  },
  "warning": "No GPS position: points are not being recorded. Wait for a better fix or stop.",
  "settings": {
    "allow_float": false,
    "min_spacing_m": 0.25,
    "max_accuracy_m": 0.05,
    "float_max_accuracy_m": 0.2
  },
  "resumed_after_restart": false,
  "simulated": true,
  "track_from": 0,
  "track": []
}
```

A second start while a recording is active:

```http
POST /api/v2/teach/start
{"kind": "path", "name": "Other"}
```

HTTP 409:
```json
{
  "detail": "The recording 'Back lawn' is recording. Save or discard it before starting another."
}
```

Bad input:

```http
POST /api/v2/teach/start
{"kind": "boundary", "name": "", "min_spacing_m": 9}
```

HTTP 422:
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "name"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    },
    {
      "type": "less_than_equal",
      "loc": [
        "body",
        "min_spacing_m"
      ],
      "msg": "Input should be less than or equal to 5",
      "input": 9,
      "ctx": {
        "le": 5.0
      }
    }
  ]
}
```

`name` is stripped; a blank name is 422.

### 5.3 `POST /api/v2/teach/pause | resume | stop | discard`

No body. Each returns the TeachStatus (same shape as above).

| Route | Allowed from | Effect |
|---|---|---|
| `pause` | recording | sampling stops, track kept |
| `resume` | paused | sampling continues the same track; clears `resumed_after_restart` |
| `stop` | recording, paused | state `stopped`, kept for review |
| `discard` | recording, paused, stopped | the active recording's files are deleted; state `idle` |

Otherwise 409:

```http
POST /api/v2/teach/pause
```

HTTP 409:
```json
{
  "detail": "Cannot pause: the recording is paused."
}
```

After a backend restart during a recording (state was recording or paused), the first status:

```http
GET /api/v2/teach/status
```

HTTP 200:
```json
{
  "state": "paused",
  "recording_id": "20261123T000113-ca2ea5",
  "kind": "boundary",
  "name": "Back lawn",
  "started_at": "2026-11-23T00:01:13.036349+00:00",
  "updated_at": "2026-11-23T00:01:13.050528+00:00",
  "points": 3,
  "float_points": 0,
  "distance_m": 20.0,
  "skipped_close": 1,
  "rejected": {
    "total": 1,
    "reasons": {
      "no_position": 0,
      "stale": 0,
      "no_fix": 0,
      "rtk_float": 1,
      "accuracy": 0,
      "accuracy_unknown": 0
    }
  },
  "last_rejection": {
    "reason": "rtk_float",
    "detail": "RTK float: the point was not recorded.",
    "at": "2026-11-23T00:01:13.043294+00:00"
  },
  "fix": {
    "rtk_status": null,
    "fix_state": null,
    "accuracy_m": null,
    "age_s": null,
    "stale": false,
    "quality": "none",
    "detail": "No GPS position: a recording would not store points now."
  },
  "warning": "The backend restarted during this recording. It is paused: resume to continue the same track, or stop.",
  "settings": {
    "allow_float": false,
    "min_spacing_m": 0.25,
    "max_accuracy_m": 0.05,
    "float_max_accuracy_m": 0.2
  },
  "resumed_after_restart": true,
  "simulated": true,
  "track_from": 99,
  "track": []
}
```

### 5.4 `GET /api/v2/teach/recordings`

```http
GET /api/v2/teach/recordings
```

HTTP 200:
```json
{
  "recordings": [
    {
      "id": "20261123T000113-ca2ea5",
      "kind": "boundary",
      "name": "Back lawn",
      "state": "stopped",
      "points": 5,
      "float_points": 0,
      "distance_m": 39.0,
      "started_at": "2026-11-23T00:01:13.036349+00:00",
      "stopped_at": "2026-11-23T00:01:13.057538+00:00",
      "saved": null
    }
  ]
}
```

### 5.5 `GET /api/v2/teach/recordings/{id}`

```http
GET /api/v2/teach/recordings/20261123T000113-ca2ea5
```

HTTP 200:
```json
{
  "id": "20261123T000113-ca2ea5",
  "kind": "boundary",
  "name": "Back lawn",
  "state": "stopped",
  "points": 5,
  "float_points": 0,
  "distance_m": 39.0,
  "started_at": "2026-11-23T00:01:13.036349+00:00",
  "stopped_at": "2026-11-23T00:01:13.057538+00:00",
  "saved": null,
  "track": [
    [
      52.0,
      5.0,
      "fixed"
    ],
    [
      52.0,
      5.000175288851155,
      "fixed"
    ],
    [
      52.00007194572847,
      5.000175288851155,
      "fixed"
    ],
    [
      52.00007194572847,
      5.0,
      "fixed"
    ],
    [
      52.000008993216056,
      5.0,
      "fixed"
    ]
  ]
}
```

```http
GET /api/v2/teach/recordings/nope
```

HTTP 404:
```json
{
  "detail": "Recording not found"
}
```

### 5.6 `POST /api/v2/teach/recordings/{id}/review`

Body `{"simplify_tolerance_m": 0.10, "close": true}` (both optional). Changes nothing.

A good boundary:

```http
POST /api/v2/teach/recordings/20261123T000113-ca2ea5/review
{"simplify_tolerance_m": 0.1, "close": true}
```

HTTP 200:
```json
{
  "recording_id": "20261123T000113-ca2ea5",
  "kind": "boundary",
  "simplify_tolerance_m": 0.1,
  "raw_points": 5,
  "outliers_removed": 0,
  "points": 5,
  "float_points": 0,
  "geometry": [
    [
      52.0,
      5.0
    ],
    [
      52.0,
      5.000175288851155
    ],
    [
      52.00007194572847,
      5.000175288851155
    ],
    [
      52.00007194572847,
      5.0
    ],
    [
      52.000008993216056,
      5.0
    ]
  ],
  "closing_gap_m": 1.0,
  "closing_segment": [
    [
      52.000008993216056,
      5.0
    ],
    [
      52.0,
      5.0
    ]
  ],
  "area_m2": 96.0,
  "perimeter_m": 40.0,
  "length_m": null,
  "problems": [],
  "can_save": true
}
```

A figure-eight (exclusion), with the crossing location:

```http
POST /api/v2/teach/recordings/20261123T000113-4e5bb3/review
{}
```

HTTP 200:
```json
{
  "recording_id": "20261123T000113-4e5bb3",
  "kind": "exclusion",
  "simplify_tolerance_m": 0.1,
  "raw_points": 4,
  "outliers_removed": 0,
  "points": 4,
  "float_points": 0,
  "geometry": [
    [
      52.00001798643212,
      5.000029214808526
    ],
    [
      52.00005395929635,
      5.0000876444255775
    ],
    [
      52.00001798643212,
      5.0000876444255775
    ],
    [
      52.00005395929635,
      5.000029214808526
    ]
  ],
  "closing_gap_m": 4.0,
  "closing_segment": [
    [
      52.00005395929635,
      5.000029214808526
    ],
    [
      52.00001798643212,
      5.000029214808526
    ]
  ],
  "area_m2": 0.0,
  "perimeter_m": 19.314,
  "length_m": null,
  "problems": [
    {
      "code": "self_intersection",
      "message": "The exclusion crosses itself. Record it again without crossing the track.",
      "where": [
        52.00003597286424,
        5.000058429617051
      ],
      "blocking": true
    },
    {
      "code": "area_too_small",
      "message": "The enclosed area is 0.00 m2; the minimum is 4 m2.",
      "where": null,
      "blocking": true
    }
  ],
  "can_save": false
}
```

An exclusion that is not inside the boundary:

```http
POST /api/v2/teach/recordings/20261123T000113-30af9a/review
{}
```

HTTP 200 (excerpt: kind, area_m2, problems, can_save):
```json
{
  "kind": "exclusion",
  "area_m2": 12.0,
  "problems": [
    {
      "code": "outside_boundary",
      "message": "The exclusion zone is not completely inside the mowing boundary.",
      "where": [
        52.00001798643212,
        5.000204503659681
      ],
      "blocking": true
    }
  ],
  "can_save": false
}
```

A recording that is not stopped (preview):

```http
POST /api/v2/teach/recordings/20261123T000113-ca2ea5/review
{}
```

HTTP 200 (excerpt: points, area_m2, closing_gap_m, problems, can_save):
```json
{
  "points": 5,
  "area_m2": 96.0,
  "closing_gap_m": 1.0,
  "problems": [
    {
      "code": "still_recording",
      "message": "This recording is not stopped yet. This is a preview; stop it to save.",
      "where": null,
      "blocking": true
    }
  ],
  "can_save": false
}
```

A path:

```http
POST /api/v2/teach/recordings/20261123T000113-419d25/review
{}
```

HTTP 200:
```json
{
  "recording_id": "20261123T000113-419d25",
  "kind": "path",
  "simplify_tolerance_m": 0.1,
  "raw_points": 5,
  "outliers_removed": 0,
  "points": 4,
  "float_points": 0,
  "geometry": [
    [
      52.000008993216056,
      5.000014607404263
    ],
    [
      52.000008993216056,
      5.000043822212789
    ],
    [
      52.00005845590439,
      5.000043822212789
    ],
    [
      52.00005845590439,
      5.000131466638367
    ]
  ],
  "closing_gap_m": null,
  "closing_segment": null,
  "area_m2": null,
  "perimeter_m": null,
  "length_m": 13.5,
  "problems": [],
  "can_save": true
}
```

Field notes:

- `geometry` is the simplified track. A ring is **not** repeated at the end.
- `points` is the number of points in `geometry`; `raw_points` is what was stored.
- `float_points` counts the stored float points that survive outlier removal, **not only those
  left after simplification**: a float point that was simplified away still shaped the line.
- `closing_gap_m`, `closing_segment`, `area_m2`, `perimeter_m` are `null` for a path;
  `length_m` is `null` for a boundary or exclusion.
- `close: true`: the last point is joined to the first; `closing_segment` is that segment when
  the gap is within `max_closing_gap_m`. `close: false`: no segment is offered, and the ends
  must already meet within 0.5 m, else `gap_too_large`.
- `can_save` is true when no problem is blocking.

Problem codes:

| Code | Blocking | Applies to | Meaning |
|---|---|---|---|
| `still_recording` | yes | all | the recording is recording or paused; this is a preview |
| `too_few_points` | yes | all | fewer than 3 points (boundary, exclusion) or 2 (path), before or after simplification |
| `float_points` | **no** | all | some points were recorded with RTK float |
| `gap_too_large` | yes | boundary, exclusion | the ends are further apart than the limit; `where` is the last point |
| `self_intersection` | yes | boundary, exclusion | the ring crosses or touches itself; `where` is the first crossing along the track |
| `area_too_small` | yes | boundary, exclusion | area below 4.0 m2 |
| `no_boundary` | yes | exclusion, path | no boundary on the map, or the saved map could not be read |
| `outside_boundary` | yes | exclusion, path | not completely inside one boundary; `where` is the first vertex outside or the first crossing |
| `inside_exclusion` | yes | path | the path enters or touches an exclusion zone; `where` is where |
| `overlaps_zone` | yes | boundary, exclusion | **added code, not in the first contract**: a new boundary overlaps an existing boundary, or a new exclusion overlaps an existing exclusion |

A path may cross itself and need not close.

### 5.7 `POST /api/v2/teach/recordings/{id}/save`

Body `{"simplify_tolerance_m": 0.10, "close": true, "name": null}` (all optional; `name` defaults
to the recording's name). The review is run again with these values and that geometry is what
is saved.

```http
POST /api/v2/teach/recordings/20261123T000113-ca2ea5/save
{"simplify_tolerance_m": 0.1, "close": true, "name": "Back lawn"}
```

HTTP 200:
```json
{
  "saved": {
    "type": "zone",
    "id": "teach-20261123T000113-ca2ea5",
    "name": "Back lawn"
  },
  "review": {
    "recording_id": "20261123T000113-ca2ea5",
    "kind": "boundary",
    "simplify_tolerance_m": 0.1,
    "raw_points": 5,
    "outliers_removed": 0,
    "points": 5,
    "float_points": 0,
    "geometry": [
      [
        52.0,
        5.0
      ],
      [
        52.0,
        5.000175288851155
      ],
      [
        52.00007194572847,
        5.000175288851155
      ],
      [
        52.00007194572847,
        5.0
      ],
      [
        52.000008993216056,
        5.0
      ]
    ],
    "closing_gap_m": 1.0,
    "closing_segment": [
      [
        52.000008993216056,
        5.0
      ],
      [
        52.0,
        5.0
      ]
    ],
    "area_m2": 96.0,
    "perimeter_m": 40.0,
    "length_m": null,
    "problems": [],
    "can_save": true
  }
}
```

A blocking problem (nothing is written):

```http
POST /api/v2/teach/recordings/20261123T000113-30af9a/save
{"simplify_tolerance_m": 0.1}
```

HTTP 422:
```json
{
  "detail": {
    "message": "The recording cannot be saved. The exclusion zone is not completely inside the mowing boundary.",
    "problems": [
      {
        "code": "outside_boundary",
        "message": "The exclusion zone is not completely inside the mowing boundary.",
        "where": [
          52.00001798643212,
          5.000204503659681
        ],
        "blocking": true
      }
    ]
  }
}
```

Not stopped, or already saved:

```http
POST /api/v2/teach/recordings/20261123T000113-ca2ea5/save
{"simplify_tolerance_m": 0.1}
```

HTTP 409:
```json
{
  "detail": "This recording is already saved."
}
```

### 5.8 `DELETE /api/v2/teach/recordings/{id}`

```http
DELETE /api/v2/teach/recordings/20261123T000113-30af9a
```

HTTP 200:
```json
{
  "deleted": "20261123T000113-30af9a"
}
```

```http
DELETE /api/v2/teach/recordings/20261123T000113-0c0676
```

HTTP 409:
```json
{
  "detail": "Cannot delete: the recording is recording. Use discard, or stop it."
}
```

A stopped (unsaved) recording may be deleted this way too; the service then returns to idle.

## 6. Post-processing (`teach_geometry.py`, `teach_review.py`)

All metric work is done in a local equirectangular frame around the track centroid, in plain
Python. Order: outliers out, Douglas-Peucker, then measurements and checks.

1. **Outliers** (`reject_outliers`). An interior point is removed when BOTH the jump from the
   previous kept point and the jump to the next point are longer than 1 m AND both imply a speed
   above 5 m/s (the point's time is the receiver's time of the fix when it gave one, else the time
   it was stored). When a timestamp is missing, a point is removed only when both jumps and its
   distance from the line between its neighbours exceed 10 m. The first and last point are never
   removed, and two bad points in a row are not caught: it removes isolated spikes only.
2. **Simplification** (`douglas_peucker`), tolerance in metres. Tolerance 0 returns the input.
   First and last point are always kept.
3. **Closing** (boundary, exclusion): gap between the last and first point, see `close` above.
4. **Self-intersection** (`first_self_intersection`): every pair of non-neighbouring edges of
   the closed ring, including the closing edge; touching counts. O(n^2) on the simplified ring.
5. **Area and perimeter** (shoelace), of the closed ring.
6. **Containment**. Point-in-polygon is `nav.geoutils.point_in_polygon`, called with local
   metres (called with degrees, its fixed on-edge tolerance would count a point about a metre
   outside a 10 m edge as inside). Edges are checked for crossings as well, so a leg between two
   inside vertices that cuts across a notch is caught. The map's rings come from
   `nav.zone_coverage.load_zone_rings()`, the same reader the mission start gate uses.
   - An exclusion must lie inside ONE boundary ring.
   - A path must lie inside ONE boundary ring and must not enter or touch any exclusion.
   - With several boundaries the mission gate allows their union; this check is stricter (one
     ring), which only matters when two boundaries touch.

`nav.geofence_validator` is not used: it needs shapely.

## 7. Persistence

`<LAWNBERRY_DATA_DIR>/teach/<recording_id>/` (`./data/teach/...` when the variable is unset).
The files after the example session:

```
map_configuration_v2.json
planning_jobs_v2.json
teach/20261123T000113-021a67/header.json
teach/20261123T000113-021a67/points.jsonl
teach/20261123T000113-419d25/header.json
teach/20261123T000113-419d25/points.jsonl
teach/20261123T000113-ca2ea5/header.json
teach/20261123T000113-ca2ea5/points.jsonl
```

`header.json` (rewritten atomically, temp file plus rename, on every state change):

```json
{
  "id": "20261123T000113-ca2ea5",
  "kind": "boundary",
  "name": "Back lawn",
  "state": "saved",
  "started_at": "2026-11-23T00:01:13.036349+00:00",
  "updated_at": "2026-11-23T00:01:13.068944+00:00",
  "stopped_at": "2026-11-23T00:01:13.057538+00:00",
  "settings": {
    "allow_float": false,
    "min_spacing_m": 0.25,
    "max_accuracy_m": 0.05,
    "float_max_accuracy_m": 0.2
  },
  "points": 5,
  "float_points": 0,
  "distance_m": 38.99998071338702,
  "skipped_close": 1,
  "rejected": {
    "total": 1,
    "reasons": {
      "no_position": 0,
      "stale": 0,
      "no_fix": 0,
      "rtk_float": 1,
      "accuracy": 0,
      "accuracy_unknown": 0
    }
  },
  "last_rejection": {
    "reason": "rtk_float",
    "detail": "RTK float: the point was not recorded.",
    "at": "2026-11-23T00:01:13.043294+00:00"
  },
  "resumed_after_restart": false,
  "saved": {
    "type": "zone",
    "id": "teach-20261123T000113-ca2ea5",
    "name": "Back lawn"
  }
}
```

`points.jsonl` (append-only, one stored point per line, flushed per point; first two lines):

```
{"i":0,"lat":52.0,"lon":5.0,"q":"fixed","acc":0.02,"t":"2027-01-15T08:00:00+00:00"}
{"i":1,"lat":52.0,"lon":5.000175288851155,"q":"fixed","acc":0.02,"t":"2027-01-15T08:01:00+00:00"}
```

- A point is on disk before it is counted. There is no fsync: a power cut can lose what the
  operating system had not written yet; a backend crash loses at most the point being written.
- A torn last line (crash mid-write) is dropped on load and trimmed off the file, so the next
  point starts on a clean line.
- After a crash `points`, `float_points` and `distance_m` are recomputed from `points.jsonl`.
  `skipped_close`, `rejected` and `last_rejection` are only as fresh as the last state change.
- On start-up (`TeachService.startup()`, also run lazily by the first request) a recording found
  in state recording or paused becomes **PAUSED** with `resumed_after_restart: true`. Nothing
  samples until `POST /resume`. A recording found stopped stays stopped and active.

## 8. What a save writes

### 8.1 Boundary or exclusion: a zone in the map configuration

The zone is **added** to `zones` of `map_configuration_v2.json` in the format the map editor
uses: GeoJSON polygon, `[lng, lat]`, ring repeated at the end. Its `zone_id` is
`teach-<recording_id>`. Everything else in the configuration is kept. The map after saving a
boundary and an exclusion:

```http
GET /api/v2/map/configuration
```

HTTP 200 (excerpt: zones, updated_by):
```json
{
  "zones": [
    {
      "zone_id": "teach-20261123T000113-ca2ea5",
      "zone_type": "boundary",
      "name": "Back lawn",
      "geometry": {
        "type": "Polygon",
        "coordinates": [
          [
            [
              5.0,
              52.0
            ],
            [
              5.000175288851155,
              52.0
            ],
            [
              5.000175288851155,
              52.00007194572847
            ],
            [
              5.0,
              52.00007194572847
            ],
            [
              5.0,
              52.000008993216056
            ],
            [
              5.0,
              52.0
            ]
          ]
        ]
      },
      "last_modified": "2026-11-23T00:01:13.068710+00:00",
      "source": "teach"
    },
    {
      "zone_id": "teach-20261123T000113-021a67",
      "zone_type": "exclusion",
      "name": "Pond",
      "geometry": {
        "type": "Polygon",
        "coordinates": [
          [
            [
              5.000058429617051,
              52.00001798643212
            ],
            [
              5.000102251829841,
              52.00001798643212
            ],
            [
              5.000102251829841,
              52.000044966080296
            ],
            [
              5.000058429617051,
              52.000044966080296
            ],
            [
              5.000058429617051,
              52.00001798643212
            ]
          ]
        ]
      },
      "last_modified": "2026-11-23T00:01:13.107607+00:00",
      "source": "teach"
    }
  ],
  "updated_by": "teach"
}
```

Rules read from the code, not invented:

- The backend has **no "one boundary" rule**: `zones` may hold several boundary zones, the
  coverage planner and the mission gate use all of them, and the map route's PUT refuses
  polygons that overlap. So a taught boundary is added, never replaces one, and a boundary that
  overlaps an existing boundary is refused (`overlaps_zone`). To re-teach a boundary, remove the
  old one in the map editor first.
- The dashboard's map store keeps ONE boundary (`boundary_zone`; with several it shows the last
  and writes only that one back on its next save). A second, non-overlapping taught boundary
  would therefore be dropped by the next map-editor save. That is the dashboard's rule.
- The zone is written with the map router's `get_map_configuration()` and its public
  `save_config()`, which raises `OSError` when the file cannot be written (the route's own
  `_save_config()` swallows that, so teach no longer uses it). The public `PUT /api/v2/map/configuration` handler
  is **not** used: where shapely is installed its overlap rule (`_find_overlaps`) rejects any
  exclusion that lies inside a boundary with `GEOMETRY_OVERLAP`, i.e. every valid exclusion.

### 8.2 Path: a planning job that carries waypoints

```http
POST /api/v2/teach/recordings/20261123T000113-419d25/save
{"simplify_tolerance_m": 0.1}
```

HTTP 200 (excerpt: saved):
```json
{
  "saved": {
    "type": "job",
    "id": "teach-20261123T000113-419d25",
    "name": "To the shed"
  }
}
```

The job as `GET /api/v2/planning/jobs` returns it:

```http
GET /api/v2/planning/jobs
```

HTTP 200:
```json
[
  {
    "id": "teach-20261123T000113-419d25",
    "name": "To the shed",
    "schedule": null,
    "zones": [
      "teach-path:20261123T000113-419d25"
    ],
    "priority": 1,
    "enabled": true,
    "created_at": "2026-11-23T00:01:13.119641+00:00",
    "kind": "taught_path",
    "teach_recording_id": "20261123T000113-419d25",
    "length_m": 13.5,
    "waypoints": [
      {
        "lat": 52.000008993216056,
        "lon": 5.000014607404263,
        "blade_on": false,
        "speed": 50
      },
      {
        "lat": 52.000008993216056,
        "lon": 5.000043822212789,
        "blade_on": false,
        "speed": 50
      },
      {
        "lat": 52.00005845590439,
        "lon": 5.000043822212789,
        "blade_on": false,
        "speed": 50
      },
      {
        "lat": 52.00005845590439,
        "lon": 5.000131466638367,
        "blade_on": false,
        "speed": 50
      }
    ]
  }
]
```

The job file is written with `planning.save_jobs()` (public; raises `OSError` on a failed
write) after `planning.load_jobs()`.

**Starting it (changed 2026-11-23):**

- `POST /api/v2/planning/jobs/{id}/start` **drives the taught path.** A job that carries a
  `waypoints` key is started as that path: `planning_job_action` passes `job["waypoints"]` and
  the job's name to `AutonomyService.start(zone_ids, waypoints=..., name=...)`, which builds
  `MissionWaypoint`s from them and calls the existing `MissionService.create_mission` +
  `start_mission`. No gate was added or bypassed: the start is refused, with the mission
  service's own reason, when the E-stop is latched (`estop`), something else is driving
  (`another_mission_active`), the tractor is not authorised (`not_authorized`), the engine is
  not marked running (`engine_not_running`), the position is not RTK fixed
  (`position_unavailable`), there is no valid heading (`heading_unavailable`), or any leg
  (including the transit from where the mower is to the first waypoint) leaves the saved
  boundary less the 0.5 m containment margin or touches an exclusion zone (`geofence`). While
  it drives, the per-tick fence, the fix gate and the blade-off-on-hold rule apply as for any
  mission (`docs/heading-and-fix-rules.md`). Blade off, speed 50, as saved.
- `waypoints` present but empty, null, not a list, or not `MissionWaypoint`-shaped, or a
  `kind: taught_path` job that has lost its `waypoints` key: the start is `rejected`. A path
  job never falls back to a coverage mow of `zones` (the `teach-path:<id>` token in `zones` is
  kept as a second guard for anything that reads only `zones`).
- A refused start leaves no mission behind and leaves the job's `status` as it was;
  `last_action` records the reason. Pause, resume and cancel are the planning job's usual
  actions.
- `POST /api/v2/missions/create` + `POST /api/v2/missions/{id}/start` with the job's waypoints
  still works and is the same gated start.
- Missions live in memory: the mission is gone after a backend restart, the job is not.
- Nothing else starts a job: schedules only remind (`api/routers/schedules.py`), and
  `POST /api/v2/navigation/start` takes zones only. The planning start route is the one
  caller that passes waypoints.
- **The margin:** the review at save checks the path against the boundary as drawn; the
  mission start checks it against the boundary shrunk by `geofence_margin_m` (0.5 m). A path
  taught within half a metre of the boundary therefore saves and is then refused at start with
  `geofence` (refused, not latched: nothing moves). Teach the path at least 0.5 m inside, or
  lower the margin. The review does not warn about this yet.

The `autonomy` part of the answer to an accepted start (shape as asserted in the SIM test
`tests/unit/test_nav_sim_scenarios.py`; the id is a UUID):

```json
{
  "autonomy": {
    "status": "started",
    "mode": "autonomous",
    "mission_id": "<uuid>",
    "waypoint_count": 3
  }
}
```

Tests: `test_a_taught_path_starts_through_the_planning_route_and_is_driven` (saved by
`teach_store.save_path_as_job`, started by the planning route, driven to its last waypoint by
the real mission loop on a simulated plant), `test_every_mission_gate_refuses_a_taught_path_too`,
`test_a_taught_path_with_a_leg_outside_the_boundary_is_refused`,
`test_a_job_with_unusable_waypoints_is_refused_and_never_mows_its_zones`. The dashboard's
"Planning cannot run a taught path" notice was removed with them.

## 9. Unverified

Nothing here was recorded from a real mower. SIM and mocks only. In particular:

- No real drive: the track of a real RTK receiver on the moving mower (noise, antenna offset
  from the mower's edge or cutting deck, multipath near buildings and trees) has not been seen.
  The recorded line is the antenna's path, not the deck's edge; no offset is applied.
- The default limits (0.05 m accuracy, 0.25 m spacing, 5 m closing gap, 5 m/s outlier speed,
  0.20 m float limit) are reasoned, not tuned on real data. Without NMEA GST sentences the
  driver reports a nominal 0.03 m for RTK fixed and 0.20 m for RTK float, so `accuracy` only
  discriminates on a receiver that sends GST.
- The live provider path (`app.state.sensor_manager` -> `gps.read_gps()` at 5 Hz alongside the
  navigation feed and the telemetry loop) was exercised with a fake sensor manager only.
- Behaviour when RTK corrections drop mid-drive, and how long a fixed solution takes to come
  back, on the real NTRIP / base-station link.
- Disk behaviour on the Pi's SD card (write latency of one small append per stored point at up
  to 5 Hz; power loss without fsync).
- A real backend restart under systemd during a recording (only a second service instance on
  the same directory was tested).
- Running a saved path: started and driven in SIM only (a kinematic plant under the real
  mission loop). Never on the mower. The recorded line is the antenna's path, and the mission
  drives the antenna back along it with a 0.5 m waypoint tolerance: how closely the deck
  repeats the taught line is unmeasured.
- The dashboard against these routes (built in parallel).
