# Backend state additions (2026-11-22)

For the frontend. Everything here is **additive**: no existing field or route was renamed or
removed. The examples were produced by calling the code in SIM
(`TractorControlService`, the FastAPI app through `httpx.ASGITransport`, the telemetry hub), not
written by hand. Nothing here was validated on hardware.

Tests: `tests/unit/test_tractor_state_honesty.py`, `tests/unit/test_mission_reasons.py`,
`tests/unit/test_power_telemetry_honesty.py`, `tests/unit/test_global_rate_limiter.py`,
`tests/unit/test_stop_path_review.py`, `tests/integration/test_autonomy.py`, and for section 10
`tests/unit/test_stop_path_table.py`, `tests/unit/test_one_driver.py`,
`tests/unit/test_gate_states.py`, `tests/unit/test_dir_overrides.py`, and for section 11
`tests/unit/test_stop_path_stall.py`, `tests/unit/test_stop_path_stall_paths.py`,
`tests/unit/test_fix_loss.py`.

Section 10 (second review, same day) changes some behaviour described in sections 1 to 8; those
sections are corrected in place and section 10 lists what changed. Section 11 (third review, same
day) does the same; the examples above it that it changes are corrected in place.

## 1. Tractor state: `GET /api/v2/tractor/state` and WebSocket `telemetry.tractor`

Same object in both places (`telemetry.tractor` wraps it as `{"tractor": <state>, "source": ...}`).

### New fields

| Field | Type | Meaning |
|---|---|---|
| `interlocks` | `TractorInterlock[]` | Every gate the service enforces, evaluated at read time by the code that refuses the commands. Use this instead of deriving interlocks in the client. |
| `tilt` | `TiltStatus` | Roll/pitch as the tilt cutoff sees them, with their source and the configured limit. |
| `tilt_protection_active` | `bool` | Same value as `tilt.tilt_protection_active`. `false` means a rollover will NOT drop the blade. |
| `engine_state` | `"off" \| "cranking" \| "assumed_running"` | The engine mark without the claim. Derived from `engine` (`off`/`starting`/`running`, unchanged). |
| `engine_run_sensor` | `bool`, always `false` | Nothing measures whether the engine runs. Never show "running" as a fact. |
| `engine_kill_output` | `bool`, always `false` | Nothing can stop the engine from software. |
| `min_crank_s` | `float` | A release sooner than this is a tap (`too_short`). `config/tractor.yaml` `relays.starter.min_crank_s`, default 0.5. |
| `max_crank_s` | `float` | Starter relay drops after this in any case. |
| `keepalive_timeout_s` | `float` | Starter relay drops if no keepalive arrives within this. |
| `rest_s` | `float` | Rest enforced between cranks. |
| `rest_remaining_s` | `float` | Seconds until the starter may be cranked again; 0 when it may. |

Existing fields that are unchanged: `engine`, `engine_running` (still `engine == "running"`,
i.e. `engine_state == "assumed_running"`), `interlock_reason` (the last refusal string),
`crank_end_reason`, `last_updated`, and the rest.

### `TractorInterlock`

| Field | Type | Meaning |
|---|---|---|
| `id` | string | Stable id, see the table below. |
| `label` | string | Short operator label. |
| `state` | `"met" \| "unmet" \| "inactive"` | **The authoritative field.** `inactive` = the protection is not working or is switched off in config; it gates nothing. |
| `met` | bool | `state == "met"`. `false` for both `unmet` and `inactive`. |
| `blocks` | string[] | Commands refused while this item is `unmet`. Empty while `inactive`. Listed also while `met` (what it would block). |
| `detail` | string | One sentence. While `unmet` it is the string the refused command returns in `reason`, except for `estop_clear` and `authorized`, whose detail also says what is still accepted (their `reason` strings stay `"emergency stop active"` and `"motors not authorized"`). |

Command names used in `blocks`: `levers` (left-lever, right-lever, command: **motion beyond
neutral**, i.e. a lever beyond ±0.05), `throttle` (**above idle**, i.e. > 0.01), `blade_on` (blade
with `engaged: true`), `starter` (starter/start, and it ends a running crank), `authorize`,
`clear_emergency`. Safe-direction commands (levers to neutral, throttle to idle, blade off,
starter stop, stop-engine, revoke, emergency-stop) are never blocked by any gate, latched or not,
and never appear. A lever inside ±0.05 is written as exactly neutral and a throttle at or below
0.01 as exactly idle.

Representation chosen for a protection that is not working: **`state: "inactive"`, `met: false`,
`blocks: []`**. A UI should render three states, not two: `inactive` is a warning, not a pass.

| `id` | Blocks | Met when | Notes |
|---|---|---|---|
| `platform_enabled` | all six | `enabled: true` in `config/tractor.yaml` | Enforced by the routes (HTTP 503), not by the service. |
| `estop_clear` | `levers`, `throttle`, `blade_on`, `starter`, `authorize` | the shared E-stop latch is clear | `POST /tractor/authorize` answers 409 while latched. Neutral levers and idle throttle are still accepted while latched, so neutral can be sent again after a stop that was only partly confirmed. |
| `authorized` | `levers`, `throttle`, `blade_on`, `starter` | `authorized` is true | Gates motion: a lever command off neutral (beyond ±0.05) and a throttle command above idle (> 0.01) are refused with `"motors not authorized"`. Levers to neutral and throttle to idle are the safe direction and are never refused by any gate. `POST /tractor/revoke` also writes both levers to neutral, the throttle to idle and the blade off (500 if a write is not confirmed), and pauses a running mission / halts the AI loop before it returns. An E-stop revokes authorisation and clearing it does not restore it, so nothing moves after a clear until the operator authorises again. |
| `stop_confirmed` | `levers`, `throttle`, `blade_on`, `starter` | no stop is running and the last stop confirmed every output it wrote | Section 11. Unmet from the moment any stop is requested until neutral / idle / off has landed; `detail` names the outputs still unconfirmed. The service keeps re-asserting them. Refusal `reason`: `"stop not confirmed"`. |
| `blade_off` | `starter` | blade/PTO off | `inactive` if `require_blade_off_to_start: false`. |
| `levers_neutral` | `starter` | both levers within ±0.05 | `inactive` if `require_levers_neutral_to_start: false`. |
| `crank_rest` | `starter` | `rest_remaining_s == 0` | |
| `engine_running` | `blade_on` | `engine == "running"` (assumed) | `inactive` if `require_engine_running_for_blade: false`. |
| `not_reversing` | `blade_on` | not both levers back | `inactive` if `disengage_blade_in_reverse: false`. Entering reverse also drops an engaged blade. |
| `tilt` | `clear_emergency`, `authorize` | no active tilt interlock | A tilt trips the shared E-stop (which is what refuses commands) and holds the clear and the authorise. `inactive` with detail `tilt sensor not reading — tilt protection inactive` when no fresh reading exists. |
| `obstacle` | `clear_emergency`, `authorize` | no active `obstacle_detected` interlock | Says only whether an obstacle stop is being held, not whether obstacle sensing works (on the mower nothing raises it yet). |
| `interlock_state` | `clear_emergency`, `authorize` | the stop interlocks can be read | Unmet (`interlock_state_unavailable`) when the interlock registry raises; the clear is refused then. |

The last three are exactly the set `clear_emergency_stop()` reads; the refused clear names the
active one in its 409 `detail`.

Not in the list, on purpose: there is **no link or watchdog gate** in the service. The only link
check is the starter keepalive (`keepalive_timeout_s`); the watchdog and controller heartbeat do
not refuse commands. Nothing is reported that is not enforced.

### `TiltStatus`

| Field | Type | Meaning |
|---|---|---|
| `source` | `"real" \| "simulated" \| "unavailable"` | `unavailable` = no fresh reading; the values are null. |
| `roll_deg`, `pitch_deg` | `float \| null` | Null unless `source` is `real` or `simulated`. Never a placeholder 0.0. |
| `limit_deg` | `float \| null` | `config/limits.yaml` `tilt_threshold_degrees` (one limit for roll and pitch). Null only before startup has loaded it. |
| `age_s` | `float \| null` | Age of the reading. |
| `tilt_protection_active` | bool | True only while the safety monitor has a reading younger than 1 s. |
| `detail` | `string \| null` | Set when unavailable. |

On hardware today this is always `unavailable`: the BNO085 driver has no real read (see section 9).
In SIM, when no monitor runs (platform disabled), `source` is `simulated` with the roll/pitch the
telemetry reports and `tilt_protection_active: false`; with the monitor running it reads the same
simulated IMU.
The backend logs one WARNING at startup when that is the case.

### Example: authorised, engine off, tilt sensor not reading

```json
{
  "left_lever": 0.0,
  "right_lever": 0.0,
  "throttle": 0.0,
  "blade_engaged": false,
  "engine": "off",
  "enabled": true,
  "emergency_stop_active": false,
  "authorized": true,
  "interlock_reason": null,
  "cranking": false,
  "crank_id": 0,
  "crank_elapsed_s": 0.0,
  "last_crank_s": null,
  "crank_end_reason": null,
  "min_crank_s": 0.5,
  "max_crank_s": 5.0,
  "keepalive_timeout_s": 0.6,
  "rest_s": 10.0,
  "rest_remaining_s": 0.0,
  "engine_run_sensor": false,
  "engine_kill_output": false,
  "tilt": {
    "source": "unavailable",
    "roll_deg": null,
    "pitch_deg": null,
    "limit_deg": 30.0,
    "age_s": null,
    "tilt_protection_active": false,
    "detail": "tilt sensor not reading — tilt protection inactive"
  },
  "tilt_protection_active": false,
  "interlocks": [
    {
      "id": "platform_enabled",
      "label": "Platform enabled",
      "state": "met",
      "met": true,
      "blocks": [
        "levers",
        "throttle",
        "blade_on",
        "starter",
        "authorize",
        "clear_emergency"
      ],
      "detail": "enabled in config/tractor.yaml"
    },
    {
      "id": "estop_clear",
      "label": "E-stop clear",
      "state": "met",
      "met": true,
      "blocks": [
        "levers",
        "throttle",
        "blade_on",
        "starter",
        "authorize"
      ],
      "detail": "no emergency stop is latched"
    },
    {
      "id": "authorized",
      "label": "Authorised",
      "state": "met",
      "met": true,
      "blocks": [
        "levers",
        "throttle",
        "blade_on",
        "starter"
      ],
      "detail": "authorised: motion beyond neutral, throttle above idle, blade-on and the starter are allowed"
    },
    {
      "id": "stop_confirmed",
      "label": "Last stop confirmed",
      "state": "met",
      "met": true,
      "blocks": [
        "levers",
        "throttle",
        "blade_on",
        "starter"
      ],
      "detail": "no stop is waiting to be confirmed"
    },
    {
      "id": "blade_off",
      "label": "Blade off",
      "state": "met",
      "met": true,
      "blocks": [
        "starter"
      ],
      "detail": "blade/PTO is off"
    },
    {
      "id": "levers_neutral",
      "label": "Levers neutral",
      "state": "met",
      "met": true,
      "blocks": [
        "starter"
      ],
      "detail": "both drive levers are neutral"
    },
    {
      "id": "crank_rest",
      "label": "Starter rested",
      "state": "met",
      "met": true,
      "blocks": [
        "starter"
      ],
      "detail": "the starter may be cranked"
    },
    {
      "id": "engine_running",
      "label": "Engine marked running",
      "state": "unmet",
      "met": false,
      "blocks": [
        "blade_on"
      ],
      "detail": "engine must be running to engage blade"
    },
    {
      "id": "not_reversing",
      "label": "Not reversing",
      "state": "met",
      "met": true,
      "blocks": [
        "blade_on"
      ],
      "detail": "not in reverse"
    },
    {
      "id": "tilt",
      "label": "Tilt within limit",
      "state": "inactive",
      "met": false,
      "blocks": [],
      "detail": "tilt sensor not reading — tilt protection inactive"
    },
    {
      "id": "obstacle",
      "label": "No obstacle stop",
      "state": "met",
      "met": true,
      "blocks": [
        "clear_emergency",
        "authorize"
      ],
      "detail": "no obstacle is holding a stop"
    },
    {
      "id": "interlock_state",
      "label": "Stop interlocks readable",
      "state": "met",
      "met": true,
      "blocks": [
        "clear_emergency",
        "authorize"
      ],
      "detail": "the stop interlocks can be read"
    }
  ],
  "last_updated": "2026-11-22T10:12:34.670927Z",
  "engine_running": false,
  "engine_state": "off",
  "moving": false,
  "reversing": false
}
```

### Example: `tilt` and its interlock item with a (simulated) reading

```json
{
  "source": "simulated",
  "roll_deg": 4.0,
  "pitch_deg": -2.5,
  "limit_deg": 30.0,
  "age_s": 0.001,
  "tilt_protection_active": true,
  "detail": null
}
```

```json
{
  "id": "tilt",
  "label": "Tilt within limit",
  "state": "met",
  "met": true,
  "blocks": [
    "clear_emergency",
    "authorize"
  ],
  "detail": "within the 30° limit"
}
```

## 2. Starter

`crank_end_reason` values (existing field; new values marked):

| Value | Meaning | Engine mark afterwards |
|---|---|---|
| `released` | Operator released after at least `min_crank_s` | `running` / `assumed_running` |
| `too_short` (new) | Released before `min_crank_s`: a tap | as before the crank |
| `keepalive_timeout` | No keepalive within `keepalive_timeout_s` (link loss, closed tab) | as before the crank |
| `max_time` | `max_crank_s` reached | as before the crank |
| `emergency_stop` | E-stop during the crank | as before the crank |
| `interlock` | A gate stopped holding mid-crank (lever moved, blade engaged) | as before the crank |
| `revoked` (new; was `interlock`) | `POST /tractor/revoke` during the crank | as before the crank |
| `shutdown` (new; was `emergency_stop`) | Backend shutting down (`park()`) | as before the crank |
| `stop_engine` | `POST /tractor/stop-engine` during the crank | `off` |

The task asked for the name `estop`; the value stays `emergency_stop` because
`frontend/src/types/control.ts` at HEAD types it. `tap` and `too_short` are one value: `too_short`.

Replies of `starter/start`, `starter/keepalive`, `starter/stop` gained `engine_state`,
`engine_run_sensor`, `min_crank_s`, `rest_s`, `rest_remaining_s`.

Start reply:

```json
{
  "status": "ok",
  "cranking": true,
  "crank_id": 1,
  "crank_elapsed_s": 0.0,
  "crank_end_reason": null,
  "engine": "starting",
  "engine_state": "cranking",
  "engine_run_sensor": false,
  "min_crank_s": 0.5,
  "max_crank_s": 5.0,
  "keepalive_timeout_s": 0.6,
  "rest_s": 10.0,
  "rest_remaining_s": 0.0
}
```

Stop after 0.2 s (a tap):

```json
{
  "status": "ok",
  "cranking": false,
  "crank_id": 1,
  "crank_elapsed_s": 0.0,
  "crank_end_reason": "too_short",
  "engine": "off",
  "engine_state": "off",
  "engine_run_sensor": false,
  "min_crank_s": 0.5,
  "max_crank_s": 5.0,
  "keepalive_timeout_s": 0.6,
  "rest_s": 10.0,
  "rest_remaining_s": 10.0
}
```

State 3 s later (excerpt) and the `crank_rest` item:

```json
{
  "engine": "off",
  "engine_state": "off",
  "engine_running": false,
  "engine_run_sensor": false,
  "engine_kill_output": false,
  "cranking": false,
  "crank_end_reason": "too_short",
  "last_crank_s": 0.2,
  "min_crank_s": 0.5,
  "max_crank_s": 5.0,
  "keepalive_timeout_s": 0.6,
  "rest_s": 10.0,
  "rest_remaining_s": 7.0,
  "interlock_reason": null
}
```

```json
{
  "id": "crank_rest",
  "label": "Starter rested",
  "state": "unmet",
  "met": false,
  "blocks": [
    "starter"
  ],
  "detail": "starter resting (7.0 s left)"
}
```

Stop after 1.2 s:

```json
{
  "status": "ok",
  "cranking": false,
  "crank_id": 2,
  "crank_elapsed_s": 0.0,
  "crank_end_reason": "released",
  "engine": "running",
  "engine_state": "assumed_running",
  "engine_run_sensor": false,
  "min_crank_s": 0.5,
  "max_crank_s": 5.0,
  "keepalive_timeout_s": 0.6,
  "rest_s": 10.0,
  "rest_remaining_s": 10.0
}
```

### `POST /api/v2/tractor/stop-engine`

There is no kill actuator. The reply gained `engine_state`, `engine_kill_output: false` and a
`detail` saying only the software engine mark changed. The route also writes both levers to
neutral, the throttle to idle and the blade off; when one of those is not confirmed it answers
**500** with the outputs named (section 11), never `ok`:

```json
{
  "status": "ok",
  "engine": "off",
  "engine_state": "off",
  "engine_kill_output": false,
  "detail": "No engine-kill output is fitted: only the software engine mark was set to off. Stop the engine at the mower."
}
```

## 3. `last_updated`

Now moves on every state change: authorize, revoke, after the last servo write of an emergency
stop or a shutdown park, on each read while `crank_elapsed_s` or `rest_remaining_s` is counting,
and when the `interlocks` or `tilt` view differs from the one last served (a tilt, a reading that
stopped arriving). A read of an idle tractor does not move it.
The relaxed stale-guard in the frontend can be tightened again.

## 4. Missions

### `GET /api/v2/missions/{id}/status` (`MissionStatus`): new fields

| Field | Type | Meaning |
|---|---|---|
| `pause_reason` | `MissionReason \| null` | Why it is paused: `operator`, `estop`, `geofence` (a geofence-breach stop), `not_authorized` (the tractor's authorisation was revoked while it drove, or the backend parked the outputs for a shutdown), `heading_unavailable` / `position_unavailable` (lost mid-mission for longer than `sensor_loss_grace_s`), or `resume_refused` (the last resume was refused; the mission is still paused). Null when not paused. Every pause leaves levers neutral, blade off and throttle idle. |
| `failure_reason` | `MissionReason \| null` | Why it failed: `engine_not_running` or `error`. |
| `reason_detail` | `string \| null` | The sentence for the operator. |

`MissionReason`: `estop`, `operator`, `engine_not_running`, `not_authorized`, `geofence`, `resume_refused`,
`invalid_state`, `another_mission_active`, `heading_unavailable`, `position_unavailable`, `error`.
`invalid_state` and `another_mission_active` only appear in a 409 body (`invalid_state`: pause of
a mission that is not running, a second start of the same mission, a resume while the loop is
still stopping; `another_mission_active`: a different mission's task or the AI drive loop is live).

### Status codes of `start`, `pause`, `resume`, `abort`, `status`

| Code | When | Body |
|---|---|---|
| 200 | done | unchanged |
| 404 | unknown mission id, and nothing else | `{"detail": "Mission not found."}` |
| 409 | the mission exists but the action is refused now | `{"detail": "<sentence>", "reason": "<MissionReason>"}` |

Before, every error was a 404. `detail` is still a string.

### A start is checked before the route answers

`start` and `resume` now refuse synchronously (409), before any state changes, when:

- the E-stop is latched (`estop`);
- an enabled tractor is not authorised (`not_authorized`). Autonomy never authorises by itself;
  the AI drive loop refuses to start, and halts, on the same condition;
- the engine is not marked running on an enabled tractor (`engine_not_running`). Before, `start`
  answered 200 and the mission failed a moment later inside its task;
- the mower's position or heading is unknown (`position_unavailable`, `heading_unavailable`);
- the path cannot be shown to be inside the saved zones (`geofence`): no boundary saved, the map
  uses the legacy `boundaries` / `exclusion_zones` sections, the
  leg from the mower to the first waypoint leaves the boundary or crosses an exclusion zone, or
  any later leg does. `start` had no such check before; `resume` checked only the first leg;
- the mission is already running or still stopping (`invalid_state`);
- any other mission's task is not finished, or the AI drive loop is running
  (`another_mission_active`; the `detail` names the active mission id). Only one thing drives.

`POST /api/v2/missions/create` with `waypoints: []` answers 422.

```json
{
  "http_status": 409,
  "body": {
    "detail": "Cannot start: mission ad6144b4-2ba2-4a47-af23-5d883b55a1f7 is active - stop it first.",
    "reason": "another_mission_active"
  }
}
```

```json
{
  "http_status": 409,
  "body": {
    "detail": "Cannot start: the engine is not running (crank it with the press-and-hold starter first).",
    "reason": "engine_not_running"
  }
}
```

```json
{
  "http_status": 409,
  "body": {
    "detail": "Cannot start: the leg from waypoint 1 to 2 leaves the mowing boundary.",
    "reason": "geofence"
  }
}
```

```json
{
  "http_status": 404,
  "body": {
    "detail": "Mission not found."
  }
}
```

```json
{
  "mission_id": "ad6144b4-2ba2-4a47-af23-5d883b55a1f7",
  "status": "paused",
  "current_waypoint_index": 0,
  "completion_percentage": 0.0,
  "pause_reason": "operator",
  "failure_reason": null,
  "reason_detail": "Paused by the operator."
}
```

Resume refused (the 409, then the status):

```json
{
  "http_status": 409,
  "body": {
    "detail": "Cannot resume: the engine is not running (crank it with the press-and-hold starter first).",
    "reason": "engine_not_running"
  }
}
```

```json
{
  "mission_id": "ad6144b4-2ba2-4a47-af23-5d883b55a1f7",
  "status": "paused",
  "current_waypoint_index": 0,
  "completion_percentage": 0.0,
  "pause_reason": "resume_refused",
  "failure_reason": null,
  "reason_detail": "Cannot resume: the engine is not running (crank it with the press-and-hold starter first)."
}
```

Paused by an emergency stop:

```json
{
  "mission_id": "ad6144b4-2ba2-4a47-af23-5d883b55a1f7",
  "status": "paused",
  "current_waypoint_index": 0,
  "completion_percentage": 0.0,
  "pause_reason": "estop",
  "failure_reason": null,
  "reason_detail": "Emergency stop (nav_mode)."
}
```

A mission now completes (it used to drive to its final waypoint forever): status `completed`,
`completion_percentage` 100. While it runs, `current_waypoint_index` can briefly equal the
waypoint count (one past the last index) just before the status turns `completed`.

### `POST /api/v2/navigation/start|pause|resume` and `POST /api/v2/control/mode`

Bodies with `status: "rejected"` gained `reason` (a `MissionReason`). `navigation/start` (and
`control/mode` `autonomous`) is rejected with `another_mission_active` and the existing
`mission_id` while its own run is running or paused, so a double click creates no second mission.
`navigation/stop`, `pause` and `status` act on the mission that is driving, whoever started it;
`stop` also stops the AI loop and always ends with the safe stop. `navigation/pause` now
answers `status: "rejected"` (with `detail`, `reason`, and the real `mode`) when its mission
could not be paused (for example it is not running); before it said `paused`. With no mission at
all it still answers `status: "idle"`. HTTP status stays 200.

## 5. `POST /api/v2/nav/mode`

With `{"mode": "EMERGENCY_STOP"}` it is now a stop route like the others:

- never rate limited (other modes on the same route still are);
- HTTP 500 with a `detail` string naming the actuators when the stop was not confirmed for all
  of them (the latch is set either way), same as `POST /api/v2/tractor/emergency-stop`;
- the 200 body gained `status: "emergency_stop"`.

```json
{
  "http_status": 200,
  "body": {
    "ok": true,
    "mode": "EMERGENCY_STOP",
    "status": "emergency_stop"
  }
}
```

```json
{
  "http_status": 409,
  "body": {
    "detail": "Emergency stop active - clear it before changing mode"
  }
}
```

## 6. Planning jobs: `POST /api/v2/planning/jobs/{id}/{start|pause|resume|cancel}`

`job.status` is now what happened, not what was asked. A refused action leaves `status` as it was
(`idle` for a job that never ran). New field on the job:

| Field | Type | Meaning |
|---|---|---|
| `last_action` | object | `{action, accepted: bool, result, reason, detail, at}`: the last action and whether it took effect. `reason` is a `MissionReason` or null. |

HTTP status stays 200; read `job.last_action.accepted` (or `autonomy.status`).

```json
{
  "job": {
    "id": "6b7afab8-1948-4587-aa2e-3e81f2b16ed5",
    "name": "mow",
    "schedule": null,
    "zones": [
      "yard"
    ],
    "priority": 1,
    "enabled": true,
    "created_at": "2026-11-22T10:12:35.068909+00:00",
    "mission_id": null,
    "status": "idle",
    "last_action": {
      "action": "start",
      "accepted": false,
      "result": "rejected",
      "reason": "engine_not_running",
      "detail": "Cannot start: the engine is not running (crank it with the press-and-hold starter first).",
      "at": "2026-11-22T10:00:00+00:00"
    }
  },
  "autonomy": {
    "status": "rejected",
    "mode": "idle",
    "mission_id": null,
    "detail": "Cannot start: the engine is not running (crank it with the press-and-hold starter first).",
    "reason": "engine_not_running"
  }
}
```

## 7. WebSocket `telemetry.power` (and the `battery` block of the telemetry snapshot)

| Field | Type | Meaning |
|---|---|---|
| `battery.percent_source` | `"voltage_estimate"` | Always this value: there is no coulomb counter, the percentage is read off the pack voltage. Label it as an estimate. |
| `battery.stale` | `bool \| null` | True = the last INA3221 read failed and the numbers are the last good ones. Null = no reading at all. |
| `battery.age_s` | `float \| null` | Age of the reading the numbers come from. |
| `power.age_s` | `float \| null` | Same value (`power.stale` already existed). |

The keys are present in every branch (hardware, SIM, no sensor manager), and in the `battery`
block of `GET /api/v2/dashboard/telemetry`.

```json
{
  "source": "hardware",
  "battery": {
    "percentage": 64.0,
    "voltage": 12.4,
    "percent_source": "voltage_estimate",
    "stale": true,
    "age_s": 42.0,
    "charging_state": "discharging",
    "current": -3.0,
    "power": -37.2
  },
  "power": {
    "battery_voltage": 12.4,
    "battery_current": -3.0,
    "battery_power": -37.2,
    "timestamp": "2026-11-22 10:11:53.079857+00:00",
    "stale": true,
    "age_s": 42.0
  },
  "timestamp": "2026-11-22 10:11:53.079857+00:00"
}
```

## 8. Behaviour changes a client can observe

- A short tap on the starter no longer marks the engine running.
- `start`/`resume` of a mission can answer 409 where they answered 200 or 404.
- On hardware, IMU roll/pitch/yaw in telemetry are null (they were a constant 0.0), so the
  navigation heading is unknown and a mission start is refused (409 `heading_unavailable`) until a
  real IMU read exists.
- See section 10: authorise can answer 409; every stop-like path also drops the blade and idles
  the throttle; a second mission is refused; an unknown position is `position_unavailable`
  (it was `geofence`).

## 9. What the real tilt read needs (not implemented)

(The monitor's default IMU reader imported the hub module instead of the hub instance and so
never returned a reading, in SIM or on hardware; fixed in section 10. On hardware the driver below
still returns nothing.)

`backend/src/drivers/sensors/bno085_driver.py` returns no reading off SIM. A real read needs: the
SH-2/SHTP transport on I2C 0x4A/0x4B (for example `adafruit_bno08x`, imported lazily); the
rotation-vector report enabled at 20 Hz or faster (the monitor polls at 20 Hz and distrusts a
reading older than 1 s); quaternion to roll/pitch/yaw; the report's accuracy bits as
`calibration_status`; a timestamp per sample so a stalled sensor reads as stale rather than
level; and the mounting orientation of the board on the mower. Until then
`tilt_protection_active` is false on the machine.

## 10. Second review (2026-11-22): stop paths, one driver, gate states

SIM only; nothing here was validated on hardware. Examples produced by calling the code.

### End state of every stop-like path

| Path | Levers | PTO | Throttle | Authorised afterwards | Mission |
|---|---|---|---|---|---|
| `POST /tractor/revoke` (also mid-mission) | neutral | off | idle | no | paused `not_authorized`, synchronously |
| mission pause (operator) | neutral | off | idle | unchanged | paused `operator` |
| mission pause (heading / position lost or stale, section 11) | neutral at once; full stop after the grace | off | idle | unchanged | paused `heading_unavailable` / `position_unavailable` |
| mission abort, `navigation/stop` | neutral | off | idle | unchanged | aborted |
| mission completion | neutral | off | idle | unchanged | completed |
| mission task dies on an exception | neutral | off | idle | unchanged | failed `error`, logged at ERROR |
| AI loop stop, AI loop halt (revoke, E-stop) | neutral | off | idle | unchanged / no | n/a |
| `POST /tractor/stop-engine` | neutral | off | idle | unchanged | unchanged |
| E-stop, tilt, obstacle, watchdog | neutral | off | idle | no (latched) | paused `estop` |
| shutdown park | neutral | off | idle | no | paused `not_authorized` |

A resume drives the transit leg back to the saved waypoint with the blade off; the blade comes
back only by a waypoint's own `blade_on`. A safe stop whose write is not confirmed escalates to
the E-stop. After the revoke in the example below:

```json
{
  "left_lever": 0.0,
  "right_lever": 0.0,
  "throttle": 0.0,
  "blade_engaged": false,
  "authorized": false
}
```

```json
{
  "mission_id": "ad6144b4-2ba2-4a47-af23-5d883b55a1f7",
  "status": "paused",
  "current_waypoint_index": 0,
  "completion_percentage": 0.0,
  "pause_reason": "not_authorized",
  "failure_reason": null,
  "reason_detail": "Paused: the tractor's authorisation was revoked. Authorise it, then resume."
}
```

Heading lost mid-mission for longer than `sensor_loss_grace_s` (`config/limits.yaml`, default 2 s),
then the refused resume while it is still missing:

```json
{
  "mission_id": "ad6144b4-2ba2-4a47-af23-5d883b55a1f7",
  "status": "paused",
  "current_waypoint_index": 0,
  "completion_percentage": 0.0,
  "pause_reason": "heading_unavailable",
  "failure_reason": null,
  "reason_detail": "Paused: the mower's heading is unknown. Resume when it is available again."
}
```

```json
{
  "http_status": 409,
  "body": {
    "detail": "Cannot resume: the mower's heading is unknown.",
    "reason": "heading_unavailable"
  }
}
```

### Authorise and the latch

`POST /api/v2/tractor/authorize` answers 409 while the E-stop is latched or a stop interlock is
active; a clear always leaves the tractor unauthorised. While latched, neutral is still accepted:

```json
{
  "http_status": 409,
  "body": {
    "detail": "Cannot authorise: emergency stop active"
  }
}
```

```json
{
  "http_status": 200,
  "body": {
    "status": "ok",
    "left_lever": 0.0,
    "right_lever": 0.0,
    "moving": false
  }
}
```

On a platform with `enabled: false` whose outputs were initialised, the lever, throttle, blade
and command routes accept a safe-direction command (200) and answer 503 for anything else.

### Non-finite commands

NaN / ±inf levers or throttle are refused at the service, with no write:

```json
{
  "status": "rejected",
  "reason": "command is not a finite number"
}
```

### Other read-outs

- `GET /api/v2/telemetry/stream` item `metadata` is real: `rtk_fix` is `fixed` / `float` / `none`
  or null (no GPS reading), `rtk_status_message` and `rtk_fallback_reason` follow it, `orientation`
  is the IMU's last roll/pitch/yaw or nulls, and `simulated` says whether this is SIM. Before, the
  block was a constant. With no sensor manager started:

```json
{
  "rtk_fix": null,
  "rtk_fallback_reason": null,
  "rtk_status_message": null,
  "simulated": true,
  "orientation": {
    "type": "euler",
    "roll": null,
    "pitch": null,
    "yaw": null
  }
}
```

- `GET /api/v2/dashboard/status` `last_updated` is the time of the read (it was frozen at import).
- `GET /api/v2/camera/status` with the camera service's socket absent:

```json
{
  "http_status": 200,
  "body": {
    "status": "unavailable",
    "available": false,
    "detail": "The camera service is not running or cannot be reached."
  }
}
```

- The tilt monitor's default IMU reader now reads the hub's sensor manager (it never did), so in
  SIM with the platform enabled `tilt.source` is `simulated` and tilt protection is active.
- The simulated IMU's periodic 35° roll spike is now opt-in (`SIM_IMU_TILT_SPIKE=1`): with the
  monitor reading it, the spike latched the E-stop every few seconds.
- `POST /tractor/left-lever` / `right-lever` with a neutral value writes that one lever to neutral
  in every gate state, whatever the other lever is commanded to.
- The PCA9685 driver sends its pulses from one writer thread, in the order commanded, so a
  cancelled motion write cannot land after the neutral that stopped it (unit-tested against a fake
  bus; not validated on the chip). Section 11 replaces the plain queue with a per-channel
  "latest wins" rule.
- `LAWNBERRY_DATA_DIR` (database), `LAWNBERRY_LOG_DIR` (log file, also over `config/logging.yaml`)
  and `LAWNBERRY_CONFIG_DIR` (`ConfigLoader`) are honoured; the defaults are unchanged.

## 11. Third review (2026-11-22): stalled bus, fix loss, Thor safe hold

SIM / fake bus only; nothing here was validated on hardware. The stall tests run the real
`PCA9685Driver` over a fake `smbus2` whose writes can block.

### A stop on a slow or hung bus

Once any stop is requested (E-stop, safe stop, stop-engine, revoke, park, a single lever to
neutral that had to escalate) neutral / idle is eventually the LAST pulse on every channel, however
long the bus stalls and whether or not the caller timed out or was cancelled:

- The stop still answers after `safing_write_timeout_s` (`config/tractor.yaml`, 0.5 s) with the
  outputs it could not confirm (`partial` / HTTP 500), so the operator sees "not confirmed". All
  three writes are queued at once, so a hung bus costs one timeout, not six.
- The queued neutral is **not abandoned**: it stays queued and lands when the bus recovers. The
  writer keeps only the latest pulse per channel, and from the moment a stop is requested until
  it is confirmed that pulse can only be neutral / idle: a motion pulse still queued is
  superseded, and one issued later is replaced by neutral.
- While a stop is running or unconfirmed the new `stop_confirmed` interlock is `unmet`: lever
  motion, throttle above idle, blade-on and the starter are refused with
  `"stop not confirmed"`. A command that was already in flight when the stop was requested is
  answered `rejected` with `"a stop was requested"` and re-asserts neutral.
- An unconfirmed stop is re-asserted every `stop_retry_interval_s` (1 s) for up to
  `stop_retry_max_s` (120 s), logged at ERROR each time (`Tractor stop still NOT CONFIRMED for:
  ...`). It is confirmed by the first safe write that lands on the output, whoever sent it
  (`Tractor stop CONFIRMED`); after the 120 s it stays unconfirmed (motion refused) until one does.
- A shutdown park waits up to `park_drain_s` (2 s) for a slow neutral before it reports it.
  The writer thread is a daemon: a hung write does not keep the process from exiting.

`GET /api/v2/tractor/state` gained two keys (HTTP only; the WebSocket `telemetry.tractor` payload
carries the same information as the `stop_confirmed` interlock item):

```json
{
  "stop_unconfirmed": true,
  "stop_unconfirmed_for": ["left_lever"]
}
```

```json
{
  "id": "stop_confirmed",
  "label": "Last stop confirmed",
  "state": "unmet",
  "met": false,
  "blocks": ["levers", "throttle", "blade_on", "starter"],
  "detail": "stop not confirmed for: left_lever -- neutral is being re-asserted; motion, blade-on and the starter are refused"
}
```

### Neutral paths that reported success or hung

| Route / call | Before | Now |
|---|---|---|
| `POST /tractor/stop-engine` | `ok` whatever the safe stop did | 500, `detail` names the outputs, when the stop was not confirmed (the engine mark is `off` all the same) |
| `POST /tractor/left-lever` / `right-lever` with a neutral value | waited for ever on a hung write | bounded by `safing_write_timeout_s`; on a timeout or a failed write the E-stop is latched and the route answers 500 |
| neutral sent by navigation (`levers_neutral_or_estop`) | waited for ever on a hung write | bounded (one timeout per lever), then escalated to the E-stop |

```json
{
  "http_status": 500,
  "body": {
    "detail": "Engine marked off, but not confirmed for: left_lever, right_lever, throttle. Neutral is being re-asserted; treat the mower as still live and stop it at the machine."
  }
}
```

### Heading and position: a stale value is a missing value

`config/limits.yaml` gained four keys, read by `NavigationService` itself:

| Key | Default | Meaning |
|---|---|---|
| `heading_max_age_s` | 1.0 | A heading whose last real IMU sample is older is treated as missing. |
| `position_max_age_s` | 2.0 | Likewise for the last real GPS fix. |
| `fix_holdoff_s` | 3.0 | After any loss, the fix must be continuously good this long before a mission moves again. |
| `fix_loss_window_s` | 30.0 | Lost time is added up over this sliding window; at `sensor_loss_grace_s` (2.0) the mission safe-stops and pauses. |

- "Missing" applies everywhere: mission start / resume (409 `heading_unavailable` /
  `position_unavailable`), the drive loop (neutral on the first stale tick), and the reported
  state (`heading` / `current_position` become `null`). `get_navigation_status()` also reports
  `heading_age_s` and `position_age_s`.
- A sample only counts when its own timestamp has advanced, and it is aged by its own `age_s`,
  so a reading handed out twice does not look fresh.
- Without GPS there is **no position**. The dead-reckoned position this service used to produce
  (a placeholder 0.1 m step per update) is gone; `dead_reckoning_active` stays `false`.
- A heading or position that flaps faster than the grace no longer alternates drive and neutral
  for ever: it stays neutral through the hold-off and pauses once the lost time adds up. A paused
  mission never resumes by itself.
- Worst case from the last good sample to the pause: 1.0 + 2.0 s (heading), 2.0 + 2.0 s
  (position), levers neutral from the first stale tick.
- The feed is the telemetry loop (5 Hz by default). A client that sets the telemetry cadence to
  1 Hz slows the feed to the heading limit, and a mission then holds neutral and pauses.
  **Superseded by section 13:** navigation now has its own fixed-rate feed.

### Thor link safe hold

Safe hold is now `revoke_and_stop`: levers neutral, PTO off, **throttle idle**, authorisation
**revoked**, and a running mission / the AI loop paused (`pause_reason: "not_authorized"`,
`reason_detail: "Paused: authorisation lost (thor_link_lost)."`). An output that could not be
confirmed (a blade relay that did not open included) is escalated to the E-stop and retried in the
background. The service is still not instantiated anywhere.

### Mission task cancelled twice

A second cancel while a mission's (or the AI loop's) final stop is running no longer skips the
E-stop escalation of an unconfirmed stop: the stop and its escalation finish in their own task and
the cancellation is re-raised afterwards.

## 12. Clean-up (2026-11-22): secrets, E-stop audit, wiring honesty

SIM only; nothing here was run on the mower or the Pi.

### Settings: a stored secret is never returned

Applies to `GET` and to the `PUT` answer of `/api/v2/settings`, `/settings/system`,
`/settings/security`, `/settings/maps` and `/settings/remote-access` (these stores keep unknown
keys as sent, so any of them could hold one). A key is a secret when its name contains
`password`, `passwd`, `passphrase`, `secret`, `token`, `api_key`/`apikey`, `private_key`,
`auth_key`, `credential` or `psk`, at any depth.

```json
{"provider": "google", "api_key": {"configured": true, "hint": "…ZYXW"}}
```

- `hint` is the last 4 characters and only for a secret of 12 characters or more; else `null`.
- `configured` is `false` when nothing is stored.
- **Writing:** a new string replaces the stored value. A secret that is omitted (also when its
  parent object is resent without it), `null`, `""`, a string starting with `…`, or the
  `{"configured": ...}` object itself keeps the stored value, so a client can send back what it
  read. `{"clear": true}` removes it.
- `/settings/maps` `api_key` was `string | null`; it is now always that object on read.
- `GET /api/v2/settings/schema` is unchanged apart from the `api_key` description.

### E-stop audit rows and `safety_events`

`GET /api/v2/diagnostics/summary` `safety_events` gains two kinds, both `source: "audit_log"`:

| kind | reason | detail |
|---|---|---|
| `estop_latch` | the latch reason | `latched from <module.function>` (the entry point) |
| `estop_clear` | the reason that was latched | `cleared by <who> after <n> s latched` (`an unknown time` for a latch restored after a restart) |

`at` is the time of the edge. With operator login off no person is known: `<who>` is the calling
function unless the caller passes `cleared_by`. `estop_trigger` rows (the two route-level audit
actions) are still listed and can sit next to an `estop_latch` for the same press.
`safety_events_note` is rewritten to say this. Audit rows: `action` `estop.latch` / `estop.clear`,
`resource` `estop`, `details` `{reason, source, at}` / `{cleared_by, at, reason, latched_s}`.

### Tractor state: two more interlock items

| id | unmet when | blocks | detail when unmet |
|---|---|---|---|
| `relay_pins` | a relay has no GPIO pin (`config/tractor.yaml` `relays.*.gpio: null`) | `starter` and/or `blade_on` | `starter relay pin not assigned — see docs/tractor-platform.md open decisions` |
| `servo_bus` | `/dev/i2c-<pca9685.bus>` does not exist (checked when the service initialises) | `levers`, `throttle` | `I2C bus 1 is not enabled on this computer: the servo board ... cannot be reached, so lever and throttle commands are refused` |

- On a real machine an unassigned relay pin also keeps the platform disabled: `enabled` is
  `false`, `platform_enabled` is unmet, and the tractor routes answer 503 with
  `Tractor platform is not enabled: starter relay pin not assigned — ...`. No GPIO is opened for
  an unassigned relay; switching it off is accepted, so every stop still confirms.
- In simulation no GPIO exists: `relay_pins` is `inactive` (its detail names the unassigned pins)
  and commands are accepted as before. `servo_bus` is always `met` in simulation.
- Neutral, idle, blade-off, starter release and every stop are never refused by either item.

### Power status

`GET /api/v2/sensors/power/status` gains `detail: string | null`:
`"I2C bus 1 is not enabled on this computer"` when the INA3221's bus device is missing. The
diagnostics `power` service row carries the same sentence in `detail`. The diagnostics `camera`
row's `detail` now ends with the socket path this backend opens.

### Sensor status routes

`/sensors/health`, `/sensors/tof/status`, `/sensors/gps/status`, `/sensors/imu/status`,
`/sensors/environmental/status` and `/sensors/power/status` now take the SensorManager from the
hub (`websocket_hub._ensure_sensor_manager()`), which builds it with the IMU, ToF, power and GPS
configuration. Before, the first of these routes to run could install a bare `SensorManager()`
for everyone, leaving the IMU unconfigured.

## 13. Heading, GPS policy, mission events (2026-11-22)

SIM only; nothing here has been driven. Rules, thresholds and operator steps:
`docs/heading-and-fix-rules.md`.

### Heading comes from the estimator only

The IMU's `yaw_relative` is never a heading. `backend/src/nav/heading_estimator.py` joins GPS
course (from successive RTK positions, with the commanded lever state: forward, reverse, pivot,
arc, stopped, unknown) and the IMU's relative yaw. Without a valid heading:

- `POST /missions/{id}/start` and `/resume` answer **409** at once:

```json
{
  "detail": "Cannot start: the mower's heading is unknown. No heading: no GPS track yet. Drive the mower forward a few metres in a straight line by hand; GPS then gives its direction of travel.",
  "reason": "heading_unavailable"
}
```

- mid-mission the section 11 rules apply unchanged (neutral at once, pause at the grace, explicit
  resume). No automatic calibration drive exists.
- AI mode (`start_ai_navigation`, the loop, `apply_ai_prediction`) is gated the same way: refused
  without a fix, neutral while it is missing, AI mode ended when the loss reaches the grace.

### Position blocks

`GET /api/v2/dashboard/telemetry` `position`, the telemetry snapshot `position` and WebSocket
`telemetry.navigation` `position` all carry:

| field | type | notes |
|---|---|---|
| `rtk_status`, `satellites`, `hdop`, `accuracy` | as before | `null` when the fix is lost: never refilled from the last good fix |
| `fix_state` | `fresh \| stale \| unavailable \| simulated` | the GPS driver's `fix_status()` state |
| `age_s` | `number \| null` | seconds since the fix |
| `stale` | `boolean` | `fix_state == "stale"` |
| `heading` | `number \| null` | degrees, north-referenced, clockwise |
| `heading_source` | `gps_course \| imu_fused \| imu_absolute \| none` | `unknown` only for a value no sensor feed produced (test rigs) |
| `heading_uncertainty_deg` | `number \| null` | 1-sigma |
| `heading_age_s` | `number \| null` | seconds since a GPS course last anchored it |
| `heading_reason` | `string \| null` | why there is no heading and what to do; `null` when there is one |

`NavigationState` gained `heading_source`, `heading_uncertainty_deg`, `heading_age_s`,
`heading_reason`. `get_navigation_status()` gained those plus `position_accuracy_m` and
`fix_limits` (`max_accuracy_m`, `position_grace_s`, `source`).

### GPS policy is enforced by the mission gate

Precedence, one source of truth (`NavigationService.fix_limits()`):

1. a saved, enabled policy (`gps_policy_v2.json`): `max_accuracy_m` is the accuracy limit,
   `max_fix_age_s` is how long a lost or degraded position is held at neutral before the pause;
2. else `config/limits.yaml`: `position_max_accuracy_m` (5.0), `sensor_loss_grace_s` (2.0).

A position reporting worse accuracy than the limit is a missing position
(`position_unavailable`, detail `the GPS accuracy (2.50 m) is worse than the 1 m limit`). The
policy never changes `position_max_age_s`, `heading_max_age_s`, `fix_holdoff_s` or the heading
grace. The settings route's `effect` text (`_GPS_EFFECT` in `api/routers/settings.py`) still says a
running mission is not stopped; that sentence is now wrong and is owned by the settings work.

### Navigation feed

`NavigationService.start_sensor_feed` reads GPS and IMU at `nav_feed_hz` (5). The WebSocket hub
starts and stops it with its telemetry loop, so `set_cadence` no longer changes how often
navigation sees its sensors.

### Mission lifecycle events

`mission_service.add_mission_listener(fn)` / `remove_mission_listener(fn)` (module level) and
`MissionService.add_listener(fn)`. `fn(MissionEvent)` with `kind` (`started`, `paused`, `resumed`,
`completed`, `aborted`, `failed`), `mission_id`, `at` (UTC, when it happened), `reason`
(`MissionReason` for a pause or failure), `detail`, `waypoint_index`. Listeners are synchronous,
run later on the event loop (`call_soon_threadsafe`), outside every critical section; one that
raises is logged, one that returns an awaitable is ignored. A stop never waits for them.

`scheduler/history_recorder.py` uses the events (`method: "events"`), so a run shorter than the
old 2 s poll is recorded with the time it really ended. The poll remains only as a safety net.

### Steering sign

`go_to_waypoint` turned away from the target: for a bearing clockwise of the heading it sped up
the right side. It now speeds up the left (as `ActionPrediction.to_motor_commands` does). Two
tests pinned the old sign and were corrected. Unverified on the mower.

### Module split

`navigation_service.py` (1,431 lines) is now `navigation_service.py`, `navigation_support.py`,
`navigation_fix.py`, `navigation_mission.py`, `navigation_ai.py`, `navigation_feed.py`, all under
800 lines. Pure moves into mixins; `NavigationService`, `EngineNotRunning`, `ObstacleDetector`,
`DeadReckoningSystem` still import from `services.navigation_service`.

## 14. Fourth review (2026-11-22): the position gate, the fence, heading trust

Simulation only; never driven. Reasoning for every default is in
`docs/heading-and-fix-rules.md`. Tests: `tests/unit/test_nav_sim_scenarios.py` (review 4's
plant), `test_nav_safety_gates.py`, and additions to the estimator, NMEA, policy and listener
tests.

### Autonomous motion needs RTK

`config/limits.yaml` `autonomy_min_fix: rtk_fixed` (or `rtk_float`; anything else means
`rtk_fixed`). A fix of any other type is a missing position for missions and the AI loop,
whatever accuracy it reports: 409 `position_unavailable` at start and resume, neutral then
pause while driving. `get_navigation_status()` adds `position_rtk_status`, `autonomy_min_fix`,
`geofence_margin_m`.

The accuracy limit is capped at 2.0 m (`nav/fix_limits.MAX_ACCURACY_CAP_M`) for the config
default (`position_max_accuracy_m`, now 2.0) and for the GPS policy: `PUT /settings/gps-policy`
rejects `max_accuracy_m` above 2.0 (422; `limits.max_accuracy_m` is now
`{min 0.05, max 2.0, default 2.0}`), a file saved earlier is read as 2.0. The policy `effect`
text says it cannot admit a non-RTK fix or exceed 2 m. **Client-visible:** the default shown
by Settings changes from 5.0 to 2.0 and values above 2.0 are refused.

### `accuracy` may be null; `accuracy_source`

`GpsReading.accuracy_source`: `gst` | `assumed_rtk` | `unknown`. The NMEA feed no longer
reports HDOP as metres: a non-RTK fix without GST has `accuracy: null`. Every position block
(`/api/v2/dashboard/telemetry`, the telemetry snapshot, `telemetry.navigation`) carries
`accuracy_source` (it is one of `POSITION_TRUST_KEYS`). The hub no longer refills `accuracy`
or `rtk_status` from the previous fix. A client must show a null accuracy as unknown.

### Per-tick containment

Mission loop and AI loop: the RTK position must be inside the saved boundary less
`geofence_margin_m` (0.5) and outside every exclusion zone, or the E-stop latches with reason
`geofence: ...` and the mission is paused with `pause_reason: geofence`. Start and resume use
the same shrunk boundary (409 `geofence`). AI mode is refused without a saved boundary.
`coverage_planner.plan_coverage` now keeps its path 1.0 m inside the boundary and off every
exclusion zone (`edge_inset_m`, default `EDGE_INSET_M`), for the mission and the coverage
preview alike. **Client-visible:** previews and missions no longer reach the boundary edge;
row counts and lengths are smaller; a zone narrower than 2 m has no path.

### Heading

- `heading_max_uncertainty_deg` (8.0): above it the heading is reported as none with a reason.
- The IMU offset expires after 60 s of driving without a GPS course
  (`heading_offset_max_age_moving_s`), 300 s otherwise.
- RTK float gives no GPS course by default (`heading_course_allow_float`), reverse neither
  (`heading_course_allow_reverse`); a track must cover half the commanded distance
  (`heading_course_min_progress_ratio`).
- The heading's age is its newest sample's, not the tick's.
- `TractorControlService.lever_command_seq`, `non_straight_seq`,
  `last_non_straight_command_at`: attributes of the service (not in `TractorState`, not
  serialised). Navigation uses them to end a held heading after a turn between two looks.

### Blade during a hold

Levers held neutral for a lost fix or heading for `hold_blade_off_s` (3.0): the blade is
disengaged (mission and AI loop). It returns only by the mission's waypoint rule when motion
resumes.

### Job history

`HistoryRecorder.on_event` reads no file. The planning job of a record is looked up when the
record is written, in the worker thread. A record is still written with null job fields when
no planning job names the mission.

### Finished 2026-11-23

- `TractorControlService`: one lever set to neutral while the other drives is counted as a
  lever command (and as a turn). It bypassed `set_levers` and was missed.
- `HeadingEstimator.note_turn` restarts `heading_course_settle_s`; the IMU offset takes at
  most one sample a second, so `heading_offset_min_samples` means about 2 s more of straight
  travel, not three fixes of one chord. **Client-visible:** `heading_source` stays
  `gps_course` about 2 s longer before it becomes `imu_fused`.
- **Taught paths can be driven.** `AutonomyService.start(zone_ids=None, waypoints=None,
  name=None)`: with `waypoints` (a list of `MissionWaypoint`-shaped dicts) it creates and
  starts a mission from exactly those, through `MissionService.start_mission` and every gate
  there. `POST /api/v2/planning/jobs/{id}/start` passes `job["waypoints"]` and `job["name"]`
  when the job has a `waypoints` key or `kind: taught_path`; such a job is never mowed as
  zones, and missing, empty or malformed waypoints answer `rejected`. The answer is unchanged in shape
  (`autonomy.status` `started` | `rejected`, `reason` = the mission refusal reason).
  **Client-visible:** the Teach page no longer says a taught path cannot be run.
- `api/routers/planning.py`: public `load_jobs()` and `save_jobs()` (raises `OSError`);
  `api/routers/maps.py`: public `save_config()` (raises `OSError`). The private
  `_load_jobs` / `_save_jobs` / `_save_config` remain for the routes and keep swallowing a
  failed write. `teach_store` and `history_recorder` use the public ones.

### Defaults of this review, and why

All in `config/limits.yaml`; the longer reasoning is in `docs/heading-and-fix-rules.md`.

| key | default | why |
|---|---|---|
| `autonomy_min_fix` | `rtk_fixed` | A single-point fix reporting 0.9 m finished a simulated mission 3.9 m off its path. Only RTK holds a mower with blades on a lawn; `rtk_float` is the one relaxation. |
| `position_max_accuracy_m` (and the policy cap) | 2.0 | The policy's old 50 m bound switched the gate off. It can only tighten: it never admits a non-RTK fix. |
| `geofence_margin_m` | 0.5 | The stop must land before the line: one 5 Hz tick at full speed is 0.16 m, and the deck reaches about half a metre past the antenna. |
| `heading_max_uncertainty_deg` | 8.0 | 14 cm of cross-track per metre driven; a GPS course is accepted at 5. |
| `heading_offset_max_age_moving_s` | 60.0 | Simulated gyro drift of 1-6 deg/min gave 5-30 degrees at the old 300 s; at 60 s it is 1-6. Standing still does not count (`heading_offset_max_age_s` stays 300). |
| `heading_course_allow_float` | false | Float error wanders by decimetres over tens of seconds; a chord cannot tell that from motion. |
| `heading_float_accuracy_floor_m` | 0.5 | Only when float is allowed: at least 5.7 m of straight travel for a 5 degree course. Was 0.20. |
| `heading_course_min_progress_ratio` | 0.5 | The chord must cover half the distance the levers asked for, so a stuck mower whose fix creeps yields no course. Half, because lever x 0.8 m/s is uncalibrated. |
| `heading_course_allow_reverse` | false | Only commanded forward motion yields a course. |
| `heading_max_age_s` | 1.0 (unchanged) | Now measured from the sample, not from the tick that read it: the effective limit had been about 2 s. |
| `hold_blade_off_s` | 3.0 | Longer than a one-epoch GPS dropout, so a blip does not cycle the PTO clutch; short enough that a held mower is not left cutting one spot. |
| offset sample spacing | 1 s (constant in `nav/heading_estimator.py`) | The same spacing the sign learner uses; successive fixes of one chord are one measurement. |

