# Backend state additions (2026-11-22)

For the frontend. Everything here is **additive**: no existing field or route was renamed or
removed. The examples were produced by calling the code in SIM
(`TractorControlService`, the FastAPI app through `httpx.ASGITransport`, the telemetry hub), not
written by hand. Nothing here was validated on hardware.

Tests: `tests/unit/test_tractor_state_honesty.py`, `tests/unit/test_mission_reasons.py`,
`tests/unit/test_power_telemetry_honesty.py`, `tests/unit/test_global_rate_limiter.py`,
`tests/unit/test_stop_path_review.py`, `tests/integration/test_autonomy.py`.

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
| `detail` | string | One sentence. While `unmet` it is the same string the refused command returns in `reason`. |

Command names used in `blocks`: `levers` (left-lever, right-lever, command), `throttle`,
`blade_on` (blade with `engaged: true`), `starter` (starter/start, and it ends a running crank),
`authorize`, `clear_emergency`. Safe-direction commands (blade off, starter stop, stop-engine,
revoke, emergency-stop) are never blocked by anything and never appear.

Representation chosen for a protection that is not working: **`state: "inactive"`, `met: false`,
`blocks: []`**. A UI should render three states, not two: `inactive` is a warning, not a pass.

| `id` | Blocks | Met when | Notes |
|---|---|---|---|
| `platform_enabled` | all six | `enabled: true` in `config/tractor.yaml` | Enforced by the routes (HTTP 503), not by the service. |
| `estop_clear` | `levers`, `throttle`, `blade_on`, `starter` | the shared E-stop latch is clear | |
| `authorized` | `levers`, `throttle`, `blade_on`, `starter` | `authorized` is true | Gates motion: a lever command off neutral (beyond ±0.05) and a throttle command above idle (> 0) are refused with `"motors not authorized"`. Levers to neutral and throttle to idle are the safe direction and are never refused by this gate. `POST /tractor/revoke` also writes both levers to neutral (500 if a write is not confirmed). An E-stop revokes authorisation and clearing it does not restore it, so nothing moves after a clear until the operator authorises again. |
| `blade_off` | `starter` | blade/PTO off | `inactive` if `require_blade_off_to_start: false`. |
| `levers_neutral` | `starter` | both levers within ±0.05 | `inactive` if `require_levers_neutral_to_start: false`. |
| `crank_rest` | `starter` | `rest_remaining_s == 0` | |
| `engine_running` | `blade_on` | `engine == "running"` (assumed) | `inactive` if `require_engine_running_for_blade: false`. |
| `not_reversing` | `blade_on` | not both levers back | `inactive` if `disengage_blade_in_reverse: false`. Entering reverse also drops an engaged blade. |
| `tilt` | `clear_emergency` | no active tilt interlock | A tilt trips the shared E-stop (which is what refuses commands) and holds the clear. `inactive` with detail `tilt sensor not reading — tilt protection inactive` when no fresh reading exists. |

`clear_emergency` is also held by an active `obstacle_detected` interlock, which has no item
here (the service cannot say whether obstacle sensing is working); it is in
`GET /api/v2/status` `safety_status`, and the refused clear names it in its 409 `detail`.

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
        "starter"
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
      "detail": "authorised: levers, throttle, blade-on and the starter are allowed"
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
    "clear_emergency"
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
`detail` saying only the software mark changed:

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
| `pause_reason` | `MissionReason \| null` | Why it is paused: `operator`, `estop`, `geofence` (a geofence-breach stop), `not_authorized` (the tractor's authorisation was revoked while it drove; the levers were brought to neutral), or `resume_refused` (the last resume was refused; the mission is still paused). Null when not paused. |
| `failure_reason` | `MissionReason \| null` | Why it failed: `engine_not_running` or `error`. |
| `reason_detail` | `string \| null` | The sentence for the operator. |

`MissionReason`: `estop`, `operator`, `engine_not_running`, `not_authorized`, `geofence`, `resume_refused`,
`invalid_state`, `error`. `invalid_state` only appears in a 409 body (wrong state for the action:
pause of a mission that is not running, a second start, a resume while the loop is still stopping).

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
- the path cannot be shown to be inside the saved zones (`geofence`): no boundary saved, the map
  uses the legacy `boundaries` / `exclusion_zones` sections, the mower's position is unknown, the
  leg from the mower to the first waypoint leaves the boundary or crosses an exclusion zone, or
  any later leg does. `start` had no such check before; `resume` checked only the first leg;
- the mission is already running or still stopping (`invalid_state`).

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

Bodies with `status: "rejected"` gained `reason` (a `MissionReason`). `navigation/pause` now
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
  navigation heading is unknown and a mission will not drive until a real IMU read exists.

## 9. What the real tilt read needs (not implemented)

`backend/src/drivers/sensors/bno085_driver.py` returns no reading off SIM. A real read needs: the
SH-2/SHTP transport on I2C 0x4A/0x4B (for example `adafruit_bno08x`, imported lazily); the
rotation-vector report enabled at 20 Hz or faster (the monitor polls at 20 Hz and distrusts a
reading older than 1 s); quaternion to roll/pitch/yaw; the report's accuracy bits as
`calibration_status`; a timestamp per sample so a stalled sensor reads as stale rather than
level; and the mounting orientation of the board on the mower. Until then
`tilt_protection_active` is false on the machine.
