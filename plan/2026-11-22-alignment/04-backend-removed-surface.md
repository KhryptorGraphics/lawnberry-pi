# 04 - Backend surface removed or changed (for the frontend check)

Worktree `lawnberry-pi-align`, branch `feat/project-alignment`, uncommitted, written against
`f4353df` (HEAD moved to `b87002e`, a documentation commit, while this was in progress).
Produced from a diff of the runtime route table (`app.routes` under `SIM_MODE=1`) before and after,
and from the telemetry code. SIM only: nothing here was run on the mower.

Route registrations (`len(app.routes)`, including `/docs`, `/redoc`, `/openapi.json`): **146 before, 142 after**.

## 1. HTTP paths removed

| Method | Path | Was | Replacement |
|---|---|---|---|
| GET | `/api/v2/hardware/robohat` | RoboHAT firmware/watchdog status | none. E-stop state: `GET /api/v2/tractor/state` -> `emergency_stop_active` |
| POST | `/api/v2/control/drive` | joystick differential drive (RoboHAT) | `POST /api/v2/tractor/left-lever`, `/right-lever`, `/command` |
| POST | `/api/v2/control/blade` | IBT-4 blade | `POST /api/v2/tractor/blade` (`{engaged}`) |
| POST | `/api/v2/motors/drive` | dry-run PWM arithmetic | none |
| POST | `/api/v2/tractor/starter` | fixed 800 ms starter pulse | the three starter routes in section 3 |
| GET | `/api/v2/health/liveness` (second registration, `api/health.py`) | shadowed, unreachable | the live one in `api/routers/maintenance.py` is unchanged |
| GET | `/api/v2/health/readiness` (second registration, `api/health.py`) | shadowed, unreachable | same |

`frontend/src` callers found (read-only grep, 2026-11-22, the frontend is being edited by another
agent): `frontend/src/services/api.ts` posts to `/api/v2/tractor/starter` (now 404/405) and calls
`/api/v2/maintenance/imu/calibrate`. No caller of the other removed paths.

Kept on purpose: `POST /api/v2/control/emergency`, `/control/emergency-stop`,
`/control/emergency_clear`, `/tractor/emergency-stop`, `/tractor/clear-emergency`. All feed the one latch.

## 2. HTTP paths whose behaviour changed

| Path | Change |
|---|---|
| `POST /api/v2/tractor/revoke`, `/tractor/stop-engine` | Always accepted: no 503 on a disabled platform and no operator-auth dependency (same as `/tractor/emergency-stop`). |
| `POST /api/v2/tractor/clear-emergency`, `/control/emergency_clear` | **409** `Cannot clear: interlock still active (<names>)` while a tilt or obstacle interlock is active. |
| `POST /api/v2/missions/{id}/start`, `/resume` | Refused while the E-stop is latched: 404 with the reason in `detail` (the handler maps every error to 404). A mission also refuses to start when the tractor engine is not running; it never cranks. |
| `POST /api/v2/navigation/start`, `/resume`, `/api/v2/control/mode` (`mode: "autonomous"`) | Same refusal, answered as HTTP 200 `{status:"rejected", mode, mission_id, detail}`. Before, `resume` answered `status:"running"` whatever happened. |
| `POST /api/v2/planning/jobs/{id}/start`, `/resume` | Same object, nested: HTTP 200 `{job, autonomy:{status:"rejected", ...}}`. |
| `POST /api/v2/debug/sensors/inject-tilt`, `/inject-tof` | Crossing the threshold now latches the E-stop (they call the real interlock manager). Injecting a value back in range ends the interlock, after which the E-stop can be cleared. |
| `POST /api/v2/maintenance/imu/calibrate` | SIM: unchanged (`status: "simulated"`). Hardware: **501**, `detail` says the routine is not available on this platform. `GET` on the same path is unchanged. |
| `GET /api/v2/status` | `safety_status.tilt_detected`, `obstacle_detected`, `blade_safety_ok` are now derived from the active interlocks and the latch; `motor_status` is `moving`/`idle` from the tractor's commanded state. |
| `GET /api/v2/telemetry/export` (CSV) | `battery_channel` value is `ina3221_ch3` (was `ina3221_ch1`). |
| `GET /api/v2/system/selftest` | `ultrasonic` block and `summary.ultrasonic_gpio_accessible`, `summary.ultrasonic_sensors_ok` removed (the probe claimed GPIO 4/9/10/11). |
| `GET /api/v2/sensors/health` and health reports | no `ultrasonic` sensor entry; hardware checks no longer list `motor_controller`. |
| `GET/PUT /api/v2/settings*` | `hardware.robohat_port` is no longer part of the settings model. |
| Rate limit | `/api/v2/tractor/starter*` has its own bucket (10 req/s, burst 30). The `/control/drive` and `/control/blade` overrides are gone. |

`/api/v1/*`: all six routes are kept. None has a caller in `frontend/src`; each has a contract test
(`tests/contract/test_status.py`, `test_auth_login.py`, `test_zones.py`, `test_jobs.py`).

## 3. New starter API (press and hold, owner decision D6)

All three under `/api/v2`. `start` and `keepalive` need the platform enabled and operator auth
(503 / 401 otherwise); `stop` is always accepted.

| Method | Path | Request body | Meaning |
|---|---|---|---|
| POST | `/tractor/starter/start` | none | Energise the starter relay. The only call that can turn it on. While already cranking it acts as a keepalive and does not restart the maximum-crank clock. |
| POST | `/tractor/starter/keepalive` | `{ "crank_id": int }` (optional) | Re-assert the hold. Send about every 250 ms. Never energises the relay. |
| POST | `/tractor/starter/stop` | none | Release. |

Response of all three (HTTP 200):

| Field | Type | Notes |
|---|---|---|
| `status` | `"ok"` or `"rejected"` | |
| `reason` | string | only on `rejected`: `emergency stop active`, `motors not authorized`, `blade/PTO must be disengaged to start`, `drive levers must be neutral to start`, `starter resting (N s left)`, `not cranking` |
| `cranking` | bool | |
| `crank_id` | int | increments on every crank start; pass it back in the keepalive |
| `crank_elapsed_s` | float | live while cranking, else 0 |
| `crank_end_reason` | string or null | `released`, `keepalive_timeout`, `max_time`, `emergency_stop`, `interlock`, `stop_engine` |
| `engine` | `off`, `starting`, `running` | |
| `max_crank_s`, `keepalive_timeout_s` | float | the configured limits, so the client can size its timer |

A `start` refused by an interlock answers `{status:"rejected", reason}` only.

Limits (`config/tractor.yaml` `relays.starter`): `max_crank_s: 5.0`, `keepalive_timeout_s: 0.6`,
`rest_s: 10.0`. The relay drops by itself on any of them, on an E-stop, on `revoke`, on
`stop-engine`, and when a lever leaves neutral or the blade comes on during the crank.

Engine state after a crank (there is no engine-run sensor): `released` sets `engine: "running"`;
every other ending restores the state from before the crank.

## 4. Telemetry: topics and fields

### Removed

| Topic / field | Note |
|---|---|
| topic `telemetry.ultrasonic` | removed |
| `ultrasonic` block in `telemetry/updates`, in `GET /api/v2/dashboard/telemetry` source data and in the `_generate_telemetry` dict | removed |
| `SensorType` value `ultrasonic`, interlock type `ultrasonic_obstacle` | removed |

### Changed

| Topic | Field | Before | After |
|---|---|---|---|
| `system.performance` | `cpu_usage_percent`, `memory_usage_percent`, `disk_usage_percent`, `temperature_c` | random in every mode | read from `/proc/stat`, `/proc/meminfo`, the root filesystem and `thermal_zone0`; `null` when unreadable (CPU is `null` on the first sample) |
| `system.performance` | `source`, `simulated` | `"simulated"` | `"host"`, `false` |
| `system.connectivity` | `wifi_signal_strength` | random | dBm of the first interface in `/proc/net/wireless`, else `null` |
| `system.connectivity` | `wifi_interface` | absent | **new**: that interface's name, else `null` |
| `system.connectivity` | `internet_connected`, `mqtt_connected` | random booleans | `null` (nothing measures them) |
| `system.connectivity` | `source`, `simulated` | `"live"`/`"simulated"` | `"host"`, `false` |
| `telemetry.system`, `system.health`, `telemetry/updates` | `uptime_seconds` | epoch seconds | seconds since the backend process started |
| `telemetry.motors`, `telemetry/updates` | `motor_status` | constant `"idle"` | `"moving"` / `"idle"` from the tractor's commanded state |
| `telemetry/updates` (sensor manager missing) | `simulated` | absent | `true` in SIM. On hardware the synthetic ToF and stereo values are `null`, `source: "unavailable"`, `simulated: false` |
| `telemetry.tractor` (`tractor{}`), `GET /api/v2/tractor/state` | new fields | - | `cranking` (bool), `crank_id` (int), `crank_elapsed_s` (float), `last_crank_s` (float or null), `crank_end_reason` (string or null) |

Unchanged names: every other `telemetry.tractor` field, `telemetry.power`, `telemetry.navigation`,
`telemetry.sensors`, `telemetry.environmental`, `telemetry.tof`, `telemetry.stereo_camera`,
`telemetry.weather`, `jobs.progress`, `system.safety`.

## 5. Model / config names changed

| Where | Before | After |
|---|---|---|
| `INA3221Reading` (`models/power_management.py`) | `channel1_voltage/current/power` (battery) | `channel3_voltage/current/power` |
| `PowerSpecification.ina3221_channels` (`models/hardware_baseline.py`) | `channel_1: Battery` | `channel_1: Unused`, `channel_2: Unused`, `channel_3: Battery` |
| `HardwareConfig` / `config/hardware.yaml` | `motor_controller`, `blade_controller` | removed |
| `SafetyLimits` / `config/limits.yaml` | `ultrasonic_obstacle_distance_cm`, `ultrasonic_enabled` | removed |
| `config/tractor.yaml` `relays.starter` | `pulse_ms: 800` | `max_crank_s`, `keepalive_timeout_s`, `rest_s` |
| `HardwareSettings` / `config/default.json` | `robohat_port` | removed |
| `HardwareBaseline.drive_controller`, `SystemConfiguration.drive_controller` and their enums | present | removed |

## 6. Deleted modules

Services: `robohat_service`, `motor_service`, `blade_service`, and the six with no importer:
`telemetry_hub`, `jobs_service`, `maps_service`, `settings_service`, `power_service`, `camera_client`.
Drivers: `drivers/motor/robohat_rp2040.py`, `drivers/blade/ibt4_gpio.py`, `drivers/sensors/ultrasonic_driver.py`.
API: `api/motors.py`. Models: `motor_control.py`, `motor_command.py`. Script: `scripts/test_ultrasonic.py`.
CLI: the `drive` and `blade` commands of `cli/control_commands.py`.
Tests deleted with them: `test_robohat_rp2040_driver`, `test_robohat_service_usb_control`,
`test_ibt4_blade_driver`, `test_ultrasonic_driver`, `test_sensor_manager_ultrasonic`,
`test_jobs_waypoints`, `test_jobs_execution`, `test_maps_service`, `test_settings_service` (unit),
`test_manual_teleop` (contract).

## 7. Left in place (see the phase report)

- `MowerDataFrame.ultrasonic` (`UltrasonicData`) and the three ultrasonic slots of the 20-value
  sensor vector in `ai_inference_service`: they are the recorded-dataset format and the VLA model's
  input shape. Nothing fills them any more (they read 0.0, as they already did with the array disabled).
- `ThorLinkService`, `hardware/control`, `safety/interlock_validator.py`.
