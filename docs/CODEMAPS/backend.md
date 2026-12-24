<!-- Updated: 2026-11-22 for feat/project-alignment | First generated: 2026-10-06 | Token estimate: ~1000 -->
# Backend (FastAPI, `backend/src/`)

Nothing here is validated on the mower; the tests run in `SIM_MODE=1`.

## Middleware chain (main.py, applied in this order)
global rate limit → input_validation → security → api_key_auth → correlation → sanitization
(`middleware/*.py`, registered via `register_*` helpers). Auth is deliberately disabled project-wide
(`OPERATOR_AUTH_REQUIRED=0` in the systemd unit). The stop routes are exempt from rate limiting by
exact path (`middleware/rate_limiting.py`, `SAFE_DIRECTION_PATHS`); `/api/v2/tractor` and
`/api/v2/tractor/starter` have their own allowance.

## Router mounts (main.py)
| Prefix | Module | Main routes |
|---|---|---|
| /api/v2 | api/rest.py (434 L, legacy) | control/{emergency,emergency-stop}, map/{zones,locations}, docs/*, verification-artifacts |
| /api/v2 | routers/auth.py | auth/{login,logout,refresh,profile}, control/manual-unlock |
| /api/v2 | routers/telemetry.py | telemetry/{stream,export,ping}, dashboard/telemetry, **WS** ws/telemetry, plus HTTP handshake checks on ws/{telemetry,settings,notifications} |
| /api/v2 | routers/sensors.py | sensors/{gps,imu,tof,power,environmental}/status, sensors/gps/rtk/diagnostics, sensors/health, dashboard/status, debug/sensors/inject-{tof,tilt} (SIM only) |
| /api/v2 | routers/maintenance.py | health/{liveness,readiness}, maintenance/imu/calibrate, system/{selftest,timezone} |
| /api/v2/recording | routers/recording.py | start/stop/pause/resume/status, sessions[/{id}] |
| /api/v2/camera | routers/camera.py | status, start, frame, stream.mjpeg |
| /api/v2/ai | routers/ai_control.py | status, enable/disable, model, metrics, health, datasets |
| /api/v2 | routers/{maps,autonomy,planning,settings,weather} | map/configuration, navigation/{start,stop,pause,resume,return,status}, control/mode, planning/jobs, settings/*, weather/* |
| /api/v2 | routers/tractor.py | tractor/{state,authorize,revoke,command,left-lever,right-lever,throttle,blade,stop-engine,emergency-stop,clear-emergency}, tractor/starter/{start,keepalive,stop} |
| /api/v2 | routers/controllers.py | controllers, controllers/rearm, power/channels |
| /api/v2 | routers/capture.py | capture/{start,stop,status} (W1 teleop logger) |
| /api/v2 | api/safety.py | control/emergency_clear |
| own paths | api/{metrics,status,navigation,fusion,dashboard,health,mission}.py | /metrics, /health, /healthz, /api/v2/{missions/*,nav/*,status,fusion/state,dashboard/metrics}, /api/v2/debug/{gps/inject,geofence} |
| /api/v1 | api/rest_v1.py | auth/login, status, maps/zones, mow/jobs (compat) |

There are no schedule, GPS-policy or coverage-plan routes.

## Services (`services/`, one long-lived object each, mostly reached through `get_<x>_service()`)
| Service | Lines | Drives |
|---|---|---|
| sensor_manager | 925 | drivers/sensors/{gps,bno085,vl53l0x,ina3221,bme280,stereo_camera} |
| websocket_hub | 1081 | WS topic fan-out, the telemetry loop |
| navigation_service | 1061 | nav/*; waypoint following, mission execution, the pre-drive zone check |
| mission_service | 311 | mission lifecycle; start and resume refusals; `halt_for_estop` |
| tractor_service | 791 | drivers/actuators/{pca9685_driver,tractor_actuators}; interlock list, press-and-hold starter, safing (+ on_change hook → capture) |
| controller_link_service (+ controller_peer, controller_link_config, controller_link_report) | 617 / 293 / 199 / 299 | UDP heartbeat with the peer controller; stops the mower on its loss (`interlocks.stop_on_peer_loss`, owner ruling R36); reads config/controllers.yaml |
| camera_stream_service | 2654 | camera + drivers/ai/{hailo_driver,yolo26} (detector IPC: status/release/reload); owns the stereo camera and its on-demand depth view (`get_stereo_depth`) |
| stereo_depth | 243 | the colourised disparity map of a stereo pair (OpenCV StereoSGBM, imported lazily); used only by camera_stream_service |
| ai_inference_service | 608 | drivers/ai/hailo_driver (HailoRT 4.24, hailo8l HEFs) |
| capture_service + capture_integrity | 470 / 78 | gps/imu/commands/camera/state JSONL sessions, integrity gate |
| thor_link_service | 172 | Pi↔Thor UDP protocol (models/thor_link.py); not yet wired into main.py |
| acme_service, ai_service, auth_service, autonomy_service, calibration_service, camera_ipc_client, hw_selftest, ntrip_client, perimeter_recorder, remote_access_service, thor_uploader, timezone_service, weather_service | – | domain logic |

## Safety (`safety/`, high-risk)
- **estop_handler**: the ONE E-stop latch (`latch_estop`, `trigger_emergency_stop`, `clear_emergency_stop`, `restore_latch`). Every stop entry point latches it; it halts missions and the AI loop; it is persisted across a restart.
- watchdog, tractor_safety_monitor (tilt from the IMU reading; started only when the tractor is enabled), safety_triggers (tilt, obstacle, low battery, high temperature; tilt and obstacle hold the clear), safety_monitor, motor_authorization, safety_validator (`validate_on_start`).
- Off SIM the BNO085 driver returns no reading, so the tilt trigger cannot fire on hardware. The obstacle trigger is called only from the SIM-only debug route `debug/sensors/inject-tof`. The geofence-breach stop in `api/navigation.py` is evaluated only inside the routes `debug/gps/inject`, `debug/geofence` and `nav/waypoints`, and the geofence it tests is set only by `debug/geofence`; no periodic check runs it against the live position. Those two debug routes in `api/navigation.py` have no SIM check (the test for SIM-only injection covers the two in `routers/sensors.py`).

## Drivers (`drivers/`)
actuators/{pca9685_driver,tractor_actuators}, sensors/{gps,bno085,vl53l0x,ina3221,bme280,stereo_camera}_driver, ai/{hailo_driver,yolo26}, base.

## Navigation algorithms (`nav/`, unit-testable)
coverage_patterns, coverage_planner, zone_coverage, path_planner, geofence_validator, obstacle_avoidance, odometry, gps_degradation, geoutils, location_features, thor_strategist.

## Core (`core/`)
config_loader, config, persistence (SQLite), ipc, message_bus, message_persistence, observability, health, logging, secrets_manager, env_validation, tls_status, robot_state_manager, simulation, system_metrics, driver_registry, weather_client.
