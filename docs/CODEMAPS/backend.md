<!-- Updated: 2026-12-24 | First generated: 2026-10-06 | Token estimate: ~1100 -->
# Backend (FastAPI, `backend/src/`)

Nothing here is validated on the mower; the tests run in `SIM_MODE=1`.

## Middleware chain (main.py, applied in this order)
global rate limit → input_validation → security → api_key_auth → correlation → sanitization → body
limit (added last, so outermost)
(`middleware/*.py`, registered via `register_*` helpers). Auth is deliberately disabled project-wide
(`OPERATOR_AUTH_REQUIRED=0` in the systemd unit). The stop routes are exempt from rate limiting by
exact path (`middleware/rate_limiting.py`, `SAFE_DIRECTION_PATHS`); the tractor command POSTs share
one allowance and `GET /api/v2/tractor/state` has its own.

## Router mounts (main.py)
| Prefix | Module | Main routes |
|---|---|---|
| /api/v2 | api/rest.py (434 L, legacy) | control/{emergency,emergency-stop}, map/{zones,locations}, docs/*, verification-artifacts |
| /api/v2 | routers/auth.py | auth/{login,logout,refresh,profile}, control/manual-unlock |
| /api/v2 | routers/telemetry.py | telemetry/{stream,export,ping}, dashboard/telemetry, **WS** ws/telemetry, plus HTTP handshake checks on ws/{telemetry,settings,notifications} |
| /api/v2 | routers/{halow,rtk_base,diagnostics,history,schedules,coverage,map_imagery,teach} | halow/link[/check], rtk/base, diagnostics/{summary,logs}, history/jobs[/{id}], schedules/*, coverage/{patterns,preview}, map/imagery[/download], teach/* |
| /api/v2/thor | routers/thor.py | thor/{link,uploads} (read only) |
| /api/v2/ops | routers/ops.py | ops/{inventory,backup,calibration/check} |
| /api/v2 | routers/sensors.py | sensors/{gps,imu,tof,power,environmental}/status, sensors/gps/rtk/diagnostics, sensors/health, dashboard/status, debug/sensors/inject-{tof,tilt} (SIM only) |
| /api/v2 | routers/maintenance.py | health/{liveness,readiness}, maintenance/imu/calibrate, system/{selftest,timezone} |
| /api/v2/recording | routers/recording.py | start/stop/pause/resume/status, sessions[/{id}] |
| /api/v2/camera | routers/camera.py | status, start, config, frame, npu-frame, stream.mjpeg, stereo/{status,frame,stream.mjpeg} |
| /api/v2/ai | routers/ai_control.py | status, enable/disable, model, metrics[/reset], health, detectors, cutline, thor/stereo |
| /api/v2 | routers/{maps,autonomy,planning,settings,weather} | map/configuration, navigation/{start,stop,pause,resume,return,status}, control/mode, planning/jobs, settings/*, weather/* |
| /api/v2 | routers/tractor.py | tractor/{state,attest,authorize,revoke,command,left-lever,right-lever,throttle,blade,stop-engine,emergency-stop,clear-emergency} |
| /api/v2 | routers/controllers.py | controllers, controllers/rearm, power/channels |
| /api/v2 | routers/capture.py | capture/{start,stop,status} (W1 teleop logger) |
| /api/v2 | api/safety.py | control/emergency_clear |
| own paths | api/{metrics,status,navigation,fusion,dashboard,health,mission}.py | /metrics, /health, /healthz, /api/v2/{health,missions/*,nav/*,status,ws/status,fusion/state,dashboard/metrics}, /api/v2/debug/{gps/inject,geofence} |
| /api/v1 | api/rest_v1.py | auth/login, status, maps/zones, mow/jobs (compat) |

## Services (`services/`, one long-lived object each, mostly reached through `get_<x>_service()`)
| Service | Lines | Drives |
|---|---|---|
| sensor_manager | 1023 | drivers/sensors/{gps,bno085,vl53l0x,ina3221,bme280,stereo_camera} |
| websocket_hub (+ websocket_topics, websocket_telemetry) | 453 | WS topic fan-out, the telemetry loop |
| navigation_service (+ navigation_* mixins) | 528 | nav/*; waypoint following, mission execution, return to base, the pre-drive zone check |
| mission_service | 542 | mission lifecycle; start and resume refusals; `halt_for_estop` |
| tractor_service (+ tractor_gates/stop/supervision/attestation/config) | 1218 | drivers/actuators/{pca9685_driver,tractor_actuators}; interlock list, safing, command deadman (+ on_change hook → capture) |
| controller_link_service (+ controller_peer, controller_link_config, controller_link_report) | 617 / 293 / 199 / 299 | UDP heartbeat with the peer controller; stops the mower on its loss (`interlocks.stop_on_peer_loss`, owner ruling R36); reads config/controllers.yaml |
| camera_stream_service | 2702 | camera + drivers/ai/{hailo_driver,yolo26} (detector IPC: status/release/reload, and the VLA); owns the stereo camera and its on-demand depth view (`get_stereo_depth`) |
| stereo_depth | 243 | the colourised disparity map of a stereo pair (OpenCV StereoSGBM, imported lazily); used only by camera_stream_service |
| ai_inference_service | 853 | the VLA: builds tensors and runs them through the camera service's Hailo (`load_vla`, `infer_vla`) |
| capture_service + capture_integrity | 603 / 78 | gps/imu/commands/camera/state JSONL sessions, integrity gate |
| thor_link_service (+ thor_link_wiring, thor_plan_follower) | 782 | Pi↔Thor UDP protocol (models/thor_link.py); wired into main.py, off until config/thor_link.yaml enables it |
| acme_service, auth_service, autonomy_service, calibration_service, camera_ipc_client, cutline_service, halow_link_service, hw_selftest, ntrip_client, peer_detector_service, perimeter_recorder, remote_access_service, teach_service, thor_stereo_service, thor_uploader, timezone_service, vision_obstacle_guard, weather_service | – | domain logic |

## Safety (`safety/`, high-risk)
- **estop_handler**: the ONE E-stop latch (`latch_estop`, `trigger_emergency_stop`, `clear_emergency_stop`, `restore_latch`). Every stop entry point latches it; it halts missions and the AI loop; it is persisted across a restart.
- watchdog, tractor_safety_monitor (tilt from the IMU reading; runs on both platforms, without the watchdog and the actuation self-check while the tractor platform is disabled), safety_triggers (tilt, obstacle, low battery, high temperature; tilt and obstacle hold the clear), safety_monitor, motor_authorization, safety_validator (`validate_on_start`).
- The IMU is on the Libre Alta; off SIM the driver reads its sealed stream (`imu.transport: remote-udp`), so the tilt trigger acts on hardware: over the limit it latches the E-stop, on the disabled platform too. The stop on a lost IMU reading or a lost Alta needs the enabled platform.
- obstacle_stop (ToF guard: caps or holds autonomous motion, and latches the obstacle interlock at the stop line) and live_triggers (battery and temperature) act on the live sensor readings.
- Missions, return to base, the AI loop and Thor plan legs check the saved boundary and exclusion zones on every tick (`nav/geofence_validator.Containment`); a breach latches the E-stop. Manual driving is not fenced. The older breach stop in `api/navigation.py` belongs to its `debug/geofence` and `debug/gps/inject` routes, which answer 404 outside SIM.

## Drivers (`drivers/`)
actuators/{pca9685_driver,tractor_actuators}, sensors/{gps,bno085,vl53l0x,ina3221,bme280,stereo_camera}_driver + bno085_rvc, lsm9ds1, nmea_feed, ai/{hailo_driver,yolo26,tensor_wire}, base.

## Navigation algorithms (`nav/`, unit-testable)
coverage_patterns, coverage_planner, coverage_route, coverage_rows, edge_laps, lap_plan, zone_coverage, path_planner, path_follower, path_clearance, home_route, geofence_validator, fence_limits, outline_fence, mower_outline, fix_limits, pose_tracker, heading_estimator, motion_watch, odometry, gps_degradation, geoutils, camera_ground, location_features, thor_strategist.

## Core (`core/`)
config_loader, config, persistence (SQLite), ipc, message_bus, message_persistence, observability, health, logging, logger, log_redaction, secrets_manager, credential_policy, env_validation, tls_status, network_posture, peer_address, connection_guard, uvicorn_protocol, ws_policy, service_manager, tasks, off_loop, freshness, context, globals, robot_state_manager, simulation, system_metrics, driver_registry, weather_client.
