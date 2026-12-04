<!-- Updated: 2026-11-22 for feat/project-alignment | First generated: 2026-10-06 | Token estimate: ~800 -->
# Architecture

LawnBerry Pi v3 is an autonomous mower (Toro TimeCutter 77603, 60 in zero-turn). The Raspberry Pi 5 is the primary controller and the Libre Alta the backup controller; each has its own HaLow link to an access point. The failsafe is software-only (constitution 6.0.0): the two are meant to monitor each other by heartbeat. The heartbeat exists in the backend as an **observe-only** service: it reports a lost peer and takes no action. The same service can be configured as the backup role; whatever runs on the Alta must speak the same 52-byte heartbeat format (`plan/2026-11-22-alignment/05-controller-api.md`). The Thor and the workshop machine are off the runtime safety path. Nothing below is validated on the mower.

```
 operator browser ──HTTP/WS──► nginx / frontend/server.mjs (Express static + proxy)
                                   │  /api, /api/v2/ws/telemetry
                                   ▼
 ┌──────────────── Raspberry Pi 5 + Hailo-8L (systemd, /apps/lawnberry-pi) ────────────────┐
 │ FastAPI backend.src.main:app                                                              │
 │  middleware ─► api/ + api/routers/ ─► services/ ─► drivers/ ─► GPIO / I2C / UART / USB   │
 │                                     │            └► safety/ (one E-stop latch, watchdog,  │
 │                                     │                        interlocks)                  │
 │                                     ├► nav/ (pure algorithms)                             │
 │                                     ├► core/persistence ─► SQLite data/lawnberry.db       │
 │                                     └► websocket_hub ─► WS telemetry topics               │
 │ lawnberry-camera.service owns the camera ─unix sock─► camera_ipc_client (backend)         │
 └──────────┬────────────────────────────────────────────┬──────────────────────────────────┘
            │ UDP heartbeat, 52-byte datagram,           │ WiFi HaLow, compact JSON UDP (≤1,200 B),
            │ controller_link_service (observe-only;     │ thor_link_service (not wired into main.py)
            │ off until config/controllers.yaml is set)  ▼
            ▼                                   NVIDIA Thor: coverage strategist (nav/thor_strategist.py);
   Libre Alta (backup controller)               decides WHERE, never WHETHER safe
   Workshop x86 (offline, $LB): Isaac Sim SDG, auto-labelling, YOLO training, Hailo compile
     (workshop/*.py, scripts/isaacsim-*.sh, scripts/hailo_compile.sh) → artifacts only
```

## Platforms
- **mower** (the only platform; dormant, `config/tractor.yaml enabled:false`): Toro 77603 zero-turn. Lever and throttle servos on a PCA9685, starter and PTO relays on GPIO. `config/tractor.yaml` still drives all three servos from one PCA9685; the design puts the throttle on the Alta's (see `docs/tractor-platform.md`).
- The push-mower platform (RoboHAT RP2040 drive, IBT-4 blade, ultrasonic sensors) is removed from the design and from the code.

## Data flow (telemetry)
```
drivers/sensors/* → sensor_manager → websocket_hub
  → topics telemetry.{navigation,power,sensors,tof,tractor,controllers,...}, system.*
  → frontend services/websocket.ts (one shared socket) → Pinia stores → views
```

## Control flow (manual command)
```
TractorControlView / scripts/teleop.py → POST /api/v2/tractor/* → middleware chain
  → api/routers/tractor.py (503 while enabled:false)
  → tractor_service: _gates() interlock list refuses or allows
  → drivers/actuators/pca9685_driver (I2C) and relay GPIO
```

## Stop path (one latch)
```
any stop entry point (shell E-stop → /tractor/emergency-stop, legacy /control/emergency*,
  nav mode EMERGENCY_STOP, geofence breach, tilt/obstacle trigger, tractor watchdog)
  → safety/estop_handler.latch_estop: set the latch, park running missions as paused,
    cancel the AI drive loop
  → tractor_service.emergency_stop: starter and PTO relays off, authorisation revoked,
    levers neutral and throttle idle (own task, each write retried once)
  → latch persisted to SQLite; restored at the next start
The engine is left running. Clearing is an explicit operator action and is refused while a
tilt or obstacle interlock is active. Stop routes are exempt from rate limiting.
```

## Boot (lifespan, backend/src/main.py)
1. Load the config into `app.state`: hardware.yaml and limits.yaml via core/config_loader.
2. Restore the E-stop latch from the database (an unreadable row comes up latched).
3. Start the GPS degradation monitor.
4. Run the safety-limits validation.
5. If the tractor is enabled, initialize it (levers neutral, throttle idle, both relays off) and start the tractor watchdog and the tractor safety monitor.
6. Start the controller link service. It opens no socket until it is fully configured, and never in SIM, where it reports a simulated peer marked `simulated`.
7. Start the camera client and the telemetry loop.

On shutdown the tractor outputs are parked first (same writes as a stop, without latching).

## Constraints (see docs/constitution.md)
- **Camera ownership:** camera-stream.service alone owns the camera; everything else consumes it over IPC.
- **Dependencies:** Coral/edgetpu packages are banned from the main env.
- **Simulation:** `SIM_MODE=1` makes every hardware path simulated (CI and off-Pi).
- **Driver imports:** hardware libraries are imported lazily inside functions.
