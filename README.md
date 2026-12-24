# LawnBerry Pi v3

**Professional Autonomous Mowing System with AI-Powered Navigation**

An autonomous lawn mower: a Toro TimeCutter 77603 (60 in) zero-turn conversion controlled by a Raspberry Pi 5 with Hailo 8L AI accelerator (primary) and a Libre Alta (backup), with a Vision-Language-Action (VLA) inference path (no trained model yet), RTK GPS positioning, multi-sensor fusion, and a professional web dashboard. The mower platform is dormant pending physical bring-up; nothing has been validated on the mower.

---

## Features

### AI-Powered Autonomous Navigation
- **Vision-Language-Action (VLA) Model**: a teacher (ResNet50 visual encoder, 4-layer Transformer) to be distilled into the model the Pi runs; no trained model exists yet
- **Hailo 8L Acceleration**: the Pi's 13 TOPS INT8 accelerator runs the camera detector, and the VLA once there is one
- **Sensor Inputs**: camera image, GPS, IMU and ToF ranges to the VLA; stereo depth from the Thor feeds a separate vision guard

### Precision Positioning
- **RTK GPS**: Centimeter-level accuracy via LC29H-DA dual-band GNSS module
- **NTRIP**: RTK corrections from a caster (the deployed Pi uses a public RTK2go base) or from the own base
- **Position Loss**: a mission that loses position or heading holds, then safe-stops and pauses
- **Geofencing**: the saved boundary and exclusion zones hold the whole machine, not only the antenna

### Safety Systems
- **Multi-Layer Obstacle Detection**: ToF (VL53L0X, not fitted yet); stereo depth from the Thor (no verdict until the mower is measured); the camera detectors are advisory
- **Emergency Stop**: Software E-STOP with watchdog timer, a guard that makes the outputs safe when the backend hangs or dies, and a Pi 5 / Libre Alta peer heartbeat (a lost Alta stops the mower once the platform is enabled). There is no external hardware watchdog and no added physical E-stop (constitution 6.0.0), so the software stop path is the only stop path. The engine is meant to keep running on an E-stop; the stop also drops the engine-kill relay, which nothing energises yet ([open decision 22](docs/tractor-platform.md)). Software cannot stop the engine today.
- **Tilt Protection**: rollover cutoff from the IMU (a Raspberry Pi Sense HAT's LSM9DS1 on the Libre Alta). The tilt monitor runs on the deployed Pi with the platform disabled too; the cutoff has not been tested on the mower
- **Safety Interlocks**: Motor authorization, blade guards, perimeter enforcement

### Professional Dashboard
- **Real-Time Telemetry**: 5Hz WebSocket streaming of all sensor data
- **Interactive Mission Planner**: Draw boundaries, set waypoints, configure mowing patterns
- **Live Camera Feeds**: Stereo (with a relative depth view) and Pi Camera streams
- **1980s Cyberpunk UI**: Professional dark theme with Orbitron fonts and neon accents

### Training Infrastructure (Thor Server)
- **NVIDIA Jetson AGX Thor**: Blackwell GPU with 2070 TFLOPS for AI training
- **Isaac Sim Environment**: Synthetic labelled images (`workshop/isaac_sdg.py`); the obstacle detector is trained on real photos only
- **NVIDIA Cosmos**: Synthetic data augmentation and domain randomization
- **Knowledge Distillation**: Teacher-student pipeline for Hailo 8L deployment

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    TRAINING INFRASTRUCTURE (NVIDIA Thor)                     │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐                    │
│  │  Isaac Sim    │  │    Cosmos     │  │  LawnMower    │                    │
│  │  Environment  │──│   Augment     │──│     VLA       │                    │
│  │  (Simulation) │  │  (Synthetic)  │  │   (Policy)    │                    │
│  └───────────────┘  └───────────────┘  └───────────────┘                    │
│                                      │                                       │
│                           Model Distillation                                 │
│                                      ▼                                       │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
                              Wireless Link
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      EDGE INFERENCE (Raspberry Pi 5)                         │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐  ┌──────────────┐ │
│  │   Hailo 8L    │  │    Stereo     │  │     GPS       │  │  ToF Sensors │ │
│  │   (13 TOPS)   │──│    Camera     │──│   LC29H-DA    │──│  VL53L0X x2  │ │
│  │   INT8 Model  │  │  ELP-960P     │  │   RTK/GNSS    │  │  I2C 0x29/30 │ │
│  └───────────────┘  └───────────────┘  └───────────────┘  └──────────────┘ │
│                              │                                               │
│                    LawnBerry Pi Backend (FastAPI)                            │
│                              │                                               │
│                    Mower actuation (PCA9685, relays)                         │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Hardware Requirements

### Edge Device: Raspberry Pi 5 + Hailo 8L
| Component | Specification |
|-----------|---------------|
| CPU | Broadcom BCM2712, Cortex-A76 @ 2.4GHz |
| AI Accelerator | Hailo 8L M.2 (13 TOPS INT8) |
| Memory | 8-16GB LPDDR4X |
| Storage | 128GB microSD + USB SSD |
| OS | Ubuntu 24.04 (64-bit), as deployed |
| Backup controller | Libre Alta (peer heartbeat, the IMU and an advisory detector) |
| HaLow | Each controller has its own HaLow link to an access point |

### Sensors
| Sensor | Model | Interface | Purpose |
|--------|-------|-----------|---------|
| Stereo Camera | ELP-USB960P2CAM-V90 | USB 2.0 | Depth perception |
| Pi Camera | Raspberry Pi Camera 2 | CSI | The Alta's detector and cut line |
| GPS/RTK | LC29H(DA) HAT | UART | Centimeter positioning |
| IMU | Raspberry Pi Sense HAT (LSM9DS1) on the Libre Alta; BNO085 alternative, not fitted | I2C on the Alta, streamed to the Pi over Ethernet (BNO085: UART) | Roll and pitch for the tilt cutoff |
| ToF | VL53L0X x2 | I2C | Front obstacle ranging (not fitted yet) |

### Mower Actuation (Toro TimeCutter 77603, 60 in zero-turn)
| Component | Model | Interface |
|-----------|-------|-----------|
| Drive levers | Two lever servos (owner-reported 150 kg class; make and ratings to be inspected) | Pi 5 PCA9685 (I2C PWM) via a servo multiplexer |
| Throttle | MG995 servo | Pi 5 PCA9685, channel 1 (designed for the Alta's, whose I2C bus is undecided) |
| Engine start | None: a person starts the engine with the key | — |
| Engine kill | Relay, energise to run; nothing energises it yet | GPIO20 |
| Blade (PTO) | Software on/off is required; no engaging contact is designed yet (open design item, conflict C1) | Relay, GPIO26 |
| Battery | The mower's own 12V starting battery | INA3221 monitoring (I2C), channel 3 |

Open hardware decisions (seat circuit, engine-kill contact, the Alta's relay pins and I2C address,
converter models, the PTO engaging contact) are listed once in
[docs/tractor-platform.md](docs/tractor-platform.md) under "Open decisions".

### Training Server (Optional)
| Component | Specification |
|-----------|---------------|
| Platform | NVIDIA Jetson AGX Thor |
| GPU | Blackwell architecture (2070 TFLOPS FP4) |
| Memory | 128GB unified RAM |
| Storage | 8TB NVMe array |
| Software | JetPack 7.x, Isaac Sim 6.2, Cosmos 2.5 |

---

## Quick Start

### Prerequisites
- Raspberry Pi 5 (8GB+ recommended)
- Ubuntu 24.04 64-bit (as deployed)
- Python 3.12 as deployed (3.11 and 3.12 supported)
- [uv](https://docs.astral.sh/uv/) (Python environment)
- Node.js 18+ (for frontend)

### Installation

```bash
# Clone the repository
git clone https://github.com/KhryptorGraphics/lawnberry-pi.git
cd lawnberry-pi

# Backend: .venv with the locked dependencies, hardware extras included
uv sync --frozen --all-extras --dev

# Frontend
cd frontend
npm ci
```

### Running the System

Without the hardware, from the repository root:

```bash
# Terminal 1: Backend API. SIM_MODE=1 exactly: any other value means real hardware.
# OPERATOR_AUTH_REQUIRED=0 as the deployed service sets it; without it, writes need a login.
SIM_MODE=1 OPERATOR_AUTH_REQUIRED=0 uv run uvicorn backend.src.main:app --host 127.0.0.1 --port 8081 --reload

# Terminal 2: Frontend Dashboard (proxies /api to port 8081)
cd frontend
npm run dev
```

On the Pi the backend and the dashboard are systemd services; deploy a tag as
[docs/runbooks/deploy.md](docs/runbooks/deploy.md) says.

### Access Points
| Service | URL |
|---------|-----|
| Dashboard | http://localhost:3000 |
| API Docs | http://localhost:8081/docs |
| WebSocket | ws://localhost:8081/api/v2/ws/telemetry |

---

## API Reference

### AI Control

```bash
# Enable AI autonomous mode (the reply says why when it is refused)
curl -X POST http://localhost:8081/api/v2/ai/enable \
  -H "Content-Type: application/json" \
  -d '{"mode": "ai_autonomous"}'

# Check AI status
curl http://localhost:8081/api/v2/ai/status

# View inference metrics
curl http://localhost:8081/api/v2/ai/metrics

# Disable AI mode (return to manual)
curl -X POST http://localhost:8081/api/v2/ai/disable
```

### Telemetry

```bash
# Get current sensor readings
curl http://localhost:8081/api/v2/dashboard/telemetry

# Get GPS position
curl http://localhost:8081/api/v2/sensors/gps/status

# Get battery status
curl http://localhost:8081/api/v2/sensors/power/status
```

### Mission Control

```bash
# Create a new mission (each waypoint: lat, lon, optional blade_on and speed)
curl -X POST http://localhost:8081/api/v2/missions/create \
  -H "Content-Type: application/json" \
  -d '{"name": "Front Yard", "waypoints": [{"lat": 0.0001, "lon": 0.0001}, {"lat": 0.0001, "lon": 0.0002}]}'

# The id that create returned
ID=paste-the-id-here

# Start mission (refused with 409 and the reason while a gate is unmet)
curl -X POST http://localhost:8081/api/v2/missions/$ID/start

# Pause/Resume mission
curl -X POST http://localhost:8081/api/v2/missions/$ID/pause
curl -X POST http://localhost:8081/api/v2/missions/$ID/resume

# Emergency stop (what the dashboard's E-STOP calls)
curl -X POST http://localhost:8081/api/v2/tractor/emergency-stop
```

---

## Project Structure

```
lawnberry-pi/
├── backend/
│   └── src/
│       ├── api/              # FastAPI routes
│       │   └── routers/      # API endpoint modules
│       ├── core/             # Configuration and startup
│       ├── drivers/          # Hardware abstraction
│       │   ├── actuators/    # PCA9685 servo driver, lever/throttle servos, PTO and engine-kill relays
│       │   ├── ai/           # Hailo inference driver
│       │   └── sensors/      # Sensor drivers
│       ├── fusion/           # Sensor fusion algorithms
│       ├── models/           # Pydantic data models
│       ├── nav/              # Navigation algorithms
│       ├── safety/           # Safety systems
│       │   ├── estop_handler.py
│       │   ├── safety_monitor.py
│       │   └── watchdog.py
│       └── services/         # Business logic
│           ├── ai_inference_service.py
│           ├── navigation_service.py
│           ├── sensor_manager.py
│           ├── ntrip_client.py
│           └── websocket_hub.py
├── frontend/
│   └── src/
│       ├── components/       # Vue.js components
│       ├── views/            # Page views
│       ├── stores/           # Pinia state management
│       └── services/         # API clients
├── config/                   # Configuration files
│   ├── hardware.yaml
│   ├── limits.yaml           # Safety limits
│   └── tractor.yaml          # Mower actuation
├── docs/                     # Documentation
├── tests/                    # Test suites
│   ├── unit/
│   ├── integration/
│   ├── contract/
│   └── hil/                  # Hardware-in-loop tests
├── scripts/                  # Utility scripts
└── systemd/                  # Service definitions
```

---

## Services Overview

### Core Services
| Service | Description |
|---------|-------------|
| `ai_inference_service` | Hailo 8L VLA model inference |
| `navigation_service` | Path planning and waypoint following |
| `sensor_manager` | Multi-sensor data aggregation |
| `tractor_service` | Mower actuation: levers, throttle, blade, engine stop |
| `safety_monitor` | Real-time safety enforcement |

### Communication Services
| Service | Description |
|---------|-------------|
| `websocket_hub` | Real-time telemetry streaming |
| `ntrip_client` | RTK correction data client |
| `perimeter_recorder` | Records drives for training |
| `thor_uploader` | Training data sync to Thor |

### Support Services
| Service | Description |
|---------|-------------|
| `auth_service` | JWT authentication |
| `weather_service` | Weather data integration |
| `calibration_service` | Sensor calibration |

---

## AI Model Architecture

### VLA Teacher Model
The teacher (`train_vla.py`) belongs to the separate `~/thordrive/mower` project on the Thor. No
trained model exists yet.

| Parameter | Value |
|-----------|-------|
| Total Parameters | 37.4M |
| Visual Encoder | ResNet50 (pretrained) |
| Transformer Layers | 4 |
| Attention Heads | 8 |
| Hidden Dimension | 512 |
| Action Heads | 3 (steering, throttle, blade) |

### Inputs of the Model the Pi Runs
The distilled model, as `backend/src/services/ai_inference_service.py` feeds it
([docs/ai-training-pipeline.md](docs/ai-training-pipeline.md)):

| Input | Shape | Content |
|-------|-------|---------|
| `image` | 1x3x224x224 | Left eye of the stereo camera |
| `sensors` | 1x20 | 8 location features (RTK position, heading, speed, fix quality), 9 IMU values, 3 ToF range slots |
| `coverage_map` | 1x1x64x64 | Cells already mowed |

### Output Actions
| Output | Range | Description |
|--------|-------|-------------|
| Steering | [-1.0, 1.0] | Left/right turn |
| Throttle | [0.0, 1.0] | Forward speed |
| Blade | [0.0, 1.0] | Blade engagement probability |

---

## Testing

### Run All Tests
From the repository root:

```bash
# Run full test suite
SIM_MODE=1 uv run pytest -q

# Run specific test categories
SIM_MODE=1 uv run pytest tests/unit           # Unit tests
SIM_MODE=1 uv run pytest tests/integration    # Integration tests
SIM_MODE=1 uv run pytest tests/contract       # API contract tests
SIM_MODE=1 uv run pytest tests/hil            # Hardware-in-loop probe, in simulation
```

CI runs the full suite on Python 3.11 and 3.12 (`.github/workflows/sim-tests.yml`).

---

## Configuration

### Hardware Configuration (`config/hardware.yaml`)
```yaml
camera:
  # Primary camera dimensions and framerate seed the service at startup.
  primary:
    type: picamera2
    width: 1920
    height: 1080
    framerate: 30
  stereo:
    enabled: true
    type: usb-stereo
    device_path: /dev/v4l/by-id/usb-3D_USB_Camera_3D_USB_Camera-video-index0
    width: 2560
    height: 960
    framerate: 30
imu:
  type: LSM9DS1
  transport: remote-udp   # the Alta's Sense HAT over the direct Ethernet link
sensors:
  tof_config:
    fitted: false         # true once the VL53L0X pair is wired
    bus: 3
```

NTRIP and the model are not set here: the backend's NTRIP client reads `NTRIP_HOST`,
`NTRIP_MOUNTPOINT` and the like from the environment (`.env.example`), and the VLA model is looked
for at `$LAWNBERRY_DATA_DIR/models/lawnmower_vla.hef`.

### Safety Limits (`config/limits.yaml`)
```yaml
estop_latency_ms: 100
tilt_threshold_degrees: 30.0
tilt_cutoff_latency_ms: 200
watchdog_timeout_ms: 600
outputs_guard_timeout_ms: 500
geofence_margin_m: 0.5
tof_obstacle_distance_meters: 0.2
```

There is no GPIO E-stop pin: no physical E-stop is added (owner decision D3, constitution 6.0.0).
The E-stop is the software path; the engine is meant to keep idling (D5; see open decision 22 on the
kill relay). The bench measurements for the stop, the Pi-Alta peer failsafe and the latency tiers are
in [docs/tractor-acceptance-criteria.md](docs/tractor-acceptance-criteria.md); none has been run on
the mower.

---

## Documentation

| Document | Description |
|----------|-------------|
| [Installation Guide](docs/installation-setup-guide.md) | Complete setup instructions |
| [AI Architecture](docs/ai-architecture.md) | VLA model and inference details |
| [Deployment Guide](docs/deployment-guide.md) | Production deployment |
| [GPS RTK Setup](docs/gps-ntrip-setup.md) | RTK corrections configuration |
| [Hardware Overview](docs/hardware-overview.md) | Sensor specifications |
| [Operations Guide](docs/OPERATIONS.md) | Day-to-day operations |
| [Field Validation](docs/field-validation-protocol.md) | Testing protocols |
| [Tractor Acceptance Criteria](docs/tractor-acceptance-criteria.md) | Bench sign-off checklist |

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on:
- Code style and conventions
- Pull request process
- Testing requirements
- Documentation standards

---

## License

This project is licensed under the MIT License. The repository has no `LICENSE` file yet.

---

## Acknowledgments

- **NVIDIA** for Isaac Sim and Cosmos platforms
- **Hailo** for the 8L AI accelerator
- **Raspberry Pi Foundation** for the Pi 5 platform
- **Quectel** for the LC29H GNSS module
- Original fork from [acredsfan/lawnberry_pi](https://github.com/acredsfan/lawnberry_pi)
