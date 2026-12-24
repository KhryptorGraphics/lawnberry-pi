# AI Architecture - LawnBerry Pi Autonomous Mowing System

> **Note 2026-11-21:** the ultrasonic input and the ultrasonic proximity override below describe the earlier push-mower design. The ultrasonic sensors are removed from the mower (owner decision D4); treat those inputs as legacy until the model and code are updated. The model's single steering output still has to be mixed into the twin drive levers (`tractor-platform.md`, "Configuration").

> **Cameras and accelerators (owner, 2026-12-07):** the USB stereo camera (ELP-USB960P2CAM-V90) feeds the Hailo-8L, whose detector is YOLO26s (`zoo-yolo26s-coco`, `data/hailo/detector.hef`); it analyses the left eye (1280x960) of every stereo pair. The Pi Camera v2 (IMX219, CSI) stream feeds the Libre Alta's NPU detector, SSDLite MobileDet through Mesa's Teflon delegate (`docs/npu-detector.md`). The two detectors run different models on different cameras. `camera-stream.service` opens both cameras and the Hailo; the backend reads the stereo camera over its socket (`stereo_status`, `get_stereo_frame`) and never opens the device. Measured on the Pi, 2026-12-07: 27.7 analyses/s from the 30 fps camera, 22-23 ms per Hailo inference, with the CSI stream streaming at the same time. The dashboard's stereo card opens on a depth view (`docs/stereo-depth.md`): a relative disparity map the camera service computes from the same pair, on demand, for the operator. Neither detector nor the VLA reads it.

## Overview

The LawnBerry Pi AI system enables autonomous mowing through a Vision-Language-Action (VLA) model architecture. The system combines multi-modal sensor fusion with edge inference on the Hailo 8L accelerator.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                    SENSOR INPUTS                                     │
├─────────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │
│  │ Stereo Camera│  │  Pi Camera 2 │  │  LC29H GPS   │              │
│  │  1280x960x2  │  │  1920x1080   │  │   RTK/GNSS   │              │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘              │
│         │                 │                 │                       │
│  ┌──────┴───────┐  ┌──────┴───────┐  ┌──────┴───────┐              │
│  │  BNO085 IMU  │  │ Ultrasonic   │  │   VL53L0X    │              │
│  │  9-axis      │  │   HC-SR04x3  │  │   ToF x2     │              │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘              │
└─────────┴──────────────────┴──────────────────┴─────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    AI INFERENCE SERVICE                              │
├─────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                   PREPROCESSING PIPELINE                      │   │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────────────────┐  │   │
│  │  │ Image      │  │ Sensor     │  │ Feature Normalization  │  │   │
│  │  │ Resize/Norm│  │ Encoding   │  │ GPS/IMU/Ultrasonic     │  │   │
│  │  └────────────┘  └────────────┘  └────────────────────────┘  │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              │                                       │
│                              ▼                                       │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                   HAILO 8L ACCELERATOR                        │   │
│  │                   13 TOPS INT8 Inference                      │   │
│  │  ┌────────────────────────────────────────────────────────┐  │   │
│  │  │              VLA Model (lawnmower_vla.hef)              │  │   │
│  │  │  Stereo Encoder → RGB Encoder → Sensor Fusion → Actions │  │   │
│  │  └────────────────────────────────────────────────────────┘  │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              │                                       │
│                              ▼                                       │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                   POSTPROCESSING                              │   │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────────────────┐  │   │
│  │  │ Action     │  │ Confidence │  │ Safety Override Check  │  │   │
│  │  │ Decoding   │  │ Scoring    │  │ Obstacle/Boundary      │  │   │
│  │  └────────────┘  └────────────┘  └────────────────────────┘  │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    CONTROL OUTPUTS                                   │
├─────────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │
│  │   Steering   │  │   Throttle   │  │    Blade     │              │
│  │   -1.0..1.0  │  │   0.0..1.0   │  │   On/Off     │              │
│  └──────────────┘  └──────────────┘  └──────────────┘              │
└─────────────────────────────────────────────────────────────────────┘
```

## Components

### 1. AI Inference Service

**Location**: `backend/src/services/ai_inference_service.py`

The central service that orchestrates AI-based autonomous control:

```python
from backend.src.services.ai_inference_service import get_ai_inference_service

# Get singleton instance
service = get_ai_inference_service()

# Initialize and start
await service.initialize()
await service.start()

# Run inference on sensor data
prediction = await service.infer(sensor_frame)

# Check confidence before applying
if prediction.confidence > 0.7:
    motor_commands = prediction.to_motor_commands()
```

**Features**:
- Async lifecycle management (HardwareDriver pattern)
- Hardware acceleration via Hailo 8L
- Graceful fallback to simulation mode
- Input preprocessing pipeline
- Output postprocessing with confidence scoring
- Performance metrics tracking
- Safety override integration

### 2. Hailo Driver

**Location**: `backend/src/drivers/ai/hailo_driver.py`

Manages the Hailo 8L AI accelerator:

```python
from backend.src.drivers.ai.hailo_driver import HailoDriver

driver = HailoDriver({"hef_path": "data/hailo/detector.hef", "input_format": "uint8"})
await driver.initialize()

# Check hardware availability
if driver.hardware_available:
    result = await driver.infer(input_tensors)
```

**Capabilities**:
- Model loading from HEF format
- Async inference execution
- Temperature monitoring
- Hardware health checks
- Simulation fallback

### 3. Action Prediction Models

**Location**: `backend/src/models/action_prediction.py`

Data models for AI predictions:

```python
@dataclass
class ActionPrediction:
    steering: float          # -1.0 to 1.0
    throttle: float          # 0.0 to 1.0
    blade: bool              # On/Off
    confidence: float        # 0.0 to 1.0
    safety_override: bool    # Safety system engaged
    obstacle_detected: bool  # Obstacle proximity warning

    def to_motor_commands(self) -> Dict[str, float]:
        """Convert to differential drive commands."""
        ...

    def to_tractor_command(self, engine_throttle: float = 0.75) -> TractorCommand:
        """Map the same action onto a zero-turn mower's twin drive levers."""
        ...
```

The model predicts a single `steering` axis regardless of platform; the
platform-specific mapping happens in these two methods. `to_motor_commands()`
applies an arcade mix (steering biases the left/right balance around throttle)
to produce differential wheel speeds for the push-mower. `to_tractor_command()`
reuses that *exact same mix* and maps it onto the zero-turn's `left_lever` /
`right_lever` fields — so both platforms are driven by one control model, not
two. Engine throttle (RPM) is held at a steady mowing value on the tractor
platform, not driven by the model. See `docs/tractor-platform.md`.

### 4. Navigation Integration

**Location**: `backend/src/services/navigation_service.py`

AI control modes in navigation:

```python
# Enable AI autonomous mode
await navigation_service.start_ai_navigation()

# Apply AI predictions to motors
await navigation_service.apply_ai_prediction(prediction)

# Return to manual control
await navigation_service.stop_ai_navigation()
```

**Navigation Modes**:
- `MANUAL` - Direct user control
- `AUTO` - Waypoint-based navigation
- `AI` - Full AI autonomous control
- `AI_ASSISTED` - AI suggestions with human override

## REST API

**Base URL**: `/api/v2/ai`

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/enable` | Enable AI control mode |
| POST | `/disable` | Disable AI control mode |
| GET | `/status` | Get AI system status |
| POST | `/model` | Load a new AI model |
| GET | `/metrics` | Get inference metrics |
| POST | `/metrics/reset` | Reset performance metrics |
| GET | `/health` | Health check endpoint |

### Example Usage

```bash
# Enable AI control
curl -X POST http://localhost:8000/api/v2/ai/enable \
  -H "Content-Type: application/json" \
  -d '{"mode": "ai_autonomous"}'

# Check status
curl http://localhost:8000/api/v2/ai/status

# Get metrics
curl http://localhost:8000/api/v2/ai/metrics
```

## VLA Model Architecture

The Vision-Language-Action model is designed for lawn mowing:

### Input Specifications

| Input | Shape | Description |
|-------|-------|-------------|
| Stereo Left | 256x320x3 | Resized left camera |
| Stereo Right | 256x320x3 | Resized right camera |
| RGB | 224x224x3 | Pi Camera 2 frame |
| Sensors | 9 | GPS, IMU, Ultrasonic features |

### Output Specifications

| Output | Shape | Description |
|--------|-------|-------------|
| Steering | 21 | Probability distribution (-1.0 to 1.0) |
| Throttle | 11 | Probability distribution (0.0 to 1.0) |
| Blade | 2 | Binary classification (on/off) |

### Model Files

Models are stored in HEF format for Hailo, under `LAWNBERRY_DATA_DIR`
(`/apps/lawnberry-pi/data` on the Pi, `./data` otherwise):
- VLA model: `$LAWNBERRY_DATA_DIR/models/lawnmower_vla.hef`
- Object detector: `$LAWNBERRY_DATA_DIR/hailo/detector.hef`, a symlink to a
  YOLO26 HEF with its JSON sidecar (`<target stem>.json`). Swap the link and run
  `scripts/pi_detector_ctl.py reload` (no restart; it exits 1 when the detector
  did not come up). After a code update restart `lawnberry-camera` instead: a
  reload keeps the decoder the service started with.
  The sidecar's schema is `lawnberry-detector/1`, `/2` when it has a
  `logit_offset`, which makes up for the lower confidences of a converted model
  (measure it for every HEF: `docs/autonomy-toolchain-matrix.md`, "First HEF of
  the 61-class detector"), or `/3` when it gives classes their own confidence
  limit (`class_conf_thresholds`). A decoder that does not know a sidecar's
  schema refuses it.
- Depth placeholder: `$LAWNBERRY_DATA_DIR/hailo/scdepthv3.hef`

Override either with an explicit `model_path` / `hef_path` in the service
config. If no model is present, inference stays disabled and the service logs
`ai.no_model_at_path` at WARNING — a missing model is not an error, but it is
never silent.

### Ground-type model (Thor, not on the mower)

`ground_v1` labels each pixel with one of 13 ground classes (`yard_perception/ground.py`). When its
training ends, `thor-ground-v1-after.service` copies the best checkpoint, exports it to ONNX (scores
per 8 x 8 cell of a 640 x 640 letterboxed picture), checks the export and scores it on held-out
pictures. The report is `experiments/ground_v1/result/REPORT.md`. Nothing steers or stops by the
mask, and it is not compiled for the Hailo.

### Confidence limits per class

A box has to reach the limit of its class. Without `class_conf_thresholds` there
are two single limits: `conf_threshold` of the sidecar in the decoder, then
`detections.min_conf` of `config/thor_link.yaml` on the uplink. A class with its
own limit has that one only; the decoder applies it and everything after trusts
it. A class name the model does not have is refused when the model loads.

The values come from a scoring run on the chip (release the detector first:
`scripts/pi_detector_ctl.py release`):

```bash
# 1. Per class, the highest limit at which recall still meets the gate of its tier
scripts/eval_detector.py --backend hef --model P.hef --images DIR --labels DIR \
  --out REPORT.json --conf 0.05 --class-limits LIMITS.json
# 2. Put them into the sidecar of the same HEF
python -m workshop.export_detector class-limits --sidecar P.json --limits LIMITS.json
# 3. Gate with them, on other photos than step 1 used
scripts/eval_detector.py --backend hef --model P.hef --images DIR2 --labels DIR2 \
  --out GATE.json --gate
```

A class with too few labelled boxes, or one that misses its gate at every limit,
gets none and stays at the single limits.

### Detections on the Thor uplink

- **Detector state.** Every uplink says `live`, `stale`, `down` or `off`, judged
  by the age of the newest frame the model really processed
  (`detections.max_age_s`, 0.5 s). An empty list means "nothing seen" only while
  it is `live`. The `hailo` entry of `GET /api/v2/ai/detectors` judges the
  detector the same way. One difference: while the camera geometry is not
  measured no box can be placed, and the uplink says `off`; the entry still shows
  the running detector.
- **Range and bearing** are over the ground, from the position the uplink
  reports (the camera's offsets from the GNSS antenna are added). The foot of a
  box is placed on flat ground, or by the Thor's stereo depth where it has one.
- **Stereo depth** describes the rectified picture, so the Pi maps the foot from
  the raw picture with `config/stereo_calibration.yaml`: the same file the Thor
  was installed with. Without it no depth is used.

### Picture age

Every picture of the camera service carries `captured_mono_ms`, the Pi's
monotonic clock at capture. `/api/v2/camera/npu-frame` and the stereo stream give
no picture that is older than 0.5 s or of unknown age: they answer 503, saying
how old it is, and a running stream sends nothing and ends after 30 s without a
new one. Both send `X-Frame-Mono-Ms` (the Alta and the Thor send it back, so
their results age from the capture) and `X-Frame-Age-S`.

## Safety Integration

### Safety Overrides

The AI system respects safety constraints:

1. **Obstacle Proximity**: Throttle reduced/stopped when ultrasonic < 30cm
2. **Confidence Threshold**: Actions only applied if confidence > 0.5
3. **Boundary Warning**: GPS geofence integration
4. **Tilt Detection**: IMU-based slope safety

### Safety Priority

```
1. Emergency Stop (hardware) - Highest
2. Safety Interlocks (software)
3. AI Safety Overrides
4. AI Predictions - Lowest
```

## Performance Metrics

The AI service tracks comprehensive metrics:

```python
@dataclass
class InferenceMetrics:
    total_inferences: int
    successful_inferences: int
    failed_inferences: int
    safety_overrides: int
    avg_inference_time_ms: float
    min_inference_time_ms: float
    max_inference_time_ms: float
    inferences_per_second: float
    target_fps: float  # Default: 10.0
    avg_confidence: float
    hardware_accelerated: bool
```

### Target Performance

| Metric | Target | Notes |
|--------|--------|-------|
| Inference Time | < 50ms | Including pre/post processing |
| FPS | 10+ | Control loop frequency |
| Confidence | > 0.7 | For reliable operation |
| Latency | < 100ms | End-to-end response |

## Simulation Mode

When hardware is unavailable, the system falls back to simulation:

```python
# Set environment variable
os.environ["SIM_MODE"] = "1"

# Or check programmatically
from backend.src.core.simulation import is_simulation_mode
if is_simulation_mode():
    # Using simulated inference
```

Simulation features:
- Realistic obstacle avoidance behavior
- Simulated inference latency (~15ms)
- Confidence variation based on conditions
- Safety override simulation

## Future Enhancements

### Thor Training Server Integration

The system is designed for future integration with NVIDIA Thor:

1. **Model Training**: Isaac Sim + Cosmos for synthetic data
2. **Distillation**: Full VLA → Edge-optimized model
3. **OTA Updates**: Remote model deployment
4. **Online Learning**: Continuous improvement from field data

### Hailo Version Resolution

Current status: Version mismatch (driver 4.21.0 vs library 4.20.0)

Resolution options:
1. Wait for Pi repo update to hailo-all 4.21.0
2. Manual HailoRT 4.21.0 installation from Hailo Developer Zone
3. Continue using simulation mode (current fallback)

## Testing

Run AI inference tests:

```bash
SIM_MODE=1 python -m pytest tests/unit/test_ai_inference_service.py -v
```

All 20 tests should pass in simulation mode.
