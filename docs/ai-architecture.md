# AI Architecture - LawnBerry Pi Autonomous Mowing System

> **Cameras and accelerators (owner, 2026-12-07):** the USB stereo camera (ELP-USB960P2CAM-V90) feeds the Hailo-8L, whose detector is the yard detector (`real_v3_full_r21_final`, `docs/models/yard-detector.md`) since 1 January 2027 (`data/hailo/detector.hef`); it analyses the left eye (1280x960) of every stereo pair. The Pi Camera v2 (IMX219, CSI) stream feeds the Libre Alta's NPU detector, SSDLite MobileDet through Mesa's Teflon delegate (`docs/npu-detector.md`). The two detectors run different models on different cameras. `lawnberry-camera.service` opens both cameras and the Hailo; the backend reads the stereo camera over its socket (`stereo_status`, `get_stereo_frame`) and never opens the device. Measured on the Pi, 2026-12-07, with the stock YOLO26s (COCO) model that ran then: 27.7 analyses/s from the 30 fps camera, 22-23 ms per Hailo inference, with the CSI stream streaming at the same time. With the yard detector (one look, since 1 January 2027): 51.0 ms a picture, 14.4 analysed pictures a second at the install (`docs/models/yard-detector.md`). The dashboard's stereo card opens on a depth view (`docs/stereo-depth.md`): a relative disparity map the camera service computes from the same pair, on demand, for the operator. Neither detector nor the VLA reads it.

## Overview

The mower's AI today is two advisory object detectors. The code can also drive from a Vision-Language-Action (VLA) model on the Hailo-8L, but no VLA model has been trained, so AI mode cannot start on the mower.

| Model | State on 2027-01-01 |
|-------|---------------------|
| Yard detector, 61 classes, `real_v3_full_r21_final` (`docs/models/yard-detector.md`) | **running on the Pi's Hailo-8L since 1 January 2027 00:17 CST, advisory only**; advisory grade, P4 no verdict (`wire` has 4 of 150 boxes) |
| SSDLite MobileDet (COCO) on the Alta's NPU | running; a small candidate (`docs/models/alta-candidate.md`) passed its export check and waits for its board test |
| Cut-line segmenter (`alta-cutline.md`) | trained on public data; not installed |
| Ground-type model, `ground_v1` (`docs/models/ground-type.md`) | trained, compiled for the Hailo-8L and scored on the Pi's chip (22.0 ms a picture, beside the detector 12.6 / 12.6 a second); not in service: the camera service holds one model |
| VLA (below) | not trained; code only |

## Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│ INPUTS (MowerDataFrame)                                              │
│   USB stereo camera, left eye          -> image        1x3x224x224   │
│   GPS (8), IMU (9), front ToF (3)      -> sensors      1x20          │
│   cells already mowed                  -> coverage_map 1x1x64x64     │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ AIInferenceService (backend) -> infer_vla over the camera socket     │
│   -> camera service -> Hailo-8L, models/lawnmower_vla.hef            │
│      (no such model exists yet)                                      │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ DECODING: steering (21 bins), throttle (11 bins), blade (1 value),   │
│ confidence; throttle 0 when the nearer ToF range is under 30 cm      │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ NavigationService.apply_ai_prediction: E-stop, authorisation, fix,   │
│ boundary, obstacle stop -> twin drive levers and blade PTO, through  │
│ the tractor's interlocks                                             │
└──────────────────────────────────────────────────────────────────────┘
```

## Components

### 1. AI Inference Service

**Location**: `backend/src/services/ai_inference_service.py`

The service that runs the VLA model:

```python
from backend.src.services.ai_inference_service import get_ai_inference_service

# Get singleton instance
service = get_ai_inference_service()

# Initialize and start
await service.initialize()
await service.start()

# Run inference on sensor data (raises on a missing input or a failed run)
prediction = await service.infer(sensor_frame)
motor_commands = prediction.to_motor_commands()
```

**Features**:
- Async lifecycle management (HardwareDriver pattern)
- Runs the model through the camera service, the Hailo's one owner
- Input preprocessing, output decoding with confidence scoring
- Simulated only under `SIM_MODE=1`; on the mower a missing input or a failed run is an error, never a made-up prediction
- Performance metrics tracking
- Safety override from the model's own ToF check

### 2. Hailo Driver

**Location**: `backend/src/drivers/ai/hailo_driver.py`

Drives the Hailo-8L. On the mower only the camera service opens the device:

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
- Hardware health checks
- Simulation: under `SIM_MODE=1`, and when the device or the model cannot be opened (`hardware_available` stays False; the camera service counts that as a failed detector)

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
to give a left and a right speed. `to_tractor_command()` maps that same mix onto
the zero-turn's `left_lever` / `right_lever` fields. Engine throttle (RPM) is held
at a steady mowing value, not driven by the model. See `docs/tractor-platform.md`.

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
- `AI` - AI autonomous control (needs a VLA model)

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
| GET | `/detectors` | What every object detector reports (`alta-npu-detections.md`) |
| GET | `/cutline` | The Alta's cut line, advisory (`alta-cutline.md`) |
| POST | `/thor/stereo` | The Thor's stereo result, from the Alta's relay (`stereo-thor-perception.md`) |

### Example Usage

```bash
# Enable AI control (a refusal answers success: false and says why)
curl -X POST http://localhost:8081/api/v2/ai/enable

# Check status
curl http://localhost:8081/api/v2/ai/status

# Get metrics
curl http://localhost:8081/api/v2/ai/metrics
```

## VLA Model Architecture

The model the Pi expects (none exists yet); the details are in `ai-training-pipeline.md`:

### Input Specifications

| Input | Shape | Description |
|-------|-------|-------------|
| `image` | 1x3x224x224 | USB stereo camera, left eye |
| `sensors` | 1x20 | 8 location features, 9 IMU values, 3 front ToF range slots |
| `coverage_map` | 1x1x64x64 | Cells already mowed |

### Output Specifications

| Output | Size | Description |
|--------|------|-------------|
| `steering` | 21 | Probability distribution (-1.0 to 1.0) |
| `throttle` | 11 | Probability distribution (0.0 to 1.0) |
| `blade` | 1 | On above 0.5 |

### Model Files

Models are stored in HEF format for Hailo, under `LAWNBERRY_DATA_DIR`
(`/apps/lawnberry-pi/data` on the Pi, `./data` otherwise):
- VLA model: `$LAWNBERRY_DATA_DIR/models/lawnmower_vla.hef` (none exists yet)
- Object detector: `$LAWNBERRY_DATA_DIR/hailo/detector.hef`, a symlink to a
  YOLO26 HEF with its JSON sidecar (`<target stem>.json`); on the Pi today the
  zoo YOLO26s. Swap the link and run
  `scripts/pi_detector_ctl.py reload` (no restart; it exits 1 when the detector
  did not come up). After a code update restart `lawnberry-camera` instead: a
  reload keeps the decoder the service started with.
  The sidecar's schema is `lawnberry-detector/1`, `/2` when it has a
  `logit_offset`, which makes up for the lower confidences of a converted model
  (measure it for every HEF: `docs/autonomy-toolchain-matrix.md`, "First HEF of
  the 61-class detector"), `/3` when it gives classes their own confidence
  limit (`class_conf_thresholds`), or `/4` when it asks for a second look
  (`middle_look`, below); `/3` and `/4` may have the keys of those before. A
  decoder that does not know a sidecar's schema refuses it.

Override either with an explicit `model_path` / `hef_path` in the service
config. If no model is present, inference stays disabled and the service logs
`ai.no_model_at_path` at WARNING — a missing model is not an error, but it is
never silent.

### Ground-type model (GPU machine, not on the mower)

`ground_v1` labels each pixel with one of 13 ground classes (`yard_perception/ground.py`). Its
first training ended on 2026-12-28 at 19:28 UTC, after 100 rounds and 17.5 hours on the Thor
(`thor-ground-v1.service`; the trainer's best mean IoU 0.72, at round 98, on pictures shrunk to
640 px). `thor-ground-v1-after.service` then copied the best checkpoint, exported it to ONNX
(scores per 8 x 8 cell of a 640 x 640 letterboxed picture), checked the export (18 held-out
pictures: the same class as the checkpoint on every pixel) and scored it on 5,519 held-out
pictures of 9 public sources, each at its own size. The report is
`~/lawnberry-data/experiments/ground_v1/result/REPORT.md`:

- Of the ground a mower must not drive on, 5.6 % was called drivable (lawn, path or driveway).
  Counting only what does damage (bed, water, drop-off, hole, hard obstacle, other): 3.0 %.
- Of the drivable ground, 5.4 % was called not drivable.
- Mean IoU of the 13 classes: 0.74. Worst at being called drivable: soil (23 %), drop-off (21 %),
  hole (16 %; learned and tested mostly on road potholes), bed (11 %).
- What the numbers cannot tell: the same pictures chose the checkpoint, and none comes from this
  mower's camera. Of the two sources at mower height, one marks no ground that is forbidden; the
  other (733 pictures of 2 recordings) gives 2.3 %.

`workshop/train_ground.py` is the same training for either GPU machine (`docs/gpu-machines.md`).
**On the Pi's chip** (1 January 2027, `experiments/ground_hef/REPORT.md`): the chip's scores match the
ONNX (no-go ground called drivable 5.77 % against 6.11 %, mean IoU 0.734 against 0.735); it takes 22.0 ms
a picture alone and 12.6 / 12.6 a second beside the detector in service, one thread in turn. Nothing
steers or stops by the mask, and it is not in service: the camera service holds one model today
(`docs/models/ground-type.md`).

### Confidence limits per class

A box has to reach the limit of its class. Without `class_conf_thresholds` there
are two single limits: `conf_threshold` of the sidecar in the decoder, then
`detections.min_conf` of `config/thor_link.yaml` on the uplink. A class with its
own limit has that one only; the decoder applies it and everything after trusts
it. A class name the model does not have is refused when the model loads.

The values come from a scoring run on the chip (release the detector first:
`scripts/pi_detector_ctl.py release`):

```bash
# On the Pi, from the checkout.
# 1. Per class, the highest limit at which recall still meets the gate of its tier
PYTHONPATH=. .venv/bin/python scripts/eval_detector.py --backend hef --model P.hef \
  --images DIR --labels DIR --out REPORT.json --conf 0.05 --class-limits LIMITS.json
# 2. Put them into the sidecar of the same HEF
.venv/bin/python -m workshop.export_detector class-limits --sidecar P.json --limits LIMITS.json
# 3. Gate with them, on other photos than step 1 used
PYTHONPATH=. .venv/bin/python scripts/eval_detector.py --backend hef --model P.hef \
  --images DIR2 --labels DIR2 --out GATE.json --gate
```

A class with too few labelled boxes, or one that misses its gate at every limit,
gets none and stays at the single limits.

### A second look at the middle

The stereo eye's picture is 1280 x 960, the model's input half as wide. An animal 25 cm
high, 3 m in front of the mower, is 15 pixels high in it. With a second look the
model gets every picture twice: all of it, shrunk, and the 640 x 640 pixels of its middle
as they are. That is the lane ahead, about 1.7 m to each side 1 m in front of the
mower and 2.6 m at 3 m (camera 1.5 m high and 2.1 m behind the front edge, 25 degrees down).
What both looks saw is reported once, in a box around both of theirs
(`backend/src/drivers/ai/yolo26.py`, `join_looks`). So nothing the first look saw is lost, and
nothing is reported farther away than it would be without the second one. A thing that only the
second look saw, and that goes on beyond the side of the middle, says so in `cut_off`: "Cut off"
below says what for.

It is off unless the model's sidecar asks for it:

```json
"schema": "lawnberry-detector/4", "middle_look": true
```

Measured on 2026-12-26 with round 115 of the yard detector's training (the round that stayed its best and was
converted for the chip; first written here as epoch 113, see the journal of 2026-12-27), on 1,169 photos it had
never seen, with an animal or a person as small as in the mower's picture, in its middle; blur,
noise and JPEG loss of a cheap camera added. Found in a single picture, at confidence 0.25:

| Height in the camera's picture | One look | Two looks |
|---|---|---|
| animals, 22 to 46 px | 41 % | 61 % |
| animals, 46 to 110 px | 64 % | 79 % |
| people (far away, or lying), 22 to 46 px | 13 % | 44 % |
| people, 46 to 110 px | 54 % | 78 % |

Against the standard model that ran on the Pi then (YOLO26s, COCO), each at the confidence at which it gives a false
alarm in 8 of 690 lawn photos: the standard model finds 59 of 100, the yard detector 65, and with the second look 79.

- **False alarms:** on 714 lawn photos it had never seen, it took something else for a person or an animal in six
  photos instead of four (dry leaves, droppings, a piece of bark), and found 247 instead of 224 of 409 droppings in the
  middle. These are phone photos from close up: the empty-lawn rounds of the approach tests decide.
- **It costs a second run of the model.** The yard detector (YOLO26m) took 57 ms a picture on the Pi, so expect
  8 to 9 pictures a second instead of 17; not measured yet. YOLO26s takes 23 ms.
- **For cords it is not proven.** `find_cord`, which knows where a cord lies, made out as many of 400 drawn cords in
  the shrunk picture (55 %) as in the full one (54 %): a line of hundreds of pixels does not need the sharpness.
- **Order:** measure the `logit_offset` with one look, as the float model is measured. Then ask for the second
  look, and only then find the class limits and do the approach tests: both hold for the looks they were
  made with, and `eval_detector.py` refuses to compare a run with two looks with a baseline of one.
- **A picture no larger than the input is looked at once.** That is so for the eyes the Thor gets (640 x 480), and for
  many photos: `eval_detector.py` says how many it looked at twice (`looked_at_twice`) and gives no verdict and no class
  limits when there are none. Larger photos than the mower's picture it shrinks to 1280 pixels first.

### Detections on the Thor uplink

- **Detector state.** Every uplink says `live`, `stale`, `down` or `off`, judged
  by the age of the newest frame the model really processed
  (`detections.max_age_s`, 0.5 s). An empty list means "nothing seen" only while
  it is `live`. The `hailo` entry of `GET /api/v2/ai/detectors` judges the
  detector the same way. One difference: while the camera geometry is not
  measured no box can be placed, and the uplink says `off`; the entry still shows
  the running detector.
- **A lens that sees nothing.** A picture with nothing to see (a covered lens, the
  night, one white or grey all over) is not analysed, so "no boxes" never comes from
  it: after the limit the state is `stale` (`down` if no picture has been analysed
  yet) and the planner holds. The entry's `error` says that the left lens of the
  stereo camera sees nothing, until the first picture with something in it; the
  service's log says so once. `scripts/approach_passes.py` refuses to record through
  such a lens. The rule and its measurements are in `yard_perception/blind.py`. A lens
  that is only partly covered or dirty still counts as seeing. Only a drive the Thor
  plans is held by this: a mission the Pi drives by itself stops for the distance
  sensors and does not ask this detector.
- **Range and bearing** are over the ground, from the position the uplink
  reports (the camera's offsets from the GNSS antenna are added). The foot of a
  box is placed on flat ground, or by the Thor's stereo depth where it has one.
- **Cut off.** A box that ends at the side of the picture also says how far from its
  place that is. A fence beside the row is one box from next to the mower to far
  ahead, and the middle of its lower edge lies on the free lawn in front; where the
  side of the picture cuts it off is where the fence is. The same holds at the sides of the
  detector's second look, for a thing that the first one did not see go on or end there.
- **What the map knows.** The planner makes no keep-out of a structure (house, fence,
  hedge, bed, tree, post and the like) that stands at the boundary or a no-go zone: the
  rows are planned beside it already. A structure that is not on the map gets one, and so
  does everything that can lie anywhere, wherever it lies.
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

1. **Obstacle Proximity**: the model's own check stops the throttle when the nearer front ToF range is under 30 cm (with no ToF reading, as today, it sees nothing); the obstacle stop at the lever chokepoint caps or holds as for a mission
2. **Confidence Threshold**: Actions only applied if confidence is at least 0.5; a safety override is honoured whatever the confidence
3. **Boundary**: AI mode does not start without the saved mowing boundary, and a breach latches the E-stop
4. **Tilt Detection**: IMU-based tilt cutoff

### Safety Priority

```
1. Emergency Stop (software; there is no physical E-stop) - Highest
2. Safety Interlocks (software)
3. AI Safety Overrides
4. AI Predictions - Lowest
```

## Performance Metrics

The AI service tracks comprehensive metrics:

```python
class InferenceMetrics(BaseModel):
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

Only `SIM_MODE=1` simulates the model; nothing falls back to it on its own:

```python
# Set environment variable
os.environ["SIM_MODE"] = "1"

# Or check programmatically
from backend.src.core.simulation import is_simulation_mode
if is_simulation_mode():
    # Using simulated inference
```

Simulation features:
- Steering away from the nearer front ToF range
- Simulated inference latency (~15ms)
- Confidence variation
- Safety override simulation

## Testing

Run AI inference tests:

```bash
SIM_MODE=1 python -m pytest tests/unit/test_ai_inference_service.py -v
```

All tests should pass in simulation mode.
