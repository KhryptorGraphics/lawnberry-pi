# AI Training & Deployment Pipeline (Pi ↔ Thor)

How a manually-driven mow is meant to become an autonomous, location-aware policy
on the Pi. The Pi only records data and runs INT8 inference; training/distillation
runs on the NVIDIA Thor server. No such policy has been trained yet. The receiver,
the collector and the training scripts below belong to the `~/thordrive/mower`
project, outside this repository.

## Data flow

```
Pi records a mow (perimeter_recorder, manual drive, blade on)
  └─ auto-uploads on stop      (THOR_UPLOAD_ENABLED=1, THOR_BASE_URL → Thor receiver)
       └─ Thor upload receiver  :15454  → data/real/uploaded/<session>/<task>/session.msgpack
            └─ session collector        → data/real/sessions/<id>.msgpack
                 └─ train_vla.py  → distill_hailo.py → ONNX → Hailo .hef
                      └─ deploy .hef to Pi → autonomous AI navigation
```

## Pi side (this repo)

- **Recording → upload.** Finishing a recording queues it for upload when
  `THOR_UPLOAD_ENABLED=1`; point `THOR_BASE_URL` at Thor's receiver
  (`http://<thor-host>:15454`). Neither is set on the Pi today. See `.env.example`
  and `backend/src/services/thor_uploader.py`. The Thor's installed receiver is
  the mower project's (`thor-upload-receiver.service`); this repository has its own
  on the same port (`thor/dataset_receiver`, `scripts/install_thor_receiver.sh`,
  keeps `<session>.msgpack`), not installed. Run one of the two.
- **What a recording holds.** The start button of the Ops page records up to 10 frames a second, as fast as
  the disk takes them, one file in `data/recordings`. Each frame has position, IMU, front ranges and
  battery as the backend last read them (not older than 1 s), both cameras, and under `command` what
  the tractor service last commanded: `left`, `right`, `throttle`, `blade`, `source` (the names of a
  capture's `commands.jsonl`), `authorized` and `age_s`. A value that was not there is null, never 0,
  and the session's `missing` says what and in how many frames. The stereo camera is `missing` too while
  its left lens sees nothing (covered, too dark, too bright): the page says so when the recording starts. `action` (`steering`, `throttle`) is
  null: nothing turns the two levers into it yet, so `train_vla.py` skips every such frame and says how
  many. Pictures need `msgpack` and `msgpack-numpy`; without them the file is JSON, has no pictures and
  is not uploaded. The uploader needs `aiohttp`. None of the three is in `pyproject.toml`, and the Pi
  has no `msgpack-numpy` today, so it records without pictures.
- **Location features (runtime).** `backend/src/nav/location_features.py` turns
  RTK GPS into an 8-d local-ENU feature vector (position east/north relative to
  the yard datum, heading sin/cos, speed, RTK fix/HDOP/satellite confidence) and
  maintains a causal 64×64 **coverage map** of already-mowed cells.
- **Inference inputs.** `ai_inference_service._preprocess` emits the deployed
  (distilled) model's inputs: `image (1,3,224,224)` from the USB stereo camera's
  `stereo_left` BGR frame (converted to RGB during preprocessing); the Pi Camera v2
  remains the Alta NPU detector's input. Also `sensors (1,20)` and
  `coverage_map (1,1,64,64)`. The 20 sensor values are the 8 location features, the
  9 IMU values (roll, pitch, yaw /180; acceleration /10; angular rate /5), and three
  **range slots**, once the ultrasonic array (deleted, D4), now the front ToF pair:
  left, the nearer of the two, right, in cm /100. A side with no valid ToF reading
  holds 500 cm (5.0 after scaling): farther than a VL53L0X sees, so "nothing measured"
  never reads as an obstacle. Recordings carry the same three values
  (`MowerDataFrame.ultrasonic`, filled from `tof` by the recorder), so training and
  runtime agree. The model's own obstacle check (nearer slot under 30 cm: throttle 0)
  reads the same values and is skipped when no ToF is fitted (`sensors.tof` in
  `config/hardware.yaml`); the obstacle guard at the lever chokepoint is separate.
- **Missing inputs are never filled in.** A frame without all nine IMU values, a GNSS
  position or a camera image is not inferred (`missing_model_input`), and a picture with
  nothing to see (a covered lens, the night) is no image: the AI loop
  counts it (`ai_input_skips`, `ai_input_missing` in the navigation status, e.g.
  "IMU not reading"), applies nothing that tick (levers neutral) and, after
  `ai_no_prediction_stop_s` of such ticks, ends AI mode. The IMU reading has no
  yaw and no angular rates today (`sensor_manager.read_imu`), so no live frame
  passes this check: AI mode would not drive even with a model.
- **Tensor names and layout.** The HEF names its vstreams `<network>/<layer>`; a
  sidecar `<hef>.json` (`{"schema": "lawnberry-vla/1", "input_names": {...},
  "output_names": {...}}`) maps the student's names onto them. An output no name maps
  is an error, never a default prediction. Image-like inputs go to the HEF as NHWC.
- **One Hailo owner.** The camera service runs the detector and the VLA on one
  scheduled VDevice; the backend sends the tensors over its socket (`load_vla`,
  `infer_vla`) and never opens `/dev/hailo0`.
- **Autonomous loop.** `navigation_service` builds a live frame, infers with the
  current location features + coverage snapshot, applies the prediction through
  the existing safety-gated motor path, then causally marks mowed cells.
  **Autonomy will not start on hardware until a real model is loaded.**

## Thor side (separate `~/thordrive/mower` project)

Teacher (`train_vla.py`) and the Hailo student (`distill_hailo.py`) consume the
same location + coverage features; both need `msgpack_numpy`, torch and
torchvision. Train on `data/real/sessions`, distil to a 3-input ONNX (`image`,
`sensors`, `coverage_map`), compile to a `hailo8l` `.hef` with the Hailo Dataflow
Compiler on an x86 machine (it does not run on the Pi or the Thor), then deploy.
Today the student has one output, `actions`, while the Pi needs `steering` (21
values), `throttle` (11) and `blade` (1), so a HEF made from it is refused.

## Yard-datum contract (required for location features to work)

Training and runtime must share one local coordinate frame. Set Home on the
Maps page and copy its latitude/longitude into the mower project's training config
`config/training.yaml: data.yard_datum`. If they differ, the
model sees positions from a different distribution than it trained on.

## Prerequisites before autonomy

1. A real `.hef` trained on actual mow data (the first mow is manual — no model
   needed to collect it).
2. The Hailo Dataflow Compiler on an x86 machine to compile the ONNX → HEF
   (`autonomy-toolchain-matrix.md`).
3. RTK fixed solution (NTRIP configured) so location features are accurate.
4. On-device hardware-in-the-loop safety validation.

## Obstacle-detector frames from the yard

The obstacle detector is trained on the Thor from real photos only; the 61-class yard
detector (`docs/models/yard-detector.md`) runs on the Pi's Hailo-8L as an advisory detector since 1 January 2027. Pictures from the mower's own cameras are
collected with `scripts/capture_yard_frames.py` while the mower is driven around the yard:

```bash
# on the Pi, as the service user, from /apps/lawnberry-pi
.venv/bin/python scripts/capture_yard_frames.py                 # until Ctrl-C
.venv/bin/python scripts/capture_yard_frames.py --minutes 30
.venv/bin/python scripts/capture_yard_frames.py --cameras picam,stereo_left,stereo_right
```

- **Read-only.** Frames come from the camera service over its socket (`get_frame` for the
  Pi camera, `get_stereo_frame` for the stereo pair); the script opens no camera and sends
  no motion, blade or camera-setting command. JPEGs are saved as the service sends them.
- **Defaults:** the Pi camera and the stereo left eye, one round every 0.5 s. A frame
  within 4 dHash bits of the last one saved from the same camera is skipped, so a parked
  mower adds nothing: on the Pi, parked, a 21 s run saved 1 frame per camera and skipped
  41. Sizes measured on the Pi: Pi camera 1920x1080 about 62 KB, stereo eye about 210 KB
  at quality 92, so at most about 2 GB per hour of driving at the defaults.
- **Output:** `data/yard_frames/<UTC start>/<camera>/*.jpg`, `frames.jsonl` (per frame:
  time, camera, SHA-256, dHash, source frame id and time, the newest reading of
  `/api/v2/sensors/gps/status` as served and its age, `null` when there is no fix) and
  `session.json` (arguments, counts, errors by cause, silent cameras, stop reason;
  rewritten every 30 s, so a crash keeps the counts).
- **Private by default:** each session directory is created exclusively (a second run in
  the same second gets `<UTC start>-1`) and owner-only, with every file `0600`; files are
  written through exclusive temporary files that never follow a symlink.
- **Stops** after `--minutes`, on Ctrl-C or SIGTERM, when the login is lost, when free space falls below
  `--min-free-gb` (default 5), before a frame would take the session past `--max-gb`
  (default 20), or when no camera has produced a new frame for `--give-up-s` (default 60).
  A camera that keeps returning its cached last frame counts as silent; one that falls
  silent while another still works is named in the status line and in `session.json`.
- **To the GPU machine:** `scripts/pull_yard_frames.sh` copies finished sessions over SSH
  and checks every frame's SHA-256 against `frames.jsonl`. Only whole, checked sessions
  arrive in its folder. The frames show the yard, anyone
  in it and GNSS positions: they stay on the Pi and the property's GPU machine and are never
  committed (`data/` is git-ignored).

### How they get their labels

`workshop/label_recordings.py` draws the boxes; nobody looks at them (owner, 2026-12-13). A model that
is asked "what is in this picture?" is wrong too often for that: of the boxes on which two large models
agreed, about half were right. So the program uses what else is known, and leaves a picture out when that
is not enough:

| Recording | What is known | Where a box comes from |
|---|---|---|
| training round with a cord, hose or rope (`B1-B2=wire`) | its two ends, to centimetres | its line is computed for every picture and found again in it (`workshop/find_cord.py`), also where it is less than a pixel wide |
| training round with a thing on a spot (`A=toy`) | its class and the point it stands on | both models draw the class there and agree: right in 90 to 100 of 100 cases for most classes, 80 at least |
| training round on the empty lawn | nothing is there | none |
| free drive (`capture_yard_frames.py`) | nothing | one model is measured to be right in 95 of 100 cases, or both in 90; for what the mower must stop for 80 |

**What has no box must not be in the picture**, or the detector learns that it is nothing:

- Of a round's picture only the lawn in front is kept (up to 9 m, and all of the subject), because nobody
  wrote down what stands behind it.
- A picture is left out when something that is written down may be in it and got no box: half at the side,
  farther off than the lawn that is kept, or behind a cart that is pulled back, because then the camera looks the
  other way than the cart goes.
- A picture is left out when both models see something in it that got no box, whatever it is. On 985 photos with
  human boxes that this rule threw away, at least 692 held a thing that would have gone unlabelled.
- A picture with nothing to see (a covered lens, the night) is left out. It would teach that a black picture is an
  empty lawn. `capture_yard_frames.py` says so at once when the left lens sees nothing.

Every labelled picture goes into the data set twice, as the detector gets it on the mower: whole, and its middle without
being shrunk (`docs/ai-architecture.md`, "A second look at the middle"). A middle that shows only a bit of something is
left out.

One recording in five is for validation. Its name decides, so none ever moves to the other side in a later
data set and a model is never examined on what an earlier one has learned. The two models
learned from real photos only: `google/owlv2-large-patch14-ensemble` and `iSEE-Laboratory/llmdet_large`
(`workshop/labellers.py`, with their measured scores in `labellers.json`).

How to record: `docs/runbooks/detector-approach-tests.md`, "Pictures to learn from".

### The next training

It starts from the detector there is and learns from the photos and the recordings together. On either GPU machine
(`docs/gpu-machines.md`), with `LAST` the folder of the last training and `PHOTOS` that of its photos:

```bash
PY="$(python3 -m gpu_host env training)/bin/python" DATA="$(python3 -m gpu_host data)"
python3 -m gpu_host run detector-training --wait 60 -- "$PY" -m workshop.train_detector \
    --model LAST/weights/best.pt --real PHOTOS --real "$DATA/datasets/recordings_1" --link --epochs 30 \
    --hyp optimizer=MuSGD --hyp lr0=0.001 --tag yard2

# does it see the cords in recordings it has not learned from?
NEW="$DATA/models/yolo26s_yard2/weights"
"$PY" -m workshop.export_detector spec --names-from "$NEW/best.onnx" --tag yard2 --out "$NEW/best.json"
PYTHONPATH=. "$PY" scripts/eval_detector.py --backend onnx --model "$NEW/best.onnx" --spec "$NEW/best.json" \
    --images "$DATA/datasets/recordings_1/images/val" --labels "$DATA/datasets/recordings_1/labels/val" \
    --out "$NEW/recordings.json"
```

- **The head that counts.** Training, the choice of `best.pt`, early stopping and the manifest's recall use the
  one-to-one head, the one the mower's chip runs. The manifest names it (`head`). `--resume` keeps the head its run was
  started with.
- **`--save-period N`** (10) keeps the weights of every Nth round (`weights/epochN.pt`, about 220 MB each with
  yolo26m), so another round can be picked later. 0 keeps none.
- **`--hyp KEY=VALUE`** (repeatable) changes a training setting of the library without changing the script; `--help`
  lists the keys. Give `optimizer=` with `lr0=` or `momentum=`: with the library's default, `auto`, it ignores both.
- **`--start-names objects365`** is for Objects365 start weights (`--model yolo26m-objv1-150.pt`). It copies the class
  rows of the classes they name differently (dog is pet, potted plant is planter, shovel is tool, ...). Their bed is
  furniture, so our flower bed starts fresh.
- **`--ignore-bands auto|on|off`** applies the sources' `ignore/` files: boxes where a photo does not say whether a
  class is there, so it is not learned as background. `auto` (the default) applies them when there are any, `on` refuses
  to start without one, `off` never does.
  - **What an ignore file is.** A data set may hold an `ignore/` folder next to `images/` and `labels/`, with the same
    file names. A row is `class cx cy w h`, written like a label row. It does not say an object is there and does not
    say none is: a teacher model saw something that no label has, or the photo's source does not label that class.
  - **What the trainer does with it** (`workshop/ignore_bands.py`). The boxes move with the training photos through the
    mixing and scaling. Inside one, the class is not trained as background; real boxes, the other classes, the
    validation and the saved model are as without it. When the random crop leaves less than a tenth of an ignore box,
    the library drops it and the rest is trained as background.
  - **Why.** The photos come from sources that label different things, and the library reads every spot without a box
    as "nothing there" for all 61 classes. Of the 155,000 training photos of December 2026, 95 of 100 say nothing
    about signs and 97 of 100 nothing about toys.
- **How long:** on the Thor 55 minutes a round over 155,000 photos, so 30 rounds take a day and a half. With
  `--fraction 0.3` it takes three of ten photos and every recording: half a day. Neither has been tried yet.
- **`--link`** saves copying the photos (58 GB) when they lie on the same disk as the data folder.
- **The best round** (`best.pt`) is chosen half by the classes the mower stops for and half by all of them. In the mean
  over all 61 classes, the library's rule, a cord that is seen for the first time counts for 0.01, as much as the mean
  changes from one round to the next. A class with fewer than 20 boxes in the validation set has no say: the photos
  alone have four of cords.
- **Then** the conversion for the mower (`scripts/hailo_compile.sh`) and the approach tests. They decide.
