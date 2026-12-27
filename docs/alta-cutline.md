# The cut line on the Alta's NPU (advisory)

The Libre Alta's NPU finds the line between mown and unmown grass, so the mower can hold its
pass against the last one. This page covers the whole path: the camera, the model and its
training, the export, the Alta's runner, the wire format, and the estimate on the Pi.

**Advisory only.** The estimate is shown to the operator (`GET /api/v2/ai/cutline`, the AI page's
*Cut line* card) and nothing else. No navigation, planner, gate or safety code reads it. Steering
on it is an owner decision, to be taken after it has been checked on this mower.

**Not yet in service.** The model computes correctly on the Alta's NPU beside the detector (run by
hand on 2026-12-22, "Measured on the Alta" below), but it is not installed there
(`cutline_model` is empty in the Alta's `npu.json`). The Pi's backend has the receiver and listens
on 47803; nothing sends to it. The model has been pretrained on public data only; no image from
this mower's camera has been used. The list of open items is at the end.

```
Pi 5 camera (Pi Camera v2) --> GET /api/v2/camera/npu-frame?size=320 (stretched, JPEG q70)
   --> alta_npu on the Alta: one decode, then the detector AND the cut-line segmenter (Teflon)
   --> UDP 10.73.56.2 -> 10.73.56.1:47803, LBCL v1, HMAC-SHA256 with the link key
   --> backend/src/services/cutline_service.py: accept, fit the line, place it on the ground
   --> GET /api/v2/ai/cutline, telemetry.detections["alta_cutline"], CutlineCard.vue
```

## Which camera

The Pi Camera v2 frame the Alta already receives for its detector. Not the stereo pair:

- every public source with cut and uncut grass is ordinary single-camera images, so a depth input
  could be trained only on this mower's own footage;
- the NPU runs only convolutions: depth would come from the Thor (off the mower, behind the radio)
  or cost CPU on the Pi or the Alta;
- the stereo pair is uncalibrated and its mount unmeasured;
- the height step between cut and uncut grass is a few centimetres, at the noise of stereo on
  grass and of a quality-45 stream.

Measured (`/home/kp/lawnberry-data/research/cutline/CUTLINE_PLAN.md`): colour alone does not
separate cut from uncut grass (balanced accuracy 0.52-0.54), texture does (0.80-0.86 on unseen
recordings of a mower's forefield crops, at the size the Alta sees them). Stereo stays a possible
labelling aid, not an input.

## The model

`workshop/cutline_model.py`: a fully convolutional network, three stride-2 convolutions, residual
depthwise-separable blocks, a 1 x 1 head. Input 320 x 320 RGB (pixel / 255), output a 40 x 40 grid
of three classes: `cut`, `uncut`, `not_grass`. Two sizes: `bandnet` (28,579 parameters, receptive
field 31 px) and `wide` (164,803, 79 px).

Every op is one the Alta's NPU runs, read from the Alta's Mesa (`mesa-teflon-delegate` 25.0.7,
`tfl_device.c:PrepareDelegate`):

| Mesa 25.0.7 accepts | how the model meets it |
|---|---|
| `CONV_2D`, `DEPTHWISE_CONV_2D` with a bias, dilation 1, fused activation none or ReLU | the only layers there are |
| per-tensor quantization of input, weights, bias and output; **per-axis is refused** | the exporter disables per-channel quantization |
| uint8 tensors; **int8 graphs are accepted too, and computed wrongly with no error** (measured) | the exporter rewrites the converter's int8 graph as uint8, and the runner refuses an int8 model |
| `ADD` of two computed tensors | the residual adds |
| `PAD` only as 1 pixel on each side | no `PAD` at all: stride-2 convolutions use TensorFlow `SAME` padding (`SameConv`), MobileNet's padding |

## Training

`workshop/train_cutline.py`, in the `training` environment of either GPU machine
([`gpu-machines.md`](gpu-machines.md)); on the CPU at nice 19 while the card is busy with other training:

```bash
python -m workshop.train_cutline prepare --cache ~/lawnberry-data/research/cutline/cache
python -m workshop.train_cutline train --cache ~/lawnberry-data/research/cutline/cache \
    --arch wide --out ~/lawnberry-data/research/cutline/runs/pre_wide
# Train a finished run further: a new run from its checkpoint, with a fresh learning-rate cycle.
python -m workshop.train_cutline train --cache ~/lawnberry-data/research/cutline/cache \
    --arch wide --init ~/lawnberry-data/research/cutline/runs/pre_wide/best.pt \
    --lr 1e-3 --seed 1 --threads 8 --out ~/lawnberry-data/research/cutline/runs/pre_wide_cycle2
```

`--init` loads the weights only (the optimiser starts fresh, its one-cycle schedule over the new
epochs) and refuses a checkpoint of another network before it reads anything. The starting
weights are scored first and recorded as epoch 0, so the new run's `best.pt` is never worse than
the network it continued.

Every image goes through the Alta's input transform (camera JPEG, stretch to 320 x 320, JPEG
q70; `workshop/cutline_data.py`). No source shows a mown lawn beside an unmown one from a mower's
camera, so each is a proxy, and the result is a pretrained network for the fine-tune on this
mower's frames:

| source | labels used | validation |
|---|---|---|
| GOOSE 2D (CC BY-SA 4.0) | low_grass / high_grass / other, per pixel | whole sequences, 18 % of the frames |
| YCOR (CC BY 4.0) | traversable grass / low vegetation / other, per pixel | its `valid` split |
| `real/ground_v1` (Bremen lawn mower, RUGD, RELLIS-3D) | lawn as *grass* (cut or uncut not known), the rest not grass | its own split |
| forefield_grassland (CC BY 4.0) | one label per crop: grass, mowed, dry | three whole recordings, scored per crop position |

Grass cells without a cut/uncut call are trained with `-log(p_cut + p_uncut)`; forefield crops
through the mean of their cells' probabilities. The forefield's crop position predicts its label
(no held-out right crop is labelled grass), so its score is read on left and centre crops.

A loss term with no cell to score is left out (`dense_loss`). 838 of the 3,838 ground training
frames are lawn only, and cross-entropy over no cell is 0/0: a ground batch of six such frames
(about 1e-4 per step, so about once per 30 x 300-step run) would give a NaN that poisons every
weight for the rest of the run. A non-finite loss now stops the run before the step.

Measured 2026-12-21/22, each run 30 epochs of 300 steps on the Thor's CPU, balanced accuracy on
the held-out split, float checkpoint / quantized export (`research/cutline/score_int8.py`). The second
`wide` cycle continues the first and is the model to deploy (`runs/pre_wide_cycle2/export/`):

| held out | `bandnet` (best epoch 19) | `wide`, first cycle (best epoch 30) | `wide`, second cycle (best epoch 23) |
|---|---|---|---|
| GOOSE, short vs tall grass cells | 0.613 / 0.604 | 0.679 / 0.677 | 0.725 / 0.723 |
| YCOR, short grass vs low vegetation cells | 0.590 / 0.582 | 0.702 / 0.689 | 0.719 / 0.710 |
| ground_v1, grass vs not grass cells | 0.889 / 0.889 | 0.945 / 0.945 | 0.945 / 0.945 |
| forefield, grass vs mowed, left and centre crops (float only: the graph's input is 320) | 0.865 | 0.860 | 0.878 |
| exported file, multiply-adds per frame | 32,944 bytes, 78 M | 175,400 bytes, 371 M | the same |

Read: both sizes separate mown from standing hay at a mower's forefield and grass from everything
else. `wide` is ahead of `bandnet` on every dense source and level on the forefield; short from
tall grass seen from a car it separates only partly (tall-grass IoU 0.31 on GOOSE and 0.18 on
YCOR after the second cycle, 0.26 and 0.16 after the first).
Quantization costs at most 0.013. None of these frames is this mower's camera, which is why the
fine-tune on its own frames comes next. `bandnet` ran before the guard above and drew no such batch (its loss is
finite in every epoch); the batches follow from the seed, not the network, so `wide`'s first run
drew the same ones. `wide` was restarted on the guarded trainer anyway, repeated that run's
epochs exactly (its first 8 are kept in `runs/pre_wide_v0`) and ran to the end.

Because it was still improving, `wide` trained a second cycle from its best checkpoint
(2026-12-22 02:11 to 03:44, `runs/pre_wide_cycle2`): 30 more epochs of 300 steps, peak learning
rate 1e-3 (the first cycle's was 3e-3), seed 1, eight CPU threads (0.67 s a step against 1.03 s on
four). Its epoch 0 scored 0.7469, the first cycle's best exactly, which shows the weights loaded
intact. `best.pt` is chosen by score on the split it is reported on, so whether the cycle helped
is read from each cycle's last epoch, which nothing chose:

| held out (float) | first cycle, epoch 30 | second cycle, epoch 30 |
|---|---|---|
| GOOSE, short vs tall grass cells | 0.679 | 0.727 |
| YCOR, short grass vs low vegetation cells | 0.702 | 0.721 |
| ground_v1, grass vs not grass cells | 0.945 | 0.948 |
| forefield, grass vs mowed, left and centre crops | 0.860 | 0.865 |
| score (mean of GOOSE, YCOR and forefield) | 0.747 | 0.771 |

The gain is mostly GOOSE. Its last three epochs scored 0.7706, 0.7704 and 0.7707, so this cycle has
levelled off, as a one-cycle schedule does when its learning rate runs out; that does not rule out
a small gain from a third.

## Export

`workshop/export_cutline.py` rebuilds the network as a TensorFlow function from the same weights
(no ONNX step), converts it to full-integer with per-tensor quantization, rewrites the converter's
int8 graph as uint8 (`to_uint8`: stored values and zero points both move by 128, so every real value
is unchanged), pins the input to scale 1/255 and zero point 0 (the Alta feeds the pixels as they
are), and refuses to write a model when:

- the graph holds an op or a quantization Mesa 25.0.7 would not run, or an int8 tensor
  (`npu_problems`);
- the TensorFlow rebuild differs from PyTorch by more than 1e-3;
- the quantized graph's class per cell agrees with the float network's on less than 95 % of the
  calibration frames' cells (`--min-agreement` sets another bar; `--random` waives it, since an
  untrained network only proves the path).

```bash
python -m workshop.export_cutline --checkpoint RUN/best.pt --calib-npy RUN/calib.npy --out RUN/export
```

It writes `cutline.tflite`, its sidecar `cutline.json` (schema `lawnberry-cutline/1`: class names
in channel order, `trained`, tag, input quantization, SHA-256) and `export_report.json`. An
untrained network (`--random wide`) exports too, marked `"trained": false`: it proves the path, and
the Pi fits no line to its cells. Ops: `CONV_2D` v3, `DEPTHWISE_CONV_2D` v3, `ADD` v2
(tflite-runtime 2.14 on the Alta runs these).

These checks run on the Thor's CPU, so none of them can see what the NPU computes. After every
export, compare the two on the Alta: `--once` prints `cpu_agreement` (next section).

## On the Alta

`alta_npu/cutline.py` loads the model with its sidecar, checks the tensors (one `[1, H, W, 3]`
uint8 input, one `[1, rows, cols, 3]` output, quantized, at most 2048 cells) and runs it on
the frame the detector already decoded (`alta_npu/frames.py`). Per cell: the most probable class
and a confidence level 0-3 (how many of 0.6, 0.75 and 0.9 the probability reaches).
`alta_npu/service.py` runs the detector and the segmenter on each frame; either may be absent,
never both. A model that fails to load is reported in the status file (`cutline.problem`,
`detector_problem`) and the other keeps running; with neither, the process exits 1 and systemd
retries. Ten failed inferences in a row of either model restart the process.

`/etc/lawnberry/npu.json`:

| key | default | |
|---|---|---|
| `cutline_model` | `""` | the model's absolute path, its sidecar beside it with `.json`; empty: no cut line |
| `cutline_port` | `47803` | must differ from `port` (47802) |
| `model` | the COCO detector that `build-rootfs.sh` installs | empty: no detector |

Deploy (on the Alta, as root). `install.sh` installs the code, not models: copy
`cutline.tflite` and `cutline.json` over from the export directory on the Thor first
(`~/lawnberry-data/research/cutline/runs/pre_wide_cycle2/export/`). Before the restart set
`"cutline_model": "/opt/lawnberry-npu/models/cutline.tflite"` in `/etc/lawnberry/npu.json`, which the
installer never replaces.

```bash
install -m 0644 cutline.tflite cutline.json /opt/lawnberry-npu/models/
systemctl restart lawnberry-npu
python3 -m alta_npu --once --config /etc/lawnberry/npu.json   # in the NPU root, see npu-detector.md
```

`--once` prints the grid (`c` cut, `u` uncut, `n` not grass), the class shares, the inference time
and, on the NPU, `cpu_agreement`: the share of cells the same file gives the same class on the CPU.
Expect about 0.97; a model the NPU computes wrongly shows up here and nowhere else.
`TEFLON_DEBUG=verbose` lists every op as `supported` or not: all of them must be.

### Measured on the Alta (2026-12-22)

`wide`, second cycle, 120 held-out frames (40 each from GOOSE, YCOR and ground_v1), run by hand in
the NPU root while the installed detector kept its 5 frames/s
(`research/cutline/alta_test/bench.py`):

| | the converter's int8 graph | the same graph as uint8 |
|---|---|---|
| cells with the CPU's class | 26 % (one class everywhere) | 97.3 % |
| GOOSE, short vs tall grass: CPU / NPU | 0.721 / 0.500 | 0.721 / 0.720 |
| YCOR, short grass vs low vegetation: CPU / NPU | 0.662 / 0.500 | 0.662 / 0.667 |
| ground_v1, grass vs not grass: CPU / NPU | 0.952 / 0.500 | 0.952 / 0.952 |
| NPU time per frame, p50 / p95 (CPU, two threads: 27.6 / 28.1 ms) | 10.2 / 25.0 ms | 7.2 / 7.6 ms |

The whole graph ran as one delegate node both times, and neither the delegate nor the kernel
reported anything. Run one operator at a time (`split_ops.py`, `compare_ops.py`), every int8
convolution, depthwise convolution and addition came out wrong.

Two Teflon delegates in one process work: detector then segmenter on each frame, 32 ms and 7 ms
(p50), the segmenter's graph loading in 0.5 s beside the detector's 64 s, no error in either or in
the installed service. Not measured: a long run of both.

## The datagram: LBCL version 1

UDP from the Alta (`10.73.56.2`) to `10.73.56.1:47803`, one per segmented frame, network byte
order. Sender `alta_npu/cutline_stream.py`, receiver `backend/src/services/cutline_service.py`.

| Bytes | Type | Field | Meaning |
|---|---|---|---|
| 0-3 | `4s` | magic | `LBCL` |
| 4 | `B` | version | 1 |
| 5 | `B` | flags | bit 0: on the NPU; bit 1: the model is trained; other bits 0 |
| 6 | `B` | rows | 1-64 |
| 7 | `B` | cols | 1-64, and rows x cols at most 2048 |
| 8-11 | `I` | boot_id | random per process start, never 0 |
| 12-15 | `I` | seq | per-stream send count mod 2^32, the first is 1 |
| 16-23 | `Q` | frame_mono_ms | the `X-Frame-Mono-Ms` of the frame |
| 24-25 | `H` | infer_ms | the segmenter's inference time |
| 26-27 | `H` | reserved | 0 |
| 28-31 | `I` | model_id | the first four bytes of the model file's SHA-256 |
| then | | cells | row-major from the top-left, two per byte, first in the high nibble; nibble = `level << 2 \| code`, code 0 cut, 1 uncut, 2 not grass (3 refused), level 0-3 |
| last 32 | `32s` | mac | HMAC-SHA256 of every byte before it, key `bytes.fromhex(LAWNBERRY_CONTROLLER_LINK_KEY)` |

A 40 x 40 grid is 864 bytes, one Ethernet frame. Acceptance is the detector stream's
(`docs/alta-npu-detections.md`): from the configured peer, exact length, magic and version, MAC,
boot id not 0, no reserved bit and no code 3, frame time not ahead of the Pi's clock, a new boot
id retiring the old session, RFC 1982 sequence order within one. A frame older than 2.0 s is
offline.

Pi configuration (in `/apps/lawnberry-pi/.env`): `LAWNBERRY_CUTLINE_PORT` (default 47803); the
listen address, the peer and the key are the detector stream's (`LAWNBERRY_DETECT_LISTEN`,
`LAWNBERRY_DETECT_PEER`, `LAWNBERRY_CONTROLLER_LINK_KEY`). The receiver opens nothing under
`SIM_MODE` or while one is missing, and says why.

## The estimate on the Pi

In every grid row, the places where a run of confident cut cells meets a run of confident uncut
cells (across at most `max_gap` other cells) are candidates. The side the uncut grass is on that
carries more support wins; each row keeps its strongest candidate; a Theil-Sen fit refined by
least squares on the rows within `inlier_cells` gives the line. With fewer than `min_rows` rows
on it there is no line, and the report says why. An untrained model's cells are shown, never
fitted.

`boundary` is in fractions of the camera frame (`/npu-frame` stretches the frame, so a fraction of
the grid is the same fraction of the frame): `uncut_side`, the segment's `top` and `bottom`
`[x, y]`, `x_at_frame_bottom`, `slope`, the rows used, the residual in cells and the share of
confident cells on the side the line says.

`ground` places it on the ground once the camera is known (`config/cutline.yaml`): the lens
(`intrinsics` in pixels of the 1920 x 1080 frame, with its distortion) and the `mount` (height,
pitch down, yaw, roll, position from the mower's turning point). Both ship **null**: a guessed
height or pitch would move the line on the ground with no warning. `scripts/camera_calibrate.py`
measures them; the geometry is `backend/src/nav/camera_ground.py`, which the labels below use too.
With both set, the report gives the
lateral offset of the line at `look_ahead_m` (positive to the left) and its heading, from the
segment's near end to the farthest point still on the ground within 5 m.

## Labels from this mower's own drives

`workshop/cutline_autolabel.py` labels recordings of the capture recorder with nobody drawing a
mask. A cell is `cut` when all of it was under the deck with the blade on before the picture was
taken, `uncut` when all of it is mown later in the same growth and was not before. Everything else
is ignored, never guessed; `not_grass` is never given, because a track cannot show it. The owner's
page is [`runbooks/cutline-data.md`](runbooks/cutline-data.md).

It refuses to label anything while the lens, the mount, the mower's outline in the picture or the
antenna's place is not measured, and refuses a recording made in simulation. A picture is used only
with fresh RTK positions around it, while the mower drives straight, and when the recorded heading
agrees with the track within 2 degrees.

The ignore band beside every strip is the root of the summed squares of what each measurement may
be off (`Errors` in the script: 3 cm position, 10 cm offsets, 2 degrees heading, 0.1 s, 0.7 degrees
of tilt, 3 cm of height): about 0.25 m wide 2.5 m ahead and 0.36 m at 5 m. Grass that taller grass
in front of it may hide is ignored as well.

Checked on a drawn lawn (`tests/unit/test_cutline_autolabel.py`; the drawings never leave the test):
six rows, noisy headings, picture times 100 ms late, the antenna 10 cm beside where the settings
have it. Wrong means that less than three quarters of the cell show what the label says.

| Share of the band | Likely errors: wrong labels, cells ignored | Every error at its limit: wrong labels, cells ignored |
|---|---|---|
| none | 1.8 %, 43 % | 9.4 %, 44 % |
| half | 0 %, 56 % | 3.9 %, 59 % |
| three quarters | 0 %, 62 % | 2.0 %, 65 % |
| all of it | 0 %, 69 % | 0.04 %, 71 % |

These are errors that were put in, on flat ground. How large the mower's own are is not known until
it has driven: look at `sheet.jpg` before a network is trained on the labels.

The picture's time is taken just before the camera is read. The delay inside the camera is not
measured; 0.1 s is three pictures at 30 per second. The exposure time is not recorded: the camera
service does not read it. At mowing speed it blurs millimetres and moves no label.

Two growths give a validation set: the last one, on the last 30 % of the yard. Training pictures
come from the other growths and the rest of the yard, so the two share neither a day nor a place.

## Checking it

```bash
curl -s http://127.0.0.1:8081/api/v2/ai/cutline | python3 -m json.tool
sudo tcpdump -ni eth0 -c 10 udp port 47803
```

## Open items

1. **Data from this mower.** The tools are there, the recordings are not
   ([`runbooks/cutline-data.md`](runbooks/cutline-data.md)).
2. **The fine-tune** on those frames, and a hand-checked validation set from this lawn. The trainer
   reads the labels' format, but has no option yet to add them to its sources.
3. **Install it** on the Alta (above); the Pi already has the receiver. Then the 30-minute gate of
   `docs/npu-detector.md` with both models.
4. **Camera geometry** in `config/cutline.yaml`: measure it with `scripts/camera_calibrate.py`.
5. **Steering** on the estimate: an owner decision, after the above.

Code: `workshop/cutline_model.py`, `workshop/cutline_data.py`, `workshop/train_cutline.py`,
`workshop/cutline_autolabel.py`, `scripts/camera_calibrate.py`, `backend/src/nav/camera_ground.py`,
`workshop/export_cutline.py`, `alta_npu/cutline.py`, `alta_npu/cutline_stream.py`,
`alta_npu/frames.py`, `alta_npu/service.py`, `backend/src/services/cutline_service.py`,
`backend/src/api/routers/ai_control.py` (`/cutline`), `frontend/src/components/ai/CutlineCard.vue`.
Tests: `tests/unit/test_alta_cutline.py`, `tests/unit/test_cutline_service.py`,
`frontend/tests/unit/cutlineCard.spec.ts`.
