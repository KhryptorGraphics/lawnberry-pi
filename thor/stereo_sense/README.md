# Thor stereo sensing

The third perception layer: metric depth and obstacles from the Pi 5's stereo pair. Runs on the
property's GPU machine, a Thor or the V100 server (the names say `thor` on both), pulls the pair
through the Alta's relay, and posts one compact result per frame back. **Advisory**: the Pi's
navigation-level guard may slow or hold an autonomous run on it; the ToF obstacle guard and the
E-stop stay independent.

```
Alta relay :8090/stereo.mjpeg  -->  rectify (calibration) --> SGBM disparity --> depth
                                    --> the mower's own pixels taken out (behind the front edge)
                                    --> 32x24 grid of mm  --> obstacles in the corridor
                                    --> advisory detections, each ranged from the grid
Alta relay :8090/detections    <--  one JSON per frame (HMAC-signed there, verified at the Pi)
```

The Alta reads the Pi's stream and posts the results over the direct cable
(`docs/stereo-thor-perception.md`); this host talks to the Alta's Wi-Fi address only.

## Install

```bash
# on the GPU machine, from a checkout of this repository
./scripts/install_thor_stereo.sh --calibration config/stereo_calibration.yaml \
    --tag real_v2_...              # a training run's export; or --model path/to/best.onnx
```

It asks `python3 -m gpu_host track` which machine this is (`--track thor|v100` names it instead),
creates `/home/kp/mower/stereo_sense`, builds the venv with the track's locked list
(`gpu_host/requirements/stereo-<track>.txt`, with `uv pip sync`, or pip and a Python 3.12
`python3` without uv), copies this package, `yard_perception/`, `gpu_host/` and the calibration,
installs the detector, writes `config.yaml`, runs the detector once where it will run (saying where
and how long) and (re)starts `thor-stereo-sense`. A download that fails stops it before an
installed service's files change. The lists differ in ONNX Runtime: 1.32.0 on the Thor, and on the
V100 server 1.26.0, the last built for CUDA 12, with cuDNN 9.10 (later ones hold no code for its
Volta card).

Without a calibration nothing is installed. A new machine gets the venv, which
`scripts/stereo_calibrate.py` needs too, and the command that makes a calibration.

`--tag T` is `models/yolo26s_T/weights/best.onnx` in the machine's data folder
(`python3 -m gpu_host data`). The sidecar is `--sidecar FILE`, else
`best.json` beside the export, else written by `workshop/export_detector.py`. Before anything is
copied the model is checked (`--check-model` does only this, and needs no card): the sidecar is
this file's (`onnx_sha256`; a HEF's sidecar is refused), its classes are the repository's yard
list, its opset is 17, and a picture goes through. A mismatch stops the install and names it.
Without `--model` and `--tag` a model installed before is kept, else the depth layer runs alone.

## Result schema (v1)

```json
{"v": 1, "boot_id": 1234, "seq": 17, "frame_id": "stereo_000417", "frame_mono_ms": 9458624,
 "infer_ms": 41.2, "model": "real_v2_e6_trial.onnx",
 "calibration_id": "9f2c1a4b7d0e", "depth_valid": true,
 "mount": {"height_m": 1.5, "pitch_down_deg": 25.0, "yaw_deg": 0.0, "forward_offset_m": -0.4,
           "right_offset_m": 0.0, "front_edge_m": 2.1},
 "depth_grid": {"w": 32, "h": 24, "mm": [0, 0, 1834, ...]},
 "obstacles": [{"kind": "obstacle", "label": null, "score": 0.8, "distance_m": 2.02,
                "bearing_deg": -3.5, "width_m": 0.4, "height_m": 0.55}],
 "detections": [{"kind": "detection", "label": "person", "score": 0.72,
                 "bbox": [0.41, 0.28, 0.58, 0.86], "distance_m": 2.1}],
 "detector": {"state": "live", "reason": null}}
```

`depth_grid.mm` is row-major, `w*h` values, millimetres, 0 where the cell has no valid depth
(the mower's own pixels have none).
The Pi maps a Hailo box onto cell centres (`int(u/20), int(v/20)`), so the grid must divide
640x480 evenly — the config refuses a grid that does not.

## What each number means

| Field | Meaning |
|---|---|
| `frame_id` / `frame_mono_ms` | The Pi's own stamps, echoed back, so the Pi ages the result on its clock with no clock sync. |
| `depth_valid` | At least 5 % of the grid cells had a valid depth. The Pi's guard treats `false` as "no verdict". |
| `mount` | The mount numbers this frame was made with. The Pi gives no verdict unless they are its own. |
| `obstacles[].distance_m` | The nearest cell's forward distance from the GNSS antenna (mount offsets applied). The Pi subtracts `forward_offset_m` and `front_edge_m` to get the distance past the front edge. |
| `obstacles[].height_m` | The highest cell above the ground: the ground itself is filtered out by `min_height_m`. |
| `detector` | `live`, or why `detections` says nothing: `off` (disabled, or the model is missing or refused), `down` (failing, or nothing processed yet), `stale` (its newest picture is older than `max_age_s`). A `live` detector with a reason runs on the processors although it should be on the card. |
| `detections[].bbox` | Fractions of the raw left picture. |
| `detections[].distance_m` | Median depth in the box's lower-centre third, mapped into the rectified picture the grid is of; `null` when there is none. |

## Configuration

`/home/kp/mower/stereo_sense/config.yaml`, written by the install script: `config/stereo.yaml` with
the mount of `config/stereo.local.yaml` over it (that file holds only `mount:`; anything else in
it stops the install), this folder's file paths, the relay URLs (`--relay`, else `ALTA_ADDRESS`
of `/etc/lawnberry/site.env`, else 192.168.1.63) and the threads of the track (4 on the Thor, 12
on the V100 server):

```yaml
calibration_file: /home/kp/mower/stereo_sense/stereo_calibration.yaml
relay:
  stream_url: http://192.168.1.63:8090/stereo.mjpeg
  result_url: http://192.168.1.63:8090/detections
mount: {height_m: 0.55, pitch_down_deg: 12.0, yaw_deg: 0.0, forward_offset_m: 0.0, right_offset_m: 0.0, front_edge_m: null}
depth: {num_disparities: 128, block_size: 5, min_depth_m: 0.3, max_depth_m: 10.0, grid_w: 32, grid_h: 24}
obstacles: {corridor_half_width_m: 0.75, min_height_m: 0.10, max_range_m: 8.0, min_cells: 2}
semantic: {enabled: true, model_path: models/detector.onnx, device: auto, gpu_mib: 1500,
           idle_release_s: 10, threads: 4, rate_hz: 5.0, max_age_s: 1.5}
```

**The mount numbers are UNVALIDATED until measured.** A wrong height moves every obstacle; a
wrong pitch tilts the ground plane into the corridor and invents obstacles. Measure, then run
`scripts/stereo_geometry.py` on this host and on the Pi, and restart this service.

## The mower in the picture

The camera looks over the seat, so the pair shows the seat back, the levers, the deck and the
foot plate. With `mount.front_edge_m` measured, every pixel that shows a point behind the
mower's front edge (and no higher than the lens) is taken out of the depth before the grid is
made; a cell that shows the mower keeps a depth only when a quarter of it shows something else.
Nothing but the mount goes in: no picture of the mower, no model of it. Without the front edge
nothing is taken out, and the Pi gives no verdict.

What the seat hides stays hidden: low things close ahead of the mower can lie behind the seat
back where no depth sees them (`docs/stereo-thor-perception.md`, "Limits").

## Run and check

```bash
systemctl status thor-stereo-sense
journalctl -u thor-stereo-sense -f
curl -sS http://192.168.1.63:8090/health          # the relay
curl -sS http://192.168.1.60:8081/api/v2/ai/detectors | jq '.detectors[]|select(.id=="thor_stereo")'
```

With nothing ahead, `obstacles` is empty. Place a box at a measured distance past the mower's
front edge: the guard's reason should name that distance within ±15 %, `guard.hold` true at
0.5 m and false at 2 m. Remove the box or stop this service: within 2 s the Pi reports
`online: false` and `guard.hold: false` (fail-open).

## The detector

An ONNX export with its sidecar, on ONNX Runtime, on its own thread: it takes the newest left
picture when it is free (at most `rate_hz` a second), so a slow model skips pictures and the depth
keeps the stream's rate. Names, per-class limits and `logit_offset` come from the sidecar; the
model's own names must equal the sidecar's. Its boxes are ranged in the depth grid of the same
picture.

A missing or broken model or runtime never stops the service: the geometric obstacles are the
core of this layer, and the result says `detector: off` with the reason.

## The card

`semantic.device`:

- `auto` (default): on the card when `gpu_mib` of it (1500) are free, else on the processors. On
  the processors it looks again at most once a minute and moves to the card when there is room.
- `gpu`: only the card; without it the detector is `down`, with the reason.
- `cpu`: never touches the card.

The card is shared: on the V100 server a language model may fill it at any moment.

- Our session takes at most `gpu_mib`, and only as much as it asks for.
- An error of the card during a picture (out of memory above all) sends the same picture to the
  processors. The detector stays there and looks again after a minute.
- After `idle_release_s` (10 s) without a picture the card is given back.
- The card's session runs in a process of its own. ONNX Runtime holds Python's lock while it loads
  a session, which takes seconds and would stop the depth; and only a process that ends frees all
  it held on the card.
- ONNX Runtime falls back to the processor without saying so: the session must run on CUDA, or it
  counts as no card.

The V100's card has memory of its own, and the language models there size themselves by what is
free while they load. So the detector also watches it:

- After every picture on the card it asks how much is free. Somebody else taking more than 200 MiB
  sends it to the processors at once (`somebody else needs the card`); that picture still counts.
- It takes the card only when two looks in a row, a minute apart, found at least `gpu_mib` free
  and the same amount within 200 MiB, so that nobody is loading: after a start, or after a pause
  in the pictures, it is on the processors for a minute. The installer's trial takes it at once.

The Thor's card shares the system's memory: there none of this applies, and the first picture
takes the card.

While the detector is on the processors although it should be on the card, `detector.reason` says
why (`on the processor: 552 MiB of the card are free, 1500 needed`), and the log says each move
with the reason and the time a picture takes. The installer also has one convolution computed on
the card with the processor fallback off, and compares the result.

## Speed

Measured on 2026-12-26, `yolo26m` at 640 px, one picture:

| | a picture | on the card |
|---|---|---|
| Thor's card (ONNX Runtime 1.32.0), beside a training | 26 ms | 620 MiB |
| Thor's processors, 4 threads | 600 ms | |
| V100 server's processors, 4 / 12 / 24 / 48 threads | 702 / 315 / 295 / 274 ms | |

With `yolo26s` at 640 px over 60 photos: 28 ms a picture on the Thor's card, 189 ms on 4
processor threads of the loaded Thor. On the V100's card 97 ms (the slowest 119) and 500 MiB
beside a language model that kept the card fully busy, 38 ms while a model was being loaded, and
190 ms on 12 of that server's processor threads, with the same boxes on all 60 photos. When a
model began to load, the detector left the card at the next picture and the model got all of it.

On the Thor's processors, while it was also training, `yolo26s` took 670, 360 and 290 ms on 1, 2
and 4 threads; with 4 threads the depth held 5 Hz beside `yolo26m`.
