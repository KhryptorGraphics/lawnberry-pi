# The advisory detector on the Alta's NPU (R18)

AI is advisory and never a safety input. The Libre Alta runs an object detector on its NPU
against the Pi 5's camera and sends each frame's detections to the Pi over the direct
Ethernet link. The Pi shows them; nothing in its safety chain reads them. Whether a camera
detector may ever stop the mower is an owner decision that has not been made.

## The hardware (measured on the Alta, 2026-12-07)

| Item | Value |
|---|---|
| SoC and NPU | Amlogic A311D; VeriSilicon VIPNano-QI. The kernel's `etnaviv` driver reports `model: GC8000, revision: 7120` |
| Device tree | node `/npu@ff100000` ships `disabled`; `ldto enable npu` answers "npu does not exist and cannot be added", so `systemd/alta-npu/lawnberry-npu.dts` enables it |
| Driver | `etnaviv` (in tree, kernel `6.12.73-g6b2d05eda916`): binds `ff100000.npu`, creates `/dev/dri/renderD129` (group `render`). The kernel logs that the NPU UAPI is still experimental |
| Userspace | Mesa's Teflon delegate, `mesa-teflon-delegate 25.0.7-2~bpo12+1` (Debian bookworm-backports), with `tflite-runtime 2.14.0`, Python 3.11.2, NumPy 1.24.2, Pillow 9.4.0, in the Debian bookworm root `/opt/lawnberry-npu/rootfs`. The Alta's own Ubuntu 22.04 has Mesa 23.2.1, which has no Teflon |

**Only uint8 graphs.** This delegate accepts an int8 graph, runs all of it on the NPU and returns
wrong numbers without an error (measured 2026-12-22, `docs/alta-cutline.md`). TensorFlow's
converter writes int8, so every new model needs its NPU output compared with the CPU's.

An earlier attempt on this board looked for a Rockchip `rknpu` driver and concluded the NPU
could not run. That was the wrong NPU family: the A311D's NPU is a Vivante core and Mesa
drives it.

## The model

`ssdlite_mobiledet_coco_qat_postprocess.tflite` (SSDLite MobileDet, COCO, quantisation-aware
trained, uint8 input 320 x 320, with the `TFLite_Detection_PostProcess` op) and its
`coco_labels.txt`, from the Coral test data. This is what the Alta runs today and what a new board
starts with. The yard detector (`alta-npu-detections.md`) runs on the Pi's Hailo-8L since 1 January 2027 (`docs/models/yard-detector.md`); a small Alta candidate (`docs/models/alta-candidate.md`) waits for its board test after the quiet week, not installed. SHA-256:

| File | SHA-256 |
|---|---|
| `ssdlite_mobiledet_coco_qat_postprocess.tflite` | `32c486140391eb4dc43fca7113ad392be632dc5366687f2731f73d740678693f` |
| `coco_labels.txt` | `dc183f003fc753c4c43fae6fdf7f387559449573f13fa32e517fb7453fd380f1` |

The label file has one name per line; the line number is the class id the datagram carries
(unused COCO ids read `n/a`).

Measured with this model on the Alta (20 inferences after load, 2026-12-07):

| | Load | Inference p50 | Inference p95 |
|---|---|---|---|
| NPU (Teflon) | 63.9 s (the graph is compiled for the NPU at load) | 30.4 ms | 32.4 ms |
| CPU (XNNPACK) | under 0.1 s | 208.7 ms | 211.6 ms |

On Coral's `grace_hopper.bmp` the NPU found "person" and "tie" at 68 %; the CPU found the
same two at 67-68 % and a second, partial "person" at 42 % that the NPU scored under 40 %.

## Which names a model's ids get

The names the model file carries come first (Ultralytics' own `.tflite` exports have them); else
the `labels` file, one name per line. Either way they are used only when they can
be that model's (`yard_perception/names.py`): a YOLO26 head needs exactly as many names as it has
classes, and the SSD model is refused the yard list. Otherwise the boxes go to the Pi by id, the
status file says why (`names_problem`), and the datagram says which list and model were used, so
the Pi never names a box from another model's list (`docs/alta-npu-detections.md`, "Names").

## How it runs

```
Pi 5 camera --> GET /api/v2/camera/npu-frame?size=320 (JPEG, X-Frame-Mono-Ms)
            --> alta_npu on the Alta: Teflon on the NPU, 5 frames/s
            --> UDP 10.73.56.2 -> 10.73.56.1:47802, LBDT v1, HMAC-SHA256 with the link key
            --> backend/src/services/peer_detector_service.py on the Pi
```

- `alta_npu/feed.py` fetches the frame over the link with a 1 s timeout. The Pi answers with
  the frame already resized to the model's input and its own monotonic time of the fetch.
- `alta_npu/detector.py` runs the model. Detections under 40 % are dropped; at most 16, best
  first, are kept.
- `alta_npu/stream.py` packs one datagram per frame, also when nothing was found (an empty
  datagram says the detector is alive). It says which model and name list the class ids index. The layout is in that file's docstring. The frame
  time is echoed unchanged, so the Pi measures the age of every set on its own clock.
- `alta_npu/service.py` paces the loop, notifies the systemd watchdog every frame and
  rewrites `/run/lawnberry-npu/status.json` every second: delegate, measured frame rate,
  inference p50 and p95, counters per error kind, the last error, the SoC temperature, the
  model id and name list the datagram says (`model_id`, `class_list`, `names_problem`) and the newest detections with
  their labels.

Ten inference failures in a row end the process, so systemd restarts it and the delegate
loads again. A missing or malformed link key does not stop detection; the status file then
says `"sending": false` and why.

The same process runs the cut-line segmenter on the same decoded frame and sends its grid on
port 47803 (`docs/alta-cutline.md`). Either model may be missing or refused: its reason is kept
in the status file (`detector_problem`, `cutline.problem`) and the other keeps running; with
neither the process exits 1.

## Install (on the Alta, as root)

The Alta has no checkout: copy `alta_npu/`, `yard_perception/` and `systemd/alta-npu/` over,
keeping their relative paths.

```bash
sudo sh systemd/alta-npu/build-rootfs.sh   # the bookworm root, Teflon, tflite-runtime, the model
sudo sh systemd/alta-npu/install.sh        # user, overlay, package, units; enables nothing. A new
                                           # npu.json names the model above; an existing one is kept
sudo systemctl start lawnberry-npu-overlay # node enabled, etnaviv loaded
sudo dmesg | grep etnaviv                  # "bound ff100000.npu", "model: GC8000, revision: 7120"
sudo systemctl start lawnberry-npu         # about a minute to ready (the NPU compile)
cat /run/lawnberry-npu/status.json
```

One frame by hand, nothing sent (a JPEG file, or the feed when `--frame` is left out):

```bash
sudo systemd-run --wait --pipe --collect -p RootDirectory=/opt/lawnberry-npu/rootfs \
  -p MountAPIVFS=yes \
  -p 'BindReadOnlyPaths=/opt/lawnberry/alta_npu /opt/lawnberry/yard_perception /opt/lawnberry-npu/models /etc/lawnberry' \
  -p Environment=PYTHONPATH=/opt/lawnberry \
  /usr/bin/python3 -m alta_npu --once --config /etc/lawnberry/npu.json
```

## Gate before it starts at boot

Run it with `"delegate": "teflon"` for 30 minutes at 5 frames/s. Enable it at boot
(`systemctl enable lawnberry-npu-overlay lawnberry-npu`) only when, throughout: SSH and the
`lawnberry-imu` stream stay up (the Pi's IMU age never over 0.2 s), the SoC stays under 80 C,
`infer_ms_p95` stays under 150, and a person in view is detected in a manual check.

If the NPU fails the gate, set `"delegate": "cpu"` and `"fps": 3` in `/etc/lawnberry/npu.json`
and repeat the 30 minutes; enable only if the IMU stream stays under 0.2 s age. Record the
outcome in `plan/2026-12-04-completion/RESULTS.md`.

## Undo

```bash
sudo systemctl disable --now lawnberry-npu lawnberry-npu-overlay
sudo modprobe -r etnaviv
sudo rmdir /sys/kernel/config/device-tree/overlays/lawnberry-npu
```

The kernel warns that removing an overlay leaks memory; a reboot without the overlay unit is
the clean way back.
