<!-- Updated: 2026-12-24 (platform, control flow and boot) | First generated: 2026-10-06 | Token estimate: ~1000 -->
# Architecture

LawnBerry Pi v3 is an autonomous mower (Toro TimeCutter 77603, 60 in zero-turn). The Raspberry Pi 5 is the primary controller and the Libre Alta the backup controller; each has its own HaLow link to an access point. The failsafe is software-only (constitution 6.0.0): the two are meant to monitor each other by heartbeat. The heartbeat runs in the backend (`controller_link_service`) and on the Alta (`controller_agent/`). Losing the Alta makes the Pi stop the mower (owner ruling R36); the Alta commands no output and only reports. The same service can be configured as the backup role; whatever runs on the Alta must speak the same 52-byte heartbeat format (`plan/2026-11-22-alignment/05-controller-api.md`). The Thor and the workshop machine are off the runtime safety path. Nothing below is validated on the mower.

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
            │ controller_link_service (loss stops mower; │ thor_link_service (off until configured)
            │ off until config/controllers.yaml is set)  ▼
            ▼                                   NVIDIA Thor: coverage strategist (nav/thor_strategist.py);
   Libre Alta (backup controller)               decides WHERE, never WHETHER safe
   GPU machine of the property (gpu_host/): a Thor or the V100 server. Offline work on either: auto-labelling,
     YOLO training, Isaac Sim (workshop/*.py, scripts/isaacsim-*.sh) → artifacts only.
     Hailo compile on the V100 server only (x86-64: scripts/hailo_compile.sh)
   Laptop (WSL2, RTX 5080): helps out with YOLO training - CUDA works, Vulkan does not,
     so it renders nothing (scripts/setup_gpu_worker.sh) → artifacts only
```

## Platforms
- **mower** (the only platform; dormant, `config/tractor.yaml enabled:false`): Toro 77603 zero-turn. Lever and throttle servos on one PCA9685 (the throttle stays on the Pi's, owner ruling R6), PTO and engine-kill relays on GPIO; there is no starter relay (R4). See `docs/tractor-platform.md`.
- The push-mower platform (RoboHAT RP2040 drive, IBT-4 blade, ultrasonic sensors) is removed from the design and from the code.

## Build and training hosts (off the runtime safety path)

Nothing here is on the mower's safety chain; each host produces artifacts or advisory output. Every part that
needs a card runs on the Thor and on the V100 server (R38): `docs/gpu-machines.md` has the parts, the commands
and the limits.

| host | hardware | toolchain (measured 2026-12-10) | role |
|---|---|---|---|
| V100 server (the "workshop", x86-64) | Tesla V100 32 GB, shared with the owner's language models; no AVX2; the RTX 3080 Ti and the P100 are gone (2026-12-26) | `gpu_host` track `v100`: PyTorch 2.14.1 for CUDA 12.6; the Isaac Sim 6.2 container; DFC 3.34 (`/home/kp/repossata1/env-dfc-dali`) | YOLO training, Hailo compile, the stereo detector of the second property |
| Thor `192.168.1.64` | AGX Thor, JetPack 7.2.1, driver 595.113 (R39.2.2) | `gpu_host` track `thor`: PyTorch 2.14.1 for CUDA 13.0; Isaac Sim **6.1.0-rc.26** at `/home/kp/thor-nvidia/isaacsim` (symlinked as `~/isaacsim`); Isaac Sim **6.2.0.0** verified rendering in `/home/kp/thor-nvidia/isaac-6.2-env` (torch 2.14.1+cu130, CUDA 13.2); GR00T N1.7, Cosmos and 3DGRUT in `/home/kp/thor-nvidia/nvidia-sim` (back from the owner's backup since 2026-12-24, not run on the card since) | tier 3 stereo depth, Cosmos augmentation, GR00T policy, **validation** renders (~137 s/frame) |
| GPU worker (WSL2 laptop) | RTX 5080 Laptop 60 SMs 17.1 GB, Ubuntu 26.04, driver 597.32 | venv `~/yard-env`: Python 3.12, torch 2.11.0+cu128 (CUDA available), ultralytics 8.4.232, onnx 1.23.2, transformers 4.57.1; Isaac Sim **6.2.0.0 installed** in `~/isaac-env`; it boots headless but **does not render** (one-frame SDG produced an empty readback - no NVIDIA Vulkan device) | **YOLO training only** |

**Thor versioning, as measured.** Isaac Sim 6.2 renders RTX on the Thor even though the driver
exposes **no `VK_KHR_ray_query`** (it lists `ray_tracing_pipeline` and `ray_tracing_maintenance1`
only) - so the extension list is not a predictor of whether RTX works, and the 6.0 black-frame
finding does not carry to 6.2. 6.2 needs `LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1` and
`OMNI_KIT_ACCEPT_EULA=YES`. Its 137 s/frame makes it a validation renderer, never the throughput
one. NVIDIA lists aarch64 Isaac Sim for DGX Spark, so this Thor result is measured here, not
supported by NVIDIA.

**The WSL worker is a training host, not a renderer - measured.** CUDA works (torch matmul on
`sm_120`, 17.1 GB), but the distro has **no NVIDIA Vulkan ICD** (`/usr/share/vulkan/icd.d` holds
only Mesa entries; `vulkaninfo` reports `llvmpipe`). Isaac Sim 6.2 boots headless there
(`SIM_APP_STARTED`) and a one-frame SDG run produced an **empty ID-pass readback** - no image, and
`idpass.decode` now raises `IdPassError("the ID pass returned an empty image")` instead of a bare
`IndexError`. The trace proves the readback was empty; it does **not** isolate the cause. The
missing NVIDIA Vulkan device is the leading explanation and the thing to fix first (the Windows
driver must expose `libnvidia-vulkan-producer.so`), but it is a hypothesis, not a measurement. Its purpose is to run the same
`workshop/train_detector.py` jobs as the workshop, in parallel, at 60 SMs.

**Storage.** The Thor's datasets and models live on the NVMe under `/home/kp/lawnberry-data`
(`data/{real,sdg,models}` are symlinks to it); `~/thordrive` is a magnetic OneTouch HDD and is not
used for training I/O. Thor NVIDIA software lives under `/home/kp/thor-nvidia`;
`/usr/local/cuda-13.*` stays put because dpkg owns those paths.

### Toolchain status, 2026-12-10: done, open, decided

**Done and measured.**
- **Thor driver/toolchain**: Isaac Sim 6.1.0-rc.26 stays at `/home/kp/thor-nvidia/isaacsim`
  (`~/isaacsim` symlink); a second, isolated Isaac **6.2.0.0** in
  `/home/kp/thor-nvidia/isaac-6.2-env` **renders a real frame** (mean 209.8, 4 labels) at ~137 s/frame
  with `LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1` and `OMNI_KIT_ACCEPT_EULA=YES`. The driver
  (595.113) exposes **no `VK_KHR_ray_query`**, so the extension list does not predict RTX support -
  the 6.0 black-frame result is a 6.0 result only.
- **Workshop GPUs: leave both drivers alone, and convert for the Hailo on the processor (2026-12-23).** A
  graphics card brought no proven gain there, and the 3080 Ti dropped off the bus during a conversion at the owner's
  clock; the server went down after it (`docs/autonomy-toolchain-matrix.md`, "Converting on a graphics
  card"). The `620.70.06` module on the 3080 Ti
  is the owner's own setup, not an orphan: `gpu-3080ti-boot.timer` loads it two minutes after every boot
  (since 2026-12-05). The installed userspace is `580.196.11`, so plain `nvidia-smi` says `Failed to
  initialize NVML`; with `LD_LIBRARY_PATH=/home/kp/nv620/lib620` it works. On 2026-12-10 the on-disk module
  was reloaded here as a "recovery", which undid that setup until the next boot. The V100 is bound to
  `vfio-pci` and serves the owner's language models from a guest. The P100 is no longer in the machine.
  `nvidia-container-toolkit 1.20.2` installed and the `nvidia` docker runtime registered with a
  **reload**, not a restart. CUDA 12.6/13/13.5, TensorRT 10.16.1.11 and cuDNN 9.28 were already current
  and were left alone.
- **WSL worker**: `~/yard-env` = torch 2.11.0+cu128 (CUDA available), ultralytics 8.4.232, onnx 1.23.2,
  onnxslim 0.1.99, transformers 4.57.1, pandas/polars/matplotlib; `train_detector`, `dataset_stats` and
  `build_yard_dataset` all start. A one-epoch run produced `best.pt` and a 36.4 MB `best.onnx`.
  Isaac 6.2 is installed there and **boots headless but renders nothing** (empty ID-pass readback).
- **Real data**: COCO + LVIS on the already-local images give **479,236 instances across 20 of 60
  classes** (`workshop.coco_to_yard`); LVIS v1 shares COCO's images so it cost no download.
- **SDG ID-pass leak**: rejections cut from **7/171 (4.1%)** to **3/161 (1.9%)** by dropping large
  unassigned islands that are not pixel-adjacent to a labelled object.

**Open, each with the measurement that would close it.**
- **WSL epoch proof: done.** `yolo26s_wsl_smoke/results.csv` carries `epoch 1, time 13.42 s` with
  precision 0.164 / recall 0.165 against the synthetic val split, so a full epoch ran and was scored -
  a recipe check, not a recall gate.
- **Three-GPU training benchmark** (5080 vs Thor vs 3080 Ti): no torch env is present in the Thor's
  `lawnberry-pi-complete/.venv` or in the workshop's checked paths, so the identical-job comparison
  has not run; the Thor trained earlier from a different interpreter that has not been identified.
- **Workshop Isaac 6.2 smoke**: the image was still pulling; the host CPU reports **no AVX2**, which
  Isaac has historically required, so the container may yet fail.
- **NVMe move**: ~17 GB of `data/real` still on the OneTouch HDD (`rsync -a` without `-H`, so hardlinked
  COCO images are materialised as separate copies: ~88 GB apparent vs 76 GB of unique blocks).
- **Class coverage**: 40 of 60 classes have **zero** real instances, including **`child` (tier 1)**, so
  the release gate is `not_evaluated` by construction; Open Images was checked and supplies only
  House/Stairs/Tree/Pool/Porch from that list.
- **Leak root cause**: no prim is bound to `IdLooks/id_13`, yet its exact colour renders adjacent to a
  real object. Unidentified; the three residual frames are rejected rather than risk a wrong box.

**Current long run (record before touching it).**
- **`yard2` fine-tune**, launched 2026-12-10 14:19:12 on the WSL 5080.
- init: `/home/kp/lawnberry/data/models/yolo26s_yard1/weights/last.pt` (6 epochs on the 22-class
  set), proven by `models/yolo26s_yard2/args.yaml` `model:` rather than by the transfer line alone.
- data: `yard_v2` = 102,372 train / 4,347 val, 483,560 boxes, **55 of 60 classes**; empty: rock,
  root, fence, tree, unknown_obstacle. Class names == `workshop.classes.NAMES` in order.
- schedule: 60 epochs, batch 32, imgsz 640, ~13 min/epoch (~13 h); `best.pt`/`last.pt` every epoch
  under `/home/kp/lawnberry/data/models/yolo26s_yard2/weights/`.
- the trainer re-stages its input, so the 5080's copy carries a doubled source prefix
  (`s0_s0_000000000139.jpg` vs `s0_...` on the Thor). Counts, boxes (19,398) and stems verified equal
  otherwise; `--link` keeps the second copy at 106 MB.
- stop/restart procedure: stop at an **epoch boundary** (so `last.pt` matches a completed epoch),
  then `train_detector --model <that last.pt> --real <dataset>`.
  Exact resume command on the 5080 (verified shape; only the tag and epoch count change):

  ```
  cd ~/lawnberry
  PYTHONPATH=. ~/yard-env/bin/python -m workshop.train_detector \
    --real /home/kp/lawnberry/data/datasets/yard_v2 --tag yard2_resume \
    --model /home/kp/lawnberry/data/models/yolo26s_yard2/weights/last.pt \
    --epochs 40 --imgsz 640 --batch 32 --device 0 --link \
    --out-root /home/kp/lawnberry/data/models
  ```

  The staged dataset lives at `models/<tag>/dataset` (the trainer re-stages with `--link`, so it is
  106 MB of hardlinks, not a second 17 GB copy).

  **Epoch accounting is additive, not absolute.** The resumed run trains epochs `1..N` in its own
  `results.csv` starting from a checkpoint that already holds 7 epochs, so its "epoch 53" is the
  60th epoch overall. Read a `best.pt` by the total of (checkpoint epochs + resumed epochs), never
  by the number printed in the resumed run. Each run keeps its own directory:
  `models/yolo26s_yard2` (7 epochs) and `models/yolo26s_yard2_resume` (the continuation).

  **Stall watchdog** (`~/lawnberry/stall_watchdog.sh`, 10-min interval, 3 strikes): a WSL dxg/CUDA
  hang leaves the trainer at 100% CPU with the GPU at 0% and `results.csv` frozen, so a live PID is
  not evidence of progress. It acts only when *both* the results mtime is unchanged for three
  consecutive checks *and* the GPU reads under 5% - a healthy 12-min epoch always refreshes the CSV
  inside that 30-min window. On trigger it kills the trainer and relaunches from the **newest**
  `models/yolo26s_yard2*/weights/last.pt` (`ls -t`), so it cannot resume from a stale earlier run.

**GPU utilisation on the 5080, diagnosed 2026-12-10.** `nvidia-smi utilization.gpu` reads
26-31 % during training, but that counter is **not trustworthy on this WSL device**: during a
`torch.randn` matmul benchmark that sustained **41.0 TFLOPS** it sampled 99 %, 20 %, 53 %, 31 % and
39 %. The FLOPs arithmetic is the honest measure - training does ~99 img/s at ~69 GFLOP/img, about
**6.8 TFLOPS against 41 achievable**, so the loop really is not compute-saturated. It is also not
power-limited: the card draws 92-94 W of a **105 W maximum** (default 90 W) with `SW Power Cap`
active, i.e. it is already at the ceiling the hardware exposes, and the minimiser is host-side.

The cause was measured, not guessed: `utime+stime` against wall gives **0.355 s of host CPU per
0.335 s of wall per iteration**, and a `py-spy` profile (needs root here - `ptrace_scope=1`) puts the
leaf frames in `Conv2d._conv_forward`, `torch/utils/data/_utils/pin_memory.py`,
`ultralytics/optim/muon.py:45-47` (Muon, not AdamW) and `BboxLoss.forward`. The step is
**launch-bound**: hundreds of small kernels per iteration, one Python thread issuing them.

`workshop/train_detector.py` now takes `--compile {off,default,reduce-overhead,max-autotune}` and
`--workers N`, passed through to `model.train`; `reduce-overhead` adds CUDA graphs and is avoided by
default on this host, which has a history of dxg hangs. `attempt_compile` returns the model unchanged
if inductor fails, so the flag cannot break a run.

**The resumed run does not produce the Phase 3 artifacts by itself.** The production run is now
driven by the checkpoint-resume probe, which ends at `export_hailo_onnx(best)`. It does **not** write
`run_manifest.json`, the per-class metrics or the gate verdict - those live in
`workshop/train_detector.py`'s post-training block, which the probe bypasses. So when this run
finishes it yields `best.pt`, `last.pt` and `best.onnx`, and the plan's Phase 3.5/3.6 still need, run
against the finished run dir:

```
python -m workshop.export_detector spec --tag yard2_final     # Hailo sidecar, 60 class_names
scripts/eval_detector.py --gate ...                           # the release decision
```

plus a short script that loads `best.pt`, calls `model.val()`, then `per_class_metrics()` and
`evaluate_gate()` from `workshop/train_detector.py`, and writes the same `run_manifest.json` shape.
This run's effective batch is **64** (batch 32 x `accumulate` 2 with `nbs: 64`) at `workers: 4`,
`max_det: 400`, `compile: off` - record those, and do not compare its mAP against a run at a
different effective batch.

**Correction on the worker deaths:** the 35 GB `opencode` neighbour was *not* shown to cause them.
`journalctl -k` recorded no OOM kill, the box shows 26-35 GB *available* against a 108 GB commit
limit, and per-worker RSS is mostly copy-on-write pages inherited from the parent, so it overstates
the footprint. Keeping `workers=4` is a mitigation with an **unproven cause**; the discriminating
test is the epoch 9 -> 10 loader rebuild (child count must stay 4) and, only then, re-raising the
pool.

**GPU tenancy and the worker-death symptom, 2026-12-10.** Four facts that cost a session to learn:
(1) `utilization.gpu` on this WSL device is **not a usable target** - it read 99/20/53/31/39 % during a
matmul that sustained 41 TFLOPS; (2) free VRAM is **not** the limiter - the card is capped at **105 W**
(max = default 90, raised to 105) and training draws 92-101 W of it; (3) the trainer shared the card
with `strata-model-switcher.service` (a Qwen4-35B inference server) holding ~6 GB, which is the real
explanation for "only 10 GB of VRAM, ~50 % utilisation" - it is now `stopped` **and** `disabled`, and
re-enabling it (`systemctl --user enable --now strata-model-switcher.service`) takes that memory
straight back out of the trainer's headroom; (4) the run was dying with
`ConnectionResetError: [Errno 104]` from `multiprocessing/connection.py` at ~43 iterations - a
**dataloader worker death, unexplained and not OOM-killed** (`journalctl -k` shows no kills while the
box holds a 32 GB neighbour process). Halving the pool to 4 (`PROBE_WORKERS=4`) carried the run past
326 iterations, so it is a mitigation, not a diagnosis; the loader-only reproduction and a
`workers=0` resume test are still owed.

Supervision also moved: the trainer now runs under `systemd --user` (`Type=notify`,
`WatchdogSec=12min`, heartbeat from the batch/val/fit callbacks) and `stall_watchdog.sh` is **stopped
on purpose** - its kill pattern is `workshop.train_detector`, which cannot match `probe.py train`, so
if it fired it would launch a *second* competing trainer instead of restarting the real one.

Batch-48 was **never measured** in the production (mosaic-on) regime: both canaries died of the worker
death before their measurement window, so batch 32 stands. The earlier sweep numbers are mosaic-off
(`epochs=1` closes mosaic at epoch 0) and must not be quoted as production rates.

**One list of 61 classes.** `workshop/classes.py` holds it, ids are append-only (`limbs` is 60), and
`tests/unit/test_class_lists.py` fails when any copy loses or swaps a name. `yard1` and `yard2` were
trained with the first 60. A box is named only from the list of the model that made it
(`yard_perception/names.py`): the HEF's sidecar, or the list the Alta's message states. The Pi's
panel keeps no list of its own.

**The regression is host state, not data and not batch.** Instance density is **identical** between
the two datasets - 2,000 sampled label files give **4.7 boxes/image** in both `yard_v1` and `yard_v2`
(the "up to 304 objects" warning is a maximum, not a mean) - so density cannot explain the rate
change. Epoch wall time can: `yolo26s_yard2` ran **695 s/epoch**, while `yolo26s_yard2_resume` ran
**1,586 s/epoch**, while `yard2_final` - launched after Strata was stopped and the GPU had idled -
ran **1,119 / 1,277 / 1,052 s per epoch (deltas; mean 1,149 s = 19.2 min)**. So the picture is graded,
not a single 2.3x: `yard2_final` is **1.65x slower than the pre-hang 695 s/epoch** but **27% faster
than `yard2_resume`**. Only `yard2_resume` reached 2.3x, and it also carried the first-epoch label scan
and competed with Strata on the same GPU, so its figure overstates the host regression. The residual
gap to 695 s/epoch is what a WSL VM restart (`wsl --shutdown` from Windows) would likely recover:
restarting now would cut the remaining work from **~14.6 h to ~8.9 h** (46 epochs x 695 s) at the cost
of the partial current epoch - an operator decision quantified here rather than left vague.

Checkpoints are written **every epoch**, so a usable `best.pt`/`last.pt` exists long before epoch 50;
the ETA to a *deployable* model is therefore an epoch-10 matter, not an epoch-50 one. ETA to the
**plan** is materially later: Phases 3 (ONNX/TFLite export, gate), 4 (three host deployments) and 5
(ops GUI) have not started.

The mosaic caveat is recorded too: a sweep with `epochs=1` closes mosaic before the first batch
(`epoch >= epochs - close_mosaic`), so the batch comparison above is a **mosaic-off** comparison. It
is internally valid and both arms shared the regime, and mosaic-on would only raise per-sample work,
which argues against larger batches - but it must not be quoted as a mosaic-on production rate.

**Outcome, 2026-12-10 - corrected.** An earlier version of this paragraph claimed a sustained gain
from 2.98 to 3.45 it/s (95.5 -> 110.4 img/s). **That claim was wrong and is retracted:** 3.45 it/s was
a single warm 60-second sample taken early in a fresh epoch, and later epochs of the same run read
**2.7-3.1 it/s**. There is **no sustained throughput gain from configuration** - the steady state is
~3 it/s, unchanged. What the work did establish is that the utilisation percentage is not a usable
target (it moved 26-31 % -> 46-49 % at identical throughput) and that the real loss is the
**post-dxg host-state regression** recorded above: 695 s/epoch before the pass-through hang,
~1,150 s/epoch in the current run (~1,586 s in the run immediately after the hang), on the same data, batch and imgsz. The remedy is a **WSL VM restart**, which
ends the running job and is therefore the operator's decision, not a mid-run tweak.

Two things did **not** help and are recorded so nobody repeats them: `torch.compile` in `default` mode engaged
(`compile complete in 0.5s`) and was **neutral** at 2.8 it/s, and raising the batch made it worse -
a like-for-like sweep on the same staged data gave **batch 32 = 205 s, batch 48 = 291 s** over the
same image fraction, so 32 is the sweet spot and per-launch overhead is not the limiter. Compile did
cut VRAM 9.73 -> 7.71 GB, which is the only reason to keep the flag available; it ships **off**
for production.

The trainer now passes `max_det=400`: the merged set has frames with up to 304 boxes and
ultralytics' default of 300 capped the metric and warned about it, understating recall on exactly
the densest frames. That warning is gone from the run log.

**A config change costs a re-stage.** `train_detector` refuses to reuse an existing staged dataset
(`<tag>/dataset exists; pick a new --tag or remove it`), and the re-staged copy rescans 102,372 labels
at ~218 img/s (~8 min) because the ultralytics label cache hashes absolute image paths. Budget that
before changing anything mid-run.

**Gate path, measured 2026-12-10 - label this correctly.** The verdict below came from a **gate-path
check**, not from the production model: the ONNX was `yolo26s_yard1_b32smoke`, a 351-image smoke
train, so it says nothing about `yard2`. What it does prove is that the gate runs, that a complete
spec is required, and that its evidence check fires **before any inference** - the verdict is
identical for any model, which is exactly why no model-specific number exists yet. `yard2`'s own
verdict waits on the export at run end.

Running `scripts/eval_detector.py --backend onnx --gate` against the real val split prints:

```
[eval] INVALID, no verdict: the images, labels or reference boxes cannot support a verdict
[eval]   - tier-1 classes need at least 150 ground-truth boxes each, found: child 0, wire 0
```

So the gate refuses to score, and the reason is exactly `child 0, wire 0`; `person` 10,777, `pet` 420
and `wildlife` 427 clear the bar. SDG cannot close this: those boxes are train-only and the gate
counts the **evaluation** set. A spec is required for ONNX (`schema`, `arch: yolo26`, `input_size`,
`class_names`); `backend/src/drivers/ai/yolo26.py:load_spec_file` is the validator.

**Decided.**
- **Renderer roles**: with the 3080 Ti gone there is no fast renderer; the Thor (~137 s/frame) and the V100 render
  for tests, and the yard detector is trained on real photos only. The WSL box renders nothing and is not expected
  to until the Windows driver exposes a Vulkan ICD.
- **Worker roles**: the WSL box runs `workshop/train_detector.py` jobs only - no TensorRT, TensorFlow,
  DALI, Cosmos or Isaac dependencies are installed into `~/yard-env`, because the documented workflow
  does not need them.

## Perception (three tiers)
```
tier 1  Pi 5 Hailo-8L      drivers/ai/yolo26.py (HEF + sidecar), camera_ipc_client → left eye
tier 2  Alta NPU           alta_npu/ (TFLite on Teflon; one frame, two models):
           detector → LBDT :47802 → peer_detector_service.py
           cut line → LBCL :47803 → cutline_service.py (fit, advisory; the deployed Alta
           has no cut-line model)
tier 3  Thor stereo        thor/stereo_sense/ (SGBM depth 32x24, obstacles, detector)
                           → stereo_relay/ on the Alta (cable ⇄ Wi-Fi, signs the link key)
                           → backend/src/services/thor_stereo_service.py (verify, age)
                           → vision_obstacle_guard.py (speed cap / hold, autonomy only)
```
Only tier 3 carries metric depth, and its authority is the weakest of the three: it may slow or
hold an autonomous run and nothing else. The ToF obstacle guard and the E-stop stay independent
(`docs/stereo-thor-perception.md`). None of the three is validated on the mower. The Alta's cut
line (mown vs unmown grass, `docs/alta-cutline.md`) is shown to the operator and read by nothing
that moves the mower; its model is pretrained on public data only
(`workshop/{cutline_model,train_cutline,export_cutline}.py`).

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
  → tractor_service: tractor_gates.build_gates() interlock list refuses or allows
  → drivers/actuators/pca9685_driver (I2C) and relay GPIO
```

## Stop path (one latch)
```
any stop entry point (shell E-stop → /tractor/emergency-stop, legacy /control/emergency*,
  nav mode EMERGENCY_STOP, geofence breach, tilt/obstacle trigger, tractor watchdog)
  → safety/estop_handler.latch_estop: set the latch, park running missions as paused,
    cancel the AI drive loop
  → tractor_service.emergency_stop: engine-kill and PTO relays off, authorisation revoked,
    levers neutral and throttle idle (own task, each write retried once)
  → latch persisted to SQLite; restored at the next start
Nothing energises the engine-kill relay yet, so the engine is left running (dropping that
energise-to-run relay would stop a wired one, against D5: `docs/tractor-platform.md`, open
decision 22). Clearing is an explicit operator action and is refused while a tilt or obstacle
interlock is active. Stop routes are exempt from rate limiting.
```

## Boot (lifespan, backend/src/main.py)
1. Load the config into `app.state`: hardware.yaml and limits.yaml via core/config_loader.
2. Restore the E-stop latch from the database (an unreadable row comes up latched).
3. Start the GPS degradation monitor and the HaLow link monitor.
4. Run the safety-limits validation.
5. If the tractor is enabled, initialize it (levers neutral, throttle idle, both relays off) and start the tractor watchdog, the actuation self-check and the tractor safety monitor. If it is not, start only the tractor safety monitor (tilt).
6. Start the obstacle monitor, then the Thor link (off unless configured) and the training uploads (`THOR_UPLOAD_ENABLED=1`).
7. Start the controller link service and the Alta's detector and cut-line receivers. The link opens no socket until it is fully configured, and never in SIM, where it reports a simulated peer marked `simulated`.
8. In SIM only, embed a camera. Start the schedule, job-history and teach services, then the telemetry loop. The camera itself belongs to `lawnberry-camera`, reached over its socket.

On shutdown the tractor outputs are parked first (same writes as a stop, without latching).

## Constraints (see docs/constitution.md)
- **Camera ownership:** `lawnberry-camera.service` alone owns the camera; everything else consumes it over IPC.
- **Dependencies:** Coral/edgetpu packages are banned from the main env.
- **Simulation:** `SIM_MODE=1` makes every hardware path simulated (CI and off-Pi).
- **Driver imports:** hardware libraries are imported lazily inside functions.
