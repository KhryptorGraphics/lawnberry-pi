# Autonomy toolchain compatibility matrix (W0)

Assigns every pipeline stage of the autonomy goal to a host and records what
has actually been verified. A row is `verified` only with a tested command
and observed result. W0 is not complete until every row is verified or has a
recorded, accepted blocker.

Last run: 2026-10-06.

**The GPU machines today are in `docs/gpu-machines.md`** (2026-12-26): the Thor and the V100 server, each with its
own locked environments. The V100 server is the "workshop" of this file; its RTX 3080 Ti and P100 are gone, and the
conda environment `$LB/env` with them. What this file says about those is a record of what was measured.

**Moved on the Thor:** GR00T N1.7, Cosmos and 3DGRUT are in `/home/kp/thor-nvidia/nvidia-sim`; the folder this file
names, `~/thordrive/nvidia-sim`, is a link to it. The owner deleted it on 2026-12-23 to free that disk, and it came
back from his backup of 2026-12-03 the day after: every file was compared with the backup, and the programs and
models load on the processors. Another 43 GB of Cosmos are in `/home/kp/cosmos-work`. `~/thordrive/isaacsim` is gone;
Isaac Sim is at `/home/kp/thor-nvidia/isaacsim`.

On the card all three pass again: 2026-12-28, 20:06 to 20:38 UTC, with nothing else on the card and 6 to 14 of the 14
cores busy. Each check repeats a result this file records and compares.

| Tool | What ran | Result |
|---|---|---|
| GR00T N1.7 (stand-in backbone) | one action chunk (1, 40, 17), all finite; median time of each way to run it | PyTorch 163.7 ms, TensorRT bf16 155.2 ms, TensorRT NVFP4 70.7 ms. Recorded in October: 176.2 / 167.9 / 72.4; the check allows a quarter more |
| 3DGRUT | the recorded garden checkpoint rendered; 300 training steps | PSNR 26.785 on 24 test views, as recorded; loss 0.315 at the start, 0.163 at the end |
| Cosmos 3 | Reasoner (Edge), Transfer (Nano), the augment step on two SDG frames | 740 tokens in 13.7 s, the answer begins as recorded; 121 frames 832x480 in 343 s, 34.7 dB PSNR to the recorded video; 2 of 2 frames kept by the geometry check |

A run the day before (2026-12-28, 01:35 UTC), beside heavy processor jobs, gave GR00T's right answers at medians of
256.4 / 255.1 / 182.4 ms, and failed for that alone. A timing on this machine needs free processors, not only a free card.

## Hosts

| Host | Access | Identity | Status |
|---|---|---|---|
| Mower Pi `pi5` | From any house-LAN host: `ssh kp@192.168.1.60` (Wi-Fi), or over HaLow at the lease it has then (`docs/halow-topology.md`, "The Pi 5's HaLow address"). `192.168.50.20`, the Thor's `192.168.50.0/24` route and the `orangepi@192.168.1.140` jump host belonged to the retired NAT access point | Pi 5 8 GB, Ubuntu 24.04.4, kernel 6.8.0-raspi, Python 3.12.3. **Hailo-8L** (part `HM21LB1C2LAE`) on PCIe Gen3, firmware + HailoRT **4.24.0** (built from source: `scripts/pi_build_hailort.sh`, installed: `scripts/pi_install_hailort.sh`; apt 4.20 pkgs held). Backend on port **8081**. GNSS: **Quectel LC29H-DA** on `/dev/ttyAMA0` (RTK-fixed reached per `~/PI-SETUP-README.md`), not ZED-F9P. Cameras `/dev/video0-2`. | **verified** |
| x86 workshop `utrainn` | `ssh kp@192.168.1.53` | Ubuntu, 96 cores **without AVX2**, 377 GB RAM, driver 580.178.04, Docker 29.8.2 + `nvidia` runtime, xrdp running. V100 32 GB (reports `Tesla PG500-216`, sm_70, PCI 21:00), P100 16 GB (sm_60, PCI 04:00), 3080 Ti 12 GB (sm_86, PCI 07:00). | **verified**. 3080 Ti: CUDA works (correct 4096² FP16 matmul), but the power sensor reads ~416 W at idle, so `SW Power Cap` pins it at 1200 MHz in P2 (5.2 FP16 TFLOPS). Link is PCIe Gen3 **x4**. The GPUs are shared with other user jobs (`longcat-video` ~26 GB on the V100, `phosphene-nvidia` ~6 GB on the 3080 Ti). **Since December 2026:** the P100 is gone; the 3080 Ti (now PCI 04:00, index 0) runs the owner's 620.70.06 driver and needs `LD_LIBRARY_PATH=/home/kp/nv620/lib620` (checked with `nvidia-smi` only); the V100 belongs to the owner's language models (VFIO guest). Do not reload either driver (`docs/CODEMAPS/architecture.md`). |
| Thor `agx-thor` | local shell on the Thor itself | aarch64, Ubuntu 24.04.5, 131.86 GB RAM, 1213 GB free, driver 595.78, Vulkan 1.4 with RT extensions. Isaac Sim **6.1.0-rc.26 (arm64, native)** at `~/isaacsim` plus the `nvcr.io/nvidia/isaac-sim:6.0.0` **arm64** container. torch 2.14.0+cu130 works; no ultralytics. | **renders nucleus assets** (2026-12-10, driver 595.113): `ISAACSIM_GPU=1 ~/isaacsim/python.sh -m workshop.isaac_sdg --frames 1` wrote a 1280x720 JPEG, a YOLO label and a manifest in 162 s, assets fetched from the Omniverse S3 root — **~107 s/frame** beauty, so a probe, not a production render (the 3080 Ti stays the fast host). The generated asset config also names Objaverse USDs under `/data/assets/objaverse/…` that exist only on the workshop, so a render here needs a nucleus-only asset file, or the procedural classes alone. |
| HaLow link | Measured on the retired NAT access point: Pi `halow0` 192.168.50.20 → gateway 192.168.50.1 → LAN. Today `halow0` takes a house-LAN lease through the Orange Pi's relay (`docs/halow-topology.md`) | Morse Micro MM6108 (Seeed WM6108) | **measured at one location** (below) |

## Hardware deviations from the goal's fixed-hardware list

- Accelerator is **Hailo-8L**, not Hailo-8. `hailortcli fw-control identify` reports
  `Device Architecture: HAILO8L`, part `HM21LB1C2LAE` ("HAILO-8L AI ACC M.2 B+M KEY").
  HEFs must be compiled for `hailo8l`; the zoo's `hailo8` builds are rejected
  (`HAILO_HEF_NOT_COMPATIBLE_WITH_DEVICE`). Measured on HailoRT 4.24.0: yolo26s 41.7 FPS,
  yolo26m 20.6 FPS (hw_only, batch 1) — below the zoo's Hailo-8 spec figures (97.8/48.7),
  consistent with the halved MAC count.
- GNSS is **LC29H-DA**, not ZED-F9P. `backend` GPS drivers and the RTK-fix
  integrity metric must use its NMEA GGA quality field.

## HaLow link (Pi → Thor, 2026-10-06, single location, not yet across the yard)

| Test | Result |
|---|---|
| `iperf3` TCP Pi→Thor, 10 s | **4.79 Mbit/s** (~0.60 MB/s) |
| `iperf3 -R` TCP Thor→Pi, 10 s | **4.61 Mbit/s** |
| `ping` ×50 @ 5 Hz | 0% loss, RTT min/avg/max/mdev 7.3/18.0/73.2/12.0 ms |
| `iperf3 -u -b 200k -l 1200`, 10 s | 0% loss, jitter 4.12 ms |

The reported "1.2–1.5 MB/s" does not match this location: measured TCP is
~0.6 MB/s (4.8 Mbit/s). Worst-case protocol load is 1,200 B × 10 Hz = 12 kB/s =
0.096 Mbit/s per direction, about **2% of measured capacity** (50× margin).
Budget stays fixed at 1,200 B/datagram, 10 Hz. **Still required:** repeat at
the far and obstructed points of the yard, and record the worst result here.

### HaLow outage and re-measurement (2026-10-13, Pi ↔ AP, shed position)

The AP radio (Orange Pi 4 Pro, HT-HC01P on SPI3) vanished on 2026-10-08 01:39 UTC, about 48 h
after its TX cap was removed (28 dBm). It was restored by a cold power cycle with
`tx_max_power_mbm=2000` (20 dBm). The driver is never reloaded live; the AP's SPI-error guard only stops hostapd. Measured between the Pi 5 and
the AP (192.168.50.1). These numbers are not Pi → Thor. 4 MHz, channel 40; Pi signal at the AP is −56 dBm.

| Test | Result |
|---|---|
| `iperf3` TCP Pi→AP, 30 s | **4.84 Mbit/s** |
| `iperf3 -R` TCP AP→Pi, 30 s | **5.17 Mbit/s** |
| UDP 500 kbit/s, 1,200 B, 70 s (video-like), with `ping` 10 Hz ×600 alongside | UDP 0/3,646 lost, jitter 5.9 ms; ping 0% loss, RTT max 48.9 ms |
| `ping` 1,200 B, 1 Hz ×1,800 (30 min) | 0% loss, RTT avg 18.5 ms, max 256 ms |
| Guard trips / SPI failures during the tests | 0 / 0 |

A 500 kbit/s monitoring stream plus 10 Hz control fits with RTT far below the 0.5 s safe-hold
timeout. On that NAT access point (retired), the Thor reached the Pi directly (`ssh kp@192.168.50.20`,
backend `http://192.168.50.20:8081`) through the route `192.168.50.0/24 via 192.168.1.140` in its
NetworkManager profile "Wired connection 2". That `/24` overrode the unused Docker network `app-network`
(`192.168.48.0/20`, which contains that subnet). Other LAN hosts used the jump host
`orangepi@192.168.1.140` or the AP's forwards
(`192.168.1.140:2222` → Pi ssh, `:1337` → Pi web UI). The Pi's home WiFi is near-dead in the shed
(−83 dBm, ~43% loss), so on the Pi `halow-lan-routes.timer` (every 15 s, station mode only) keeps
`192.168.1.0/24` and `192.168.1.1` routed via HaLow (metric 500 vs wlan0's 600). It restored a
manually deleted route in 12 s. A real HaLow drop and a Pi reboot were not exercised. Failure
evidence is kept on the AP in `/var/lib/halow-diag/`. The 2026-10-13 section of its README-STATE.md
has the details.

## Stage assignments

| Stage | Host | Status | Evidence / blocker |
|---|---|---|---|
| Teleop capture logging (W1) | Pi | **built; unit-tested; Pi session blocked** | `backend/src/services/capture_service.py`, `backend/src/api/routers/capture.py`, `scripts/teleop.py`, `tests/unit/test_capture_service.py` (7 tests: clean session passes the gate, mid-stream hole rejected + renamed `.rejected`, tail loss ≤ flush buffer is undetectable by design, teleop rows carry `source`). Pi bench session (2026-10-06): the Pi dropped off HaLow because `systemctl stop lawnberry-backend` also stops `lawnberry-camera` (PartOf=), and ~10 s later the Morse SPI driver failed (`morse_spi cmd53_read ret:-71`). It stayed dark until power-cycled. **Do not stop or restart the backend without physical access.** Even when reachable, an indoor session **cannot pass**. The LC29H GGA shows 0 satellites (`...,0,00,99.99`) despite NTRIP flowing. There is also no IMU: `config.txt` sets `dtparam=i2c_arm=off`, so I2C bus 1 does not exist, and `BNO085Driver` is a stub that returns constant 0/0/0 on hardware. Do **not** repoint the probe at buses 13/14: they ACK every address with no device behind them, which would report a fake level IMU as ONLINE. `imu.jsonl` rows are null. |
| Capture integrity check (W1) | workshop / any | **verified (software)** | `backend/src/services/capture_integrity.py`, `tests/unit/test_capture_integrity.py` |
| Isaac Sim rendering on Thor | Thor | **6.0 not usable; 6.2 renders (correction at end of file)** | NVIDIA lists aarch64 Isaac Sim as DGX-Spark-only. On the Thor, the `nvcr.io/nvidia/isaac-sim:6.0.0` arm64 container runs physics (`ISAAC_SMOKE z=0.250`), and Vulkan raster plus readback work (a viewport capture shows the grid). **Every RTX frame is black with zero boxes.** Vulkan validation (`--/renderer/debug/validation/enabled=true`) shows 25 RTX compute pipelines declaring `SPIR-V Capability RayQueryKHR`, while the JetPack 7.2.1 driver (595.78) does not expose `VK_KHR_ray_query`. It exposes `VK_KHR_ray_tracing_pipeline`/`acceleration_structure` but no ray query, opacity micromap or cluster AS. Results of fixes tried: the desktop arm64 595.80 user-space ICD reports the identical extension set. `--/rtx/supportRtInline=false` gives no change. A Vulkan layer faking `VK_KHR_ray_query` makes RTX take another path, but the driver rejects it (`vkCreateRayTracingPipelinesKHR` → `ERROR_INITIALIZATION_FAILED`, then a hang). The 5.1.0 builds (source and pip) segfault in `librtx.scenedb`. **Not fixable from user space; needs an NVIDIA Thor driver with ray-query support.** |
| Isaac Sim + synthetic data (W3/W4) | **workshop: RTX 3080 Ti (`ISAACSIM_GPU=1`)**; V100 fallback | **Verified on both; native labels preferred on 3080 Ti** | 3080 Ti: full RTX path; native Replicator `bounding_box_2d_tight` + `instance_id_segmentation` labels verified. Warm RT 2.0 is 0.25 s/frame after shader cache. Path-traced v2 at 256 spp completed 2,000 frames (14.5 s/frame benchmark). **Do not use the 3080 Ti ID pass for production labels:** visual comparison found cross-object box mismatches. V100 (`ISAACSIM_GPU=2`) needs `--/renderer/gpuEnumeration/rtxRequired=false`; no DLSS, average 16 frames, use the emissive ID pass. V100 smoke: 12/12 labelled at ~26 s/frame. PathTracing crashes on V100. |
| Isaac Sim desktop in RDP | workshop: RTX 3080 Ti | **verified** | `scripts/isaacsim-rdp.sh` (run on the workshop inside an RDP session) finds the caller's xrdp display (xorgxrdp or Xvnc backend; `:10` here), exports its X cookie for the container's uid 1234, and opens Isaac Sim Full 6.0.0 there with `--init` (no zombie containers). On the 3080 Ti: RTX Real-Time 2.0, asset browser connected; first start 379 s (cold shader cache, window blank until `app ready`). The viewport is ~3 FPS through the software Xvnc display and the x4 link. |
| SfM: COLMAP (W3) | workshop (CPU) | **installed** | `apt install colmap`: COLMAP 3.9.1, **built without CUDA** (`colmap -h`: "without CUDA"; no CUDA libs in `ldd`). Feature matching runs on CPU (96 cores). GPU SfM: pyCuSFM (below). |
| Gaussian-splat reconstruction (W3) | workshop: RTX 3080 Ti | **installed; tracer builds and loads; not yet trained on data** | 3DGRUT (`envs/3dgrut`, sm_86): the 3DGUT CUDA tracer JIT-builds and loads on the 3080 Ti. Poses must come from COLMAP (`apps/colmap_3dgut`): pyCuSFM's binaries need AVX2, which this CPU lacks. NuRec `nre-ga` needs ≥24 GB. Details in "Models and tools" below. Still needs capture data. |
| Gaussian-splat reconstruction + labelled splat render (W3) | Thor (sm_110) | **verified on a public scene (Mip-NeRF 360 garden); Isaac Sim ParticleField check pending on the workshop** | 3DGRUT `e6f4552` (pyproject 2.0.0; no v2.0.0 tag), **3DGUT** (Thor has no OptiX/RT cores). Conda env `~/thordrive/nvidia-sim/envs/3dgrut`: Python 3.11, `openusd 26.08` from conda-forge (PyPI `usd-core` has no aarch64 wheel), `torch 2.13.0+cu130` (arch list includes sm_110). `fused-ssim`, `ppisp` and the JIT `lib3dgut_cc` were built with `TORCH_CUDA_ARCH_LIST=11.0` and contain sm_110 SASS only. Builds use **`CUDA_HOME=/usr/local/cuda-13.2`**: on this host `cuda-13.0/.../include/cuda` symlinks into 13.2's CCCL, so 13.0 thrust fails a `static_assert`. Garden, `images_4`, 15k iterations (densify/LR schedule halved): 3,059 s at 4.90 it/s, 2,420,270 Gaussians, test **PSNR 26.78 / SSIM 0.836 / LPIPS 0.188**, peak CUDA 5.0 GB reserved. Export: `export_last_lightfield.usdz` 545 MB (`UsdVol.ParticleField3DGaussianSplat`, SH3, root normalizing xform, upAxis Y, OpenUSD validation passes) and `export_last.ply` 572 MB (raw COLMAP frame). Newton 1.6.1 `SensorTiledCamera` with the splat (`add_shape_gaussian`) and a mesh box: 1297×840 FAST 1.30–1.43 s/frame, QUALITY 3.6–5.7 s/frame. Box shape id matches the splat-vs-box depth order on 100% of box-footprint pixels in 2 views (vase correctly occludes the box). Gotchas: `Gaussian.create_from_ply` + open3d 0.20 silently drops scale/rotation/SH (use the numpy loader in `tools/thor/newton_render_splat.py`); never share one `Gaussian` between models (CUDA error 700). Runbook: `~/thordrive/nvidia-sim/src/3dgrut/THOR_RUNBOOK.md`. Assets copied to the workshop `$LB/data/assets/w3-garden/` (sha256 match). Dataset has no stated licence (Google Research benchmark, CVPR 2022): evaluation only. |
| Detector training (W5) | workshop: V100 (P100 also works) | **verified** | `workshop/train_detector.py`: YOLO26s, 3-epoch smoke on 1448 SDG train / 162 SDG val frames (`--smoke-sdg-val`; recall gates need real val, W2) on the P100 at ~2 it/s, batch 16. Needs `polars[rtcompat]` (no AVX2). |
| Thor stereo depth layer | Thor + Alta + Pi | **code complete; unexecuted** | Calibration absent (`config/stereo_calibration.yaml` is not written), mount unmeasured (`config/stereo.yaml` `mount:` still holds guesses), and the semantic pass runs the COCO SSDLite model, so no yard class is recognised. Code: `thor/stereo_sense/` (SGBM depth, obstacle geometry, detector, relay client), `stereo_relay/` (the Alta's relay), `backend/src/services/thor_stereo_service.py` + `vision_obstacle_guard.py` (the Pi's verifier and advisory guard), `scripts/stereo_calibrate.py` + `scripts/stereo_geometry.py` (the two measurements that unblock it). Runbook: `docs/stereo-thor-perception.md`. |
| ONNX export (W5) | workshop | **verified** | opset 17, onnxslim; `onnx.checker` clean: `$LB/data/models/yolo26s_smoke/weights/best.onnx` |
| Hailo DFC compile to HEF (W5) | workshop (DFC is x86-only) | **verified** (2026-12-22) | On the processor: the 61-class yolo26m in 4 h 35 min, see "First HEF of the 61-class detector" below. The CPU (Xeon E5-4657L v2) has AVX but no AVX2/FMA; the DFC's prebuilt tensorflow 2.18 runs on it. Target **`hailo8l`**; DFC 3.34 pairs with HailoRT 4.24 (installed on the Pi). |
| HailoRT inference (W5) | Pi | **verified** | HailoRT 4.24.0; `hailortcli benchmark` on zoo v2.19.0 hailo8l HEFs: yolo26s **41.7 FPS**, yolo26m **20.6 FPS** (hw_only, batch 1, `-t 10`) |
| Detector training | Thor | **in use** since 2026-12-09 | 28.5 GiB and 55 minutes an epoch for yolo26m at 640 px, batch 32, 155,000 photos |
| Thor inference (ONNX → TensorRT) | Thor | **verified** | `trtexec` TensorRT 10.16.2 FP16 engine `PASSED` |
| ONNX Runtime on the card (live detector) | Thor and V100 server | **verified on the Thor** (2026-12-26) | `onnxruntime-gpu` 1.32.0 is the first aarch64 wheel with code for the Thor's card: yolo26s at 640 px in 28 ms, the same boxes as the processor on 59 of 60 photos. The V100 needs 1.26.0 (`gpu_host/requirements/stereo-v100.txt`) |
| Coverage planner (W6) | Thor | **verified (software)** | `backend/src/nav/thor_strategist.py`, `tests/unit/test_thor_strategist.py` |
| Pi ↔ Thor link (W7) | Pi + Thor | protocol verified in software; link measured | `tests/unit/test_thor_link.py`, HaLow table above |

## Storage

`LB=/home/kp/nvme2/lawnberrypiserver` on the workshop (`nvme2`, 1.8 TB) was the single data root for
the autonomy pipeline, laid out as below. Since December 2026 the datasets and the trained models are on
the Thor; where each machine keeps them is in `docs/gpu-machines.md`.

```
$LB/
  env/                    conda env (python 3.11, torch 2.7.1+cu126)
  repo/                   rsync mirror of the lawnberry-pi repo (workshop/, scripts/; no git, no data/)
  cache/isaacsim/         Isaac Sim shader/asset caches (uid 1234 dirs)
  cache/huggingface/      HF_HOME for workshop scripts (MM-GDINO, GDINO base, OWLv2, SAM 2.1)
  cache/objaverse/        Objaverse metadata (*.json.gz)
  data/captures/          W1 teleop sessions, offloaded from the Pi
  data/datasets/          W2 reviewed real-image datasets, versioned dirs
  data/sdg/               W4 synthetic datasets, versioned dirs
  data/assets/objaverse/  curated glb/ + usd/ + manifest.json
  data/isaac-assets/6.0/  Isaac Sim 6.0.0 local asset pack (Isaac/, NVIDIA/); zips/MD5SUMS
  data/models/            W5 float training runs
  data/models/pretrained/ YOLO26 s/m, YOLO-World v2 x, CLIP ViT-B/32 (weights/clip/)
  data/hailo/             model-zoo HEFs (mz-v2.19.0/) and our compiled HEFs (compiled/)
  data/smoke/             W0 smoke artifacts (w0/, sdg-isaac/)
  envs/3dgrut/            conda env for 3DGRUT (cuda-toolkit 12.8.1, torch 2.8.0+cu128)
  tools/                  3dgrut/, pyCuSFM/ (git checkouts); bin/ = git-lfs, uv, gcc/g++ -> gcc-11
  cache/toolchain-setup/  download, verify and smoke scripts for the models below
  logs/                   long-job stdout
```

Docker storage migration completed 2026-10-07. `/etc/docker/daemon.json` sets
`data-root=/home/kp/nvme2/docker-data/docker`, and `docker info` reports the same path. The
Isaac Sim image and other Docker images now reside on the workshop NVMe rather than the ZFS
root pool. Migration restarted Docker; all four containers returned. `snitch`, Neo4j, and
`ai-memory` were healthy, and `edgelauncher` was Up. Coordinate future Docker restarts because
they interrupt these other users' containers. Post-migration bulk-pull performance is unknown.

Programs in Isaac Sim name the data folder `/data` on both machines. On the server that is a mount in the
container, which has the repository at `/workspace` and runs as the calling user.
The workshop user's general HF cache (`HF_HOME=~/nvme2/hf-cache` in `~/.bashrc`, plus the legacy
`~/.cache/huggingface`) holds unrelated models and is not part of this layout; set
`HF_HOME=$LB/cache/huggingface` when running `workshop/autolabel.py`.

## Training environment

`python3 -m gpu_host install training`, on the V100 server and on the Thor (`docs/gpu-machines.md`). Two findings
behind its lists: transformers 5.18 returned corrupted MM Grounding DINO boxes, 4.57.1 is correct; and `polars` needs
its `rtcompat` build on this server, whose processor has no AVX2.

## Models and tools (downloaded 2026-10-06)

All on the workshop. GPU smoke tests ran on the 3080 Ti (`CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=1`, device name asserted), except SAM 3, which ran on the P100 (see its row). Scripts: `$LB/cache/toolchain-setup/`; logs:
`$LB/logs/{verify-hf,smoke-det,smoke-yolo,isaac-assets-6.0.0,isaac-assets-probe,build-3dgrut-conda,smoke-3dgut,build-pycusfm,smoke-cusfm}.log`.
Sanity images: Ultralytics `bus.jpg` (4 people + bus) and SDG `v1-wide-fold/images/000795.jpg`
(read-only).

| Item | Version / revision | License | Location | Size | Verification | Blockers |
|---|---|---|---|---|---|---|
| MM Grounding DINO large (`openmmlab-community/mm_grounding_dino_large_all`), primary W2 labeller | HF `0445d0a0ae5f` | Apache-2.0 | HF cache | 1.38 GB | Already present; the weights sit in the cache's hash-sharded store (`hub/blobs/52/…`), so the model dir looks ~1 MB. sha256 = Hub LFS oid. `bus.jpg`: bus + 4 people; frame 000795: person box within 2 px of the ground-truth label. | — |
| Grounding DINO base (`IDEA-Research/grounding-dino-base`) | HF `12bdfa3120f3` | Apache-2.0 | HF cache | 0.93 GB | Already present; sha256 OK. `bus.jpg`: bus + 4 people. | — |
| OWLv2 large ensemble (`google/owlv2-large-patch14-ensemble`) | HF `95e26936e865` | Apache-2.0 | HF cache (safetensors only, no `.bin`) | 1.75 GB | sha256 OK. Scores run far lower than DINO's. At 0.2 it finds only the bus. At 0.1, `bus.jpg` gives the bus + 4 people (+1 false person, 3 low "fence"), and on 000795 the person (box within 3 px of ground truth) plus rocks matching MM-GDINO's. | — |
| SAM 2.1 large (`facebook/sam2.1-hiera-large`) | HF `665f8e2ad61c` | Apache-2.0 | HF cache: `model.safetensors` (transformers) + `sam2.1_hiera_large.pt` (Meta `sam2` package) | 1.80 GB | Both sha256 OK. `transformers.Sam2Model` + box prompt from a DINO detection: mask returned, predicted IoU 0.99. | — |
| SAM 3.1 (`facebook/sam3.1`, `sam3.1_multiplex.pt`), chosen; SAM 3 (`facebook/sam3`, `sam3.pt` + `model.safetensors`) kept as fallback | HF `daa63191845a` (2026-03-27) / `3c879f39826c` (2025-11-20). Code: `facebookresearch/sam3` `0570b3a5` (2026-10-06) in `tools/sam3`. | Meta "SAM License" (2025-11-19): royalty-free use, modification and redistribution (licence copy must travel with it); no ITAR, military or other trade-controlled end uses. | `data/models/pretrained/sam3/{sam3.1,sam3}/` with `SHA256SUMS` and `REVISIONS.txt`. Env `envs/sam3` (uv venv, Python 3.12.3): torch 2.7.1+cu126, torchvision 0.22.1, triton 3.3.1, timm 1.0.30, numpy 1.26.4, `sam3` editable; freeze in `envs/sam3-freeze.txt`. | 3.50 GB / 6.89 GB; env 5.2 GB | All three sha256 = Hub LFS oids. Downloaded on Thor (gated access) and rsynced; no HF token on the server. **P100** (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`, name asserted), `HF_HUB_OFFLINE=1`, fp32, `build_sam3_image_model` + `Sam3Processor`, threshold 0.5. `bus.jpg`: "person" 4 (0.94–0.97), "bus" 1. SDG `000000.jpg`: "snake" 1, box IoU 0.994 vs its `wildlife` label. 1.27 s/image (0.88 s encode + 0.20 s per prompt), 4.0 GiB peak. bf16 autocast (Meta's notebook recipe) also runs on sm_60, with boxes within 1 px, but takes 1.93 s/image and 8.3 GiB. SAM 3 gives the same boxes, with scores 0.002–0.010 higher. Script `cache/toolchain-setup/smoke_sam3.py`; logs `logs/smoke-sam3{.1-fp32,.1-bf16,.0-fp32}.log`. | SAM 3.1 has no transformers integration and no image builder. Its `detector.*` weights load into `build_sam3_image_model` with only the 4th neck level (`convs.3`) missing, which the image model discards (`scalp=1`); the script asserts this. Its detector weights differ from 3.0's (1093 of 1130 shared tensors), but Meta reports gains for video only. fp32 needs a patch, because the ViT MLP's fused `addmm_act` hard-casts to bf16; the script swaps in fp32 Linear + tanh-GELU. The package also needs `einops`, `pycocotools` and `psutil`, which it does not declare. Prompts must be concrete nouns: "wildlife" finds nothing, so `classes.py`'s `" . "` lists must be split into one prompt per noun. Triton kernels (EDT, connected components, NMS fallback) are not on the image text-prompt path; triton cannot target sm_60. The 3.0 `model.safetensors` needs transformers ≥ 5 in another env, which is not set up. |
| YOLO-World v2 x (`yolov8x-worldv2.pt`) | Ultralytics assets v8.4.0 | AGPL-3.0 | `data/models/pretrained/` | 146 MB | sha256 = GitHub release digest `41e771bf…`. `set_classes` + predict: `bus.jpg` bus + 4 people. | Needs the Ultralytics CLIP fork (installed into `$LB/env`: `clip 1.0`, `ftfy 6.3.1`, `wcwidth 0.9.2`; torch/transformers unchanged) and CLIP ViT-B/32 (`pretrained/weights/clip/ViT-B-32.pt`, 338 MB, sha256 = the hash in its URL). Ultralytics' `weights_dir` is the relative path `weights`, so run from `data/models/pretrained/`. |
| YOLO26 s / m | Ultralytics v8.4.0 | AGPL-3.0 | `data/models/pretrained/yolo26{s,m}.pt` | 20 / 44 MB | Extracted from the zoo's `yolo26{s,m}_pretrained.zip` (no new download); sha256 equals the v8.4.0 release digests (`646f8bc3…`, `401cea9a…`). Both detect bus + 4 people. | — |
| Isaac Sim 6.0.0 local asset pack | `isaac-sim-assets-complete-6.0.0.00{1..5}.zip` (2026-06-04) | No pack-level license file. Per-asset LICENSE files are under `Isaac/Robots/*` and in `Isaac/Environments/environment-supplement-LICENSE.txt`. The download is offered on the Isaac Sim docs page. | `data/isaac-assets/6.0/{Isaac,NVIDIA}` | 80.2 GB download, 98 GB extracted | All five MD5s match the docs. Extracted with the documented `cat … > one.zip; unzip`. Zips deleted after verification; `zips/MD5SUMS` kept (re-download ≈20 min at the ~60 MB/s seen). All 10 `/Isaac/` paths in `sdg_assets.generated.json` exist under `6.0/Isaac`. Isaac Sim 6.0.0 container probe on the 3080 Ti, run with `--/persistent/isaac/asset_root/default=/data/isaac-assets/6.0`: `get_assets_root_path()` returns `/data/isaac-assets/6.0`, and `/Isaac/People/Characters/{F_Business_02,M_Medical_01}` stat OK and open as USD stages. | **Covers only `/Isaac/` paths.** The SDG's other S3 sources are missing: `/ArchVis/*` 0/21 and `/Vegetation/*` 0/9 are absent. `/Characters/*` 1/2 sits under `6.0/NVIDIA/Assets/`, not where `resolve()` looks. 31 of 42 non-Objaverse paths therefore still need S3 (the unversioned `…/Assets/{ArchVis,Vegetation,Characters}` tree, not part of the Isaac pack). |
| 3DGRUT (3DGUT / 3DGRT, NVIDIA's Gaussian reconstruction used by the NuRec robotics workflow) | `nv-tlabs/3dgrut` `e6f4552b` (2026-09-22) | Apache-2.0 | `tools/3dgrut`; conda env `envs/3dgrut` (cuda-toolkit 12.8.1, torch 2.8.0+cu128, tiny-cuda-nn, kaolin, slangc); build script `cache/toolchain-setup/build_3dgrut_conda.sh` | 0.36 GB checkout + 14 GB env (+2.4 GB conda pkgs, 7.8 GB uv cache in `cache/`) | `train.py --help` lists the `cusfm_3dgut`/`colmap_3dgut` apps. The 3DGUT CUDA tracer (`lib3dgut_cc`) JIT-builds and loads on the 3080 Ti from `apps/cusfm_3dgut` (5 min cold, cached in `cache/torch-ext`). Not yet trained on data. The activation recipe is `cache/toolchain-setup/smoke_3dgut.sh`. The env persists `TORCH_EXTENSIONS_DIR`/`UV_CACHE_DIR`/`PIP_CACHE_DIR` on nvme2, so JIT builds never land in `~` on `rpool`. | Built for **sm_86 only** (`TORCH_CUDA_ARCH_LIST=8.6`): run with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`. On the P100 tiny-cuda-nn refuses to load (sm_60), and torch cu128 drops sm_60. The Docker route was abandoned because it stalled `rpool` (see Storage). `tools/bin/gcc`/`g++` point at gcc-11, because Ubuntu has no plain `g++` and conda defaults has no `gcc_linux-64=13`. The repo's `create_conda.sh` dies under `set -u` in conda activate hooks; its env vars are set in the build script instead. Skipped: the playground's mesa GL headers. |
| pyCuSFM (cuSFM) | `nvidia-isaac/pyCuSFM` `0c97a670` (2026-02-09), `x86_cuda13` binaries | Repo LICENSE Apache-2.0; scripts are tagged `LicenseRef-NVIDIA-License`; third-party table in README | `tools/pyCuSFM` (`setup.bash cuda13`), image `pycusfm:cuda13` (base `nvcr.io/nvidia/tensorrt:25.09-py3`) | 1.6 GB checkout (LFS: 0.54 GB binaries, 0.16 GB models, 71 MB `r2b_galileo` sample) + 7 GB image | `git lfs fsck` OK. Image builds; inside it `nvidia-smi -L` shows the 3080 Ti and `cusfm_cli --help` runs. **The bundled sample crashes with SIGILL** in `keyframe_metadata_to_edex_main` (`ExtractStereoEdex`). | **Not runnable on this CPU.** The prebuilt, closed binaries use AVX2 (`objdump`: 62–78 AVX2-integer ops per binary, cuda12 and cuda13 builds alike). The Xeon E5-4657L v2 (Ivy Bridge) has AVX and F16C but no AVX2/FMA. They cannot be rebuilt, and the repo ships x86 binaries only, so no Thor build. Needs an AVX2 x86 host. SfM here stays COLMAP (CPU) → `apps/colmap_3dgut`. No host install either (`install_in_host.sh` uses `sudo apt`). `git-lfs` 3.8.0 installed user-space to `tools/bin` (sha256 = release digest). |
| NuRec NRE container (`nvcr.io/nvidia/nre/nre-ga`) | 26.04.01 | NVIDIA Software License + Omniverse product terms | **not pulled** (deliberate) | 14.3 GB compressed | — | The autonomous-vehicle product: NCore V3/V4 camera+lidar input, **≥24 GB VRAM** on Ampere or newer. The 3080 Ti (12 GB) is below the minimum; the V100 is Volta and shared. For the mower (cameras, no lidar) the robotics path is pyCuSFM → nvblox → 3DGRUT. `docker pull` reverses this. |
| Cosmos-Transfer2.5-2B (`nvidia/Cosmos-Transfer2.5-2B`) | HF `ce8440327c63`; code `nvidia-cosmos/cosmos-transfer2.5` `2ff49d0` (v1.5.0) | NVIDIA Open Model License (weights); Apache-2.0 (code) | **Thor:** repo `~/thordrive/nvidia-sim/src/cosmos-transfer2.5`, uv venv `~/thordrive/nvidia-sim/envs/cosmos-transfer2.5` (Python 3.13.11, torch 2.9.1+cu130, `uv sync --frozen --extra cu130`), runbook `THOR_RUNBOOK.md` in the repo. Workshop: not installed | ~40 GB cached in `~/thordrive/nvidia-sim/models/hf-hub`: seg + edge checkpoints 5.5 GB each, tokenizer 0.5 GB, Reason1-7B text encoder 16.6 GB, SigLIP2 4.3 GB, Guardrail1 3.5 GB + SigLIP 3.3 GB + Qwen3Guard 1.5 GB | **Thor: seg-controlled inference verified** (2026-10-07, repo sample `robot_input.mp4`; one 93-frame chunk at 720p (960×704); 35 steps; guardrails on and passed). Exit 0. **Wall 41:45**: denoising 33:46 at 57.9 s/step, ~5 min VAE decode. **Peak ~64 GB** system-wide (MemAvailable 95.4 → 31.3 GB with `brandy-llm` stopped); 49 GB GPU in `nvidia-smi`. Output `~/thordrive/nvidia-sim/outputs/ct25-seg-smoke-20261007-074905/robot_seg.mp4`. The GPU was 97% busy, but the DiT ran torch's flash SDPA at 46 TFLOPS: the repo puts cuDNN first only for cc 90/100. cuDNN measures 111 TFLOPS at the real shape, so ~46 of the 58 s/step was avoidable attention time. The checkout now adds `110` to that list; projected ~31 s/step, not yet re-run. Env checks (cuobjdump on all 27 CUDA `.so` + tiny GPU calls): torch has `sm_110`, and SDPA flash/efficient/cuDNN bf16 runs (the DiT's attention path on cc 11.0). natten 0.21.0 and xformers 0.0.33 have sm_110 SASS and run. transformer-engine 2.8 has no sm_110 SASS, but its compute_100 PTX JITs (RMSNorm, Linear, fused RoPE, DotProductAttention OK; 6.9 s first call, then cached). The cosmos flash-attn 2.7.4.post1 wheel has no sm_110 (`no kernel image`), so it was **rebuilt from source for sm_110** (`wheels/sm110/`, 62 min, CUDA 13.2: the 13.0 tree has a stray CCCL symlink that breaks thrust). The rebuild has sm_110 SASS; fwd, varlen, bwd, Triton rotary and the Reason1 text encoder's `flash_attention_2` import pass. `import cosmos_transfer2` and the inference CLI load. | Thor's shell sets `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, which makes HF requests anonymous, so gated repos look inaccessible. Unset it for downloads and runs (`giggahost` has access to all three gated repos). `HF_HUB_OFFLINE=1` breaks the run: Reason1/Guardrail1 resolve via `hf download --include '*'`, which needs the online tree listing. Inference needs ~64 GB of the 122 GB unified memory, so `brandy-llm.service` must be stopped first (≥70 GB free; `scripts/ct25-smoke-seg.sh` always restarts it). The workshop GPUs cannot run it (3080 Ti 12 GB; V100 32 GB, no bf16). Never `uv sync` the env: it reinstalls the non-sm_110 flash-attn. |
| COLMAP | 3.9.1 (apt) | BSD | `/usr/bin/colmap` | — | `colmap -h`: built **without CUDA** | CPU only |
| Hailo DFC | 3.34.0 (`hailo_dataflow_compiler-3.34.0-py3-none-linux_x86_64.whl`) | Hailo EULA | workshop `~/Downloads/` (not installed) | 524 MB | sha256 `f539ebb5997149ec68ca443a547196a03d28c624fbb072fdcd22a7d37fad9fb1`; zip test OK. 47 `.so` with no CPython tag; no `Requires-Python`; pins tensorflow 2.18.0, jax/jaxlib 0.5.3, scipy 1.12.0 (all have cp311 wheels). Hailo's catalogue labels the row Python 3.10. | Not yet imported; AVX2-less CPU (see W5 row) |

**SAM 3 (2026-10-07).** Access to both gated repos was granted to the Thor HF login. The weights were
downloaded there and rsynced, so the workshop needs no token. Run it as
`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 $LB/envs/sam3/bin/python
$LB/cache/toolchain-setup/smoke_sam3.py cuda $LB/data/models/pretrained/sam3/sam3.1/sam3.1_multiplex.pt IMG=prompt[,prompt]`.
`$LB/env` is unchanged (transformers 4.57.1).

**Isaac Sim local assets.** The pack is mounted at `/data/isaac-assets/6.0`. The generator's
`--local-assets` option sets that root at `SimulationApp` startup; `resolve()` uses local
`Isaac/` and `NVIDIA/Assets/` files when present and falls back to NVIDIA S3 for missing
assets. `/data` and `/workspace` asset paths pass through unchanged. SDG v2 runs with
`--local-assets`; its manifest records distinct local/S3 asset-file counts. The pack covers
the `/Isaac/` assets in the generated configuration, while missing ArchVis/Vegetation assets
and the other uncovered paths continue to resolve from S3. The asset-config hash records
the JSON configuration, not the contents of each referenced file.

## Decisions

- **Simulation and synthetic data: either GPU machine** (2026-12-26; until then the workshop's RTX 3080 Ti, 0.25 s a
  frame). The V100 has no ray tracing cores (`rtxRequired=false`, frame averaging, about 26 s a frame with Isaac Sim
  6.0); the Thor renders with 6.2 in about 137 s a frame (the correction at the end of this file).
- **Detector: YOLO26s** (Hailo Model Zoo v2.19 hailo8l: 41.7 FPS measured on the Pi;
  the zoo's Hailo-8 spec 97.8 FPS does not apply to this module),
  with **YOLO26m** (20.6 FPS measured) if hard-stop recall needs it. Train on the V100 with
  Ultralytics; compile with DFC **3.34.0** for `hailo8l`; run on HailoRT **4.24.0** (built from
  public sources on the Pi: `scripts/pi_build_hailort.sh`, installed by
  `scripts/pi_install_hailort.sh`). Zoo HEFs (hailo8 + hailo8l) and pretrained weights are
  in `$LB/data/hailo/mz-v2.19.0` (`SHA256SUMS` covers the hailo8 pair; the hailo8l
  downloads are recorded in `SHA256SUMS.hailo8l`).

## Open W0 actions

1. HaLow: repeat the measurements at far and obstructed yard points.
2. Hailo DFC 3.34.0: wheel downloaded to the workshop (2026-10-13). Install it into `$LB/env-dfc`
   and import-test it on the AVX2-less workshop CPU, then compile YOLO26s to a `hailo8l` HEF and
   benchmark it on the Pi.
3. Integrate SAM 3.1 into `workshop/autolabel.py`; the model and environment are verified on
   the P100 but not yet wired into the labelling workflow.

## Synthetic data (W4)

From the repository root, on either GPU machine (`python3 -m gpu_host install isaac` first):

```bash
"$(python3 -m gpu_host env training)/bin/python" -m workshop.build_assets_json \
    --manifest "$(python3 -m gpu_host data)/assets/objaverse/manifest.json" \
    --out workshop/sdg_assets.generated.json
python3 -m gpu_host run synthetic-pictures -- scripts/isaacsim-headless.sh workshop/isaac_sdg.py \
    --assets workshop/sdg_assets.generated.json --out /data/sdg/v1 --frames 500 --seed 1 --local-assets
# The Isaac desktop in your RDP session on the V100 server:
python3 -m gpu_host run synthetic-pictures -- scripts/isaacsim-rdp.sh
```

Output: `images/`, YOLO `labels/` (class index = `workshop/classes.py`), `rejected/`, and
`manifest.json` (seed, asset-config hash, per-class counts). `rejected_exposure` counts
unusable black/blown images; `rejected_frames` counts ID-pass failures and is meaningful only
when `--labels idpass|both` is used. ID-pass labels are the default: the V100 has no annotator
kernels, and on the Thor the native annotators answer for the first frame only. `--local-assets` uses files in
the local Isaac pack when present; missing assets fall back to S3. The manifest records the
resolved asset root and distinct local/S3 file counts. Run `build_assets_json` after every
repo rsync: the generated config is untracked, so `rsync --delete` removes it.

ID pass on the 3080 Ti (measured, `workshop/idpass.py`): ~0.3% of pixels are 1-px colour blends
at silhouettes (largest island 65 px over 13 frames); the size-gated fold treats components
≤200 pixels as background. Brightness doubling was observed in 150/1751 frames. Although the
palette maps a doubled colour back to a unique source id, v1 visual QA found large cross-object
box mismatches that this blend fix does not prevent. Use native labels for 3080 Ti datasets;
keep ID-pass for the V100 fallback.

**Dataset v1 status (2026-10-07): complete — native-label RT 2.0 with `--local-assets`.**
`v1-blown` failed visual QA (37/40 sampled frames pure white). The `v1-wide-fold` attempt had
38/2000 ID-pass rejects (1.9%) but folded small level-2 blends into unrelated boxes.
`fold_doubled()` now folds only 8-connected components larger than 200 px; tests cover the
small-blend/large-surface distinction. The completed 2,000-frame ID-pass rerun rejected 30 ID
passes (1.5%) and 67 exposure frames (3.35%), leaving 1,903 image/label pairs. A 10-frame
overlay compared with native labels showed major box mismatches in at least two samples
(wildlife IoU 0.221; tree IoU 0.174); it is preserved as `$LB/data/sdg/v1-idpass-qa`, not
accepted for training.

**Native-label rerun (2026-10-07): complete.**
- Run: `$LB/data/sdg/v1` with `--seed 1 --frames 2000 --accum 2 --labels native --local-assets` on the 3080 Ti.
- Manifest: 2,000 attempted; 1,933 image/label pairs; 67 exposure rejects (3.35%); zero native-label rejects.
- Runtime: 4,774 s total (2.4 s/frame average). Manifest `asset_sources`: 11 local, 31 S3 asset files; the asset-config hash is `77b14549…`.
- Per-class counts in `manifest.json`; classes without assets have zero. All 46 converted Objaverse USDs exist and are referenced by the merged config.
- Exposure and ID-pass counters remain separate in the manifest. The v1-idpass-qa dataset is preserved at `$LB/data/sdg/v1-idpass-qa` for diagnostic comparison.

- At frame 205, a 12-sample 1 Hz check averaged 23% GPU utilization (0–61%); only Isaac used compute memory (2.4–2.8 GiB). The card was P2 at 1,200 MHz with SW Power Cap active and reported 418–427 W. Python used 376% CPU (container 491%); no competing GPU process. Host-side/render synchronization plus power capping are the likely utilization limits.

**Dataset v2 (2026-10-07): complete; exposure attrition noted.**
- Run: `$LB/data/sdg/v2` with `--seed 1 --frames 2000 --renderer PathTracing --spp 256 --labels native --local-assets` on the 3080 Ti.
- Manifest: 2,000 attempted; 1,933 image/label pairs; 67 exposure rejects (3.35%). Native mode was used, so the ID-pass rejection counter was not exercised.
- Runtime: 26,616 s total (13.3 s/frame average). Manifest `asset_sources`: 11 local, 31 S3 asset files; the asset-config hash is `77b14549…`.
- Per-class counts are in `manifest.json`; classes without assets have zero. All 46 converted Objaverse USDs exist and are referenced by the merged config. Hose and sprinkler labels were also visible in the procedural-class overlay spot-check.
- An 8-frame label overlay, including hose/sprinkler examples, showed native boxes tracking visible objects; no suspiciously oversized boxes appeared. Native-vs-ID-pass check on 27 frames: median corner error 0 px, p95 1.2 px; IoU ≥ 0.9 on 44/46 boxes with short side ≥ 30 px. Every large disagreement was an ID-pass error.

- The ID pass stays as `--labels idpass|both`.
- PT spp scan, RMS against PT@512:

  | spp | s/frame | RMS |
  |---|---|---|
  | 128 | 9.4 | 1.5 |
  | 256 | 14.5 | 1.3 |
  | 384 | 23.0 | 0.9 |
  | RT 2.0 | 2.3 | 3.4 |

- Isaac 6.0 gotchas:
  - Set the renderer at `SimulationApp` launch; a runtime switch was once silently ignored.
  - The first PT frame is black, so warm up with 1 spp.
  - Semantics must use `rep.functional.modify.semantics`; `UsdSemantics` labels go stale after frame 0.
  - Rebuild each frame under a new prim path.
- Known issues:
  - The Kit process can crash at shutdown after `SDG done`, once the manifest is written.
  - Some assets float, from the spawn code.

## Isaac Sim hosts (measured 2026-10-23)

The Thor runs Kit but produces no usable frame, so it cannot replace the 3080 Ti for SDG:

| Check | Result |
|---|---|
| `isaac-sim.compatibility_check.sh` | `System checking result: PASSED` (RAM 131.86 GB, storage 1213 GB, driver supported) |
| `SimulationApp({"headless": True})`, native 6.1.0 | app ready in ~22 s, `ISAAC_OK` |
| `rep.orchestrator.run()` + BasicWriter, full experience, native 6.1.0 | 1000 PNGs written, **every one fully black** (320x240, max pixel 0) — including a rerun with a Dome light and `rt_subframes=8` |
| Canonical `rep.create.camera(look_at=…)` scene, native 6.1.0 | **0 frames** in 35 s |
| `nvcr.io/nvidia/isaac-sim:6.0.0` arm64 container, same script | **0 frames** |
| Logs, both paths | `[omni.rtx] Failed to create an Optix adaptor for device 0`, `NGX isn't enabled`, `Failed to initialize OptixDenoiserContext` |

`~/isaacsim_assets` is empty, so an SDG run there would also need the Isaac asset library
(the workshop keeps it under `$LB/data/isaac-assets/6.0`).

The workshop box's RTX 3080 Ti remains the only host that has produced SDG output: `data/sdg/v1` =
1,933 labelled frames from a 2,000-frame run (`manifest.json`: Isaac 6.0.0, RealTimePathTracing,
seed 1, 1280x720). Its `nvcr.io/nvidia/isaac-sim:6.0.0` image has since been removed; the box keeps
an `nvcr.io` credential in `~/.docker/config.json`, so re-pulling the 17.6 GB image is one command.

## Detector data on hand (2026-10-23)

| Item | State |
|---|---|
| `$LB/data/sdg/v1` | 1,933 images + labels (synthetic; 24 classes, `workshop/classes.py`) |
| `$LB/data/models/yolo26s_smoke` | 3-epoch recipe run on 1,610 images; `--smoke-sdg-val`, so its metrics are not a recall gate |
| `$LB/data/hailo/compiled` | `yolo26s_smoke.hef` + sidecar (opt level 2; failed its on-device gate on 2026-10-13) |
| `$LB/data/captures`, `$LB/data/datasets` | **empty** — no real imagery has been collected |
| `workshop.autolabel` | deps present in `$LB/env` (`transformers==4.57.1`, imagehash, PIL); MM-Grounding-DINO weights are **not** cached; huggingface.co reachable from the box |
| `workshop.train_detector` | requires `--real` for a valid validation split; `--smoke-sdg-val` is documented as "metrics are NOT a recall gate" |
| `$LB/repo` | a 32 MB snapshot dated 2026-10-13, **not a git checkout** (no `.git`) |

## Workshop `$LB/env` re-verified on the P100 (2026-10-24)

`$LB/env` (conda, python 3.11.17) already had everything requested except `onnxsim`, now installed.
`$LB/cache/toolchain-setup/verify_aux_software.py` passes 12/12 (exit 0; log
`$LB/logs/aux-software-2-verify-final.log`) with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
YOLO_AUTOINSTALL=False HF_HUB_OFFLINE=1`. GPU 0 is the Tesla P100-PCIE-16GB
(`GPU-2314d735-8adb-672e-23d8-7af00db59caa`, sm_60): 63 MiB idle before and after, and the script
asserts its own CUDA context sits on that UUID only (3080 Ti and V100 untouched).

| Package | Version | Verified by |
|---|---|---|
| torch | 2.7.1+cu126 | `get_arch_list()` = `sm_50 sm_60 sm_70 sm_75 sm_80 sm_86 sm_90`; `cuda:0` = P100 cc 6.0; fp32 + fp16 matmul, conv backward ok |
| torchvision | 0.22.1+cu126 | `nms` and `roi_align` on CUDA equal the CPU result |
| ultralytics | 8.4.173 | `YOLO("yolo26s.pt").predict(bus.jpg, device=0)` → bus + 4 person; `export(format="onnx", simplify=True, device=0)` (opset 18) → ONNX Runtime CPU gives the same class ids |
| transformers | 4.57.1 | tiny `BertModel` forward on cuda:0; `IDEA-Research/grounding-dino-base` from the offline HF cache → bus + 4 person on cuda:0 |
| imagehash | 4.3.2 | a/p/d/w/color hash: Hamming distance bus vs half-size blurred bus 0–1, bus vs zidane 32–38 |
| onnx | 1.23.2 | `check_model(full_check)`, `version_converter` 13→21, strict `infer_shapes`, `ReferenceEvaluator` (IR 14, max opset 28) |
| onnxsim | **0.8.1** (installed today) | `simplify()` of a torch-exported net (9→6 nodes, max abs error vs torch 4.8e-7) and of the YOLO26s ONNX (ORT class-id parity; 368→368 nodes, nothing left after onnxslim); `python -m onnxsim` rc 0 |
| onnxslim, onnxruntime | 0.1.97, 1.30.0 | already present; ultralytics' `simplify=True` uses **onnxslim**, not onnxsim; ORT is the CPU build |

Install: `$LB/env/bin/python -m pip install -c $LB/cache/toolchain-setup/pin-constraints.txt onnxsim==0.8.1`.
`--dry-run` listed exactly one distribution and `pip freeze` before/after differs by one line
(`onnxsim==0.8.1`), so torch, torchvision, numpy and transformers are untouched; `pip check` is clean.
onnxsim 0.4.36, 0.7.3 and 0.8.1 all passed a torch-2.7.1 export → simplify → ORT probe against onnx 1.23.2;
0.8.1 (2026-10-09) is the newest. The verified set is
`$LB/cache/toolchain-setup/pin-constraints-verified-20261024.txt` (use with `pip install -c`).
Ultralytics installs missing export dependencies into the active env unless `YOLO_AUTOINSTALL=False`.

| Host check | Result |
|---|---|
| `docker run --rm --gpus device=0 nvidia/cuda:12.2.0-runtime-ubuntu22.04 nvidia-smi` | exit 0; exactly one GPU row, Tesla P100-PCIE-16GB (`nvidia-smi -L` in the container: `GPU-2314d735-8adb-672e-23d8-7af00db59caa`). Docker 29.9.2, default runtime `nvidia`, NVIDIA Container Toolkit 1.20.1, driver 580.196.07 |
| NGC CLI | 4.36.6, x86-64, `~/bin/ngc` → `~/bin/ngc-cli/ngc`; already present (symlink mtime 00:39 on 2026-10-24, binary dated 2026-09-04), so not reinstalled. `find ngc-cli/ -type f -exec md5sum {} + \| LC_ALL=C sort \| md5sum -c ngc-cli.md5` → `-: OK` |

`~/bin` is on the login-shell PATH only; a non-login `ssh host cmd` needs `~/bin/ngc`. The CLI holds only a
guest token (no API key); the box's `~/.docker/config.json` has an `nvcr.io` credential.

## Isaac GR00T N1.7 on Thor (2026-10-24)

**Install verified. The official demo is blocked by a gated backbone; inference runs on a clearly labelled stand-in.**
Runbook `~/thordrive/nvidia-sim/GROOT_N17_THOR_RUNBOOK.md`; logs `~/thordrive/nvidia-sim/logs/groot-n17/`.

| Item | Result |
|---|---|
| Repo / install | `NVIDIA/Isaac-GR00T` main `944fe70` (2026-10-21, N1.7) in `~/thordrive/nvidia-sim/Isaac-GR00T-n17`. The repo's bare-metal Thor path `scripts/deployment/thor/install_deps.sh` (JetPack 7.2, Python 3.12.3), run through `scripts/groot-n17-install.sh` in an `env -i` shell: exit 0, `.venv` 8.8 GB. torch 2.13.0+cu132 (arch list has `sm_110`), torchvision 0.28.0, torchcodec 0.15.0, transformers 4.57.6, flash-attn 2.8.3 (repo LFS wheel; `flash_attn_func` vs SDPA max abs diff 0.00098 on Thor), TensorRT 10.16.1.11, ModelOpt 0.39.0. 16/16 imports OK; bf16 4096² matmul 140 TFLOPS. |
| Base checkpoint | `nvidia/GR00T-N1.7-3B` @ `2fc962b` (not gated; 27 files, 6.9 GB, 3.144 B params) in `~/thordrive/nvidia-sim/models/GR00T-N1.7-3B`. Sizes and all 6 LFS sha256 equal the Hub's; a `hf download` re-run fetched 27/27 files already up to date. |
| **Blocker (official path)** | The README zero-shot demo dies loading the VLM backbone: `RuntimeError: Cannot download the VLM backbone 'nvidia/Cosmos-Reason2-2B', which is a gated Hugging Face repo` (`403 Client Error ... Access to model nvidia/Cosmos-Reason2-2B is restricted and you are not in the authorized list`). Every GR00T N1.7 checkpoint names it; `gated=auto`, NVIDIA Open Model License. HF user `giggahost` (token `superagi`) has not accepted it. **One click by the account owner:** <https://huggingface.co/nvidia/Cosmos-Reason2-2B> → "Agree and access repository", then `~/thordrive/nvidia-sim/scripts/groot-n17-official.sh` (checks access first, exits 2 while gated). |
| Stand-in behind the numbers below | `models/GR00T-N1.7-3B-qwen3vl-standin`: symlinks to the checkpoint plus 2 edited JSON files (`model_name` → the local public `Qwen/Qwen3-VL-2B-Instruct`, Apache-2.0, sha256 verified; Cosmos-Reason2-2B is post-trained from it with the same architecture). No gated file was fetched. Loaded model: 494/494 backbone and 537/537 action-head tensors bit-identical to the GR00T shards, 0 missing/unexpected/mismatched keys. Valid for shapes and latency; action values are not guaranteed identical to the official path (the Cosmos chat template and tokenizer files are gated and were not compared). |
| Action output | `Gr00tPolicy.get_action`, batch 1, DROID embodiment: `eef_9d` (1,40,9) + `gripper_position` (1,40,1) + `joint_position` (1,40,7), float32, finite, i.e. a (1, 40, 17) chunk. Observation: 2 cameras × 2 frames `(1,2,180,320,3)` uint8, state (1,1,9/1/7), 1 instruction. |
| Latency, PyTorch eager | Idle GPU, MAXN, clocks at max (GPU 1574, CPU 2601, EMC 4266 MHz; Tj ≤ 56 °C). README demo `standalone_inference_script.py --traj-ids 1 2 --execution-horizon 8`: 48 timed steps avg **186.7 ms**, min 174.4, P90 196.3, max 253.0; Avg MSE 0.0202, MAE 0.0768. Per `get_action` call (n=50): median **176 ms**, p90 189 (5.7 Hz) = preprocess 7 + collate 16 + model 142 + decode 6. Official `build_trt_pipeline.py --steps benchmark --flat-e2e` eager median 167.4 ms. Server/client (`run_gr00t_server.py` + ZMQ client) median 169.5 ms, p90 174.8 (n=30). GPU peak 6.5 GB, process RSS 17 GB, model load 9-26 s. |
| Latency, TensorRT BF16 full pipeline | Export 1 m + build 7 m 41 s (7 engines, 6.1 GB), verify cosine 0.999958 PASS. `--flat-e2e` median **168.5 ms**, no faster than eager; component benchmark eager 161.3 → TRT 148.9 ms (backbone 77.2 → 84.0, action head 66.8 → 48.6). The README's Thor 76.8 ms is LIBERO with 2 images; DROID feeds 4, i.e. 1792 ViT patches, and the baseline ViT engine is FP32. |
| Latency, TensorRT optimized + mixed NVFP4 (README Thor recipe) | `scripts/groot-n17-nvfp4.sh` = `build_trt_pipeline.py --execution-profile optimized --quantization mixed_nvfp4 --calib-dataset-path demo_data/droid_sample --calib-size 10 --flat-e2e`: export 2 m 20 s + build 4 m 09 s (8 engines, 2.5 GB: ViT FP8, LLM and DiT NVFP4, action head as a CUDA graph), exit 0. Idle GPU, n=20: median **72.4 ms = 13.8 Hz** (min 69.1, max 84.6) against eager 174.7 ms in the same run, 2.4× faster. Verify flags "minor drift": final-action cosine 0.9952 (ViT embeds 0.977, backbone 0.998). README demo task-space error is unchanged: Avg MSE 0.0209 / MAE 0.0776 vs eager 0.0202 / 0.0768. The README's Thor 35.6 ms (28 Hz) is again the 2-image LIBERO case. |
| Noise sources | One early run, made while other agents' Cosmos jobs were starting and stopping on the Thor, measured 527 ms median; idle-GPU runs gave 161-176 ms. On Thor's unified memory a large `cudaMalloc` with a full page cache can hold the NVIDIA RM lock for minutes (CUDA processes and `nvidia-smi` sit in D state); `sudo sh -c 'sync; echo 1 > /proc/sys/vm/drop_caches'` clears it. |

Run everything with `~/thordrive/nvidia-sim/scripts/groot-n17-run.sh` (clean `env -i`, venv, `activate_thor.sh`) and plain `python`: `uv run` re-syncs against the x86 lock and destroys the Thor env.

## Cosmos on Thor (2026-10-24)

**Cosmos 3 (the current family) is installed and verified on the Thor: Reasoner (image and video to text), Generator (image to video) and edge-controlled Transfer each produced real output; the older Predict2.5 also ran. Two Hugging Face licence clicks remain (below).**
Runbook `~/thordrive/nvidia-sim/cosmos3/README.md`; scripts in `~/thordrive/nvidia-sim/cosmos3/`; outputs `~/thordrive/nvidia-sim/outputs/cosmos*`. One job at a time, idle GPU, MAXN.

| Item | Result |
|---|---|
| Which Cosmos | `github.com/NVIDIA/Cosmos` (HF collection `nvidia/cosmos3`) is the current family: Cosmos3-Edge 4B, Nano 16B, Super 64B (bf16 128 GB, does not fit Thor). The `nvidia-cosmos` org's Predict2.5, Transfer2.5 and Reason1/2 READMEs say "no longer under active development ... migrate to Cosmos 3". |
| Env A (HF Transformers/Diffusers) | uv venv `~/thordrive/nvidia-sim/envs/cosmos3` (Python 3.13.11, 5.8 GB): torch 2.14.1+cu130 (arch list has `sm_110`), transformers 5.21.0.dev0 (`50e35cc`), diffusers 0.42.0.dev0 (`aaf57d0`), torchcodec 0.17.0, cosmos_guardrail 0.3.2. `source ~/thordrive/nvidia-sim/cosmos3/env.sh`. No source build. |
| Env B (official `NVIDIA/cosmos-framework`) | `9214f43` (2026-10-23) in `~/thordrive/nvidia-sim/src/cosmos-framework`; venv `/home/kp/cosmos-work/envs/cosmos-framework` (8.8 GB) from `uv sync --frozen --all-extras --group cu130-torch213` with the repo-pinned uv 0.11.29 (system uv 0.11.28 is refused): torch 2.13.0+cu130 (`sm_110`), natten 0.21.6 sm_110 wheel; the repo's attention dispatcher has an arch-110 path (cuDNN, flash2, natten). `source ~/thordrive/nvidia-sim/cosmos3/env-framework.sh`. |
| Weights | `HF_HUB_CACHE=~/thordrive/nvidia-sim/models/hf-hub`: Cosmos3-Edge 9.2 GB; Cosmos3-Nano 35 GB (physically on `/home/kp/cosmos-work/hf-store`, symlinked in, because `~/thordrive` is 97% full); Cosmos-Predict2.5-2B `diffusers/base/post-trained` 21 GB; Wan2.2 VAE. |
| Reasoner, image (acceptance test) | **Edge, HF Transformers:** `outputs/cosmos3-edge-reasoner-20261024-005730/reasoner_text.txt`: the card's robot-flower planning prompt, 740 new tokens in 14.4 s (51 tok/s), load 10 s, GPU 4.7 GiB. A lawn photo (Mip-NeRF 360 garden) with an "autonomous mower vision system" prompt (`...-garden-20261024-010507`; Nano `cosmos3-nano-reasoner-20261024-010936/garden`): both name the round table as the obstacle and call the grass safe to mow. Video input (the generated clip, 4,006 prompt tokens) answered in 10.3 s. Nano reasoner: GPU 16.4 GiB, answers directly; Edge emits `<think>...</think>` first. Framework Edge reasoner: `cosmosfw-edge-reasoner-20261024-014240`, 78.5 ms/token. |
| Generator, image to video (Diffusers) | Edge: `outputs/cosmos3-edge-i2v-20261024-010125/edge_i2v.mp4`, 121 frames 832x480 @ 24 fps, 20 steps, **148.5 s** (4.2 s/step), GPU peak 12.4 GiB, safety checker on. Nano: `outputs/cosmos3-nano-i2v-20261024-012716/nano_i2v_480p.mp4`, same settings, **303 s** (12 s/step), load 32 s, GPU peak 35.3 GiB. Both clips show the prompted rockslide. The Nano card's default (720p, 189 frames, 35 steps) was not run. |
| Transfer (Cosmos3-Nano, framework) | `outputs/cosmosfw-nano-transfer-20261024-014456/transfer_edge_480p/vision.mp4`: Canny-edge control video to 121 frames 832x480 @ 30 fps, 20 steps, sampling 4 m 46 s, 6.5 min end to end; a control-vs-output contact sheet shows the output following the control edges. The older Cosmos-Transfer2.5-2B seg result (2026-10-07, row above) is unchanged: `envs/cosmos-transfer2.5` still imports clean. |
| Predict2.5-2B (older generation, Diffusers) | `outputs/cosmos-predict25-i2w-20261024-015307/predict25_garden_i2w.mp4`: image2world from a 16:9 crop of the garden photo with a robotic-mower prompt, 93 frames 832x480, 28 steps, **718 s** (24 s/step), load 24 s, GPU peak 25.7 GiB; a black and orange mower drives in from the right. |
| **Blockers (licence clicks by the owner of HF user `giggahost`)** | (1) `nvidia/Cosmos-1.0-Guardrail` (gated=auto, 403) is the default of `cosmos_guardrail`, Diffusers and the framework's `--guardrails`: accept at <https://huggingface.co/nvidia/Cosmos-1.0-Guardrail>. Workaround in use: `CosmosSafetyChecker(checkpoint_id="nvidia/Cosmos-Guardrail1")` in the Diffusers scripts (safety checker stays on); the framework runs use `--no-guardrails`. (2) `nvidia/Cosmos-Reason2-2B` and `-8B` (gated=auto, 403): accept at <https://huggingface.co/nvidia/Cosmos-Reason2-2B> and <https://huggingface.co/nvidia/Cosmos-Reason2-8B> (the same blocker as GR00T N1.7 above; the Cosmos 3 Reasoner needs neither). |
| Thor pitfalls | (a) transformers/diffusers `caching_allocator_warmup` makes one model-sized `cudaMalloc`; with a ~45 GB page cache it held the NVIDIA RM lock for ~4 min (`nvidia-smi` and the GR00T jobs sat in D state). `cosmos3/thor_patches.py` skips it; `sudo sh -c 'sync; echo 1 > /proc/sys/vm/drop_caches'` clears a live stall. (b) nltk refuses group-writable data dirs (umask 0002): `chmod -R go-w ~/.cache/huggingface/cosmos_guardrail`. (c) The login shell's `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` turns gated repos into 403s; `env.sh` unsets it. (d) huggingface_hub 2.x shared blob store uses relative symlinks that break for a symlinked model dir: `HF_HUB_DISABLE_SHARED_BLOBS=1`. (e) Video input needs `torchcodec`. (f) `Cosmos2_5_PredictBasePipeline._execution_device` raises when a `CosmosSafetyChecker` is attached (guardrail sub-models have no `.device`): patched in `run_predict25.py`. |

## Hailo compile with DALI (workshop box, 2026-10-24)

DFC 3.34 only uses DALI for adaround when `nvidia.dali.plugin.tf` imports
(`hailo_model_optimization/algorithms/dali_utils/__init__.py` falls back to a TF dataset otherwise, logging
"DALI is not installed"). Measured on the P100 (adaround block 2): **15 -> 21 batches/s** with DALI, GPU use 22 -> 50 %.
The GPU is not the bottleneck without it: the V100 managed only 34 min/block vs the P100's 33.5.

Env: `/home/kp/repossata1/env-dfc-dali` (ext4 copy of `$LB/env-dfc`; `$LB/env-dfc` is left without DALI). Recipe:

| Step | Why |
|---|---|
| `cp -a $LB/env-dfc $D`, then rewrite `#!$LB/env-dfc/` shebangs in `$D/bin/*` to `#!$D/` | otherwise `hailomz` and `pip` silently run the original env |
| `$D/bin/python -m pip install --force-reinstall --no-deps "setuptools<81"` | the copied setuptools lacked `pkg_resources` |
| `$D/bin/python -m pip install nvidia-dali-cuda120==2.3.0` | DALI core |
| `PATH=~/bin/cxx:$PATH` (symlinks to `x86_64-linux-gnu-g++-13`/`gcc-13`), then `pip install --no-build-isolation --extra-index-url https://pypi.nvidia.com nvidia-dali-tf-plugin-cuda120==2.3.0` | the plugin builds against the env's TF 2.18; `/usr/bin/g++` is missing on this box |

Check: `$D/bin/python -c "from hailo_model_optimization.algorithms.dali_utils import dali_train_dataset as d; print(d.__module__)"`
must print `...dali_dataset`, not `...mock_dali_dataset`. Run (on the CPU, as on 2026-12-22; the GPU these
measurements were made on is no longer available, see the workshop's row above):
`HAILO_WORK=/dev/shm/hailo_work DFC_ENV=$D scripts/hailo_compile.sh --tag T`, with a memory limit (the files count).

**Working folder on the workshop: `/dev/shm` (2026-12-23).** From level 1 up the optimizer caches layer outputs in
the working folder, and its log says how much: "will use up to 73.82 GB of storage space" for yolo26m and 1,024
photos. The workshop has about 220 GB of memory free. Set a memory limit; the files count towards it. The disks:

- **The default, under `/home/kp/nvme2`: no.** It is an ordinary folder on `/dev/sdb`, the disk the server's
  other services run on, not an NVMe disk. A compile kept it 99 % busy at 90 ms a write (0 % two minutes after the compile was paused)
  and made no visible progress for 25 minutes. Idle I/O priority did not help.
- **`/home/kp/reporaid`: no.** It stalls under long writes: the first conversion made no progress there.
- **`/home/kp/repossata1`: if memory is short.** An SSD of its own with 253 GB free. The nightly restic backup takes
  it in, unless the folder holds a `CACHEDIR.TAG`.

### First HEF of the 61-class detector (2026-12-22)

A trial of the whole path with `yolo26m` at epoch 6 of 150; not a model to deploy. Compiled on the CPU
(`--gpu "" --opt-level 1`) in 4 h 35 min: `HAILO8L`, 44.6 MB, 7 contexts. On the Pi: 17.5 FPS
(`hailortcli benchmark`, hw_only) and 57 ms a frame through `HailoDriver`, against 23 ms for the live
`yolo26s`.

1,164 held-out photos with 3,228 boxes. `HEF +1.07` is the same file with `"logit_offset": 1.07` in its sidecar.

| | float ONNX | HEF | HEF +1.07 |
|---|---|---|---|
| mean AP50, the 19 classes with at least 20 boxes | 0.422 | 0.391 | 0.391 |
| recall / precision at 0.25 (the detector) | 0.515 / 0.716 | 0.358 / 0.819 | 0.530 / 0.634 |
| recall / precision at 0.4 (Thor uplink) | 0.417 / 0.815 | 0.251 / 0.910 | 0.425 / 0.768 |
| recall / precision at 0.5 (planner) | 0.349 / 0.863 | 0.189 / 0.940 | 0.352 / 0.825 |
| child, recall at 0.25 / 0.5 | 0.656 / 0.336 | 0.340 / 0.061 | 0.730 / 0.330 |
| person, recall at 0.25 / 0.5 | 0.666 / 0.480 | 0.503 / 0.278 | 0.685 / 0.496 |
| classes that lose more than 0.10 recall (`--baseline`) | | 8 of 19 | house (8 to 4 of 21 found), bicycle (10 to 6 of 34) |

**A HEF is less confident than the model it came from.** It ranks the boxes nearly as well (93 % of the
AP50) but scores them lower, and three fixed thresholds then drop real objects: the sidecar's 0.25,
`detections.min_conf` 0.4 and the strategist's `min_obstacle_conf` 0.5 (since 2026-12-23 used only with an
older Pi). One constant added to the class
logits (`logit_offset`, `backend/src/drivers/ai/yolo26.py`) puts that right. Fitted without labels on 400
other photos it came to 0.77 to 0.88; a scale, or one constant per head level, left the AP50 as it was and moved recall by at most 0.02. For
every HEF:

1. Workshop: `scripts/eval_detector.py --backend onnx ... --out float.json`.
2. Pi, chip released: the same photos with `--backend hef --baseline float.json`. It prints the
   `logit_offset` to set, and `"schema": "lawnberry-detector/2"` to go with it.
3. Set both in the sidecar and repeat step 2. That run decides.
4. For the yard detector, ask for the second look (`docs/ai-architecture.md`, "A second look at the middle"), then find
   the class limits and do the approach tests (`docs/runbooks/detector-approach-tests.md`) with it.

Deploy the code with the model, then restart `lawnberry-camera`: the scoring run is a process of its own and
says nothing about the decoder the running service holds. A `yolo26.py` from before 2026-12-22, like the one
now on the Pi, does not know the key and would drop it without a word. It reads schema `/1` only, so it
refuses the sidecar instead: `reload` exits 1, and `scripts/install_pi_hef.sh` rolls back and says why. The
new decoder refuses an offset under `/1`. `--gate` also needs the model's own class list: the model has 61 names (`limbs` is
id 60), `workshop/classes.py` 60 here and 24 on the Pi, and the gate refuses until they match
(`~/lawnberry-data/workshop/classes.py`; `yard_perception/classes.py` is a copy). These photos cannot pass
the gate either way: they show 4 wires and it needs 150. The int8 TFLite exports for the Alta and the Thor
may be shifted too; that has not been measured.

What stays lost is precision. The zoo's own recipe (level 4 with adaround, which needs a GPU) costs this
network 52.3 to 50.6 mAP on COCO, 97 % kept. Hailo supports Pascal, Turing and Ampere cards for it, not
Blackwell (`docs/GETTING_STARTED.rst` of the model zoo, read 2026-12-22). Scripts and reports:
`~/lawnberry-data/research/hef_trial/`.

### The final model converts by itself (2026-12-23)

`thor-final-hef.service` (user unit on the Thor, enabled, waiting now) starts when `real_v2` has finished training and
runs `~/lawnberry-data/experiments/run_final_hef.sh`:

| Step | Where | Time |
|---|---|---|
| freeze a copy of `best.pt` and `best.onnx`; 61 classes and six head outputs checked | Thor | seconds |
| convert at level 1 on the processor, at the lowest priority | workshop: 24 of 96 threads, all files in memory | about 4 h 35 min (as on 2026-12-22) |
| | laptop, while the workshop is silent: 10 of 20 threads, files on disk | not measured yet |
| every detection of the original and of the converted model on the 1,164 test photos | the same machine | workshop about 1 h |
| accuracy kept, `logit_offset`, recalls at equal false alarms: `final_hef/<tag>/score.txt` | Thor | a minute |
| the same photos on the real chip, without and with the offset: `chip.txt`; the live detector is off meanwhile | Pi 5 | about 5 min |

**Which machine.** The workshop whenever it answers (R33). After three polls without an answer the chain also asks the
Lenovo laptop, and it goes on asking both until one can take the job. Once a conversion has begun,
`final_hef/<tag>/place` names its machine and the chain stays with it, also after a restart and also when the workshop
comes back. Delete that file to have it choose again. The log says `SERVER SILENT` once, not at every poll.

On the workshop `server_guard.sh` ends the conversion, and nothing else, when less than 40 GB of memory is left or
one of the server's own services is not running (it asks for the daemon's unit, not for a wrapper that always says active).
The conversion is bound to the guard (`BindsTo=`) and does not run without it. However the conversion ends, its
working files leave the memory with it (`ExecStopPost=`); they count toward its limit of 130 GB. Tried on the workshop:
guard killed, conversion and 8 GB of files gone 1.7 s later.

On the laptop the owner's own programs come first:

- It takes the job after ten minutes with 16 GB of memory and 34 GB of swap free, on mains power, and only if a small
  job that takes more than its limit dies of it there (the chain tries that before every start).
- The job has idle priority for the processor, at most 12 GB of memory and 24 GB of swap, no graphics card, and is the
  first to go when memory runs out (`OOMScoreAdjust=1000`). WSL ignores disk priorities: its disk has no scheduler.
- `laptop_guard.sh` looks every 5 seconds. With less than 4 GB left, or on the battery, it stops the job where it stands
  (`SIGSTOP`) and pushes as much of it to swap as is missing. The job goes on after two minutes with enough room. The log
  says `PAUSED` and `GOES ON`, and `GUARD` for every six hours in one pause. It ends the job when less than 10 GB of swap
  are left. Not `systemctl freeze`: systemd 259 refuses to stop a frozen unit, and the job would outlive its guard.
- The swap file is on `C:`, the laptop's system SSD. The guard's log counts what the job writes to it.
- An end by this guard or a restart of the laptop is not one of the three tries.
- Everything is under `~/lawnberry-hailo/final_{work,keep}` there and goes when the result is here.
- `hailo_compile.sh` recognises the environment there by the file `env-dfc/.lawnberry-dfc-<sha256 of the wheel>`. After
  a new `build_env_laptop.sh` that file has to be made again (`touch`), or the script stops and asks for the wheel.

After a reboot of any machine the chain goes on where it was; after three failed conversions it
stops, and `thor-chain-tripwire` reports it. Tests with a make-believe server and laptop:
`experiments/tests/test_final_hef.sh`.
**Rehearsal on the laptop:** `lb-hef-rehearsal.service` (user unit on the Thor) sends the epoch 6 trial model through the
same chain, without the server and without the Pi. `experiments/final_hef/rehearse.sh status` says how far it is; the
result is `experiments/final_hef/rehearsal/against_workshop.txt`.
**The run on the Pi's chip** is approved for this one model (R35). `experiments/final_hef/score_on_chip.sh FOLDER --go`
brings the live detector back also when the connection to the Pi is lost. It waits while the Pi is away or a mission
runs; any other fault ends the chain with an alarm, and once the detector was touched the run is not repeated. Without
`--go` it only checks that everything fits. Tests
on the real Pi with a stand-in detector: `experiments/tests/test_score_on_chip.sh`. No yard detector goes live before
the approach tests (R34, on hold).

The emulation needs no graphics card: on the workshop's processor it takes about 190 s to prepare and 2 s a photo, and
gave the same boxes as on the 3080 Ti for 23 of 24 photos (largest difference in confidence 0.03).

### The final model on the chip (2026-12-28)

`real_v2` ended its 150 rounds on 2026-12-27. `thor-final-hef` took round 115, the better of the two rounds kept, by the
head the chip gets (the 944 dev photos: mean AP of the classes with 20 boxes 0.395 against 0.376 for round 150), and
went through the table above by itself, at the first try:

- Converted on the workshop's processor at level 1 in 4 h 23 min, of which 2 h 42 min bias correction: `HAILO8L`,
  44.3 MB, 6 contexts, DFC 3.34.0, 1,024 calibration photos. Scoring the original and the emulation there took 45 min more.
- On the Pi the live detector was off for 3 minutes (06:46:07 to 06:49:07 UTC) and came back with the zoo model.
  57 ms a picture through `HailoDriver`, as the trial model.

The 1,164 held-out photos with 3,228 boxes of the trial above. Found: a box of the right class at 0.25, IoU 0.5.

| | float ONNX | HEF | HEF +0.26 |
|---|---|---|---|
| recall / precision at 0.25, all 61 classes | 0.643 / 0.753 | 0.632 / 0.753 | 0.657 / 0.715 |
| person, pet, wildlife and child together: recall (wrong boxes) | 0.751 (535) | 0.737 (515) | 0.763 (644) |
| person, recall | 0.755 | 0.696 | 0.728 |
| child, recall | 0.787 | 0.842 | 0.869 |
| pet, recall | 0.795 | 0.778 | 0.790 |
| wildlife, recall | 0.661 | 0.661 | 0.683 |
| classes that lose more than 0.10 recall (`--baseline`) | | planter (8 to 6 of 20 found) | none |

- **A trained model converts far better than the trial of round 6.** Without any correction the chip finds 98 of 100 of
  what the float model finds, at the same precision; the trial found 70 of 100 and needed `logit_offset` 1.07. This model
  needs 0.26, and with it passes `--baseline`. The offset lowers every threshold a little: 845 wrong boxes against 683.
- **The emulation predicted the chip again:** recall 0.635 and an offset of 0.27 emulated, 0.632 and 0.26 on the chip.
  Mean AP50 of the 19 classes with at least 20 boxes: float 0.486, emulated 0.473 (97 % kept). On the chip itself only
  the threshold 0.25 was measured.
- On the chip `person` loses recall and `child` gains it, with more wrong `child` boxes (87, 129, 164). Both are hard-stop
  classes. Whether the chip calls some adults children has not been looked at.
- **Nothing is installed.** The Pi runs the zoo model. Of "For every HEF", steps 1 to 3 are done: the run that decides is
  the `HEF +0.26` column, made with schema `/2` and the offset, and it passed `--baseline`. The sidecar beside the HEF is
  still schema `/1`; the corrected one is `corrected.json` in the folder below, and it is the one to install. Step 4 is
  open: the second look, the class limits, and the approach tests (R34, on hold).

Files: `~/lawnberry-data/experiments/final_hef/real_v2_8c9b4e7e80b0_150ep_final/` (`score.txt`, `chip.txt`, the three
reports) and `~/lawnberry-data/research/detector_v3/README.md`, section 9.

### Converting on a graphics card: no proven gain (2026-12-23)

**Convert on the processor at level 1 and correct the confidence, as above.** Level 2 adds four rounds of
training that teach the rounded weights to agree with the original ones, and needs a graphics card. The epoch 6
trial model, 1,164 photos, both conversions in the compiler's emulation:

| | float | level 1, processor | level 2, 3080 Ti |
|---|---|---|---|
| signal to noise of the six outputs | | 12 to 19 dB | 23 to 30 dB |
| `logit_offset` that fits | | 1.1 | 0.5 |
| mean AP50, the 19 classes with at least 20 boxes | 0.422 | 0.393 | 0.402 |
| recall at the float model's false alarms at 0.25: | | | |
| the four hard-stop classes, one threshold (514 false) | 0.617 | 0.571 | 0.557 |
| child, a threshold of its own (81 false) | 0.656 | 0.561 | 0.646 |
| pet, a threshold of its own (61 false) | 0.713 | 0.670 | 0.716 |
| person, a threshold of its own (317 false) | 0.666 | 0.630 | 0.634 |
| wildlife, a threshold of its own (55 false) | 0.380 | 0.335 | 0.346 |

- **Overall no proven gain:** level 2 minus level 1 is +0.009 mean AP50, 95 % interval -0.003 to +0.021.
- **Children and pets, each class with a threshold of its own: level 2 finds more**, +0.086 children (+0.010 to
  +0.130) and +0.046 pets (+0.010 to +0.081). At the float model's false alarms at 0.4 and 0.5 the pets' lead
  stays (0.04 and 0.05); the children's is 0.02 and may be chance. Level 1 on the real chip found 0.600 of the
  children, not 0.561, so the emulation itself is uncertain by about half of that lead.
- **With one threshold for all classes, as on the mower, level 1 finds as many or more** of the hard-stop classes
  together (at 0.4: 0.468 against 0.443, difference -0.051 to -0.009). What level 2 still loses in confidence
  differs from class to class, and one `logit_offset` cannot put that right. Level 2 could only pay off with an
  offset per class: the first thing to try if the final model misses too many children.

**Compare recalls only at equal false alarms.** At 0.25 with its offset, level 1 finds 385 children with 169 false
ones, level 2 finds 279 with 63: two trade-offs, which say nothing about which conversion is better.
`~/lawnberry-data/research/hef_trial/equal_alarms.py` makes the comparison.

**The emulation predicts the chip.** Level 1 scored 0.393 emulated and 0.391 on the Pi's chip (difference
-0.003, -0.010 to +0.005). `scripts/eval_detector.py --backend har` can judge a conversion before anything
touches the Pi. It gives the compiler all photos in one call: every call prepares the network for minutes.

**The workshop's 3080 Ti, should a card be needed after all.** On 2026-12-22, at the owner's 1650 MHz with a
200 MHz core offset, it dropped off the PCIe bus at 23:02:27, seconds into the first training step
(`NMI: IOCK error`, Xid 79, then Xid 154, "OS Reboot"). `gpu-rail-guard` reacted within 80 ms and found no card
any more. Mail kept running. At 23:12:13 another session unloaded the driver to reset the card, and the server
stopped five seconds later; it was up again at 23:21:43. The cause is not known. On 2026-12-23, at 700 MHz,
memory at 5001 MHz and no offsets, the same conversion took 55 minutes without an error, and so did the four
emulation runs (lowest 12 V input 10.99 V, 51 C). That was the only setting tried that passed a load test in steps
with every input above 10.6 V; 1000 and 1150 MHz did not. Records and scripts are on the Thor, in
`~/lawnberry-data/research/hef_trial/gpu_test_20261222/` and `.../server_card/`. The scripts run on the workshop,
from `/home/kp/repossata1/lawnberry_card2/`:

| Script | What it does |
|---|---|
| `set_card.sh gentle` / `owner` (root) | the clock that passed, with an automatic way back / the owner's setting |
| `ramp.py` | the load test in steps |
| `start_on_card.sh COMMAND` | runs a compiler command detached, with memory and time limits, all files in `/dev/shm` |
| `watch_card.py` | ends the job on a card or disk error, a low input or a higher clock |

**The Lenovo laptop's RTX 5080 (WSL) computes correctly after one repair.** The compiler pins TensorFlow
2.18.0, whose prebuilt kernels for `mul`, `add`, `cast`, comparisons and others (1,149 of 1,543 packages) are
marked `.target sm_90a`. The driver never compiles that mark for a newer card, and TensorFlow reports it as
`CUDA_ERROR_INVALID_HANDLE`. Without the letter `a` all of them load. Everything is in
`~/lawnberry-data/research/hailo_trial/` and, on the laptop, in `~/lawnberry-hailo/`:

| Step | Script |
|---|---|
| Environment: Hailo's own files checked against their installer's checksums, CUDA 12.8 libraries, the rest from PyPI | `build_env_laptop.sh` |
| Repair of a private copy of the library, every kernel loaded once | `patch_tf_kernels.py --write` |
| Proof: 22 operations and a small training loop against the processor, then 406 repeats, none off by more than 1e-7 | `probe.py`, `gate.py` (on the laptop) |
| The conversion, detached and with a memory limit | `lbrun.sh`, `convert_laptop.sh` |

`/usr/bin/ptxas` there is CUDA 12.4 and too old: `card.env` puts the environment's own first.

The level 2 conversion there took 36 minutes, 26 of them training (33 on the 3080 Ti at its gentle clock). The
signal-to-noise ratios of the six outputs are those of the 3080 Ti within 0.6 dB. A job there goes on when the laptop
leaves the network, as on 2026-12-22: look for its result before calling it lost.

## Correction 2026-12-10: Isaac Sim 6.2 renders RTX on the Thor

The rows above record Isaac Sim 6.0 producing black frames on the Thor and attribute it to the
JetPack driver not exposing `VK_KHR_ray_query`. That finding was real for 6.0, but it does **not**
generalise to 6.2, and the inference drawn from the extension list was wrong:

- **Isaac Sim 6.2.0.0 (pip, aarch64) renders correctly on this Thor.** One frame at 1280x720,
  `--labels idpass`, produced `objects=4 labelled=4` with 4 boxes (trash 3, stump 1) and a beauty
  image of mean 209.8, std 33.1, 10,852 distinct colours - not a black frame.
- The driver still reports **no** `VK_KHR_ray_query` (`vulkaninfo` on 595.113, R39.2.2, lists
  `ray_tracing_pipeline` and `ray_tracing_maintenance1` only). So **6.2 no longer needs that
  extension here**; whatever path it takes, the extension list is not a valid predictor of whether
  RTX works on this platform.
- Requirements found by measurement: `LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1` (6.2 refuses
  to start without it) and `OMNI_KIT_ACCEPT_EULA=YES`.
- **Speed is the real limit**: that single frame took **137 s** (beauty pass 132 s), so the Thor is
  usable for validation renders, not for bulk SDG. The 3080 Ti remains the throughput renderer.

### The yard detector installed, its tuned conversion, and the new Alta model (2026-12-31 to 2027-01-01)

The training `real_v3_full` (61 classes, corpus `real_v3n_86f3ee6a3b3d`, YOLO26m) ran 40 of its 60 rounds on the
Thor and stopped by its rule: rounds 26, 31 and 36 were not better than round 21 (Y1 0.4234, small people and
pets Y4s 84.12), and neither were `last.pt` (round 40) or `best.pt` (round 39). **Round 21 is the run's choice**
and the release candidate rc2 (`real_v3_full_r21_final`), converted at level 1 on the V100 server's processors and
scored on the Pi's chip on 31 December: 51.0 ms a picture with the one look it ships, 14.4 analyses a second in
service, 80.5 of 100 people found against the stock model's 76.6, 94.7 children against 93.9, 79.0 pets against
81.4 (p = 0.110, not behind), a false stop on 1 of 690 empty lawn frames against 2. **Installed on the Pi 5 on
1 January 2027 at 00:17 CST** as the advisory stereo detector, on the owner's word of 29 December. Its gate pass
(P4) gave no verdict: `wire` holds 4 of the 150 boxes a hard-stop class needs; person, pet and child are below
gate at confidence 0.05 (0.906, 0.841, 0.873 against 0.98). Model card: `docs/models/yard-detector.md`.

**A tuned conversion** of the same round (level 2: 4 passes of quantisation-aware fine-tuning on the V100's
card, with the comparison layers set by name after the compiler's default picked a split layer) keeps more of
the original model: emulated mean AP50 0.5241 against rc2's 0.5092 and the original 0.5474; at the float model's
false alarms, hard-stop classes: 0.758 against rc2's 0.718 and 0.772. The first pass failed at fine-tuning epoch 1
(`ne_activation_conv98`, a layer the quantised copy splits); `loss_layer_names` fixed it. Two chip passes on
2 January decide it: it replaces rc2 only if it passes on the chip and beats it by the rule written on
31 December (`experiments/release/RULE.md`, 22:07), which the owner approved on 1 January.

**The Alta's small candidate** (`lb_alta_md_v1`): trained on the V100 (60 epochs, then 5 with 8-bit rounding: on
its own validation mAP50-95 0.588, 0.586). Exported uint8 416 px; the `--correct 0` file passes the export check
(98 of 100 photos agree at 0.40, 99 of 100 at 0.25; bar 95). NPU check: 93 of 99 operations on the NPU, the 6
DEQUANTIZE at the outputs on the processor. Small people and pets: 13.1 of 100 at 8 false alarms against the
stock SSDLite's 10.3; at 0.25 (the floor the owner approved for its test) 32.6 of 100 with a false stop on 17 of
690 lawn photos against the stock's 47.8 with 352; at 0.40, 19.1 with 10 against 31.5 with 79. Board test after
2 January 13:07 CST. Model card: `docs/models/alta-candidate.md`.

**The ground-type model on the chip** (`ground_v1`, `docs/models/ground-type.md`): compiled level 2 and scored
on 1 January: no-go ground called drivable 5.77 % against the ONNX's 6.11 %, mean IoU 0.734 against 0.735; 22.0 ms
a picture alone, 12.6 / 12.6 a second beside the detector in service. Not in service: the camera service holds
one model.

**Wire and hoses, measured on the processors** (1 January): a wire test set adds 150 drawn and 77 real (public)
cord boxes to E's 4; the original model finds 73 of 150 drawn but 1 of 77 real. On the 23 real held-out hoses
the kept rounds find 0 by name, except round 36, `last.pt` and `best.pt`, which find 1 of 23; the trial training
`real_v4b_paste_v1` (V100) was dropped by its rule at round 6 (small people and pets 78.97 against 81.03) and no
loose-thing gain was measured (p = 0.248).
