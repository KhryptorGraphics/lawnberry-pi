# The GPU machine of a property

A property has one GPU machine: an NVIDIA Thor, or the V100 server. Everything in this project that needs a
graphics card installs and runs on both (owner ruling R38, 2026-12-26). The package `gpu_host/` holds what
differs between the two, and `tests/unit/test_gpu_host.py` fails when a program that uses a card is missing
from its list (`gpu_host/parts.py`).

| | Thor | V100 server |
|---|---|---|
| Processor | aarch64, 14 cores | x86-64, 96 threads, AVX but no AVX2 |
| Card | compute capability 11.0 (`sm_110`); shares the system's 128 GB | Tesla V100, 7.0 (`sm_70`), 32 GB; no bf16, no ray tracing cores |
| Driver | JetPack's | branch 580, the last one for this card (fixes until June 2028) |
| PyTorch | 2.14.1 for CUDA 13.0 | 2.14.1 for CUDA 12.6: the last release with code for this card |
| ONNX Runtime | 1.32.0 (CUDA 13) | 1.26.0, the last one on PyPI for CUDA 12 |
| Environments | `~/thor-nvidia/envs` | `~/nvme2/lawnberrypiserver/envs` |
| Data | `~/lawnberry-data` | `~/nvme2/lawnberrypiserver/data` |
| Shares its card with | the trainings | the owner's language models |

`LB=DIR` puts both folders under `DIR` (`DIR/envs`, `DIR/data`). A machine is recognised by its processor and
its card's compute capability, never by a card's index or name; any other pair is refused. Folders and work for
the processors need the processor only.

## The command

From the repository root. A new machine needs its card's driver first (JetPack's, or `nvidia-driver-580`), and `uv`
([how to install it](https://docs.astral.sh/uv/getting-started/installation/)) for every environment here. The V100
server also needs Docker with NVIDIA's container toolkit for Isaac Sim, and for the Hailo conversion conda
(`~/anaconda3`, or `CONDA=PROGRAM`) and Hailo's compiler 3.34.0 from their developer zone in `~/Downloads`.

```bash
python3 -m gpu_host                          # what this machine is, who uses the card, what runs here
python3 -m gpu_host install training         # a set of programs in a folder of its own, then its proof
python3 -m gpu_host run PART --wait 60 -- …  # a command, once the card has room for that part
```

`install` runs as an ordinary user. `install training` takes the locked list of the machine
(`gpu_host/requirements/`) and ends with a proof: every package is used once, a convolution on the card is
compared with the processor's, and a small network must learn. `install isaac` fetches Isaac Sim 6.2.0 from NVIDIA,
without a lock and without a proof: render one picture. Both refuse while a program runs from that folder; after an
interruption, run it again. `run` waits up to `--wait` minutes for the card, and says who has it. Start big jobs one
after the other: one that has just begun does not hold its memory yet, and the next would count it as free. A part that
runs on the processors does not see the card, and also starts while the card is away.

## The parts

| Part | Installed by | Thor | V100 server |
|---|---|---|---|
| `live-detector` (runs while mowing) | `scripts/install_thor_stereo.sh` | card, 28 ms a picture | card when it has room, 97 ms a picture beside a busy language model; else the processors, 190 ms |
| `detector-training` | `gpu_host install training` | 28.5 GiB, 55 min an epoch (yolo26m, 640 px, batch 32, 155,000 photos) | card; the computing alone does 86 pictures/s and takes 17 GiB, so at least 30 min for the same epoch. The trainer itself is not proven there yet |
| `ground-training` | `gpu_host install training` | yes | yes |
| `cutline-training` | `gpu_host install training` | processor or `--device cuda` | the same |
| `recording-labels` | `gpu_host install training` | card, about 3 s a picture | installed; speed not measured |
| `labelling` | `gpu_host install training` | card, 11 s a photo | card, 7 photos in 34 s with loading the model |
| `scoring` | `gpu_host install training` | processors | processors |
| `synthetic-pictures` | `gpu_host install isaac` | native Isaac Sim 6.2, 137 s a picture | container 6.2; not rendered yet |
| `realistic-pictures` | `workshop/cosmos_augment.py` names what it needs | Cosmos-Transfer2.5, 70 GB | cannot run: 65 GB and bf16 |
| `hailo-conversion` | `scripts/hailo_compile.sh` | cannot run: the compiler is x86-64 only | processors, 4 h 35 min |
| `hailo-tuning` (level 2) | the same; `gpu_host run hailo-tuning -- scripts/hailo_compile.sh --gpu 0 --opt-level 2 …` | cannot run | card; no proven gain, not measured there |

A finished model is a file: a detector trained on either machine is converted on the V100 server and goes to
both mowers. `workshop.export_detector` makes what each board runs from it, on the processors of either machine:
`onnx` for the GPU machine and for the Hailo conversion, `tflite` for the Alta.

```bash
PY="$(python3 -m gpu_host env training)/bin/python" DATA="$(python3 -m gpu_host data)"
python3 -m gpu_host run detector-training --wait 60 -- "$PY" -m workshop.train_detector \
    --real PHOTOS --real "$DATA/datasets/recordings_1" --link --model LAST/weights/best.pt --tag yard2
python3 -m gpu_host run ground-training --wait 60 -- "$PY" -m workshop.train_ground --tag ground_v1
python3 -m gpu_host run cutline-training -- "$PY" -m workshop.train_cutline train --device cuda …
scripts/pull_yard_frames.sh                  # the mower's recordings, from this property's Pi
python3 -m gpu_host run recording-labels --wait 60 -- "$PY" -m workshop.label_recordings \
    --recordings "$DATA/yard_frames" --out "$DATA/datasets/recordings_1"
python3 -m gpu_host run labelling -- "$PY" -m workshop.autolabel --frames DIR --out DIR
python3 -m gpu_host run synthetic-pictures -- scripts/isaacsim-headless.sh workshop/isaac_sdg.py \
    --assets workshop/sdg_assets.json --out /data/sdg/v1
```

- **Live detector.** It must answer all the time, so it never waits for the card: `docs/stereo-thor-perception.md`.
- **Trainings** go on after an interruption (`train_detector --resume`; `train_ground` by giving the same command
  again). Datasets are copied between the machines by hand (`rsync`); the ground dataset may lie in any folder.
  The detector's next training step by step: `docs/ai-training-pipeline.md`, "The next training".
- **Labels for the mower's own recordings** (`recording-labels`) need nobody (owner, 2026-12-13): a box is only taken
  where the thing is known to be, or from a model measured to be right about its class; every other picture is left out.
  The detector is trained on the photos and these together: one mower's recordings are too few to train on alone.
  What to record: `docs/runbooks/detector-approach-tests.md`, "Pictures to learn from".
- **Labelling** proposes boxes for any other photos. Nothing there is known about the place, so they are a proposal: of
  54 people in 36 photos with human labels it found 45 (COCO photos, from which the model learned: expect fewer on
  others), and `workshop.review` exports a data set only after somebody has looked at every box. The yard detector's
  photos were not labelled with it.
- On the Thor both can take minutes for the first picture while a training runs.
- **Synthetic and realistic pictures.** The yard detector is trained on real photos only (owner, 2026-12-13). The
  tools stay for simulation and tests.
- **Not here:** the training of a driving policy for the AI mode. That is a project of its own on the Thor, outside
  this repository, and has trained nothing yet (`docs/ai-training-pipeline.md`).

## The V100 server's card is shared

The owner's language models have the first word on that card. A switcher there loads and unloads them and hands
out leases on `/run/strata-model-router/gpu.sock`. `gpu_host run` takes a lease and then becomes its command, which
keeps it: an idle model is unloaded, a model in use is waited for, and the card is given back when the command ends,
however it ends. While the lease is held, a language model's request waits up to five minutes and is then refused.
Two exceptions:

- **Ollama is not held back.** To the switcher a lease is a request of Ollama's. Its models stay on the card until they
  have been idle for five minutes, and a request to Ollama in the meantime loads its model into the memory that is
  left. If a training runs out of memory because of that, continue it.
- Isaac Sim's container belongs to Docker. If its `docker run` is killed with `kill -9`, the container goes on without
  the lease until `docker stop`.

When the switcher does not answer, nothing starts. A V100 server without one says so with `LB_GPU_LEASE=""`, and
`LB_GPU_LEASE=PATH` names another socket; the Thor has none, there `run` only looks for the memory.

**A training holds the card for hours or days: ask the owner before starting one there.**

## What this V100 no longer gets

Newer versions of these install without an error and fail at the first use on the card:

| Software | Last version for it |
|---|---|
| PyTorch | 2.14.x for CUDA 12.6 |
| cuDNN | 9.11 |
| ONNX Runtime (PyPI) | 1.26.0 |
| TensorRT | 10.4 |
| CUDA toolkit | 12.9 |

`polars` needs its `rtcompat` build there, because the processor has no AVX2; the lists use it on both machines.

## Changing a package list

`gpu_host/requirements/training.in` and `stereo.in` name what is wanted, and in their first lines the commands that
lock them again for both machines. Change both locks together: a test compares them, because a model must not
depend on where it was trained. Then run `install` on both machines.
