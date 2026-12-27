"""Cosmos Transfer 2.5-2B: give Isaac frames a photograph's appearance and keep their labels.

Isaac renders a clean, lit scene; a mower camera sees glare, grain and a lawn that is not a
shader. Transfer 2.5 with edge control repaints one labelled frame at a time and should keep
every contour where it was, so the label file can be copied byte for byte. "Should" is not
"does": ``check_picture`` compares each result with its source, and only a picture whose
contours stayed lands in ``images/``; the others go to ``rejected/`` with the reason.

    D=$(python3 -m gpu_host data)
    python3 -m gpu_host run realistic-pictures -- "$(python3 -m gpu_host env training)/bin/python" \
        -m workshop.cosmos_augment --sdg "$D/sdg/v3" --out "$D/sdg/v3_cosmos"

``--dry-run`` says what that would do and how long it would take, ``--limit N`` renders N
pictures. The model is NVIDIA's own ``examples/inference.py``, run as a separate process in its
own environment and loaded once for all frames (``--env``, ``--checkout``, ``--models``; by
default the software restored on the Thor). Cost on the Thor, scaled from the recorded 93-frame
run of 2026-10-07 (58 s a step for 24 latent frames; one picture is one): about 100 s a picture
after 2 minutes of loading, and up to 64 GB of the shared memory.

The run can be stopped at any time; the next one goes on with what is left, from
``<out>/<set>/manifest.json``. When it cannot run (environment, checkpoint or guardrail
missing, a training running, GPU hidden, too little memory) it prints ``blocked: <why>``,
writes nothing and exits 0: the training set is then smaller, not broken. A crash of the
model exits 1; the pictures finished before it stay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

MODEL_ID = "nvidia/Cosmos-Transfer2.5-2B"
#: The edge checkpoint's revision, as the restored checkout (2ff49d0) pins it.
REVISION = "b67b64abda3801a9aceddbff2bdb86126c06db74"
NVIDIA_SIM = Path("/home/kp/thor-nvidia/nvidia-sim")
#: What the edge model loads: (kind, repository, pinned revision or None, file or None).
CHECKPOINTS = (
    (
        "checkpoint",
        MODEL_ID,
        REVISION,
        "general/edge/61f5694b-0ad5-4ecd-8ad7-c8545627d125_ema_bf16.pt",
    ),
    (
        "checkpoint",
        "nvidia/Cosmos-Predict2.5-2B",
        "f176dc95b4a70f53ce01c4b302851595e7322b00",
        "tokenizer.pth",
    ),
    ("checkpoint", "nvidia/Cosmos-Reason1-7B", "3210bec0495fdc7a8d3dbb8d58da5711eab4b423", None),
    ("checkpoint", "google/siglip2-so400m-patch16-naflex", None, None),
    ("guardrail", "nvidia/Cosmos-Guardrail1", "d6d4bfa899a71454a700907664f3e88f503950cf", None),
    ("guardrail", "google/siglip-so400m-patch14-384", None, None),
    ("guardrail", "Qwen/Qwen3Guard-Gen-0.6B", None, None),
)
WEIGHTS = (".safetensors", ".pt", ".pth", ".bin", ".onnx")
#: Triton's own ptxas does not know the Thor's GPU; the system one does.
PTXAS = Path("/usr/local/cuda/bin/ptxas")
#: What Cosmos is asked for: the scene as a mower camera sees it in daylight.
DEFAULT_PROMPT = (
    "a photo from a robot mower's camera in a suburban yard, daylight, realistic lens, "
    "natural grass and soil texture"
)
IMG_EXTS = (".jpg", ".jpeg", ".png")
LOAD_SECONDS = 120
PICTURE_SECONDS = 100
POLL_SECONDS = 2.0

# The geometry check. Limits from copies of real SDG frames (48 frames: copies that only
# changed appearance were kept 666 of 673 times, copies with something moved, removed or
# replaced rejected 459 of 469 times; in boxes under 8 px a removal was seen 96 of 102
# times) and from the recorded Transfer output of 2026-10-07, where it keeps the objects
# that stayed and rejects the armchair that the model reshaped.
SIGMA = 1.0  # blur before taking gradients, px
REACH = 8  # offsets tried around every contour pixel, px
SLACK = 2.3  # how far a contour may sit from where it was, px
BOX_KEPT = 1.2  # a box's contour must stand out this much against the offsets around it
PICTURE_KEPT = 1.1  # and the whole picture's
FEWEST = 8  # contour pixels needed to judge a box

_DY, _DX = (g.ravel() for g in np.mgrid[-REACH : REACH + 1, -REACH : REACH + 1])
_DISTANCE = np.hypot(_DY, _DX)

Box = tuple[int, float, float, float, float]  # class, x0, y0, x1, y1 in pixels


# -------------------------------------------------------------------------------- the check
def _gradient(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradient of the colour channel that changes most, after a light blur."""
    soft = np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(SIGMA)), np.float32)
    gy, gx = np.gradient(soft, axis=(0, 1))
    strongest = np.hypot(gx, gy).argmax(axis=2)[..., None]
    return (
        np.take_along_axis(gx, strongest, 2)[..., 0],
        np.take_along_axis(gy, strongest, 2)[..., 0],
    )


def _contour(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Thin lines along the strongest edges, away from the frame's border."""
    magnitude = np.hypot(gx, gy)
    sector = np.round(np.arctan2(gy, gx) / (np.pi / 4)).astype(np.int8) % 4
    padded = np.pad(magnitude, 1)
    height, width = magnitude.shape
    thin = np.zeros(magnitude.shape, bool)
    for index, (dy, dx) in enumerate(((0, 1), (1, 1), (1, 0), (1, -1))):
        ahead = padded[1 + dy : height + 1 + dy, 1 + dx : width + 1 + dx]
        behind = padded[1 - dy : height + 1 - dy, 1 - dx : width + 1 - dx]
        thin |= (sector == index) & (magnitude >= ahead) & (magnitude >= behind)
    thin &= magnitude > max(4.0, float(np.quantile(magnitude, 0.88)))
    thin[:REACH] = thin[-REACH:] = False
    thin[:, :REACH] = thin[:, -REACH:] = False
    return thin


def _box_mean(values: np.ndarray, radius: int = 7) -> np.ndarray:
    size = 2 * radius + 1
    padded = np.pad(values.astype(np.float64), ((radius + 1, radius),) * 2, mode="edge")
    total = padded.cumsum(0).cumsum(1)
    window = total[size:, size:] - total[:-size, size:] - total[size:, :-size]
    return (window + total[:-size, :-size]) / size**2


def _around(box: Box, shape: tuple[int, ...]) -> tuple[slice, slice]:
    _, x0, y0, x1, y1 = box
    return (
        slice(max(0, int(y0) - 2), min(shape[0], int(np.ceil(y1)) + 2)),
        slice(max(0, int(x0) - 2), min(shape[1], int(np.ceil(x1)) + 2)),
    )


def uncheckable(source: np.ndarray, boxes: list[Box]) -> str | None:
    """Why ``check_picture`` could not judge any copy of this frame, or None."""
    contour = _contour(*_gradient(source))
    if contour.sum() < FEWEST:
        return "cannot be checked: the source has no contour"
    for index, box in enumerate(boxes):
        if contour[_around(box, contour.shape)].sum() < FEWEST:
            return f"cannot be checked: box {index} (class {box[0]}) has no contour in the source"
    return None


def check_picture(
    source: np.ndarray, result: np.ndarray, boxes: list[Box]
) -> tuple[str | None, dict]:
    """``(why the result is rejected or None, the numbers behind it)``.

    For every contour pixel of the source, the result's gradient across that edge is read at
    offsets of up to ``REACH`` px and averaged over a region. Added texture averages out, so a
    contour that stayed gives a peak at offset 0: the *shift* is where the peak is, and the
    *contrast* how far the best offset within ``SLACK`` stands out above the offsets 5 px and
    more away. The whole picture and every labelled box must keep both.

    It cannot see: an object replaced by another of a similar outline (most of the misses), a
    change of colour or texture that turns one thing into another, anything added where the
    source had no contour (a new object on empty lawn), or a move of up to 2 px.
    """
    if result.shape != source.shape:
        return f"size {result.shape[1]}x{result.shape[0]} differs from the source's", {}
    sx, sy = _gradient(source)
    contour = _contour(sx, sy)
    length = np.hypot(sx, sy) + 1e-9
    nx, ny = sx / length, sy / length
    rx, ry = _gradient(result)
    local = _box_mean(np.hypot(rx, ry)).ravel()
    rx, ry = rx.ravel(), ry.ravel()
    width = source.shape[1]
    steps = (_DY * width + _DX)[:, None]

    def measure(region: tuple[slice, slice] | None) -> tuple[float, float] | None:
        ys, xs = np.nonzero(contour[region] if region else contour)
        if region:
            ys, xs = ys + region[0].start, xs + region[1].start
        if len(ys) < FEWEST:
            return None
        if len(ys) > 3000:
            pick = np.random.default_rng(0).choice(len(ys), 3000, replace=False)
            ys, xs = ys[pick], xs[pick]
        at = (ys * width + xs)[None, :] + steps
        across = np.abs(rx[at] * nx[ys, xs] + ry[at] * ny[ys, xs]) / (local[at] + 2.0)
        profile = np.minimum(across, 4.0).mean(axis=1)
        near = profile[_DISTANCE <= SLACK].max()
        typical = np.median(profile[_DISTANCE >= 5])
        return float(near / max(typical, 1e-9)), float(_DISTANCE[profile.argmax()])

    whole = measure(None)
    if whole is None:
        return "cannot be checked: the source has no contour", {}
    numbers: dict = {"contrast": round(whole[0], 2), "shift": round(whole[1], 1), "boxes": []}
    reason = None
    if whole[1] > SLACK:
        reason = f"the picture moved {whole[1]:.0f} px"
    elif whole[0] < PICTURE_KEPT:
        reason = f"the picture's contours are gone (contrast {whole[0]:.2f})"
    for index, box in enumerate(boxes):
        judged = measure(_around(box, source.shape))
        name = f"box {index} (class {box[0]})"
        if judged is None:
            reason = reason or f"cannot be checked: {name} has no contour in the source"
            continue
        numbers["boxes"].append([round(judged[0], 2), round(judged[1], 1)])
        if judged[1] > SLACK:
            reason = reason or f"{name} moved {judged[1]:.0f} px"
        elif judged[0] < BOX_KEPT:
            reason = reason or f"{name} lost its contour (contrast {judged[0]:.2f})"
    return reason, numbers


# -------------------------------------------------------------------------------- the frames
def frames(source: Path) -> Iterator[Path]:
    """Every image of a YOLO source, split layout or flat."""
    for root in (source / "images",):
        if not root.is_dir():
            return
        yield from sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)


def label_of(source: Path, image: Path) -> Path | None:
    """The label file that belongs to ``image`` (``labels/<split>/x.txt`` or ``labels/x.txt``)."""
    relative = image.relative_to(source / "images")
    for candidate in (
        source / "labels" / relative.with_suffix(".txt"),  # images/<split>/x.jpg
        source / "labels" / f"{relative.stem}.txt",  # flat images/x.jpg
    ):
        if candidate.exists():
            return candidate
    return None


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def read_boxes(label: Path, width: int, height: int) -> list[Box]:
    """YOLO ``class cx cy w h`` lines as pixel boxes; raises ValueError on anything else."""
    boxes = []
    for line in label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        kind, cx, cy, w, h = line.split()
        x, y = float(cx) * width, float(cy) * height
        half_w, half_h = float(w) * width / 2, float(h) * height / 2
        boxes.append((int(kind), x - half_w, y - half_h, x + half_w, y + half_h))
    return boxes


@dataclass
class Frame:
    source: Path  # the YOLO set it comes from
    target: Path  # where that set's augmented copy goes
    rel: str  # path below images/
    image: Path
    label: Path
    seed: int
    digest: str

    @property
    def picture(self) -> Path:
        return self.target / "images" / Path(self.rel).with_suffix(".jpg")

    @property
    def rejected(self) -> Path:
        return self.target / "rejected" / Path(self.rel).with_suffix(".jpg")

    @property
    def label_copy(self) -> Path:
        return self.target / "labels" / self.label.relative_to(self.source / "labels")


def load_manifest(target: Path) -> dict:
    path = target / "manifest.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))["frames"]
    return {}


def save_manifest(target: Path, source: Path, entries: dict) -> None:
    target.mkdir(parents=True, exist_ok=True)
    data = {
        "model": MODEL_ID,
        "revision": REVISION,
        "control": "edge",
        "source": str(source),
        "frames": entries,
    }
    partial = target / "manifest.json.tmp"
    partial.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(partial, target / "manifest.json")


def is_done(frame: Frame, entry: dict | None, prompt: str) -> bool:
    """Judged before from the same source, seed, prompt and model, and the result is there."""
    if not entry:
        return False
    same = (entry["digest"], entry["seed"], entry["prompt"], entry["revision"])
    if same != (frame.digest, frame.seed, prompt, REVISION):
        return False
    return entry["verdict"] == "rejected" or frame.picture.is_file()


def record(
    frame: Frame, entries: dict, prompt: str, reason: str | None, numbers: dict | None = None
) -> None:
    if reason:  # what an earlier run kept of this frame leaves the training set with it
        frame.picture.unlink(missing_ok=True)
        frame.label_copy.unlink(missing_ok=True)
    entries[frame.rel] = {
        "digest": frame.digest,
        "seed": frame.seed,
        "prompt": prompt,
        "revision": REVISION,
        "verdict": "rejected" if reason else "kept",
        "reason": reason,
        "check": numbers or {},
    }
    save_manifest(frame.target, frame.source, entries)
    if reason:
        print(f"rejected {frame.source.name}/{frame.rel}: {reason}", flush=True)


def judge(frame: Frame, picture: Path, entries: dict, prompt: str) -> None:
    """Check the model's picture and file it, with its label when it is kept."""
    source = read_rgb(frame.image)
    boxes = read_boxes(frame.label, source.shape[1], source.shape[0])
    reason, numbers = check_picture(source, read_rgb(picture), boxes)
    frame.rejected.unlink(missing_ok=True)
    place = frame.rejected if reason else frame.picture
    place.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(picture, place)
    if not reason:
        frame.label_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(frame.label, frame.label_copy)
    record(frame, entries, prompt, reason, numbers)


# -------------------------------------------------------------------------------- the model
@dataclass
class Software:
    env: Path  # the venv of Transfer 2.5
    checkout: Path  # NVIDIA's cosmos-transfer2.5
    models: Path  # Hugging Face hub cache

    def environ(self) -> dict[str, str]:
        """The model's environment, as the checkout's Thor runbook sets it."""
        drop = ("HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_TOKEN", "PYTHONPATH", "PYTHONHOME")
        drop += ("LD_LIBRARY_PATH",)
        env = {key: value for key, value in os.environ.items() if key not in drop}
        path = [str(self.env / "bin"), str(Path.home() / ".local/bin"), env.get("PATH", "")]
        env.update(
            PATH=os.pathsep.join(path),
            VIRTUAL_ENV=str(self.env),
            HF_HUB_CACHE=str(self.models),
            HF_HUB_DISABLE_SHARED_BLOBS="1",
            HF_HUB_ENABLE_HF_TRANSFER="0",
        )
        if PTXAS.is_file():
            env["TRITON_PTXAS_PATH"] = str(PTXAS)
        return env

    def command(self, spec: Path, out: Path) -> list[str]:
        return [
            str(self.env / "bin" / "python"),
            "examples/inference.py",
            "-i",
            str(spec),
            "-o",
            str(out),
            "--offload-guardrail-models",
        ]


def missing_model(models: Path) -> str | None:
    """The first checkpoint or guardrail that is not completely in ``models``."""
    for kind, repo, revision, name in CHECKPOINTS:
        folder = models / f"models--{repo.replace('/', '--')}"
        if revision is None:
            head = folder / "refs" / "main"
            revision = head.read_text().strip() if head.is_file() else "main"
        snapshot = folder / "snapshots" / revision
        if name:
            complete = (snapshot / name).is_file()
        else:
            files = [p for p in snapshot.rglob("*") if not p.is_dir()]
            complete = all(p.is_file() for p in files) and any(p.suffix in WEIGHTS for p in files)
        if not complete:
            return f"{kind} missing: {repo} ({snapshot / name if name else snapshot})"
    return None


def training_running(proc: Path = Path("/proc")) -> bool:
    """True when a PyTorch data loader runs: some training has the machine."""
    for comm in proc.glob("[0-9]*/comm"):
        try:
            if comm.read_text().strip() == "pt_data_worker":
                return True
        except OSError:
            continue
    return False


def free_gb(meminfo: Path = Path("/proc/meminfo")) -> float:
    found = re.search(r"MemAvailable:\s+(\d+) kB", meminfo.read_text())
    return int(found.group(1)) * 1024 / 1e9 if found else 0.0


def blocked(software: Software, min_free_gb: float) -> str | None:
    """Why the model cannot run now, or None."""
    python = software.env / "bin" / "python"
    if not python.is_file():
        return f"environment missing: no Python at {python}"
    if not (software.checkout / "examples" / "inference.py").is_file():
        return f"environment missing: no NVIDIA checkout at {software.checkout}"
    if not shutil.which("uvx", path=software.environ()["PATH"]):
        return "environment missing: uvx, with which the checkout resolves its checkpoints"
    if gone := missing_model(software.models):
        return gone
    if training_running():
        return "a training is running"
    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        return "the GPU is hidden by CUDA_VISIBLE_DEVICES"
    if (free := free_gb()) < min_free_gb:
        return f"only {free:.0f} GB of memory are free and {min_free_gb:.0f} GB are needed"
    return None


def guardrail_blocks(log: str) -> set[str]:
    """Names of the samples that the model's guardrail refused."""
    refused, sample = set(), None
    for line in log.splitlines():
        if started := re.search(r"Processing sample (\S+)", line):
            sample = started.group(1)
        elif sample and "guardrail blocked" in line.lower():
            refused.add(sample)
    return refused


class Stopped(BaseException):
    """SIGTERM: leave through the ``finally`` that stops the model."""


def _on_term(signum: int, frame: object) -> None:
    raise Stopped


def _stop(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=30)
    except ProcessLookupError:
        process.wait()
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def render(
    todo: list[Frame], software: Software, out: Path, prompt: str, manifests: dict[Path, dict]
) -> int:
    """One model process for all ``todo``; each picture is judged as soon as it is written."""
    work = out / "model-work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    pending = {f"{index:06d}": frame for index, frame in enumerate(todo)}
    spec = work / "spec.jsonl"
    with spec.open("w", encoding="utf-8") as handle:
        for name, frame in pending.items():
            sample = {
                "name": name,
                "video_path": str(frame.image.resolve()),
                "prompt": prompt,
                "seed": frame.seed,
                "max_frames": 1,
                "num_video_frames_per_chunk": 1,  # else one picture is padded to 93 frames
                "edge": {"control_weight": 1.0},
            }
            handle.write(json.dumps(sample) + "\n")

    def collect() -> None:
        for name in list(pending):
            if (work / f"{name}.txt").exists():  # the model writes it after the picture
                frame = pending.pop(name)
                judge(frame, work / f"{name}.jpg", manifests[frame.target], prompt)

    log = out / "model.log"
    with log.open("ab") as stream:
        start = stream.tell()
        process = subprocess.Popen(
            software.command(spec, work),
            cwd=software.checkout,
            env=software.environ(),
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while process.poll() is None:
                collect()
                time.sleep(POLL_SECONDS)
        finally:
            if process.poll() is None:
                _stop(process)
            collect()
    text = log.read_bytes()[start:].decode("utf-8", errors="replace")
    if process.returncode == 0:
        for name in guardrail_blocks(text) & pending.keys():
            frame = pending.pop(name)
            record(frame, manifests[frame.target], prompt, "refused by the model's guardrail")
        if not pending:
            return 0
    print(
        f"ERROR: the model ended with exit {process.returncode}, {len(pending)} of {len(todo)} "
        f"frames without a picture; the end of {log}:",
        file=sys.stderr,
    )
    print("\n".join(text.splitlines()[-15:]), file=sys.stderr)
    return 1


# -------------------------------------------------------------------------------- the run
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cosmos Transfer 2.5-2B appearance transfer for labelled Isaac SDG frames."
    )
    parser.add_argument(
        "--sdg",
        action="append",
        default=[],
        metavar="DIR",
        help="an Isaac SDG set (images/ + labels/); repeatable",
    )
    parser.add_argument("--out", required=True, metavar="DIR", help="where the sets go")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--seed", type=int, default=1, help="base of the per-frame seeds")
    parser.add_argument("--limit", type=int, default=None, help="render at most N pictures")
    parser.add_argument("--dry-run", action="store_true", help="say what would be done")
    parser.add_argument("--env", default=NVIDIA_SIM / "envs/cosmos-transfer2.5", type=Path)
    parser.add_argument("--checkout", default=NVIDIA_SIM / "src/cosmos-transfer2.5", type=Path)
    parser.add_argument("--models", default=NVIDIA_SIM / "models/hf-hub", type=Path)
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=70.0,
        help="memory that must be available before the model is loaded",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sources = [Path(path) for path in args.sdg]
    out = Path(args.out).resolve()
    missing = [str(path) for path in sources if not path.is_dir()]
    if not sources or missing:
        print(
            f"REFUSING: not a directory: {', '.join(missing) or '(no --sdg given)'}",
            file=sys.stderr,
        )
        return 2
    if len({path.resolve().name for path in sources}) < len(sources):
        print("REFUSING: two --sdg sets have the same folder name", file=sys.stderr)
        return 2
    if any(out == s.resolve() or out / s.resolve().name == s.resolve() for s in sources):
        print("REFUSING: --out would write into a source set", file=sys.stderr)
        return 2

    manifests: dict[Path, dict] = {}
    todo: list[Frame] = []
    hopeless: list[tuple[Frame, str]] = []
    for source in (path.resolve() for path in sources):
        target = out / source.name
        entries = manifests[target] = load_manifest(target)
        counts = {"kept": 0, "rejected": 0, "unlabelled": 0, "cannot": 0, "render": 0}
        for image in frames(source):
            label = label_of(source, image)
            if label is None:
                counts["unlabelled"] += 1  # not training data
                continue
            rel = image.relative_to(source / "images").as_posix()
            frame = Frame(
                source=source,
                target=target,
                rel=rel,
                image=image,
                label=label,
                seed=args.seed + zlib.crc32(f"{source.name}/{rel}".encode()) % 100_000,
                digest=hashlib.sha256(image.read_bytes() + b"\0" + label.read_bytes()).hexdigest(),
            )
            if is_done(frame, entries.get(rel), args.prompt):
                counts[entries[rel]["verdict"]] += 1
                continue
            pixels = read_rgb(image)
            try:
                boxes = read_boxes(label, pixels.shape[1], pixels.shape[0])
                why = uncheckable(pixels, boxes)
            except ValueError:
                why = "cannot be checked: the label is not 'class cx cy w h' lines"
            if why:
                counts["cannot"] += 1
                hopeless.append((frame, why))
            elif args.limit is None or len(todo) < args.limit:
                counts["render"] += 1
                todo.append(frame)
        print(
            f"{source} -> {target}: {counts['render']} to render, {counts['kept']} kept and "
            f"{counts['rejected']} rejected before, {counts['cannot']} cannot be checked, "
            f"{counts['unlabelled']} without a label"
        )

    software = Software(args.env, args.checkout, args.models)
    blocker = blocked(software, args.min_free_gb) if todo or args.dry_run else None
    if args.dry_run:
        hours = (LOAD_SECONDS + PICTURE_SECONDS * len(todo)) / 3600 if todo else 0.0
        print(f"dry run: {len(todo)} pictures with {MODEL_ID} @{REVISION[:8]}, edge control")
        print(
            f"expected: about {hours:.1f} h ({LOAD_SECONDS} s to load, then {PICTURE_SECONDS} s a "
            "picture, scaled from the recorded video run); up to 64 GB of memory"
        )
        spec, work = out / "model-work" / "spec.jsonl", out / "model-work"
        print(f"model: cd {software.checkout} && {' '.join(software.command(spec, work))}")
        print(f"now: {'blocked: ' + blocker if blocker else 'ready to run'}")
        return 0
    if blocker:
        print(f"blocked: {blocker}")
        return 0

    for frame, why in hopeless:
        record(frame, manifests[frame.target], args.prompt, why)
    previous = signal.signal(signal.SIGTERM, _on_term)
    try:
        code = render(todo, software, out, args.prompt, manifests) if todo else 0
    except (KeyboardInterrupt, Stopped):
        print("stopped; the next run goes on with what is left", file=sys.stderr)
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)
    for target, entries in manifests.items():
        kept = sum(entry["verdict"] == "kept" for entry in entries.values())
        print(f"{target}: {kept} kept, {len(entries) - kept} rejected (manifest.json)")
    return code


if __name__ == "__main__":
    sys.exit(main())
