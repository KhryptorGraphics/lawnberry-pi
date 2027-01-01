"""W5 detector training: YOLO26 on YOLO-format datasets, on either GPU machine.

    python3 -m gpu_host run detector-training --wait 60 -- \
      "$(python3 -m gpu_host env training)/bin/python" -m workshop.train_detector \
        --real DATASET --model yolo26m.pt --tag yard1

Dataset inputs are directories with ``images/`` and ``labels/`` (flat, or with
``images/{train,val}`` splits). The split rule for a flat ``--real`` dir is
deterministic: md5(filename) % 10 < 9 -> train. SDG frames NEVER appear in val
(domain gap would flatter metrics); the validation set is entirely real
imagery.

The next detector starts from the last one's ``best.pt`` and learns from the photos and the
mower's own recordings (``workshop.label_recordings``) together; ``--fraction`` makes it shorter
by taking a share of the photos. The recipe: docs/ai-training-pipeline.md, "The next training".

Training validates, chooses ``best.pt``, stops early and gates on the one-to-one head
(``nms=False``), the one the chip runs. A source may carry ``ignore/`` files beside ``labels/``:
boxes where its photo does not say whether a class is there (``workshop.ignore_bands``).

Writes ``models/yolo26s_<tag>/`` in the data folder (``python3 -m gpu_host data``), named so
whatever the size: ``dataset/data.yaml``, weights,
``best.onnx`` (opset 17, simplified, end2end for the Hailo zoo yolo26 parser),
and ``run_manifest.json`` (split assignment counts + per-class recall vs gates).

The manifest's ``gate`` block is a tri-state, because an empty list of failures proves nothing
when nothing was measured: ``status`` is ``passed`` only when every tier-1 class has validation
samples, none is below its tier's gate and the validation set is real imagery; ``failed`` when a
class is below its gate; ``not_evaluated`` otherwise (per-class extraction failed, a tier-1 class
has no validation sample, or ``--smoke-sdg-val`` made the validation set synthetic). ``reasons``
says which, ``failures`` names the classes below their gate and ``classes_without_samples`` the
ones nothing was measured for. The recall here is Ultralytics' value at the F1-maximising
confidence on the float model: ``scripts/eval_detector.py --gate`` on the compiled model is the
decision, and it refuses thin evidence too.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import shutil
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import yaml

from gpu_host.tracks import data_dir
from workshop.classes import CLASSES, NAMES, RECALL_GATE
from workshop.export_detector import export_hailo_onnx

IMG_EXTS = (".jpg", ".jpeg", ".png")

#: The library's training settings that ``--hyp`` may change; the script decides all others itself.
HYP_KEYS = tuple(
    "lr0 lrf momentum weight_decay warmup_epochs warmup_momentum warmup_bias_lr optimizer cos_lr "
    "close_mosaic mosaic mixup cutmix scale translate degrees shear perspective fliplr flipud "
    "hsv_h hsv_s hsv_v box cls dfl cls_pw multi_scale freeze nbs".split()
)

#: ``--start-names objects365``: classes of the start weights (spelled as in the checkpoint's own
#: ``names``) that are one of ours under another name. The library copies a class row from the start
#: weights only between equal names, so these are renamed in memory before training. ``person``,
#: ``bicycle``, ``swing``, ``toy`` and ``umbrella`` are spelled alike already. Their ``bed`` is
#: furniture and ours a flower bed: it gets a name that is none of ours.
OBJECTS365_TO_YARD = {
    "dog": "pet",
    "wild bird": "wildlife",
    "barrel/bucket": "bucket",
    "trash bin/can": "bin",
    "potted plant": "planter",
    "soccer": "ball",
    "traffic sign": "sign",
    "shovel": "tool",
    "chair": "furniture",
    "bed": "bed (furniture)",
}


def _images(d: Path) -> list[Path]:
    roots = [d / "images"]
    if (d / "images" / "train").is_dir():
        roots = [d / "images" / s for s in ("train", "val")]
    return sorted(p for r in roots for p in r.glob("*") if p.suffix.lower() in IMG_EXTS)


def _split_of(name: str) -> bool:
    """True -> train (90%), by deterministic md5 of the filename."""
    return (int(hashlib.md5(name.encode()).hexdigest(), 16) % 10) < 9


def _in_share(name: str, share: float) -> bool:
    """Whether a photo belongs to this share of its source: its name decides, so a smaller share
    lies in every larger one."""
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16) < share * 2**32


def _is_recordings(src: Path) -> bool:
    """Whether ``workshop.label_recordings`` wrote this data set."""
    path = src / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    return isinstance(manifest, dict) and "recording-labels/" in str(manifest.get("schema"))


def _label_for(src: Path, split: str, stem: str) -> Path | None:
    for cand in (src / "labels" / split / f"{stem}.txt", src / "labels" / f"{stem}.txt"):
        if cand.exists():
            return cand
    return None


def stage_dataset(
    out: Path, sources: list[tuple[Path, bool]], *, link: bool, share: float = 1.0
) -> dict:
    """Build a YOLO dataset dir from (dir, is_real) sources.

    Flat real dirs get the md5 split; dirs already carrying images/{train,val}
    keep their assignment; SDG sources are train-only. Files are copied (or
    hardlinked where possible) so the run dir is self-contained.

    Staged files are prefixed ``s<source index>_``: every SDG run numbers its frames
    ``000000.jpg`` upward, so unprefixed names collide between sources (v1 + v2) and the later
    source's frames used to be skipped silently while still being counted. The staged file counts
    are checked against the counted ones before returning.

    ``share`` takes so much of each source's training pictures, by their names. The mower's own
    recordings are few and what a training is for: they are always taken whole.

    A source's ``ignore/`` files (named like its ``labels/``) go to the staged ``ignore/`` under
    the same names as their labels; ``ignore`` counts them.
    """
    stats: dict = {"train": 0, "val": 0, "ignore": 0, "per_source": {}}
    for idx, (src, is_real) in enumerate(sources):
        prefix = f"s{idx}_"
        has_splits = (src / "images" / "train").is_dir()
        whole = share >= 1 or _is_recordings(src)
        n_tr = n_va = n_ignore = 0
        for img in _images(src):
            if not is_real:
                split = "train"  # SDG never validates
            elif has_splits:
                lab = _label_for(src, "val", img.stem)
                split = "val" if (lab and (src / "images" / "val" / img.name).exists()) else "train"
            else:
                split = "train" if _split_of(img.name) else "val"
            if split == "train" and not whole and not _in_share(img.name, share):
                continue
            lab = _label_for(src, split, img.stem) or _label_for(src, "", img.stem)
            if lab is None:
                continue  # unlabeled image: not part of the training set
            files = [("images", img), ("labels", lab)]
            ignore = src / "ignore" / lab.relative_to(src / "labels")
            if ignore.is_file():
                files.append(("ignore", ignore))
                n_ignore += 1
            for sub, sfile in files:
                dst = out / sub / split / (prefix + sfile.name)
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    if link:
                        try:
                            dst.hardlink_to(sfile)
                            continue
                        except OSError:
                            pass
                    shutil.copy2(sfile, dst)
            if split == "train":
                n_tr += 1
            else:
                n_va += 1
        stats["train"] += n_tr
        stats["val"] += n_va
        stats["ignore"] += n_ignore
        stats["per_source"][str(src)] = {
            "train": n_tr,
            "val": n_va,
            "ignore": n_ignore,
            "real": is_real,
            "prefix": prefix,
        }
    for split in ("train", "val"):
        staged_dir = out / "images" / split
        staged = sum(1 for _ in staged_dir.iterdir()) if staged_dir.is_dir() else 0
        if staged != stats[split]:
            raise SystemExit(
                f"staged {staged} {split} images but counted {stats[split]}: "
                "a file name occurs twice within one source"
            )
    return stats


def write_yaml(out: Path) -> None:
    lines = [
        f"path: {out.resolve()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(NAMES)}",
        "names:",
    ]
    lines += [f"  {i}: {n}" for i, n in enumerate(NAMES)]
    (out / "data.yaml").write_text("\n".join(lines) + "\n")


def per_class_metrics(box, names: dict[int, str] | list[str]) -> dict[str, dict]:
    """Per-class AP50 / recall / precision from an Ultralytics ``DetMetrics.box``.

    ``box.ap50``, ``box.r`` and ``box.p`` are compact: one entry per class that occurs in the
    validation set, in the order of ``box.ap_class_index``. Indexing them by class id mislabels
    every class after an absent one, so classes are looked up through ``ap_class_index``; a class
    absent from validation is omitted (the caller reports it as "no samples"). ``recall`` and
    ``precision`` are Ultralytics' values at the F1-maximising confidence, not at the deployed
    threshold: ``scripts/eval_detector.py`` is the fixed-threshold measurement.
    """
    out: dict[str, dict] = {}
    for pos, cls in enumerate(box.ap_class_index):
        cls = int(cls)
        if isinstance(names, dict):
            name = names.get(cls)
        else:
            name = names[cls] if cls < len(names) else None
        out[name or (NAMES[cls] if cls < len(NAMES) else str(cls))] = {
            "ap50": float(box.ap50[pos]),
            "recall": float(box.r[pos]),
            "precision": float(box.p[pos]),
        }
    return out


#: A class with fewer boxes in the validation set has no say in which round is the best: its average
#: precision is chance.
MIN_BOXES = 20


def round_score(ap: Mapping[int, float], boxes: Sequence[int], overall: float) -> float:
    """How good a round is, to choose the best one by: half what the mower stops for, half all.

    ``ap`` is the average precision (AP50-95) and ``boxes`` the number of validation boxes, both by
    class id. In ``overall``, the library's mean over all 61 classes, a cord that a model has just
    learned to see is worth 0.01, and that is also how much the mean changes from one round to the
    next: the round called best could be one that sees no cord. ``overall`` decides alone when no
    class the mower stops for has :data:`MIN_BOXES`.
    """
    known = {i: value for i, value in ap.items() if boxes[i] >= MIN_BOXES}
    stops = [value for i, value in known.items() if i < len(CLASSES) and CLASSES[i].tier == 1]
    if not stops:
        return overall
    return (sum(stops) / len(stops) + sum(known.values()) / len(known)) / 2


def yard_trainer() -> type:
    """Ultralytics' detection trainer, but ``best.pt`` is the round with the best round_score."""
    from ultralytics.models.yolo.detect import DetectionTrainer

    class YardTrainer(DetectionTrainer):
        def validate(self):
            best = self.best_fitness  # the library's own rule overwrites it
            metrics, fitness = super().validate()
            if metrics is not None:
                found = self.validator.metrics
                ap = zip(map(int, found.box.ap_class_index), map(float, found.box.ap), strict=True)
                fitness = round_score(dict(ap), found.nt_per_class, float(fitness))
                self.best_fitness = fitness if best is None else max(best, fitness)
            return metrics, fitness

    return YardTrainer


def _trainer_class(ignore_bands: bool) -> type:
    """The run's trainer; with ``ignore_bands`` it applies the staged ``ignore/`` files."""
    if not ignore_bands:
        return yard_trainer()
    from workshop.ignore_bands import ignore_trainer

    return ignore_trainer(yard_trainer())


def _rename_start_classes(names: dict[int, str]) -> None:
    """Give the start weights' classes our names where they mean the same."""
    ids = {name.strip().lower(): i for i, name in names.items()}
    missing = [name for name in OBJECTS365_TO_YARD if name not in ids]
    if missing:
        raise SystemExit(
            "--start-names objects365: the start weights have no class "
            + ", ".join(map(repr, missing))
        )
    for theirs, ours in OBJECTS365_TO_YARD.items():
        names[ids[theirs]] = ours


def _hyp_setting(text: str) -> tuple[str, object]:
    """One ``--hyp KEY=VALUE``: an allowed setting and its value, read as YAML."""
    key, separator, raw = text.partition("=")
    refusal = f"{text!r}: give KEY=VALUE with KEY one of {', '.join(HYP_KEYS)}"
    if not separator or key not in HYP_KEYS or not raw.strip():
        raise argparse.ArgumentTypeError(refusal)
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise argparse.ArgumentTypeError(refusal) from exc
    if isinstance(value, str):
        # YAML reads 5e-4 as a word, which the library refuses only after the photos are staged.
        with contextlib.suppress(ValueError):
            value = float(value)
    return key, value


def evaluate_gate(
    per_class: Mapping[str, Mapping], per_class_error: str | None, *, smoke_sdg_val: bool
) -> dict:
    """The manifest's ``gate`` block: ``passed`` / ``failed`` / ``not_evaluated`` and why.

    A class counts as measured only when its recall is a finite number (the extraction leaves a
    class out, or reports no recall, when the validation set has no sample of it). A class below
    its tier's gate makes the status ``failed`` whatever else is missing: a measured failure is
    not hidden by coverage gaps. Without one, anything that stops the numbers from being a
    verdict (a failed extraction, a tier-1 class nobody measured, a synthetic validation set)
    makes it ``not_evaluated``; only a clean run is ``passed``.
    """
    failures, without = [], []
    for c in CLASSES:
        recall = (per_class.get(c.name) or {}).get("recall")
        if not isinstance(recall, int | float) or not math.isfinite(recall):
            without.append(c.name)
        elif recall < RECALL_GATE[c.tier]:
            failures.append(c.name)
    reasons = []
    for name in failures:
        c = next(c for c in CLASSES if c.name == name)
        reasons.append(
            f"{name} (tier {c.tier}) recall {per_class[name]['recall']:.3f} < {RECALL_GATE[c.tier]}"
        )
    blockers = []
    if per_class_error:
        blockers.append(f"per-class extraction failed: {per_class_error}")
    tier1_missing = [c.name for c in CLASSES if c.tier == 1 and c.name in without]
    if tier1_missing:
        blockers.append(f"tier-1 classes without validation samples: {', '.join(tier1_missing)}")
    if smoke_sdg_val:
        blockers.append(
            "the validation set is synthetic (--smoke-sdg-val): a recipe check, not a recall gate"
        )
    status = "failed" if failures else ("not_evaluated" if blockers else "passed")
    return {
        "status": status,
        "reasons": reasons + blockers,
        "failures": failures,
        "classes_without_samples": without,
    }


RECIPE_SCHEMA = "train-recipe/1"
RECEIPT_SCHEMA = "train-complete/1"


def _jsonable(value):
    """Plain JSON for the recipe: Paths (also inside ``--real`` lists) become strings."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def staged_digest(ds_dir: Path) -> str:
    """A digest of the staged files (relative path and size), not their contents."""
    entries = []
    for split in ("train", "val"):
        for sub in ("images", "labels", "ignore"):
            folder = ds_dir / sub / split
            if not folder.is_dir():
                continue
            for path in folder.rglob("*"):
                if path.is_file():
                    entries.append(f"{path.relative_to(ds_dir)}\0{path.stat().st_size}")
    return hashlib.sha256("\n".join(sorted(entries)).encode()).hexdigest()


def results_epochs(run_dir: Path) -> int:
    """The last epoch number in ``results.csv``; -1 when nothing completed."""
    path = run_dir / "results.csv"
    if not path.is_file():
        return -1
    rows = path.read_text(encoding="utf-8").strip().splitlines()
    if len(rows) < 2:
        return -1
    try:
        return int(float(rows[-1].split(",", 1)[0]))
    except (ValueError, IndexError):
        return -1


def _patience(a) -> int:
    """``--patience`` when given, else the recipe this trainer has always used."""
    return a.patience if a.patience is not None else (0 if a.epochs <= 3 else 50)


def recipe_mismatch(recipe: Mapping, a, run_dir: Path, patience: int) -> list[str]:
    """Why a ``--resume`` does not describe this run; empty when it does."""
    problems = []
    if recipe.get("tag") != a.tag:
        problems.append(f"tag {recipe.get('tag')!r} != {a.tag!r}")
    if recipe.get("target") != str(run_dir):
        problems.append(f"target {recipe.get('target')!r} != {run_dir}")
    for key in ("epochs", "imgsz", "batch", "seed"):
        if recipe.get(key) != getattr(a, key):
            problems.append(f"{key} {recipe.get(key)!r} != {getattr(a, key)!r}")
    if recipe.get("patience") != patience:
        problems.append(f"patience {recipe.get('patience')!r} != {patience}")
    if recipe.get("hyp", {}) != a.hyp:
        problems.append(f"hyp {recipe.get('hyp', {})!r} != {a.hyp!r}")
    bands = recipe.get("ignore_bands", False)
    if a.ignore_bands != "auto" and (a.ignore_bands == "on") != bands:
        problems.append(
            f"--ignore-bands {a.ignore_bands}, but the run used {'them' if bands else 'none'}"
        )
    return problems


def resume_checkpoint(a, run_dir: Path) -> Path:
    """The run's own ``last.pt``, proven resumable; SystemExit names what is wrong otherwise."""
    last = run_dir / "weights" / "last.pt"
    if not last.is_file():
        raise SystemExit(f"{last} is missing: nothing to resume")
    import torch

    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    if not ckpt.get("optimizer"):
        raise SystemExit(
            f"{last} carries no optimizer state: a finished or exported checkpoint cannot be "
            "resumed, and it must not be restarted"
        )
    epoch = int(ckpt.get("epoch", -1))
    if epoch + 1 >= a.epochs:
        raise SystemExit(
            f"{last} is at epoch {epoch + 1} of {a.epochs} without a training_complete.json: "
            "an inconsistent result, not a completed early stop"
        )
    # results.csv counts epochs from 1; the checkpoint's ``epoch`` is the 0-based index.
    done = results_epochs(run_dir)
    if done > epoch + 1:
        raise SystemExit(
            f"results.csv reached epoch {done} but the checkpoint says {epoch + 1}: "
            "the run state is inconsistent"
        )
    return last


def write_receipt(run_dir: Path, tag: str, epoch_limit: int) -> dict:
    """A successful-return receipt; written only after ``model.train`` returned."""
    final_epoch = results_epochs(run_dir)
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "tag": tag,
        "target": str(run_dir),
        "final_epoch": max(final_epoch, 0),
        "epoch_limit": epoch_limit,
        "completed": "epoch_limit" if max(final_epoch, 0) >= epoch_limit else "early_stop",
        "successful_return": True,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    (run_dir / "training_complete.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--real",
        action="append",
        type=Path,
        default=[],
        help="real YOLO-format dataset dir (repeatable)",
    )
    ap.add_argument(
        "--sdg",
        action="append",
        type=Path,
        default=[],
        help="SDG dataset dir (train-only; repeatable)",
    )
    ap.add_argument("--tag", default="smoke")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0", help="torch device within the env")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--patience",
        type=int,
        default=None,
        help="epochs without improvement before early stopping; the default keeps the existing "
        "recipe (0 for a <=3-epoch recipe, else 50)",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue the same tag's incomplete run from its own last.pt; requires the exact "
        "run_recipe.json and does not re-stage the dataset",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="weights to start from: a pretrained model, or best.pt of the last yard detector "
        "(default: yolo26s.pt, which Ultralytics downloads)",
    )
    ap.add_argument("--out-root", type=Path, default=data_dir() / "models")
    ap.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="train on this share of every source, chosen by the names of the pictures; the "
        "mower's own recordings (workshop.label_recordings) are always used whole",
    )
    ap.add_argument(
        "--cache",
        choices=("none", "ram", "disk"),
        default="none",
        help="Ultralytics image cache; 'ram' removes the rotational-disk stall for a large set",
    )
    ap.add_argument("--link", action="store_true", help="hardlink dataset files instead of copying")
    ap.add_argument(
        "--workers",
        type=int,
        default=8,
        help="dataloader worker processes; raise when the loaders, not the step, are the limit",
    )
    ap.add_argument(
        "--compile",
        choices=("off", "default", "reduce-overhead", "max-autotune"),
        default="off",
        help="torch.compile mode for the training step. Measured on the WSL 5080: the step "
        "burned 0.355 s of host CPU per 0.335 s of wall time (GPU ~28%% busy), so the loop is "
        "launch-bound and fusing it is what raises utilisation. 'reduce-overhead' adds CUDA "
        "graphs and is avoided by default because this host has a history of dxg hangs",
    )
    ap.add_argument(
        "--smoke-sdg-val",
        action="store_true",
        help="recipe smoke only: md5-split SDG into train/val when no real "
        "data exists yet; metrics are NOT a recall gate",
    )
    ap.add_argument(
        "--save-period",
        type=int,
        default=10,
        metavar="N",
        help="keep the weights of every Nth round as epochN.pt; 0 keeps none",
    )
    ap.add_argument(
        "--hyp",
        action="append",
        type=_hyp_setting,
        default=[],
        metavar="KEY=VALUE",
        help="a training setting for the library, the value read as YAML (repeatable); KEY one of "
        + ", ".join(HYP_KEYS),
    )
    ap.add_argument(
        "--start-names",
        choices=("objects365",),
        help="--model was trained on Objects365: copy its class rows for our classes it names "
        "differently",
    )
    ap.add_argument(
        "--ignore-bands",
        choices=("auto", "on", "off"),
        default="auto",
        help="apply the sources' ignore/ files; auto does when there are any, on demands them",
    )
    a = ap.parse_args()
    if not 0 < a.fraction <= 1:
        ap.error("--fraction must be above 0 and at most 1")
    if a.save_period < 0:
        ap.error("--save-period must be 0 or more")
    a.hyp = dict(a.hyp)
    if a.hyp.keys() & {"lr0", "momentum"} and a.hyp.get("optimizer", "auto") == "auto":
        print("WARNING: the library ignores lr0 and momentum unless --hyp optimizer= names one")
    patience = _patience(a)

    sdg_split = a.smoke_sdg_val and not a.real
    sources: list[tuple[Path, bool]] = []
    if not a.resume:
        sources = [(d.resolve(), True) for d in a.real] + [(d.resolve(), sdg_split) for d in a.sdg]
        if not sources:
            raise SystemExit("no datasets given (--real/--sdg)")
        for d, _ in sources:
            if not (d / "images").is_dir():
                raise SystemExit(f"{d} has no images/ dir")

    # An unmounted data root fails as `OSError: [Errno 19] No device` from deep inside
    # pathlib; say what to do instead.
    a.out_root = a.out_root.expanduser().resolve()
    try:
        a.out_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SystemExit(
            f"--out-root {a.out_root} is not writable ({exc}): pass another, or set LB, whose "
            "data/models is the default"
        ) from exc

    run_dir = a.out_root / f"yolo26s_{a.tag}"
    ds_dir = run_dir / "dataset"
    if a.resume:
        _resume(a, run_dir, ds_dir, patience, sdg_split)
        return
    if ds_dir.exists():
        raise SystemExit(f"{ds_dir} exists; pick a new --tag or remove it")

    from ultralytics import YOLO

    weights = a.model or "yolo26s.pt"
    model = YOLO(weights)
    if a.start_names:
        _rename_start_classes(model.model.names)  # before staging: a wrong --model stops at once
    ds_dir.mkdir(parents=True)
    stats = stage_dataset(ds_dir, sources, link=a.link, share=a.fraction)
    write_yaml(ds_dir)
    print(json.dumps(stats, indent=2))
    if stats["val"] == 0:
        raise SystemExit("no real validation images; val must be entirely real")
    if a.ignore_bands == "on" and not stats["ignore"]:
        raise SystemExit("--ignore-bands on, but no source has an ignore/ file for a staged photo")
    ignore_bands = a.ignore_bands != "off" and stats["ignore"] > 0

    # Written before the first epoch: a resume must describe exactly this run, and a later
    # agent must be able to tell which data and arguments produced the weights.
    recipe = {
        "schema": RECIPE_SCHEMA,
        "tag": a.tag,
        "target": str(run_dir),
        "args": {key: _jsonable(value) for key, value in vars(a).items()},
        "epochs": a.epochs,
        "imgsz": a.imgsz,
        "batch": a.batch,
        "seed": a.seed,
        "patience": patience,
        "nms": False,
        "hyp": a.hyp,
        "start_names": OBJECTS365_TO_YARD if a.start_names else None,
        "ignore_bands": ignore_bands,
        "initial_artifact": {"path": str(weights), "sha256": _sha256(Path(weights))},
        "dataset": {"path": str(ds_dir), "digest": staged_digest(ds_dir), "stats": stats},
        "created_utc": datetime.now(UTC).isoformat(),
    }
    (run_dir / "run_recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    train_kwargs = {
        "data": str(ds_dir / "data.yaml"),
        "imgsz": a.imgsz,
        "batch": a.batch,
        "epochs": a.epochs,
        "device": a.device,
        "project": str(a.out_root),
        "name": f"yolo26s_{a.tag}",
        "exist_ok": True,
        "seed": a.seed,
        "patience": patience,
        "cache": False if a.cache == "none" else a.cache,
        "workers": a.workers,
        # The merged set has images with up to 304 boxes; ultralytics' default max_det of 300
        # silently caps the metric and warns about it, understating recall on exactly the densest
        # frames. 400 clears the observed maximum with headroom.
        "max_det": 400,
        # Score the one-to-one head, the one the chip runs, not the library's default one-to-many.
        "nms": False,
        "save_period": a.save_period or -1,
        **a.hyp,
    }
    if a.compile != "off":
        train_kwargs["compile"] = a.compile
    if a.start_names:
        train_kwargs["cls_remap"] = True  # copies the renamed classes' rows
    model.train(trainer=_trainer_class(ignore_bands), **train_kwargs)
    # Only a successful return writes this: an idle process or a partial CSV is not completion.
    write_receipt(run_dir, a.tag, a.epochs)
    best = _best(run_dir)
    if best is None:
        raise SystemExit(f"no best.pt under {run_dir}")
    _finalize(a, run_dir, recipe, best, sdg_split)


def _best(run_dir: Path) -> Path | None:
    best = run_dir / "weights" / "best.pt"
    if best.is_file():
        return best
    candidates = sorted(run_dir.glob("**/best.pt"))
    return candidates[0] if candidates else None


def _finalize(a, run_dir: Path, recipe: Mapping, best: Path, sdg_split: bool) -> None:
    """Validate, gate and export one completed run; safe to call again to fill a gap."""
    manifest_path = run_dir / "run_manifest.json"
    # A receipt-only finalize fills the gap; it never replaces an export that already exists.
    exported = best.with_suffix(".onnx")
    onnx_path = exported if exported.is_file() else Path(export_hailo_onnx(best, device=a.device))
    from ultralytics import YOLO

    model = YOLO(str(best))
    # ``best.pt`` does not remember ``nms``, so it is asked for again. A run recorded without it
    # was trained and chosen on the one-to-many head, and is validated that way.
    one_to_one = recipe.get("nms") is False
    head = {"nms": False} if one_to_one else {}
    metrics = model.val(split="val", device=a.device, verbose=False, **head)
    per_class: dict[str, dict] = {}
    per_class_error = None
    try:
        per_class = per_class_metrics(metrics.box, metrics.names or {})
    except Exception as exc:  # metrics layout differs across ultralytics versions
        per_class_error = f"{type(exc).__name__}: {exc}"
        print(f"WARNING: per-class extraction failed: {per_class_error}")

    gate = evaluate_gate(per_class, per_class_error, smoke_sdg_val=sdg_split)
    print(f"{'class':16} {'tier':4} {'recall':7} {'gate':6} verdict")
    for c in CLASSES:
        if c.name in gate["classes_without_samples"]:
            print(f"{c.name:16} {c.tier:<4} {'-':7} {RECALL_GATE[c.tier]:<6} no samples")
            continue
        recall = per_class[c.name]["recall"]
        ok = c.name not in gate["failures"]
        print(
            f"{c.name:16} {c.tier:<4} {recall:<7.3f} {RECALL_GATE[c.tier]:<6} "
            f"{'PASS' if ok else 'BELOW GATE'}"
        )
    print(f"gate: {gate['status']}" + "".join(f"\n  - {r}" for r in gate["reasons"]))

    manifest = {
        "schema": "train-v2",
        "tag": a.tag,
        "base_weights": str(
            recipe.get("initial_artifact", {}).get("path") or a.model or "yolo26s.pt"
        ),
        "datasets": recipe["dataset"]["stats"],
        "head": "one-to-one" if one_to_one else "one-to-many",  # of every number below
        "start_names": recipe.get("start_names"),
        "ignore_bands": recipe.get("ignore_bands", False),
        "split_rule": "flat real dirs: md5(filename)%10<9 -> train; dirs with "
        "images/{train,val} keep their split; SDG train-only; "
        "val is entirely real",
        "best_round_by": "AP50-95: half the mean of the hard-stop classes, half that of all, "
        f"of classes with {MIN_BOXES} validation boxes",
        "hyper": {
            "epochs": a.epochs,
            "imgsz": a.imgsz,
            "batch": a.batch,
            "device": a.device,
            "seed": a.seed,
            "workers": a.workers,
            "compile": a.compile,
            "max_det": 400,
            "fraction": a.fraction,
            "cache": a.cache,
            "patience": _patience(a),
            "save_period": a.save_period,
            "hyp": a.hyp,
        },
        "smoke_sdg_val": sdg_split,
        "per_class_val": per_class,
        "per_class_val_error": per_class_error,
        "gate": gate,
        "onnx": str(onnx_path),
        "onnx_opset": 17,
        "onnx_end2end": True,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"run manifest + ONNX: {run_dir}")


def _resume(a, run_dir: Path, ds_dir: Path, patience: int, sdg_split: bool) -> None:
    """Continue an interrupted run from its own checkpoint, or finalize it from its receipt."""
    recipe_path = run_dir / "run_recipe.json"
    if not recipe_path.is_file():
        raise SystemExit(f"{recipe_path} is missing: --resume requires the same tag's recipe")
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if not ds_dir.is_dir():
        raise SystemExit(f"{ds_dir} is missing: the staged dataset cannot be regenerated by resume")
    problems = recipe_mismatch(recipe, a, run_dir, patience)
    if recipe.get("dataset", {}).get("digest") != staged_digest(ds_dir):
        problems.append("the staged dataset changed since run_recipe.json was written")
    recorded = recipe.get("initial_artifact", {})
    if recorded.get("sha256") and _sha256(Path(recorded.get("path", ""))) != recorded["sha256"]:
        problems.append("the initial artifact's bytes changed")
    if problems:
        raise SystemExit("--resume does not match the recorded run: " + "; ".join(problems))

    receipt_path = run_dir / "training_complete.json"
    receipt = (
        json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else None
    )
    best = _best(run_dir)
    manifest_path = run_dir / "run_manifest.json"
    if receipt and receipt.get("successful_return"):
        exported = best.with_suffix(".onnx") if best is not None else None
        if manifest_path.is_file() and exported is not None and exported.is_file():
            print(f"{run_dir} is already complete: manifest and artifacts left unchanged")
            return
        if best is None:
            raise SystemExit(f"{run_dir} completed but has no best.pt to finalize")
        _finalize(a, run_dir, recipe, best, sdg_split)
        return

    last = resume_checkpoint(a, run_dir)
    print(f"resuming {a.tag} from {last} at epoch {results_epochs(run_dir) + 1}")
    from ultralytics import YOLO

    # The checkpoint keeps the head and the settings the run was started with.
    YOLO(str(last)).train(
        resume=True,
        trainer=_trainer_class(recipe.get("ignore_bands", False)),
        save_period=a.save_period or -1,
    )
    write_receipt(run_dir, a.tag, a.epochs)
    best = _best(run_dir)
    if best is None:
        raise SystemExit(f"no best.pt under {run_dir}")
    _finalize(a, run_dir, recipe, best, sdg_split)


if __name__ == "__main__":
    main()
