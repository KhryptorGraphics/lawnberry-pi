"""Pretrain the cut-line segmenter on public proxies, scored on held-out recordings.

Run from the repo root in the ``training`` environment (``docs/gpu-machines.md``)::

    python -m workshop.train_cutline prepare --cache CACHE    # from ``python3 -m gpu_host data``
    python -m workshop.train_cutline train --cache CACHE --arch wide --out RUN [--device cpu]
    python -m workshop.export_cutline --checkpoint RUN/best.pt --calib-npy RUN/calib.npy \
        --out RUN/export

To train a finished run further, start a new run from its checkpoint: ``--init RUN/best.pt``
(same ``--arch``) with a fresh optimiser and learning-rate cycle, usually at a lower ``--lr``
and another ``--seed``. The starting weights are scored first as epoch 0, so the new run's
``best.pt`` is never worse than the network it continued.

No source here shows a mown lawn beside an unmown one from the mower's camera; each is a proxy,
and the result is a **pretrained** network for the fine-tune on this mower's own frames
(``/home/kp/lawnberry-data/research/cutline/CUTLINE_PLAN.md``):

- ``goose``: GOOSE 2D low_grass / high_grass masks (vehicle windshield, natural short grass, not
  mown), as cut / uncut / not grass per pixel. Validation: whole sequences held out, in md5 order
  of their names, until 18 % of the frames (the separability probe's split).
- ``ycor``: Yamaha off-road masks, traversable (short) grass as cut and non-traversable low
  vegetation as uncut; its own train/valid split.
- ``ground``: ``real/ground_v1`` lawn masks (Bremen's lawn-mower camera, RUGD, RELLIS-3D) as
  *grass* without a cut/uncut call, everything else not grass; its own split. GOOSE frames of
  ``ground_v1`` are left out (they are the ``goose`` source with other label rules).
- ``forefield``: the hay mower's 320 x 320 forefield crops with one label per crop, uncut / mowed
  / dry (uncut, sparse), each shrunk to the 56 x 96 it covers in the Alta's stretched frame and
  scored through the mean of its cells. Validation: three whole recordings; reported per crop
  position, because no held-out right crop is labelled grass.

Every image goes through ``workshop.cutline_data.npu_pixels`` (the Alta's input transform).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from gpu_host.tracks import data_dir

from .cutline_data import CUT, GRASS, IGNORE, NOT_GRASS, UNCUT, cell_targets, npu_pixels, read_jsonl

if TYPE_CHECKING:
    import torch

SIZE = 320
GRID = SIZE // 8
FORE_SIZE = (56, 96)  # (w, h): a 320 x 320 patch of a 1920 x 1080 frame after the 320 x 320 stretch
FORE_VAL = (
    "recording_2022_10_18_13_13_08",
    "recording_2022_10_18_13_37_27",
    "recording_2022_10_18_14_08_38",
)
GOOSE_VAL_SHARE = 0.18
GROUND_SOURCES = {"bremen": None, "rugd": (1500, 300), "rellis3d": (1500, 300)}  # (train, val) caps
DENSE = ("goose", "ycor", "ground")
# Share of each training batch per dense source.
MIX = {"goose": 0.40, "ycor": 0.25, "ground": 0.35}

# Mask value -> target, per source.
GOOSE_MAP = {0: CUT, 1: UNCUT, 2: NOT_GRASS}
YCOR_MAP = {
    1: NOT_GRASS,
    2: CUT,
    3: NOT_GRASS,
    4: NOT_GRASS,
    5: NOT_GRASS,
    6: UNCUT,
    7: NOT_GRASS,
    8: NOT_GRASS,
}
GROUND_MAP = {0: GRASS, **{k: NOT_GRASS for k in range(1, 13)}}  # 0 lawn; 1..12 not grass
FORE_MAP = {"cut": CUT, "uncut": UNCUT, "uncut_dry_or_sparse": UNCUT, "not_grass": NOT_GRASS}


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def lookup(mapping: dict[int, int]) -> np.ndarray:
    table = np.full(256, IGNORE, dtype=np.uint8)
    for value, target in mapping.items():
        table[value] = target
    return table


def dense_loss(logits: torch.Tensor, y: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Cross-entropy on cut/uncut/not-grass cells; -log(p_cut + p_uncut) on grass cells.

    A term with no cell to score is left out, not averaged over nothing: a fifth of the ground
    frames are lawn only (every cell grass or ignored), so a ground batch can hold no
    cut/uncut/not-grass cell, and cross-entropy over no cell is 0/0, a NaN that would poison every
    weight for the rest of the run. The zero it starts from keeps the result on the graph.
    """
    import torch
    import torch.nn.functional as F

    loss = logits.sum() * 0.0
    labelled = y <= NOT_GRASS
    if labelled.any():
        loss = loss + F.cross_entropy(
            logits,
            torch.where(labelled, y, torch.full_like(y, IGNORE)),
            weight=weight,
            ignore_index=IGNORE,
        )
    grass = y == GRASS
    if grass.any():
        either = torch.logsumexp(F.log_softmax(logits, dim=1)[:, :2], dim=1)[grass]
        loss = loss + 0.5 * (-either.mean())
    return loss


def md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


# -- prepare ---------------------------------------------------------------------------------


def _dense_item(job: tuple[str, str, list[int]]) -> tuple[np.ndarray, np.ndarray]:
    image_path, mask_path, table = job
    with Image.open(image_path) as image:
        image.draft("RGB", (SIZE * 2, SIZE * 2))  # large JPEGs: decode at a reduced scale
        x = npu_pixels(image, SIZE)
    with Image.open(mask_path) as mask:
        values = np.asarray(mask)
    if values.ndim != 2:
        raise ValueError(f"{mask_path}: mask is {values.shape}, not one channel")
    y = cell_targets(np.asarray(table, dtype=np.uint8)[values], (GRID, GRID))
    return x, y


def _fore_item(image_path: str) -> np.ndarray:
    with Image.open(image_path) as image:
        return npu_pixels(image, FORE_SIZE)


def dense_rows(data: Path) -> dict[str, list[dict]]:
    """``{source: [{"image", "mask", "split", "group"}]}`` with absolute paths."""
    goose_dir = data / "real" / "cutline_v1" / "goose_lowhigh"
    ycor_dir = data / "real" / "cutline_v1" / "ycor"
    ground_dir = data / "real" / "ground_v1"
    rows: dict[str, list[dict]] = {"goose": [], "ycor": [], "ground": []}
    for row in read_jsonl(goose_dir / "samples.jsonl"):
        name = Path(row["image"]).name
        rows["goose"].append(
            {
                "image": str(goose_dir / row["image"]),
                "mask": str(goose_dir / row["mask"]),
                "group": name.split("__")[0],
                "split": None,  # decided at training time by whole sequence
            }
        )
    for row in read_jsonl(ycor_dir / "samples.jsonl"):
        rows["ycor"].append(
            {
                "image": str(ycor_dir / row["image"]),
                "mask": str(ycor_dir / row["mask"]),
                "group": row["split"],
                "split": "val" if row["split"] == "valid" else "train",
            }
        )
    picked: dict[tuple[str, str], list[dict]] = {}
    for row in read_jsonl(ground_dir / "samples.jsonl"):
        if row.get("source") in GROUND_SOURCES and not row.get("synthetic"):
            picked.setdefault((row["source"], row["split"]), []).append(row)
    for (source, split), group in sorted(picked.items()):
        caps = GROUND_SOURCES[source]
        cap = None if caps is None else caps[0 if split == "train" else 1]
        group.sort(key=lambda r: md5(r["image"]))
        for row in group[:cap]:
            rows["ground"].append(
                {
                    "image": str(ground_dir / row["image"]),
                    "mask": str(ground_dir / row["mask"]),
                    "group": source,
                    "split": "train" if split == "train" else "val",
                }
            )
    return rows


def fore_rows(data: Path) -> list[dict]:
    root = data / "real" / "cutline_v1" / "zenodo_forefield_grassland"
    rows = []
    for row in read_jsonl(root / "samples.jsonl"):
        if row["width"] != 320 or row["cutline_class"] not in FORE_MAP:
            continue
        rows.append(
            {
                "image": str(root / row["image"]),
                "label": row["label"],
                "target": FORE_MAP[row["cutline_class"]],
                "part": row["forefield_part"],
                "group": row["recording"],
                "split": "val" if row["recording"] in FORE_VAL else "train",
            }
        )
    return rows


def prepare(args: argparse.Namespace) -> int:
    data, cache = Path(args.data), Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    maps = {"goose": GOOSE_MAP, "ycor": YCOR_MAP, "ground": GROUND_MAP}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for source, rows in dense_rows(data).items():
            out = cache / source
            if (out / "done").exists():
                log(f"{source}: cached ({out})")
                continue
            out.mkdir(exist_ok=True)
            table = lookup(maps[source]).tolist()
            xs = np.lib.format.open_memmap(
                out / "x.npy", "w+", np.uint8, (len(rows), SIZE, SIZE, 3)
            )
            ys = np.lib.format.open_memmap(out / "y.npy", "w+", np.uint8, (len(rows), GRID, GRID))
            jobs = [(r["image"], r["mask"], table) for r in rows]
            for i, (x, y) in enumerate(pool.map(_dense_item, jobs, chunksize=8)):
                xs[i], ys[i] = x, y
                if (i + 1) % 500 == 0:
                    log(f"{source}: {i + 1}/{len(rows)}")
            xs.flush()
            ys.flush()
            with (out / "rows.jsonl").open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            (out / "done").write_text(f"{len(rows)}\n")
            log(f"{source}: {len(rows)} frames -> {out}")
        out = cache / "forefield"
        if not (out / "done").exists():
            out.mkdir(exist_ok=True)
            rows = fore_rows(data)
            w, h = FORE_SIZE
            xs = np.lib.format.open_memmap(out / "x.npy", "w+", np.uint8, (len(rows), h, w, 3))
            for i, x in enumerate(pool.map(_fore_item, [r["image"] for r in rows], chunksize=32)):
                xs[i] = x
            xs.flush()
            np.save(out / "y.npy", np.array([r["target"] for r in rows], dtype=np.uint8))
            with (out / "rows.jsonl").open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            (out / "done").write_text(f"{len(rows)}\n")
            log(f"forefield: {len(rows)} crops -> {out}")
    return 0


# -- train -----------------------------------------------------------------------------------


class Source:
    """One cached source: memory-mapped pixels and targets, its rows and its train/val split."""

    def __init__(self, cache: Path, name: str):
        self.name = name
        self.x = np.load(cache / name / "x.npy", mmap_mode="r")
        self.y = np.load(cache / name / "y.npy", mmap_mode="r")
        self.rows = list(read_jsonl(cache / name / "rows.jsonl"))
        if name == "goose":
            self.val_groups = goose_val_sequences(self.rows)
            val = np.array([r["group"] in self.val_groups for r in self.rows])
        else:
            self.val_groups = sorted({r["group"] for r in self.rows if r["split"] == "val"})
            val = np.array([r["split"] == "val" for r in self.rows])
        self.train = np.flatnonzero(~val)
        self.val = np.flatnonzero(val)


def goose_val_sequences(rows: list[dict]) -> list[str]:
    """Whole sequences, in md5 order of their names, until 18 % of the frames."""
    sizes: dict[str, int] = {}
    for row in rows:
        sizes[row["group"]] = sizes.get(row["group"], 0) + 1
    val: list[str] = []
    for name in sorted(sizes, key=md5):
        if sum(sizes[v] for v in val) >= GOOSE_VAL_SHARE * len(rows):
            break
        val.append(name)
    return sorted(val)


def balanced(pred: np.ndarray, truth: np.ndarray, classes: tuple[int, ...]) -> float | None:
    recalls = [float((pred[truth == k] == k).mean()) for k in classes if (truth == k).any()]
    return round(float(np.mean(recalls)), 4) if len(recalls) == len(classes) else None


def train(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F

    from .cutline_model import CLASS_NAMES, build, load_checkpoint

    # Refused before any data is read: a checkpoint of another network cannot be continued.
    start = load_checkpoint(args.init) if args.init else None
    if start is not None and start.arch != args.arch:
        raise SystemExit(f"--init {args.init} is a {start.arch} network, not --arch {args.arch}")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    cache, out = Path(args.cache), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dense = {name: Source(cache, name) for name in DENSE}
    fore = Source(cache, "forefield")
    fore_parts = np.array([r["part"] for r in fore.rows])
    fore_labels = np.array([r["label"] for r in fore.rows])
    for name, src in [*dense.items(), ("forefield", fore)]:
        log(f"{name}: train {len(src.train)}, val {len(src.val)} (val groups {src.val_groups})")

    # Class weights over the dense cells that carry one of the three classes.
    counts = np.zeros(3)
    for src in dense.values():
        y = np.asarray(src.y[src.train])
        counts += np.bincount(y[y < 3].ravel(), minlength=3)[:3]
    weight = torch.tensor(
        np.clip(counts.sum() / (3 * np.maximum(counts, 1)), 0.2, 5.0),
        dtype=torch.float32,
        device=device,
    )
    log(f"cell counts cut/uncut/not_grass {counts.astype(int).tolist()}, weights {weight.tolist()}")

    model = (build(args.arch) if start is None else start.train()).to(device)
    params = sum(p.numel() for p in model.parameters())
    steps = args.epochs * args.steps
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    def tensor(x: np.ndarray) -> torch.Tensor:
        return (
            torch.from_numpy(np.ascontiguousarray(x))
            .to(device)
            .permute(0, 3, 1, 2)
            .float()
            .div_(255.0)
        )

    def jitter(xb: torch.Tensor) -> torch.Tensor:
        n = xb.shape[0]
        b = torch.from_numpy(rng.uniform(0.75, 1.25, (n, 1, 1, 1)).astype(np.float32)).to(device)
        c = torch.from_numpy(rng.uniform(0.75, 1.25, (n, 1, 1, 1)).astype(np.float32)).to(device)
        mean = xb.mean(dim=(1, 2, 3), keepdim=True)
        return ((xb - mean) * c + mean * b).clamp_(0, 1)

    def fore_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """The crop's label against the mean of its cells' class probabilities."""
        mean = F.softmax(logits, dim=1).mean(dim=(2, 3)).clamp_min(1e-6)
        return F.nll_loss(mean.log(), y)

    def batch(src: Source, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        order = np.sort(idx)  # memory-mapped reads in file order
        x = jitter(tensor(src.x[order]))
        y = torch.from_numpy(np.asarray(src.y[order]).astype(np.int64)).to(device)
        flip = torch.from_numpy(rng.random(len(order)) < 0.5).to(device)
        x[flip] = x[flip].flip(-1)
        if y.dim() == 3:
            y[flip] = y[flip].flip(-1)
        return x, y

    @torch.no_grad()
    def predict(src: Source, idx: np.ndarray) -> np.ndarray:
        model.eval()
        out_logits = []
        for k in range(0, len(idx), 32):
            out_logits.append(model(tensor(src.x[idx[k : k + 32]])).float().cpu().numpy())
        model.train()
        return np.concatenate(out_logits) if out_logits else np.zeros((0, 3, 1, 1), np.float32)

    def evaluate() -> dict:
        metrics: dict = {}
        for name, src in dense.items():
            logits = predict(src, src.val)
            y = np.asarray(src.y[src.val])
            pred3 = logits.argmax(1)
            grass_cells = (y == CUT) | (y == UNCUT)
            # cut vs uncut on cells whose truth is one of them: which of the two logits is larger
            pred2 = np.where(logits[:, CUT] >= logits[:, UNCUT], CUT, UNCUT)
            entry = {"cells": int((y != IGNORE).sum())}
            if grass_cells.any():
                entry["cut_vs_uncut_bacc"] = balanced(
                    pred2[grass_cells], y[grass_cells], (CUT, UNCUT)
                )
            is_grass = (y == CUT) | (y == UNCUT) | (y == GRASS)
            labelled = is_grass | (y == NOT_GRASS)
            pred_grass = pred3 != NOT_GRASS
            entry["grass_vs_not_bacc"] = balanced(
                pred_grass[labelled].astype(int), is_grass[labelled].astype(int), (0, 1)
            )
            for k, cname in enumerate(CLASS_NAMES):
                t, p = y == k, pred3 == k
                union = (t | p) & (y != IGNORE) & (y != GRASS)
                if t.any():
                    entry[f"iou_{cname}"] = round(float((t & p).sum() / max(union.sum(), 1)), 4)
            metrics[name] = entry
        logits = predict(fore, fore.val)
        mean = np.exp(logits - logits.max(1, keepdims=True))
        mean = (mean / mean.sum(1, keepdims=True)).mean(axis=(2, 3))
        pred2 = np.where(mean[:, CUT] >= mean[:, UNCUT], CUT, UNCUT)
        truth = np.asarray(fore.y[fore.val])
        labels, parts = fore_labels[fore.val], fore_parts[fore.val]
        entry = {}
        for part in ("left", "center", "right"):
            sel = (parts == part) & np.isin(labels, ("grass", "mowed"))
            entry[f"{part}_grass_vs_mowed_bacc"] = balanced(pred2[sel], truth[sel], (CUT, UNCUT))
        sel = np.isin(parts, ("left", "center")) & np.isin(labels, ("grass", "mowed"))
        entry["left_center_grass_vs_mowed_bacc"] = balanced(pred2[sel], truth[sel], (CUT, UNCUT))
        sel = np.isin(parts, ("left", "center")) & (truth != NOT_GRASS)
        entry["left_center_with_dry_bacc"] = balanced(pred2[sel], truth[sel], (CUT, UNCUT))
        metrics["forefield"] = entry
        parts_used = [
            metrics["goose"].get("cut_vs_uncut_bacc"),
            metrics["ycor"].get("cut_vs_uncut_bacc"),
            entry["left_center_grass_vs_mowed_bacc"],
        ]
        usable = [v for v in parts_used if v is not None]
        metrics["score"] = round(float(np.mean(usable)), 4) if usable else 0.0
        return metrics

    def save(path: Path, epoch: int, metrics: dict) -> None:
        torch.save(
            {
                "arch": args.arch,
                "classes": len(CLASS_NAMES),
                "class_names": list(CLASS_NAMES),
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "epoch": epoch,
                "metrics": metrics,
            },
            path,
        )

    shares = np.array([MIX[name] for name in DENSE])
    per_source = np.maximum(1, np.round(shares * args.batch).astype(int))
    batch_mix = dict(zip(DENSE, per_source.tolist(), strict=True))
    log(
        f"{args.arch}: {params} parameters, {args.epochs} x {args.steps} steps, "
        f"dense batch {batch_mix} + {args.fore_batch} crops, device {device}"
        + (f", from {args.init}" if args.init else "")
    )

    def record(metrics: dict) -> None:
        """One scored state of the network: appended, logged, saved as last and maybe best."""
        nonlocal best
        epoch = metrics["epoch"]
        history.append(metrics)
        with (out / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics) + "\n")
        log(
            f"epoch {epoch}/{args.epochs} loss {metrics['loss']} score {metrics['score']} "
            f"goose {metrics['goose'].get('cut_vs_uncut_bacc')} "
            f"ycor {metrics['ycor'].get('cut_vs_uncut_bacc')} "
            f"forefield {metrics['forefield']['left_center_grass_vs_mowed_bacc']} "
            f"grass/not (ground) {metrics['ground'].get('grass_vs_not_bacc')} {metrics['seconds']}s"
        )
        save(out / "last.pt", epoch, metrics)
        if metrics["score"] > best:
            best = metrics["score"]
            save(out / "best.pt", epoch, metrics)

    best, history = -1.0, []
    if start is not None:
        # The starting weights, scored before any step, are epoch 0: best.pt is never worse
        # than the network this run continues.
        record({**evaluate(), "epoch": 0, "loss": None, "seconds": 0})
    for epoch in range(1, args.epochs + 1):
        started, total = time.time(), 0.0
        for _ in range(args.steps):
            loss = torch.zeros((), device=device)
            for name, n in zip(DENSE, per_source, strict=True):
                src = dense[name]
                x, y = batch(src, rng.choice(src.train, n, replace=False))
                loss = loss + dense_loss(model(x), y, weight) * (n / per_source.sum())
            xf, yf = batch(fore, rng.choice(fore.train, args.fore_batch, replace=False))
            loss = loss + args.fore_weight * fore_loss(model(xf), yf)
            if not torch.isfinite(loss):
                raise SystemExit(
                    f"epoch {epoch}: the loss is {loss.item()}; stopped before the step"
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.detach().item()
        metrics = evaluate()
        metrics.update(
            {
                "epoch": epoch,
                "loss": round(total / args.steps, 4),
                "seconds": round(time.time() - started),
            }
        )
        record(metrics)

    # Calibration frames for the quantized export: training frames, every dense source.
    picks = []
    for name in DENSE:
        src = dense[name]
        picks.append(src.x[np.sort(rng.choice(src.train, args.calib // len(DENSE), replace=False))])
    np.save(out / "calib.npy", np.concatenate(picks))
    summary = {
        "arch": args.arch,
        "params": params,
        "best_score": best,
        "best_epoch": max(history, key=lambda m: m["score"])["epoch"],
        "val_groups": {name: src.val_groups for name, src in [*dense.items(), ("forefield", fore)]},
        "args": vars(args),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"best score {best} at epoch {summary['best_epoch']}; {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="workshop.train_cutline", description=__doc__.splitlines()[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="cache every source as the Alta's input (once)")
    p.add_argument("--data", default=os.environ.get("LAWNBERRY_DATA", str(data_dir())))
    p.add_argument("--cache", required=True)
    p.add_argument("--workers", type=int, default=4)
    t = sub.add_parser("train", help="train one network and score it every epoch")
    t.add_argument("--cache", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--arch", default="wide")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--steps", type=int, default=300, help="optimiser steps per epoch")
    t.add_argument("--batch", type=int, default=16, help="dense frames per step, across sources")
    t.add_argument("--fore-batch", type=int, default=64)
    t.add_argument("--fore-weight", type=float, default=0.5)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--calib", type=int, default=210)
    t.add_argument("--device", default="cpu")
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument(
        "--init",
        help="continue from this trainer's checkpoint (same --arch): its weights, scored as "
        "epoch 0, with a fresh optimiser and learning-rate cycle",
    )
    args = parser.parse_args(argv)
    return prepare(args) if args.command == "prepare" else train(args)


if __name__ == "__main__":
    sys.exit(main())
