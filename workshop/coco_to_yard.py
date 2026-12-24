"""Convert COCO detection annotations into the YOLO layout the yard trainer consumes.

COCO is a real-pixel source for a dozen of the yard classes. The conversion is deliberately
conservative: a COCO category is kept only when it names the same thing a mower would meet, so a
label file never carries a guess ("car" is not a yard obstacle and is dropped, not relabelled).

    python -m workshop.coco_to_yard \\
        --images data/real/coco/val2017 \\
        --ann data/real/coco/annotations/instances_val2017.json \\
        --out data/real/yard_coco_val

Output: ``images/``, ``labels/`` (YOLO ``class cx cy w h``), ``data.yaml`` and ``manifest.json``
with the per-class counts and the mapping actually used. ``build_yard_dataset`` takes ``--real``
pointing at it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from workshop.classes import NAMES

#: COCO category name -> yard class name. Only unambiguous equivalents; a missing key means the
#: COCO object is dropped from the dataset.
COCO_TO_YARD: dict[str, str] = {
    # Only a COCO object that *is* the yard thing. `horse`/`sheep`/`cow`/`bear` are not what
    # `wildlife` means here (deer, rabbit, squirrel, bird, turtle, snake) and a horse on a lawn is
    # not the same hazard, so they are dropped rather than folded in. `wine glass` and `vase` are
    # tableware and indoor decor: labelling a table setting as the `glass` shard class would teach
    # the detector to stop for a picnic, so both are dropped too.
    "person": "person",
    "cat": "pet",
    "dog": "pet",
    "bird": "wildlife",
    "deer": "wildlife",
    "sports ball": "ball",
    "frisbee": "toy",
    "teddy bear": "toy",
    "bicycle": "bicycle",
    "bench": "furniture",
    "chair": "furniture",
    "couch": "furniture",
    "dining table": "furniture",
    "potted plant": "planter",
    "umbrella": "umbrella",
}


#: LVIS v1 category -> yard class, exact names only. LVIS shares COCO's images, so these
#: annotations cost no extra download: they are boxes on photographs we already have.
#: Deliberately absent: fence, gate, hedge, shed, deck, stairs, tree, house, path - LVIS has no
#: such category, and inventing one would be the guess this map exists to prevent.
LVIS_TO_YARD: dict[str, str] = {
    "garden_hose": "hose",
    "bucket": "bucket",
    "barrow": "wheelbarrow",
    "handcart": "wheelbarrow",
    "lawn_mower": "mower",
    "trampoline": "trampoline",
    "mailbox_(at_home)": "mailbox",
    "signboard": "sign",
    "street_sign": "sign",
    "flagpole": "pole",
    "telephone_pole": "pole",
    "streetlight": "pole",
    "trash_can": "bin",
    "dumpster": "bin",
    "figurine": "ornament",
    "statue_(sculpture)": "ornament",
    "sculpture": "ornament",
    "bench": "furniture",
    "chair": "furniture",
    "armchair": "furniture",
    "coffee_table": "furniture",
    "deck_chair": "furniture",
    "parasol": "umbrella",
    "umbrella": "umbrella",
    "flowerpot": "planter",
    "pot": "planter",
    "shovel": "tool",
    "ball": "ball",
}


def _yolo_box(bbox: list[float], width: float, height: float) -> tuple[float, float, float, float]:
    """COCO ``[x, y, w, h]`` in pixels -> YOLO ``cx cy w h`` as fractions, clamped to the frame."""
    x, y, w, h = bbox
    cx, cy = (x + w / 2) / width, (y + h / 2) / height
    return (
        min(max(cx, 0.0), 1.0),
        min(max(cy, 0.0), 1.0),
        min(max(w / width, 0.0), 1.0),
        min(max(h / height, 0.0), 1.0),
    )


def convert(
    images: Path,
    ann: Path,
    out: Path,
    *,
    mapping: dict[str, str] | None = None,
    split: str = "flat",
    link: bool = True,
) -> dict:
    """Write the YOLO copy and return the manifest.

    ``split`` writes ``images/<split>`` + ``labels/<split>``. COCO val2017 must be written as
    ``val``: a flat directory is md5-split 90/10 by ``train_detector``, which would train on
    nine tenths of the evaluation set.
    """
    table = mapping or COCO_TO_YARD
    if split not in {"flat", "train", "val"}:
        raise ValueError(f"split must be flat, train or val, not {split!r}")
    img_dir = out / "images" if split == "flat" else out / "images" / split
    lbl_dir = out / "labels" if split == "flat" else out / "labels" / split
    data = json.loads(ann.read_text(encoding="utf-8"))
    categories = {c["id"]: c["name"] for c in data["categories"]}
    wanted = {cid: table[name] for cid, name in categories.items() if name in table}
    by_image: dict[int, list[tuple[int, list[float]]]] = {}
    for a in data["annotations"]:
        if a["category_id"] in wanted and not a.get("iscrowd", 0):
            by_image.setdefault(a["image_id"], []).append((wanted[a["category_id"]], a["bbox"]))

    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    written = skipped = 0
    for img in data["images"]:
        boxes = by_image.get(img["id"], [])
        if not boxes:
            continue
        # LVIS images carry no file_name: they are COCO images named by their 12-digit id.
        name = img.get("file_name") or f"{img['id']:012d}.jpg"
        src = images / name
        if not src.exists():
            skipped += 1
            continue
        stem = Path(name).stem
        dst = img_dir / name
        if not dst.exists():
            if link:
                try:
                    dst.hardlink_to(src)
                except OSError:
                    shutil.copy2(src, dst)
            else:
                shutil.copy2(src, dst)
        lines = []
        for name, bbox in boxes:
            cx, cy, w, h = _yolo_box(bbox, img["width"], img["height"])
            if w <= 0 or h <= 0:
                continue
            lines.append(f"{NAMES.index(name)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            counts[name] += 1
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        written += 1

    yaml_names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    train_line = "images" if split == "flat" else "images/train"
    val_line = "images" if split == "flat" else "images/val"
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: {train_line}\nval: {val_line}\nnames:\n{yaml_names}\n",
        encoding="utf-8",
    )
    manifest = {
        "source": "coco",
        "images_dir": str(images),
        "annotations": str(ann),
        "split": split,
        "images_written": written,
        "images_missing_on_disk": skipped,
        "instances": dict(sorted(counts.items())),
        "classes": list(NAMES),
        "mapping": {k: v for k, v in sorted(table.items())},
        "dropped_categories": sorted(set(categories.values()) - set(table)),
    }
    blob = json.dumps(manifest, indent=2) + "\n"
    (out / "manifest.json").write_text(blob, encoding="utf-8")
    # one file per split: two conversions into the same directory would otherwise
    # overwrite each other and hide half the dataset from an audit
    (out / f"manifest_{split}.json").write_text(blob, encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--images", type=Path, required=True, help="the COCO image directory")
    ap.add_argument("--ann", type=Path, required=True, help="instances_*.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--copy", action="store_true", help="copy instead of hard-linking")
    ap.add_argument(
        "--source",
        choices=("coco", "lvis"),
        default="coco",
        help="which category map to use; LVIS shares COCO images and adds hose, bucket, "
        "wheelbarrow, mower, trampoline, mailbox, sign, pole, bin, ornament, planter",
    )
    ap.add_argument(
        "--split",
        choices=("flat", "train", "val"),
        default="flat",
        help="write images/<split> + labels/<split>; use val for COCO val2017 so the trainer's "
        "md5 split cannot train on it",
    )
    a = ap.parse_args(argv)

    if not a.images.is_dir():
        raise SystemExit(f"{a.images} is not a directory")
    if not a.ann.is_file():
        raise SystemExit(f"{a.ann} is not a file")
    table = LVIS_TO_YARD if a.source == "lvis" else COCO_TO_YARD
    manifest = convert(a.images, a.ann, a.out, mapping=table, split=a.split, link=not a.copy)
    print(json.dumps({k: manifest[k] for k in ("images_written", "instances")}, indent=2))
    if not manifest["instances"]:
        print("no mapped instances; nothing usable was written", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
