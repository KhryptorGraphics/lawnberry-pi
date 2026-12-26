"""Assemble one training set from every source that exists, with a manifest.

The trainer takes each source separately and applies its own split rules; this builds the one
directory a run, an evaluation and a calibration set can all name, and records exactly what
went into it:

    D=$(python3 -m gpu_host data)    # the data folder on either GPU machine
    python -m workshop.build_yard_dataset \
      --sdg "$D/sdg/v1" --sdg "$D/sdg/v2" \
      --real "$D/captures/yard1" \
      --out "$D/datasets/yard_v1"

Writes ``images/{train,val}``, ``labels/{train,val}``, ``data.yaml`` and ``manifest.json``. The
split is the trainer's own rule (``md5(filename) % 10 < 9`` -> train for flat real dirs, a
dir's existing ``images/{train,val}`` kept as it is, SDG train-only), because a validation set
that is synthetic, or that differs between two runs, measures nothing.

It refuses to build a set where a class of the model has no instance at all: a class with no
samples trains to a class that is never predicted, and the release gate would then read the
absence as a low recall rather than as missing data. ``--allow-missing`` records the gap in the
manifest instead, for a deliberate partial set.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

from workshop.dataset_stats import scan
from workshop.train_detector import stage_dataset

#: Where the class set lives unless ``--classes-from`` says otherwise.
DEFAULT_CLASSES = "workshop.classes"


def names_from(module_name: str) -> list[str]:
    """The ordered class names of ``module_name`` (a ``workshop.classes``-shaped module)."""
    module = importlib.import_module(module_name)
    names = list(getattr(module, "NAMES", []))
    if not names:
        raise SystemExit(f"{module_name} has no NAMES list")
    if len(set(names)) != len(names):
        raise SystemExit(f"{module_name} has duplicate class names")
    return names


def label_set_digest(source: Path) -> str:
    """A stable digest of one source's label files: names and contents, in path order.

    A dataset's meaning is its labels; a digest of them is what makes "this manifest describes
    these files" checkable after the fact, without storing the labels twice.
    """
    digest = hashlib.sha256()
    labels_dir = source / "labels"
    files = sorted(labels_dir.rglob("*.txt")) if labels_dir.is_dir() else []
    for path in files:
        digest.update(str(path.relative_to(source)).encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def write_yaml(out: Path, names: list[str]) -> None:
    lines = [
        f"path: {out.resolve()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(names)}",
        "names:",
    ]
    lines += [f"  {index}: {name}" for index, name in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(
    real: list[Path],
    sdg: list[Path],
    out: Path,
    *,
    classes_from: str = DEFAULT_CLASSES,
    link: bool = False,
    allow_missing: bool = False,
) -> dict:
    """Stage the sources into ``out`` and return the manifest."""
    names = names_from(classes_from)
    missing_sources = [str(path) for path in [*real, *sdg] if not path.is_dir()]
    if missing_sources:
        raise SystemExit(f"not a directory: {', '.join(missing_sources)}")
    sources: list[tuple[Path, bool]] = [(path, True) for path in real]
    sources += [(path, False) for path in sdg]
    if not sources:
        raise SystemExit("nothing to build: give at least one --real or --sdg directory")

    out.mkdir(parents=True, exist_ok=True)
    stats = stage_dataset(out, sources, link=link)
    write_yaml(out, names)
    report = scan(out, names)
    per_class = [
        {
            "class": entry["class"],
            "name": entry["name"],
            "images": entry["images"],
            "instances": entry["instances"],
        }
        for entry in sorted(report["classes"], key=lambda c: c["class"])
    ]
    empty = [entry["name"] for entry in per_class if entry["instances"] == 0]
    if empty and not allow_missing:
        # Exit 2: the set cannot be built, which a script must be able to tell from a bad
        # argument (1) and from success (0).
        print(
            f"{len(empty)} of {len(names)} classes have no instance in this set: "
            f"{', '.join(empty)}. Render samples for them (workshop/isaac_sdg.py) or pass "
            "--allow-missing to record the gap.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    manifest = {
        "out": str(out.resolve()),
        "classes_from": classes_from,
        "names": names,
        "sources": [
            {
                "path": str(source),
                "real": is_real,
                "label_set_sha256": label_set_digest(source),
                "train": stats["per_source"][str(source)]["train"],
                "val": stats["per_source"][str(source)]["val"],
            }
            for source, is_real in sources
        ],
        "split": {"train": stats["train"], "val": stats["val"]},
        "split_rule": (
            "flat real dirs: md5(filename) % 10 < 9 -> train; existing images/{train,val} kept; "
            "SDG train-only (a synthetic validation set flatters every metric)"
        ),
        "per_class": per_class,
        "classes_without_samples": empty,
        "images": report["images"],
        "boxes": report["boxes"],
        "malformed_label_lines": report["malformed_lines"],
        "images_without_label_file": report["images_without_label_file"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Assemble a YOLO dataset (and its manifest) from real captures and SDG runs."
    )
    parser.add_argument(
        "--real",
        action="append",
        default=[],
        metavar="DIR",
        help="a real capture set (images/ + labels/); repeatable",
    )
    parser.add_argument(
        "--sdg",
        action="append",
        default=[],
        metavar="DIR",
        help="an Isaac SDG render set; repeatable, train-only",
    )
    parser.add_argument("--out", required=True, metavar="DIR", help="where to write the set")
    parser.add_argument(
        "--classes-from",
        default=DEFAULT_CLASSES,
        help=f"the module holding NAMES (default {DEFAULT_CLASSES})",
    )
    parser.add_argument(
        "--link", action="store_true", help="hardlink files instead of copying (same filesystem)"
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="record classes with no samples in the manifest instead of refusing",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = build(
        [Path(path) for path in args.real],
        [Path(path) for path in args.sdg],
        Path(args.out),
        classes_from=args.classes_from,
        link=args.link,
        allow_missing=args.allow_missing,
    )
    print(
        f"Wrote {manifest['split']['train']} train / {manifest['split']['val']} val images, "
        f"{manifest['boxes']} boxes over {len(manifest['names'])} classes -> {args.out}"
    )
    if manifest["classes_without_samples"]:
        print(
            f"WARNING: no samples for {', '.join(manifest['classes_without_samples'])}",
            file=sys.stderr,
        )
    if not (Path(args.out) / "images" / "val").is_dir() or manifest["split"]["val"] == 0:
        print(
            "WARNING: the validation split is empty; the gate cannot be evaluated on this set",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
