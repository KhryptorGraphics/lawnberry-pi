"""Ground-type training: YOLO26s-sem on photos with human masks, on either GPU machine.

    python3 -m gpu_host run ground-training --wait 600 -- \\
      "$(python3 -m gpu_host env training)/bin/python" -m workshop.train_ground --tag ground_v1

The dataset (``real/ground_v1`` in the data folder unless ``--data`` names another) holds
``images/{train,val}``, ``masks/{train,val}`` (PNG, one class id of ``yard_perception/ground.py``
per pixel, 255 = not judged) and ``lists/train_recommended.txt``. Its own files name the folder it
was built in, so the run gets a list and a YAML of its own for the folder it is in here.

Results are in ``models/yolo26s_sem_<tag>/`` of the data folder. The same command goes on with a
run that was cut off, and says so when there is nothing left to do.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from gpu_host.tracks import data_dir
from yard_perception.ground import CLASSES

TRAIN_LIST = Path("lists") / "train_recommended.txt"
VAL = Path("images") / "val"
#: Every picture is a real photo; the checkpoint is chosen on ``images/val``.
RECIPE = {"epochs": 100, "patience": 30, "imgsz": 640, "workers": 6, "seed": 1, "plots": False}


def _mask_of(picture: Path) -> Path:
    split = picture.parent
    return split.parent.parent / "masks" / split.name / f"{picture.stem}.png"


def write_dataset(dataset: Path, run_dir: Path) -> Path:
    """The YAML of ``dataset`` for the folder it is in; refused when a photo or mask is missing.

    Ultralytics only counts what it cannot find and trains on the rest.
    """
    names = (dataset / TRAIN_LIST).read_text(encoding="utf-8").split()
    train = [dataset / "images" / "train" / Path(name).name for name in names]
    val = sorted(p for p in (dataset / VAL).iterdir() if p.is_file())
    if not train or not val:
        raise SystemExit(f"{dataset}: {len(train)} photos to train on and {len(val)} to check on")
    missing = [p for photo in (*train, *val) for p in (photo, _mask_of(photo)) if not p.is_file()]
    if missing:
        raise SystemExit(f"{dataset}: {len(missing)} files are missing, the first is {missing[0]}")
    run_dir.mkdir(parents=True, exist_ok=True)
    photos = run_dir / "train.txt"
    photos.write_text("".join(f"{p}\n" for p in train), encoding="utf-8")
    config = run_dir / "data.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset),
                "train": str(photos),
                "val": str(VAL),
                "masks_dir": "masks",
                "names": dict(enumerate(CLASSES)),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    print(f"{dataset}: {len(train)} photos to train on, {len(val)} to check on", flush=True)
    return config


def is_finished(last: Path) -> bool:
    """Whether the run behind ``last.pt`` has ended: Ultralytics takes the epoch out of it then.

    Asked to resume such a file it starts a new training, on a demo dataset it downloads.
    """
    import torch

    return torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1) < 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="workshop.train_ground", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--data", type=Path, default=data_dir() / "real" / "ground_v1")
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--model",
        default="yolo26s-sem-ade20k.pt",
        help="the weights to start from; Ultralytics fetches its own when the file is not there",
    )
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    models = data_dir() / "models"
    run_dir = models / f"yolo26s_sem_{args.tag}"
    last = run_dir / "weights" / "last.pt"
    if last.is_file():
        if is_finished(last):
            print(f"{run_dir} is trained already")
        else:
            YOLO(str(last)).train(resume=True)
        return 0
    YOLO(args.model).train(
        data=str(write_dataset(args.data.expanduser().resolve(), run_dir)),
        batch=args.batch,
        device=args.device,
        project=str(models),
        name=run_dir.name,
        exist_ok=True,
        **RECIPE,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
