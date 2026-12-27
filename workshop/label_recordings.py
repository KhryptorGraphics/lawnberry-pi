"""Label the mower's own recordings, on either GPU machine. Nobody has to look at them.

    scripts/pull_yard_frames.sh                        # the recordings of this property's Pi
    python3 -m gpu_host run recording-labels --wait 60 -- \\
      "$(python3 -m gpu_host env training)/bin/python" -m workshop.label_recordings \\
        --recordings "$(python3 -m gpu_host data)/yard_frames" --out DATASET

Two kinds of recordings are labelled, by what is known about them:

* Training rounds (``approach_passes.py record --training``). It is written down what lies where, so
  a box is only taken from where the thing must be. A cord is followed along its line
  (``find_cord``). Anything else needs a box of its class from both models whose lower edge stands
  on the spot. When the thing may be in the picture and there is no such box, the picture is left
  out: trained on, it would teach that the thing is background. That holds for a thing half in the
  picture, and for one behind the camera, because a cart that is pulled back looks the other way
  than it goes. What is farther away than the lawn in front is cut off, because nobody wrote down
  what stands there.
* Free drives (``capture_yard_frames.py``). Only what a model is measured to be right about is
  labelled.

Of both, a picture is left out when both models see something in it that got no box, whatever it is,
when somebody may be there, and when it holds nothing to see (a covered lens): that is no lawn.

The rounds of the approach tests are passed over: a model is examined on them, so it must never
learn from them.

``DATASET`` is what ``workshop.train_detector --real`` takes, next to the photos. Every labelled
picture is in it as the detector gets it on the mower: whole, and as the ``_middle`` it looks at a
second time without shrinking it (``middle_look``, backend/src/drivers/ai/yolo26.py). One recording
in five is for validation, whole: neighbouring pictures of one recording would flatter the numbers.
Which ones depends on their names alone, so none ever changes sides in a later data set.
``samples.jsonl`` says of every box where it comes from, ``manifest.json`` why pictures were left
out. A run that was cut off goes on where it stopped (``predictions/``).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts import approach_passes as ap
from yard_perception.blind import sees_nothing

from .classes import CLASSES, NAMES
from .detector_eval import iou
from .labellers import LABELLERS, MODELS, Row, digest, phrases, sure_scores

#: Pictures of a round differ enough when the camera has moved or turned by this much, those of a
#: free drive when their hashes differ by so many bits.
STEP_M, TURN_DEG, HASH_BITS = 0.25, 8.0, 6
#: How far the middle of a box's lower edge may be from the point where the thing stands: the cart
#: nods, and the lawn is not flat.
POINT_DEG = 3.0
#: Two boxes of one thing, by two models.
SAME_BOX, SAME_THING = 0.7, 0.5
#: From these scores on, something that both models draw is there in about half of the cases: for
#: the classes that ``labellers.json`` has no score for.
PERHAPS = {"llmdet": 0.3, "owlv2": 0.2}
#: The same box under two class names.
ONE_THING = 0.8
#: Things are taught up to LEARN_FROM_M, and the lawn that is kept of the picture ends a little
#: behind that. People and pets are seen, and have to be labelled, from much farther away.
LAWN_M, PEOPLE_M = ap.LEARN_FROM_M + 0.7, 25.0
#: A box of which less than this is left in the cut picture is not labelled.
LEFT_OF_BOX = 0.25
#: A thing does not change its size: boxes more than this many times off the usual one are wrong.
SIZE_FACTOR, SIZES_NEEDED = 2.0, 8
MOVES = {"person", "pet"}  # sits, lies, turns
#: Closer to the camera than this, only a part of a thing is in the picture.
TOO_NEAR_M = 1.2
#: So far a thing on a spot may reach to each side.
HALF_M = 1.0
#: The detector's second look takes this many pixels of the middle: the size of its input.
LOOK_PX = 640
#: It is left out when it shows less of a cord than this, or of a box a share between these two:
#: too little for a box, too much to be there without one.
CORD_PX, A_BIT = 60, (0.05, LEFT_OF_BOX)

XY = tuple[float, float]
XYXY = tuple[float, float, float, float]


@dataclass(slots=True)
class Box:
    cls: int
    xyxy: XYXY
    how: str  # "placed", "cord" or "0.9": right in 90 of 100 cases
    path: np.ndarray | None = None  # of a cord: (n, 2) pixels, one after the other along it


@dataclass(slots=True)
class Labels:
    """What one picture teaches: its boxes and the row it is cut at, or why nothing."""

    boxes: list[Box] = field(default_factory=list)
    top: int = 0
    why_not: str | None = None
    #: Of what stands on a spot: its place, and its width and height in metres.
    sizes: dict[str, tuple[float, float]] = field(default_factory=dict)


# --- the rules, one picture at a time ------------------------------------------------------------


def box_at(
    point: tuple[float, float], cls: int, rows: dict[str, list[Row]], width: int
) -> XYXY | None:
    """The box of ``cls`` that both models draw where the thing stands."""
    reach = POINT_DEG * width / ap.HFOV_DEG

    def there(row: Row) -> bool:
        x0, _, x1, bottom = row[:4]
        off = abs((x0 + x1) / 2 - point[0])
        near = off <= reach + 0.15 * (x1 - x0) and abs(bottom - point[1]) <= reach
        return row[5] == cls and near and x1 - x0 < 0.8 * width

    one, two = ([row for row in rows[model] if there(row)][:15] for model in ("llmdet", "owlv2"))
    both = [(a[4] * b[4], tuple(a[:4])) for a in one for b in two if iou(a[:4], b[:4]) >= SAME_BOX]
    return max(both)[1] if both else None


def sure_boxes(rows: dict[str, list[Row]], sure: dict) -> tuple[list[Box], set[int]]:
    """What the measured scores alone allow, best first, and the hard-stop classes left open.

    For a hard-stop class one model has to be right in 80 of 100 cases, for any other in 95, or
    both in 90 about the same box. A weaker box of a hard-stop class, down to 50, leaves the class
    open: somebody may be there.
    """
    found: dict[int, list[tuple[float, float, str, XYXY]]] = defaultdict(list)
    for model, boxes in rows.items():
        for *xyxy, score, cls in boxes:
            shares = [share for share, least in sure[model].get(int(cls), {}).items()]
            met = [share for share in shares if score >= sure[model][int(cls)][share]]
            if met:
                found[int(cls)].append((max(met), score, model, tuple(xyxy)))
    taken: list[Box] = []
    still_open = set()
    for cls, boxes in found.items():
        mine: list[Box] = []
        for share, _, model, xyxy in sorted(boxes, reverse=True):
            agreed = any(
                other != model and least >= 0.9 and iou(xyxy, box) >= 0.6
                for least, _, other, box in boxes
            )
            enough = share >= 0.8 if CLASSES[cls].tier == 1 else share >= (0.9 if agreed else 0.95)
            if enough and all(iou(xyxy, box.xyxy) < SAME_THING for box in mine):
                mine.append(Box(cls, xyxy, str(share)))
        taken += mine
        if CLASSES[cls].tier == 1 and any(
            all(iou(xyxy, box.xyxy) < SAME_THING for box in mine) for *_, xyxy in boxes
        ):
            still_open.add(cls)
    return one_name_each(taken), still_open


def both_see(rows: dict[str, list[Row]], sure: dict) -> list[tuple[int, XYXY]]:
    """What both models draw, each with a score at which about half of its boxes are right."""
    drawn = {}
    for model, boxes in rows.items():
        least = {cls: scores.get(0.5) for cls, scores in sure[model].items()}
        drawn[model] = [
            (int(cls), tuple(xyxy))
            for *xyxy, score, cls in boxes
            if score >= (least.get(int(cls)) or PERHAPS[model])
        ]
    return [
        (cls, box)
        for cls, box in drawn["llmdet"]
        if any(cls == other and iou(box, it) >= 0.6 for other, it in drawn["owlv2"])
    ]


def without_a_box(seen: list[tuple[int, XYXY]], boxes: list[Box], top: float) -> set[int]:
    """The classes of what was ``seen`` below row ``top`` and is in none of the ``boxes``."""

    def has_one(cls: int, seen: XYXY) -> bool:
        return any(
            iou(seen, box.xyxy) >= SAME_THING or (cls == box.cls and inside(seen, box.xyxy) >= 0.8)
            for box in boxes
        )

    return {
        cls
        for cls, box in seen
        if box[3] - max(box[1], top) >= LEFT_OF_BOX * (box[3] - box[1]) and not has_one(cls, box)
    }


def inside(part: XYXY, whole: XYXY) -> float:
    """How much of the box ``part`` lies in the box ``whole``: a wheel of the bicycle is in it."""
    wide = min(part[2], whole[2]) - max(part[0], whole[0])
    high = min(part[3], whole[3]) - max(part[1], whole[1])
    area = (part[2] - part[0]) * (part[3] - part[1])
    return max(0.0, wide) * max(0.0, high) / area if area > 0 else 0.0


def perhaps(classes: set[int]) -> Labels:
    """No labels, because one of ``classes`` may be in the picture: the most dangerous is named."""
    worst = min(classes, key=lambda cls: (CLASSES[cls].tier, cls))
    return Labels(why_not=f"perhaps a {NAMES[worst]}, no model is sure")


def one_name_each(boxes: list[Box]) -> list[Box]:
    """Of two boxes around one thing under two names, the one that comes first."""
    kept: list[Box] = []
    for box in sorted(boxes, key=lambda b: b.how, reverse=True):  # "placed", "cord", "0.95", ...
        if all(b.cls == box.cls or iou(b.xyxy, box.xyxy) < ONE_THING for b in kept):
            kept.append(box)
    return kept


def label_drive(rows: dict[str, list[Row]], sure: dict) -> Labels:
    """A picture nobody wrote anything down about."""
    boxes, still_open = sure_boxes(rows, sure)
    if still_open := still_open | without_a_box(both_see(rows, sure), boxes, 0):
        return perhaps(still_open)
    return Labels(boxes)


def lowest_row(view, ends, half_m: float) -> float:
    """The lowest row of the picture in which something of a thing may be seen, -inf: in none.

    ``ends`` are metres right and ahead, ``half_m`` is how far it reaches to each side of them. The
    cart nods and turns a little, and it may have been pulled back: then the camera looked the other
    way than it went.
    """
    share = np.linspace(0, 1, 200)[:, None]
    ground = ends[0] * (1 - share) + ends[1] * share
    off = view.focal * math.tan(math.radians(POINT_DEG))
    low = -math.inf
    for seen in (ground, -ground):
        left, right = (view.pixels(seen + (side, 0))[0][:, 0] for side in (-half_m, half_m))
        may = (seen[:, 1] > 0) & (right >= -off) & (left <= view.width + off)
        if may.any():
            low = max(low, float(view.pixels(seen[may])[0][:, 1].max()) + off)
    return low


def runs_through(path, box: XYXY) -> bool:
    """Whether a line, ``(n, 2)`` pixels, passes through a box."""
    return bool(((path >= box[:2]) & (path <= box[2:])).all(1).any())


def label_round(
    rec: ap.Recording, frame: ap.Frame, picture, rows: dict[str, list[Row]], sure: dict
) -> Labels:
    """A picture of a training round; ``picture`` is the BGR array."""
    from .find_cord import find_cord

    height, width = picture.shape[:2]
    view = rec.setup.view(width, height)
    placed: list[Box] = []
    sizes, tops, missing, cords = {}, [], [], []
    for name, place in rec.places.items():
        subject = rec.placed[name]
        ends = np.array([frame.seen_from_here(end) for end in place])
        away = math.hypot(*frame.seen_from_here(ap.nearest(place, frame.camera)))
        box = path = None
        why = f"the {subject} may be half in the picture, or behind a cart pulled back"
        if frame.span(place) is None:
            pass
        elif place[0] != place[1]:
            why = f"the {subject} cannot be made out"
            if cord := find_cord(picture, view, ends, subject):
                box, how, path = cord.box, "cord", cord.path
                cords.append(path)
        elif away < TOO_NEAR_M:
            why = f"the {subject} is only partly in the picture"
        else:
            why = f"the models do not agree on the {subject}"
            (point,), (far,) = view.pixels(ends[:1])
            if box := box_at(tuple(point), NAMES.index(subject), rows, width):
                how, metre = "placed", view.focal / far
                sizes[name] = (box[2] - box[0]) / metre, (box[3] - box[1]) / metre
        if box is None:
            half_m = HALF_M if place[0] == place[1] else 0.0
            missing.append((lowest_row(view, ends, half_m), why))
            continue
        placed.append(Box(NAMES.index(subject), box, how, path))
        if away <= (PEOPLE_M if subject in MOVES else LAWN_M):
            tops.append(box[1] - 8)
    for one, two in itertools.combinations(placed, 2):
        if iou(one.xyxy, two.xyxy) >= SAME_THING:
            names = f"the {NAMES[one.cls]} and the {NAMES[two.cls]}"
            return Labels(why_not=f"{names} cannot be told apart")

    _, end_of_lawn = view.pixels(np.array([[0.0, LAWN_M]]))[0][0]
    top = int(min(max(0.0, min([end_of_lawn, *tops])), height / 2))
    for low, why in missing:
        if low > top:
            return Labels(why_not=why)

    others, _ = sure_boxes(rows, sure)
    others = [
        box
        for box in others
        if not any(box.cls == b.cls and iou(box.xyxy, b.xyxy) >= SAME_THING for b in placed)
    ]
    if strangers := {NAMES[box.cls] for box in others if CLASSES[box.cls].tier == 1}:
        return Labels(why_not=f"a {' and a '.join(sorted(strangers))} that is not written down")
    seen = [
        (cls, box)
        for cls, box in both_see(rows, sure)
        # The models draw a piece of the cord, or call it a rope.
        if not (NAMES[cls] in ap.LINES and any(runs_through(cord, box) for cord in cords))
    ]
    if unsure := without_a_box(seen, placed + others, top):
        return perhaps(unsure)
    return Labels(cut(one_name_each(placed + others), top), top, sizes=sizes)


def cut(boxes: list[Box], top: int) -> list[Box]:
    """The boxes in a picture whose first ``top`` rows are taken away."""
    kept = []
    for box in boxes:
        x0, y0, x1, y1 = box.xyxy
        left = y1 - max(y0, top)
        if left >= LEFT_OF_BOX * (y1 - y0):
            path = None if box.path is None else box.path - (0, top)
            kept.append(Box(box.cls, (x0, max(y0, top) - top, x1, y1 - top), box.how, path))
    return kept


def second_look(
    labels: Labels, width: int, height: int
) -> tuple[tuple[int, int, int, int], list[Box]] | None:
    """What the detector's second look shows of a labelled picture, and the boxes in there.

    The part of the picture without its first ``labels.top`` rows, and the boxes in its own pixels.
    ``width`` and ``height`` are those of the camera's picture. None: there is no second look, or it
    shows only a bit of something.
    """
    from .find_cord import box_around

    if max(width, height) <= LOOK_PX:
        return None
    left, upper = max(0, (width - LOOK_PX) // 2), max(0, (height - LOOK_PX) // 2)
    right, lower = min(width, left + LOOK_PX), min(height, upper + LOOK_PX) - labels.top
    upper = max(0, upper - labels.top)
    part = left, upper, right, lower
    boxes = []
    for box in labels.boxes:
        xyxy = box.xyxy
        if box.path is not None:
            seen = box.path[((box.path >= part[:2]) & (box.path < part[2:])).all(1)]
            if not len(seen):
                continue
            if len(seen) < CORD_PX:
                return None
            xyxy = box_around(seen, right - left)
        elif (share := inside(xyxy, part)) < A_BIT[1]:
            if share > A_BIT[0]:
                return None
            continue
        x0, y0, x1, y1 = xyxy
        x0, y0 = max(x0, left) - left, max(y0, upper) - upper
        x1, y1 = min(x1, right) - left, min(y1, lower) - upper
        boxes.append(Box(box.cls, (x0, y0, x1, y1), box.how))
    return part, boxes


def drop_odd_sizes(rec: ap.Recording, labels: list[Labels]) -> None:
    """Leave out the pictures in which a thing is twice as large as usual, or half."""
    for name, subject in rec.placed.items():
        seen = [label for label in labels if label.why_not is None and name in label.sizes]
        if subject in MOVES or len(seen) < SIZES_NEEDED:
            continue
        usual = [statistics.median(label.sizes[name][i] for label in seen) for i in (0, 1)]
        for label in seen:
            pairs = zip(label.sizes[name], usual, strict=True)
            if any(max(size / most, most / size) > SIZE_FACTOR for size, most in pairs):
                label.why_not = f"the box of the {subject} has not its usual size"


# --- the recordings ------------------------------------------------------------------------------


def differing(frames: list[ap.Frame]) -> list[ap.Frame]:
    """The pictures of a round that are not nearly the same as the one before."""
    kept: list[ap.Frame] = []
    for frame in frames:
        if kept:
            last = kept[-1]
            same_way = frame.way[0] * last.way[0] + frame.way[1] * last.way[1]
            turned = math.degrees(math.acos(max(-1.0, min(1.0, same_way))))
            if math.dist(frame.camera, last.camera) < STEP_M and turned < TURN_DEG:
                continue
        kept.append(frame)
    return kept


def drive_pictures(root: Path) -> list[Path]:
    """The pictures of a free drive that differ, by the hashes the recorder wrote down."""
    kept, last = [], None
    lines = (root / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except ValueError:
            if number < len(lines):  # only a power cut leaves a torn line, the last one
                raise
            continue
        now = int(row["dhash"], 16)
        if row["camera"] != ap.CAMERA:
            continue
        if last is None or (now ^ last).bit_count() >= HASH_BITS:
            kept.append(root / row["file"])
            last = now
    return kept


@dataclass(slots=True)
class Recording:
    root: Path
    round: ap.Recording | None  # None: a free drive
    pictures: list[Path]
    frames: list[ap.Frame] = field(default_factory=list)


def find_recordings(folder: Path, left_out: Counter) -> list[Recording]:
    found = []
    for root in sorted(index.parent for index in folder.glob("*/frames.jsonl")):
        if not (root / ap.NOTE).exists():
            found.append(Recording(root, None, drive_pictures(root)))
        else:
            rec = ap.read_recording(root, left_out)
            if not rec.training:
                print(f"{root.name}: a round of the approach tests, passed over")
                continue
            frames = differing(rec.frames)
            found.append(Recording(root, rec, [frame.file for frame in frames], frames))
        if gone := sum(not picture.is_file() for picture in found[-1].pictures):
            raise ap.InputError(f"{root}: {gone} pictures are missing, copy the recording again")
    return found


def split_of(recording: str) -> str:
    """Whether a recording is trained on or validated on, by its name: the same in every run."""
    return "train" if hashlib.sha256(recording.encode()).digest()[0] % 5 else "val"


def predict(recordings: list[Recording], out: Path, device: str) -> dict[str, dict[str, list[Row]]]:
    """Per picture and model the boxes; what an earlier run has written down is not done again."""
    from PIL import Image

    pictures = [(f"{r.root.name}/{p.name}", p) for r in recordings for p in r.pictures]
    seen: dict[str, dict[str, list[Row]]] = {key: {} for key, _ in pictures}
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for name, model_class in LABELLERS.items():
        path = out / "predictions" / f"{name}.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:  # cut off while it was written
                continue
            if row["picture"] in seen and row["phrases"] == digest(phrases()):
                seen[row["picture"]][name] = row["boxes"]
        todo = [(key, p) for key, p in pictures if name not in seen[key]]
        if not todo:
            continue
        print(f"{name}: {len(todo)} pictures", flush=True)
        model, start = model_class(device), time.monotonic()
        with path.open("a", encoding="utf-8") as record:
            for number, (key, picture) in enumerate(todo, 1):
                boxes = model.look(Image.open(picture).convert("RGB"))
                seen[key][name] = boxes
                row = {"picture": key, "phrases": digest(phrases()), "boxes": boxes}
                record.write(json.dumps(row) + "\n")
                record.flush()
                if number % 50 == 0 or number == len(todo):
                    each = (time.monotonic() - start) / number
                    print(f"  {number} of {len(todo)}, {each:.1f} s each", flush=True)
        del model
        if device != "cpu":
            import torch

            torch.cuda.empty_cache()  # the next model needs the room
    return seen


def write(out: Path, split: str, name: str, pixels, boxes: list[Box], cut_at: XY, record) -> None:
    """A picture as it is trained on, its label file, and where every box is from.

    ``cut_at`` is where ``pixels`` begin in the camera's picture: column and row.
    """
    import cv2

    height, width = pixels.shape[:2]
    for kind in ("images", "labels"):
        (out / kind / split).mkdir(parents=True, exist_ok=True)
    ok, jpeg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise SystemExit(f"{name} cannot be written as a JPEG")
    (out / "images" / split / f"{name}.jpg").write_bytes(jpeg.tobytes())
    lines, sources = [], []
    for box in boxes:
        x0, y0, x1, y1 = box.xyxy
        x0, x1 = max(0.0, x0), min(float(width), x1)
        y0, y1 = max(0.0, y0), min(float(height), y1)
        middle = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
        size = (x1 - x0) / width, (y1 - y0) / height
        lines.append(" ".join([str(box.cls), *(f"{v:.6f}" for v in (*middle, *size))]))
        sources.append({"class": NAMES[box.cls], "how": box.how})
    (out / "labels" / split / f"{name}.txt").write_text("".join(f"{x}\n" for x in lines))
    row = {"image": f"images/{split}/{name}.jpg", "cut_at": cut_at, "boxes": sources}
    record.write(json.dumps(row) + "\n")


def write_looks(out: Path, split: str, name: str, camera, labels: Labels, record) -> int:
    """A labelled picture as the detector gets it: whole, and its middle. How many that are."""
    height, width = camera.shape[:2]
    below = camera[labels.top :]
    write(out, split, name, below, labels.boxes, (0, labels.top), record)
    if (look := second_look(labels, width, height)) is None:
        return 1
    (x0, y0, x1, y1), boxes = look
    at = (x0, y0 + labels.top)
    write(out, split, f"{name}_middle", below[y0:y1, x0:x1], boxes, at, record)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--recordings", type=Path, required=True, help="the folder they are in")
    parser.add_argument("--out", type=Path, required=True, help="the data set to write")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    a = parser.parse_args(argv)
    os.umask(0o077)  # the pictures show the yard and who is in it
    if (a.out / "manifest.json").exists():
        print(f"{a.out} is finished; name another folder", file=sys.stderr)
        return 2
    if a.out.exists() and any(a.out.iterdir()) and not (a.out / "predictions").is_dir():
        print(f"{a.out} is not empty and not from here; name another folder", file=sys.stderr)
        return 2

    import cv2

    sure = sure_scores()
    left_out: Counter = Counter()
    try:
        recordings = find_recordings(a.recordings, left_out)
    except ap.InputError as exc:
        print(f"label_recordings: {exc}", file=sys.stderr)
        return 2
    if not any(r.pictures for r in recordings):
        print(f"no recording to learn from in {a.recordings}", file=sys.stderr)
        return 2
    seen = predict(recordings, a.out, a.device)
    for left_behind in ("images", "labels"):  # by a run that was cut off while it wrote
        shutil.rmtree(a.out / left_behind, ignore_errors=True)

    boxes: Counter = Counter()
    pictures: Counter = Counter()
    looks = 0
    with (a.out / "samples.jsonl").open("w", encoding="utf-8") as record:
        for rec in recordings:
            split = split_of(rec.root.name)
            rows = [seen[f"{rec.root.name}/{p.name}"] for p in rec.pictures]
            if rec.round is None:
                labels = [label_drive(row, sure) for row in rows]
            else:
                pairs = zip(rec.frames, rows, strict=True)
                labels = [
                    label_round(rec.round, frame, cv2.imread(str(frame.file)), row, sure)
                    for frame, row in pairs
                ]
                drop_odd_sizes(rec.round, labels)
            for picture, label in zip(rec.pictures, labels, strict=True):
                camera = None if label.why_not else cv2.imread(str(picture))
                if camera is None or sees_nothing(camera):
                    left_out[label.why_not or "nothing to see in the picture"] += 1
                    continue
                looks += write_looks(a.out, split, picture.stem, camera, label, record)
                pictures[split] += 1
                boxes.update(NAMES[box.cls] for box in label.boxes)
    manifest = {
        "schema": "recording-labels/1",
        "written_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "recordings": {
            r.root.name: "a free drive" if r.round is None else (r.round.placed or "empty lawn")
            for r in recordings
        },
        "pictures": dict(pictures),
        "looks": looks,  # what is trained on: the pictures, and the middle of nearly all
        "boxes": dict(boxes.most_common()),
        "left_out": dict(left_out.most_common()),
        "models": {name: {"id": id_, "revision": rev} for name, (id_, rev) in MODELS.items()},
        "phrases": digest(phrases()),
        "classes": NAMES,
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{sum(pictures.values())} pictures labelled ({dict(pictures)}): {a.out}")
    print(f"  with the middle of each as the detector looks at it: {looks}")
    for name, number in boxes.most_common():
        print(f"  {name}: {number} boxes")
    for why, number in left_out.most_common():
        print(f"left out: {number} pictures, {why}")
    if not (pictures["train"] and pictures["val"]):
        print("too few recordings to train on alone: give train_detector the photos as well")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
