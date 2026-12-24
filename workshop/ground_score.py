"""Scores of the ground-type model against human masks, and the report a person reads.

Per source and per class. The safety question is how much of the ground a mower must not drive on is
called drivable. A source whose masks mark none of that ground cannot answer it: its share is "not
measurable", never zero. A number that rests on fewer than ``MIN_PICTURES`` pictures is shown, but
not judged.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from yard_perception.ground import CLASSES, DRIVABLE

IGNORE = 255
MIN_PICTURES = 30
#: A picture counts for a class when at least this share of its pixels carries it.
PRESENT = 0.001
#: Not drivable, but not ground either: left out of the two ground shares.
SKY = "sky_or_far"
#: The ground that does damage: water, falls, collisions and planted beds.
HAZARDS: tuple[str, ...] = ("bed", "water", "dropoff", "hole", "hard_obstacle", "other")
#: The sources whose camera is as low as a mower's (``REAL_DATA_PLAN.md``).
MOWER_HEIGHT: tuple[str, ...] = ("bremen", "rugd")

_N = len(CLASSES)
_DRIVABLE = [CLASSES.index(name) for name in DRIVABLE]
_NOT_DRIVABLE = [i for i, name in enumerate(CLASSES) if name not in DRIVABLE and name != SKY]
_HAZARD = [CLASSES.index(name) for name in HAZARDS]


class Tally:
    """One source's running counts: pixels by (human mask, model), and the pictures behind them."""

    def __init__(self) -> None:
        self.matrix = np.zeros((_N, _N), dtype=np.int64)
        self.pictures = 0
        self.with_class = np.zeros(_N, dtype=np.int64)
        self.with_not_drivable = 0
        self.ignored = 0
        self.recordings: set[str] = set()

    def add(self, truth: np.ndarray, said: np.ndarray, recording: str | None = None) -> None:
        """One picture: its human mask and the model's class map, both at the picture's own size."""
        if truth.shape != said.shape:
            raise ValueError(f"mask {truth.shape} and model output {said.shape} differ in size")
        valid = truth != IGNORE
        known = truth[valid]
        if known.size and known.max() >= _N:
            raise ValueError(f"the mask holds class id {int(known.max())}; there are {_N} classes")
        pairs = np.bincount(known.astype(np.intp) * _N + said[valid], minlength=_N * _N)
        counts = pairs.reshape(_N, _N).astype(np.int64)
        per_class = counts.sum(axis=1)
        self.matrix += counts
        self.pictures += 1
        self.ignored += truth.size - int(known.size)
        self.with_class += per_class >= PRESENT * truth.size
        self.with_not_drivable += int(per_class[_NOT_DRIVABLE].sum() >= PRESENT * truth.size)
        if recording:
            self.recordings.add(recording)

    def merge(self, other: Tally) -> None:
        self.matrix += other.matrix
        self.pictures += other.pictures
        self.with_class += other.with_class
        self.with_not_drivable += other.with_not_drivable
        self.ignored += other.ignored
        self.recordings |= other.recordings

    def to_dict(self) -> dict[str, Any]:
        return {
            "matrix": self.matrix.tolist(),
            "pictures": self.pictures,
            "with_class": self.with_class.tolist(),
            "with_not_drivable": self.with_not_drivable,
            "ignored": self.ignored,
            "recordings": sorted(self.recordings),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Tally:
        tally = cls()
        tally.matrix = np.array(data["matrix"], dtype=np.int64)
        tally.pictures = data["pictures"]
        tally.with_class = np.array(data["with_class"], dtype=np.int64)
        tally.with_not_drivable = data["with_not_drivable"]
        tally.ignored = data["ignored"]
        tally.recordings = set(data["recordings"])
        return tally


def _share(matrix: np.ndarray, truth: list[int], said: list[int]) -> float | None:
    """Of the pixels whose mask is in ``truth``, the share the model put into ``said``."""
    total = int(matrix[truth].sum())
    return int(matrix[np.ix_(truth, said)].sum()) / total if total else None


def _block(tally: Tally) -> dict[str, Any]:
    matrix = tally.matrix
    truth, said, hit = matrix.sum(axis=1), matrix.sum(axis=0), np.diagonal(matrix)
    iou = [float(hit[c] / (truth[c] + said[c] - hit[c])) if truth[c] else None for c in range(_N)]
    judged = [c for c in range(_N) if iou[c] is not None and tally.with_class[c] >= MIN_PICTURES]
    total = int(matrix.sum())
    return {
        "pictures": tally.pictures,
        "recordings": len(tally.recordings),
        "ignored_share": tally.ignored / (total + tally.ignored) if total + tally.ignored else None,
        "iou": iou,
        "with_class": tally.with_class.tolist(),
        "judged_classes": [CLASSES[c] for c in judged],
        "miou": float(np.mean([iou[c] for c in judged])) if judged else None,
        "pixel_accuracy": float(hit.sum() / total) if total else None,
        "pictures_with_not_drivable": tally.with_not_drivable,
        "called_drivable": _share(matrix, _NOT_DRIVABLE, _DRIVABLE),
        "hazards_called_drivable": _share(matrix, _HAZARD, _DRIVABLE),
        "called_drivable_by_class": [_share(matrix, [c], _DRIVABLE) for c in range(_N)],
        "drivable_called_not": _share(
            matrix, _DRIVABLE, [c for c in range(_N) if c not in _DRIVABLE]
        ),
    }


def summarise(tallies: Mapping[str, Tally]) -> dict[str, Any]:
    """All sources pooled, and each on its own."""
    pooled = Tally()
    for tally in tallies.values():
        pooled.merge(tally)
    return {
        "classes": list(CLASSES),
        "drivable": list(DRIVABLE),
        "min_pictures": MIN_PICTURES,
        "all": _block(pooled),
        "sources": {name: _block(tally) for name, tally in sorted(tallies.items())},
    }


def _percent(share: float | None, judged: bool = True) -> str:
    if share is None:
        return "not measurable"
    text = f"{100 * share:.2f} %"
    return text if judged else f"({text})"


def _number(value: float | None, judged: bool = True) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}" if judged else f"({value:.2f})"


def _mostly_from(sources: Mapping[str, Mapping[str, Any]], index: int) -> str:
    """The source that holds at least 8 in 10 of the pictures of a class, if one does."""
    counts = {name: block["with_class"][index] for name, block in sources.items()}
    total = sum(counts.values())
    if not total:
        return ""
    name = max(counts, key=counts.__getitem__)
    return f"{name} ({100 * counts[name] / total:.0f} %)" if counts[name] >= 0.8 * total else ""


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def render(summary: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    """The report as Markdown. ``meta`` says what was scored; missing entries are left out."""
    every, sources = summary["all"], summary["sources"]
    enough = every["pictures_with_not_drivable"] >= MIN_PICTURES
    heights = meta.get("camera_height_m", {})
    out = [
        "# Ground model ground_v1: what it gets right and wrong",
        "",
        f"Written {meta.get('written', '?')}. Nothing on the mower uses this mask: it neither"
        " steers nor stops.",
    ]
    if meta.get("limit"):
        out += [
            "",
            f"**Trial run: at most {meta['limit']} pictures per source. These are not the model's"
            " scores.**",
        ]
    out += [
        "",
        "## In short",
        "",
        "- Of the ground a mower must not drive on,"
        f" **{_percent(every['called_drivable'], enough)}** was called drivable. Drivable means"
        f" {', '.join(DRIVABLE)}; every other class but {SKY} counts as ground it must not drive"
        " on.",
        f"- Counting only what does damage ({', '.join(HAZARDS)}):"
        f" **{_percent(every['hazards_called_drivable'], enough)}** was called drivable.",
        f"- Of the drivable ground, {_percent(every['drivable_called_not'])} was called not"
        " drivable.",
        "- Overlap with the human masks (IoU, 1 is exact), mean of the"
        f" {len(every['judged_classes'])} classes with at least {MIN_PICTURES} pictures:"
        f" **{_number(every['miou'])}**.",
        f"- Scored: {every['pictures']} held-out pictures from {len(sources)} sources, each at its"
        " own size.",
    ]
    if meta.get("trainer_miou") is not None:
        out.append(
            f"- The trainer's own mean IoU for this checkpoint (pictures shrunk to 640 px):"
            f" {meta['trainer_miou']:.2f}."
        )
    out += [
        "",
        "## What these numbers cannot tell",
        "",
        "- These pictures also chose the checkpoint, so they read a little better than new"
        " pictures would.",
        "- No picture comes from this mower's own camera.",
        "- `hole` is learned and tested mostly on road potholes, not on holes in a lawn.",
    ]
    for name in MOWER_HEIGHT:
        if name not in sources:
            out.append(f"- Mower height: no picture from {name} was scored.")
            continue
        block = sources[name]
        if block["called_drivable"] is None:
            safety = (
                "its masks mark no ground a mower must not drive on, so it says nothing about that"
            )
        else:
            judged = block["pictures_with_not_drivable"] >= MIN_PICTURES
            safety = (
                f"there {_percent(block['called_drivable'], judged)} of the ground it must not"
                " drive on was called drivable"
                f" ({_percent(block['hazards_called_drivable'], judged)} counting only what does"
                " damage)"
            )
        out.append(
            f"- Mower height: {name} has {block['pictures']} pictures from"
            f" {block['recordings'] or 'an unknown number of'} recordings; {safety}."
        )
    out += ["", "## Per class", ""]
    rows = []
    for index, name in enumerate(CLASSES):
        pictures = every["with_class"][index]
        judged = pictures >= MIN_PICTURES
        share = every["called_drivable_by_class"][index]
        rows.append(
            [
                name,
                "yes" if name in DRIVABLE else "no",
                _number(every["iou"][index], judged),
                "-" if name in DRIVABLE else _percent(share, judged),
                str(pictures),
                _mostly_from(sources, index),
            ]
        )
    out += _table(["class", "drivable", "IoU", "called drivable", "pictures", "mostly from"], rows)
    out += [
        "",
        f"In brackets: fewer than {MIN_PICTURES} pictures, not to be relied on.",
        "",
        "## Per source",
        "",
        "A recording is one drive, one garden or one hour; web photos have none. Pictures of one"
        " recording look alike, so a source with two recordings speaks for two places.",
        "",
    ]
    rows = []
    for name, block in sources.items():
        judged = block["pictures_with_not_drivable"] >= MIN_PICTURES
        rows.append(
            [
                name,
                str(heights.get(name, "?")),
                str(block["pictures"]),
                str(block["recordings"] or "-"),
                _percent(block["ignored_share"]),
                f"{_number(block['miou'])} ({len(block['judged_classes'])})",
                _percent(block["called_drivable"], judged),
                _percent(block["hazards_called_drivable"], judged),
                _percent(block["drivable_called_not"]),
            ]
        )
    out += _table(
        [
            "source",
            "camera height (m)",
            "pictures",
            "recordings",
            "unlabelled",
            "mean IoU (classes)",
            "not drivable, called drivable",
            "hazards, called drivable",
            "drivable, called not",
        ],
        rows,
    )
    out += [
        "",
        "## IoU per class and source",
        "",
        f"In brackets: fewer than {MIN_PICTURES} pictures. A dash: the source has none.",
        "",
    ]
    out += _table(
        ["class", *sources],
        [
            [
                name,
                *(
                    _number(block["iou"][index], block["with_class"][index] >= MIN_PICTURES)
                    for block in sources.values()
                ),
            ]
            for index, name in enumerate(CLASSES)
        ],
    )
    if meta.get("export"):
        export = meta["export"]
        out += [
            "",
            "## The exported model",
            "",
            f"`{export['file']}` gives the same result as the PyTorch checkpoint on"
            f" {export['pictures']} held-out pictures: largest difference in any score"
            f" {export['max_difference']:.1e}, same class on {100 * export['same_pixels']:.4f} %"
            " of the pixels. It is read with `yard_perception.ground` (`letterbox`, `decode`)."
            " It is not compiled for the Hailo.",
        ]
    if meta.get("files"):
        out += ["", "## Files", ""] + [f"- {label}: `{path}`" for label, path in meta["files"]]
    return "\n".join(out) + "\n"
