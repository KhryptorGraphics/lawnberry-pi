#!/usr/bin/env python3
"""Record, count and score the detector's approach tests: is a person, a pet, a cord seen in time?

The operator's page is docs/runbooks/detector-approach-tests.md. The camera is pushed on a cart past
subjects that stand on marked spots. Every picture carries the RTK position it was taken at, so the
distance and the direction to each spot are known, and every later model is scored on the same
recordings.

On the Pi, in this order (only ``mark`` and ``record`` read the position; nothing moves the mower):

    approach_passes.py setup 2.10 0.25 1.50 25          # see below
    approach_passes.py mark A                           # the antenna stands right above spot A
    approach_passes.py record A=person B1-B2=wire C=pet # one round, until Ctrl-C, then the count
    approach_passes.py record --clean                   # nobody and nothing in view: false stops
    approach_passes.py record --training B1-B2=wire     # pictures to learn from, never scored
    approach_passes.py count                            # everything recorded so far

``setup`` takes metres and degrees: camera to front edge (on the mower), antenna ahead of the camera
(on the cart), lens above the ground, lens tilted down. ``B1-B2=wire`` is a cord laid straight from
one marked spot to another: its distance is that of its nearest point, not of its middle.

Where the recordings are (on the Pi for the chip, elsewhere with --folder for a float model):

    approach_passes.py score --backend hef|onnx --model FILE [--spec JSON] --out REPORT.json

A pass is one approach of the front edge from more than 5 m to 2 m or less. It is seen in time when
the model reports the subject's class, at its deployed confidence and where the subject is, in a
picture taken from 3 m down to 1 m or to the closest point. Where matters: somebody else in the
picture, such as a driver in front of the camera, must not count as the subject, nor a power line as
the cord. Only pictures between two RTK fixed positions count.

Rounds recorded with ``--training`` are labelled by ``workshop/label_recordings.py``. They never
count here: a model must not be examined on the pictures it has learned from.

A verdict needs 150 passes of person, pet and wire, and 30 of any other class that was recorded,
over 3 spots and from two directions. The clean lawn needs 30 minutes, with at most one false stop
(any hard-stop class) per 10 minutes. Of both, one day counts for at most a fifth, so it takes five
days. With less, a result is ``pending``, never passed. Exit codes: 0 everything passed,
1 something failed, 2 usage or input error, 3 nothing failed but something is still pending.
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import itertools
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FOLDER = Path(os.getenv("LAWNBERRY_DATA_DIR") or "/apps/lawnberry-pi/data") / "yard_frames"
GPS_URL = "http://127.0.0.1:8081/api/v2/sensors/gps/status"
SITE = "approach_site.json"  # beside the recordings: the marked spots and the set-up
NOTE = "approach.json"  # in each recording: what stood where, with the site as it was then
CAMERA = "stereo_left"  # the eye the Hailo detector looks through

FAR_M, NEAR_M, REACH_M, CLOSE_M = 5.0, 3.0, 2.0, 1.0
HFOV_DEG = 90.0  # across the picture, from the camera's listing; not measured
PICTURE = 1280, 960  # one eye of the stereo camera
ASIDE_DEG = 12.0  # how far the middle of a box may be from the direction of the spot
OFF_DEG = 4.0  # how far a computed line may be off in the picture: the nod of the cart, the heading
LEARN_FROM_M = 8.0  # a training picture shows its subject when it is no farther from the camera
MIN_PICTURES = 3  # fewer pictures of one approach say nothing about the detector
MAX_FIX_GAP_S = 2.5  # a position is read between two fixes no farther apart than this
PAUSE_S = 10.0  # without a usable picture for this long, the approach (or the false stop) is over
SEARCHED = 20  # so many pictures of a round are searched for its cord: about half a second each
MAX_SPEED_MPS = 3.0  # a distance that changes faster is a change of direction, not an approach
HEADING_STEP_M = 0.3  # travel that tells the direction from centimetre positions
MARK_FIXES, MARK_SPREAD_M = 8, 0.05
SAME_SPOT_M = 1.0  # two pegs closer together are one spot
LINE_M = 5.0  # between the two pegs of a cord
LINES_M = 1.0  # between two cords: closer together, a picture does not tell which is which
COVERED = 20  # of 255: a covered lens gives noise, its brightest hundredth measured at 7

DAYS, SPOTS, DIRECTIONS_DEG = 5, 3, 120.0
PASSES_HARD_STOP, PASSES_OTHER = 150, 30
CLEAN_MINUTES, MINUTES_PER_FALSE_STOP = 30.0, 10.0
NOT_STAGED = {"child", "wildlife"}  # measured on labelled photos

# What ``setup`` takes, in its order. A mixed-up order must not move every distance.
MEASURED = {
    "camera_to_front_m": ("camera to front edge", -0.5, 5.0),
    "antenna_ahead_m": ("antenna ahead of the camera", -3.0, 3.0),
    "camera_height_m": ("lens above the ground", 0.2, 3.0),
    "camera_tilt_deg": ("degrees the lens looks down", 0.0, 80.0),
}

# What a training round can teach without anybody drawing a box (workshop/label_recordings.py).
LINES = {"wire", "rope", "hose"}  # laid straight between two spots, they are followed
#: On one spot: of the boxes both labelling models draw at a known point, at least 8 in 10 were
#: right (1,715 photos with one such thing). Rocks (75 %), planters (59 %) and hedges are not here.
TEACHABLE = {
    *("person", "pet", "ball", "bicycle", "bin", "bucket", "droppings", "furniture", "glass"),
    *("hose", "pole", "sign", "tool", "toy", "trash", "umbrella", "wheelbarrow"),
}

XY = tuple[float, float]
Place = tuple[XY, XY]  # the two ends of what lies there; one spot twice for what stands on it


class InputError(Exception):
    """A command, the site or a recording cannot be used; the message says what to do."""


def seconds(stamp: str) -> float:
    at = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    return (at if at.tzinfo else at.replace(tzinfo=UTC)).timestamp()


def metres(latitude: float, longitude: float, origin: XY) -> XY:
    """East and north of ``origin`` (latitude, longitude); exact to millimetres over a yard."""
    east = math.radians(longitude - origin[1]) * math.cos(math.radians(origin[0]))
    return east * 6_371_000, math.radians(latitude - origin[0]) * 6_371_000


def save(path: Path, body: dict) -> None:
    """Owner-only: these files say where the yard is."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600)
    path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")


def detector_classes() -> dict[str, int]:
    """Every class of the detector with its tier (1: the mower must stop)."""
    sys.path.insert(0, str(REPO))
    from workshop.classes import CLASSES

    return {c.name: c.tier for c in CLASSES}


# --- on the Pi: the site and the recording -----------------------------------------------------


def read_position(url: str) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            return json.load(resp).get("last_reading") or {}
    except (OSError, ValueError) as exc:
        raise InputError(
            f"the backend does not answer at {url} ({exc}): is lawnberry-backend running?"
        ) from exc


def average_spot(readings: list[dict]) -> dict:
    """The mean of the RTK fixed readings; refused when there are few or the antenna moved."""
    fixed = {r["timestamp"]: r for r in readings if r.get("rtk_status") == "RTK_FIXED"}
    if len(fixed) < MARK_FIXES:
        states = ", ".join(sorted({str(r.get("rtk_status")) for r in readings})) or "nothing"
        raise InputError(
            f"{len(fixed)} RTK fixed positions, {MARK_FIXES} needed (the receiver says {states}): "
            "wait for RTK_FIXED and mark again"
        )
    lat = sum(r["latitude"] for r in fixed.values()) / len(fixed)
    lon = sum(r["longitude"] for r in fixed.values()) / len(fixed)
    off = (metres(r["latitude"], r["longitude"], (lat, lon)) for r in fixed.values())
    spread = max(math.hypot(*d) for d in off)
    if spread > MARK_SPREAD_M:
        raise InputError(f"the position moved {spread:.2f} m: hold the antenna still, mark again")
    return {"latitude": lat, "longitude": lon, "spread_m": round(spread, 3)}


def nearest(place: Place, point: XY) -> XY:
    """The point of ``place`` that is nearest to ``point``."""
    (x0, y0), (x1, y1) = place
    along, up = x1 - x0, y1 - y0
    if not (length2 := along**2 + up**2):
        return place[0]
    share = ((point[0] - x0) * along + (point[1] - y0) * up) / length2
    share = min(1.0, max(0.0, share))
    return x0 + share * along, y0 + share * up


def read_site(folder: Path) -> dict:
    path = folder / SITE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"spots": {}}


def between(a: dict, b: dict) -> float:
    """Metres between two marked spots."""
    return math.hypot(*metres(b["latitude"], b["longitude"], (a["latitude"], a["longitude"])))


def points(place: Place) -> Iterator[XY]:
    """Points at most 10 cm apart from one end of ``place`` to the other."""
    steps = max(1, math.ceil(math.dist(*place) / 0.1))
    (x0, y0), (x1, y1) = place
    return ((x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps) for i in range(steps + 1))


def gap(one: list[dict], two: list[dict]) -> float:
    """Metres between two straight lines, each given by the marked spots at its ends."""
    origin = one[0]["latitude"], one[0]["longitude"]
    (a, b), (c, d) = (
        [metres(spot["latitude"], spot["longitude"], origin) for spot in line]
        for line in (one, two)
    )
    return min(math.dist(point, nearest((c, d), point)) for point in points((a, b)))


def mark_spot(site: dict, name: str, here: dict) -> str:
    """Write down where a spot is; what to tell the operator. One place has one name."""
    for other, there in site["spots"].items():
        if other != name and (apart := between(here, there)) < SAME_SPOT_M:
            raise InputError(f"{name} is {apart:.1f} m from {other}: that is the same spot")
    was = site["spots"].get(name)
    site["spots"][name] = here
    moved = 0.0 if was is None else between(was, here)
    if moved < SAME_SPOT_M:
        return f"spot {name} is marked"
    return f"spot {name} has moved by {moved:.1f} m; rounds already recorded keep the old place"


def round_note(
    items: list[str], clean: bool, site: dict, tiers: dict[str, int], training: bool = False
) -> dict:
    """What one recording needs to know later: the site and what stands on its spots."""
    if clean and items:
        raise InputError("either name what stands where or use --clean, not both")
    if not clean and not items:
        raise InputError("name what stands on each spot (A=person), or --clean for an empty lawn")
    if set(site.get("setup", ())) != {f.name for f in fields(Setup)}:
        raise InputError("first measure the camera and the antenna: setup METRES METRES METRES DEG")
    placed, spots = {}, {}
    for item in items:
        where, _, name = item.partition("=")
        if not (where and name):
            raise InputError(f"{item!r}: write it in one piece, without spaces: A=person")
        ends = sorted(where.split("-"))  # B2-B1 is the same cord as B1-B2
        place = "-".join(ends)
        if len(ends) > 2 or len(set(ends)) < len(ends):
            raise InputError(
                f"{item!r}: one spot (A=person) or the two ends of a cord (B1-B2=wire)"
            )
        if place in placed:
            raise InputError(f"{place} is named twice")
        for spot in ends:
            if spot not in site["spots"]:
                marked = ", ".join(sorted(site["spots"])) or "none"
                raise InputError(
                    f"spot {spot} is not marked: mark {spot} (marked: {marked}; capitals count)"
                )
            spots[spot] = site["spots"][spot]
        if name in NOT_STAGED:
            raise InputError(
                f"{name} is not staged in front of the camera: it is measured on photos"
            )
        if name not in tiers:
            meant = difflib.get_close_matches(name.lower(), tiers, 1)
            hint = f": did you mean {meant[0]}?" if meant else " (workshop/classes.py)"
            raise InputError(f"{item!r}: {name} is no class{hint}")
        if len(ends) == 2 and name not in LINES:
            raise InputError(f"{item!r}: only {', '.join(sorted(LINES))} lie between two spots")
        if len(ends) == 2 and (apart := between(*(spots[s] for s in ends))) < LINE_M - 0.5:
            raise InputError(
                f"{ends[0]} and {ends[1]} are {apart:.1f} m apart: the pegs of a {name} have to "
                f"be {LINE_M:.0f} m apart or more"
            )
        if len(ends) == 1 and name == "wire":
            raise InputError(f"{item!r}: a cord lies between two spots: B1-B2=wire")
        if training and len(ends) == 1 and name not in TEACHABLE:
            how = f"lay it straight between two spots (B1-B2={name})" if name in LINES else ""
            raise InputError(
                f"{item!r}: the pictures would be thrown away, no model marks it reliably on one "
                f"spot. {how or 'These work: ' + ', '.join(sorted(TEACHABLE))}"
            )
        placed[place] = name
    lines = [place for place in placed if "-" in place]
    for one, two in itertools.combinations(lines, 2):
        if (apart := gap(*([spots[s] for s in line.split("-")] for line in (one, two)))) < LINES_M:
            raise InputError(
                f"{one} and {two} come within {apart:.1f} m of each other: keep them "
                f"{LINES_M:.0f} m apart, or a picture does not tell which is which"
            )
    note = {"setup": site["setup"], "placed": placed, "spots": spots}
    return note | {"training": True} if training else note


def covered(root: Path) -> bool:
    """Whether the first picture of a recording shows nothing but the noise of a covered lens."""
    import cv2
    import numpy as np

    end = time.monotonic() + 5
    while not (pictures := sorted((root / CAMERA).glob("*.jpg"))) and time.monotonic() < end:
        time.sleep(0.1)
    if not pictures:  # the recorder says why in its next lines
        return False
    return bool(np.percentile(cv2.imread(str(pictures[0]), cv2.IMREAD_GRAYSCALE), 99) < COVERED)


def record(folder: Path, note: dict, minutes: float) -> Path:
    """Run the yard recorder until Ctrl-C or ``minutes``; the finished recording."""
    tool = Path(__file__).with_name("capture_yard_frames.py")
    if not tool.exists():
        raise InputError(f"{tool} is missing: copy it from the main branch")
    command = [sys.executable, "-u", str(tool), "--out-root", str(folder), "--cameras", CAMERA]
    command += ["--interval", "0.2", "--dedup-bits=-1", "--minutes", str(minutes)]
    # Ctrl-C and a lost login reach the recorder too: it ends the round, then we count. Not
    # SIG_IGN: the recorder would inherit it and be deaf until it has set its own handler.
    for ending in (signal.SIGINT, signal.SIGHUP):
        signal.signal(ending, lambda *_: None)
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as recorder:
        first = recorder.stdout.readline()
        root = Path(first.rstrip("\n").rpartition(" into ")[2])
        if not (first and (root / "session.json").is_file()):
            recorder.terminate()
            raise InputError(f"the recorder did not start: {first.strip() or 'see above'}")
        save(root / NOTE, note)  # first of all: without it the recording passes for a free drive
        if covered(root):
            recorder.terminate()
            recorder.communicate()  # it still writes down that it ended
            shutil.rmtree(root)
            raise InputError("the left lens of the stereo camera sees nothing: is it covered?")
        print(f"{first.rstrip()}\nCtrl-C ends the round", flush=True)
        for line in recorder.stdout:
            print(line, end="", flush=True)
    if recorder.returncode:
        print(f"the recorder ended early (exit {recorder.returncode}): see its last line")
    return root


# --- the recordings ----------------------------------------------------------------------------


@dataclass
class Setup:
    camera_to_front_m: float  # on the mower, so that the distances are those of the deck
    antenna_ahead_m: float  # of the camera, on whatever carries both
    camera_height_m: float
    camera_tilt_deg: float  # below the horizon

    def view(self, width: int, height: int):
        """From metres on the ground to the pixels of a picture (``workshop.find_cord.View``)."""
        sys.path.insert(0, str(REPO))
        from workshop.find_cord import View

        return View(width, height, HFOV_DEG, self.camera_height_m, self.camera_tilt_deg)

    def horizon(self, width: int, height: int) -> float:
        """The row of the horizon in a picture; what ends above it does not lie on the ground."""
        focal = width / 2 / math.tan(math.radians(HFOV_DEG / 2))
        return height / 2 - focal * math.tan(math.radians(self.camera_tilt_deg))


@dataclass
class Frame:
    file: Path
    at: float
    front: XY  # the middle of the front edge
    camera: XY
    way: XY  # the direction of travel, one metre long

    def seen_from_here(self, spot: XY) -> XY:
        """Metres to the right of the camera and ahead of it."""
        east, north = spot[0] - self.camera[0], spot[1] - self.camera[1]
        ahead = east * self.way[0] + north * self.way[1]
        return east * self.way[1] - north * self.way[0], ahead

    def aside(self, spot: XY) -> float:
        """The direction of ``spot`` from the camera in degrees, right of straight ahead."""
        return math.degrees(math.atan2(*self.seen_from_here(spot)))

    def span(self, place: Place) -> XY | None:
        """The directions, left to right, of the part of ``place`` in the picture; None: no part."""
        seen = [a for p in points(place) if abs(a := self.aside(p)) <= HFOV_DEG / 2]
        return (min(seen), max(seen)) if seen else None


@dataclass
class Recording:
    name: str
    day: str
    placed: dict[str, str]  # empty: a clean lawn
    places: dict[str, Place]
    setup: Setup
    training: bool
    frames: list[Frame]


@dataclass
class Pass:
    recording: str
    day: str
    spot: str
    subject: str
    bearing_deg: float
    closest_m: float
    setup: Setup
    place: Place
    window: list[Frame]  # the pictures that decide
    seen: dict | None = None  # the first box of the subject's class on the subject
    elsewhere: bool = False  # the class was reported, but never where the subject is


@dataclass
class Clean:
    recording: str
    day: str
    minutes: float
    setup: Setup
    frames: list[Frame]
    stops: list[dict] | None = None


class Track:
    """Where the antenna was, from RTK fixed positions only."""

    def __init__(self, fixes: dict[float, XY]) -> None:
        self.at = sorted(fixes)
        self.xy = [fixes[t] for t in self.at]

    def frame(self, file: Path, t: float, setup: Setup) -> Frame | None:
        """The picture taken at ``t``; None without a fix on both sides or when standing still."""
        i = bisect_left(self.at, t)
        if not 0 < i < len(self.at) or self.at[i] - self.at[i - 1] > MAX_FIX_GAP_S:
            return None
        share = (t - self.at[i - 1]) / (self.at[i] - self.at[i - 1])
        (x0, y0), (x1, y1) = self.xy[i - 1], self.xy[i]
        x, y = x0 + share * (x1 - x0), y0 + share * (y1 - y0)
        if (came := self._step(range(i - 1, -1, -1), t, (x, y))) is None:
            return None
        way = -came[0], -came[1]
        # The step ahead halves the error of the direction; not where the cart turns on the spot.
        goes = self._step(range(i, len(self.at)), t, (x, y))
        if goes and way[0] * goes[0] + way[1] * goes[1] > math.cos(math.radians(45)):
            length = math.hypot(way[0] + goes[0], way[1] + goes[1])
            way = (way[0] + goes[0]) / length, (way[1] + goes[1]) / length
        camera = x - setup.antenna_ahead_m * way[0], y - setup.antenna_ahead_m * way[1]
        ahead = setup.camera_to_front_m
        front = camera[0] + ahead * way[0], camera[1] + ahead * way[1]
        return Frame(file, t, front, camera, way)

    def _step(self, fixes: range, t: float, here: XY) -> XY | None:
        """The direction from ``here`` to the first of ``fixes`` that is far enough away."""
        for j in fixes:
            if abs(t - self.at[j]) > PAUSE_S:
                return None
            east, north = self.xy[j][0] - here[0], self.xy[j][1] - here[1]
            if (length := math.hypot(east, north)) >= HEADING_STEP_M:
                return east / length, north / length
        return None


def read_recording(root: Path, left_out: Counter) -> Recording:
    lines = (root / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    try:
        note = json.loads((root / NOTE).read_text(encoding="utf-8"))
        rows = []
        for number, line in enumerate(lines, 1):
            try:
                rows.append(json.loads(line))
            except ValueError:
                if number < len(lines):  # only a power cut leaves a torn line, the last one
                    raise
        readings = [r["gps"] for r in rows if r["gps"]]
        fixed = [g for g in readings if g.get("rtk_status") == "RTK_FIXED"]
        origin = (fixed[0]["latitude"], fixed[0]["longitude"]) if fixed else (0.0, 0.0)
        track = Track(
            {seconds(g["timestamp"]): metres(g["latitude"], g["longitude"], origin) for g in fixed}
        )
        spots = {s: metres(p["latitude"], p["longitude"], origin) for s, p in note["spots"].items()}
        ends = {place: [spots[s] for s in place.split("-")] for place in note["placed"]}
        places = {place: (xy[0], xy[-1]) for place, xy in ends.items()}
        setup, frames = Setup(**note["setup"]), []
        for row in rows:
            at = seconds(row["source_utc"] or row["utc"])
            if (frame := track.frame(root / row["file"], at, setup)) is None:
                left_out["pictures while standing still or without an RTK fixed position"] += 1
            else:
                frames.append(frame)
        start = seconds(rows[0]["utc"]) if rows else 0.0
    except (ValueError, KeyError, TypeError) as exc:
        raise InputError(f"{root} is damaged: {exc!r}") from exc
    day = datetime.fromtimestamp(start).astimezone().strftime("%Y-%m-%d")
    frames.sort(key=lambda f: f.at)
    training = note.get("training", False)
    return Recording(root.name, day, note["placed"], places, setup, training, frames)


def approaches(frames: list[Frame], place: Place) -> list[list[tuple[float, Frame]]]:
    """Per approach the pictures with their distance, from 3 m on until 5 m are left again."""
    runs, ready, run, last = [], False, None, None
    for frame in frames:
        d = math.dist(frame.front, nearest(place, frame.front))
        if last is not None:
            dt = frame.at - last[1].at
            if dt > PAUSE_S or abs(d - last[0]) > 1.0 + MAX_SPEED_MPS * dt:
                ready, run = False, None  # a pause, or backing up: not one approach any more
        last = (d, frame)
        if d > FAR_M:
            ready, run = True, None
        elif ready and d <= NEAR_M:
            ready, run = False, []
            runs.append(run)
        if run is not None:
            run.append(last)
    return runs


def find_passes(rec: Recording, left_out: Counter) -> list[Pass]:
    found = []
    for name, subject in rec.placed.items():
        place = rec.places[name]
        for run in approaches(rec.frames, place):
            closest = min(range(len(run)), key=lambda i, run=run: run[i][0])
            if run[closest][0] > REACH_M:
                left_out[f"approaches that ended more than {REACH_M:.0f} m away"] += 1
                continue
            window = []
            for d, frame in run[: closest + 1]:
                if d < CLOSE_M:
                    break
                if d <= NEAR_M and frame.span(place):
                    window.append(frame)
            if len(window) < MIN_PICTURES:
                left_out[f"approaches with fewer than {MIN_PICTURES} pictures: go slower"] += 1
                continue
            front = window[0].front
            east, north = (b - a for a, b in zip(front, nearest(place, front), strict=True))
            bearing = math.degrees(math.atan2(east, north)) % 360
            row = (rec.name, rec.day, name, subject, bearing, run[closest][0], rec.setup)
            found.append(Pass(*row, place, window))
    return found


def in_view(rec: Recording, frame: Frame, reach_m: float = LEARN_FROM_M) -> dict[str, XY]:
    """What was placed, is near enough to learn from and in the picture: its directions."""
    seen = {}
    for name, place in rec.places.items():
        near = math.dist(frame.camera, nearest(place, frame.camera)) <= reach_m
        if near and (span := frame.span(place)):
            seen[name] = span
    return seen


def made_out(rec: Recording) -> dict[str, tuple[int, int]]:
    """Of each cord: in how many pictures it can be made out, and in how many it was looked for.

    The pictures are those that decide in a test, taken 3 m to 1 m before it, without those that
    look along the cord: too short a piece of it is in them for ``find_cord``. That knows where the
    cord lies: of an orange, yellow, red or blue one it finds nearly all there is to see, and a
    detector will hardly see it more often. With green, brown and white ones it is careful.
    """
    import cv2
    import numpy as np

    sys.path.insert(0, str(REPO))
    from workshop.find_cord import find_cord, in_sight

    found = {}
    for name, place in rec.places.items():
        if place[0] == place[1]:
            continue
        before = []
        for frame in rec.frames:
            point = nearest(place, frame.front)
            away = math.dist(frame.front, point)
            ahead = sum((b - a) * w for a, b, w in zip(frame.front, point, frame.way, strict=True))
            if CLOSE_M <= away <= NEAR_M and ahead >= away / 2 and frame.span(place):
                ends = np.array([frame.seen_from_here(end) for end in place])
                if in_sight(rec.setup.view(*PICTURE), ends):
                    before.append((frame, ends))
        hits = []
        for frame, ends in before[:: max(1, math.ceil(len(before) / SEARCHED))]:
            if (picture := cv2.imread(str(frame.file))) is not None:
                view = rec.setup.view(picture.shape[1], picture.shape[0])
                hits.append(find_cord(picture, view, ends, rec.placed[name]) is not None)
        found[name] = sum(hits), len(hits)
    return found


def show_made_out(rec: Recording) -> None:
    for name, (hits, looked) in made_out(rec).items():
        cord = f"{rec.placed[name]} {name}"
        if not looked:
            print(
                f"{cord}: no picture shows it from the side, 1 to 3 m ahead: walk toward it, "
                "not along it"
            )
            continue
        print(f"{cord}: can be made out in {hits} of {looked} pictures taken 1 to 3 m before it")
        if hits < looked / 2:
            print(
                "  That is too few to learn from. Is it straight from peg to peg, and are the\n"
                "  height and the tilt of the camera right? Then its colour or the grass hides it."
            )


def collect(roots: list[Path], left_out: Counter) -> tuple[list[Pass], list[Clean], dict[str, int]]:
    """What a model is examined on and, of the training rounds, the pictures of each subject."""
    passes, cleans, lessons = [], [], Counter()
    for root in roots:
        rec = read_recording(root, left_out)
        if rec.training:
            seen = [name for frame in rec.frames for name in in_view(rec, frame)]
            lessons.update(dict.fromkeys(rec.placed.values(), 0))
            lessons.update(rec.placed[name] for name in seen)
            if not rec.placed:
                lessons["the empty lawn"] += len(rec.frames)
        elif not rec.frames:
            left_out["rounds without one usable picture"] += 1
        elif rec.placed:
            passes += find_passes(rec, left_out)
        else:
            gaps = (b.at - a.at for a, b in zip(rec.frames, rec.frames[1:], strict=False))
            moving = sum(gap for gap in gaps if gap <= MAX_FIX_GAP_S)
            cleans.append(Clean(rec.name, rec.day, moving / 60, rec.setup, rec.frames))
    return passes, cleans, dict(lessons)


# --- the verdict -------------------------------------------------------------------------------


def interval(hits_by_day: list[tuple[int, int]]) -> XY:
    """95 % Wilson interval of (seen, passes) per day, wider when the days disagree."""
    n = sum(total for _, total in hits_by_day)
    rate = sum(hits for hits, _ in hits_by_day) / n
    days, plain = len(hits_by_day), n * rate * (1 - rate)
    if days > 1 and plain:
        between = sum((hits - rate * total) ** 2 for hits, total in hits_by_day)
        n /= max(1.0, between * days / (days - 1) / plain)
    z2 = 1.96**2
    middle, half = rate + z2 / (2 * n), math.sqrt(z2 * (rate * (1 - rate) + z2 / (4 * n)) / n)
    return (middle - half) / (1 + z2 / n), (middle + half) / (1 + z2 / n)


def judge_class(passes: list[Pass], tier: int, gate: float | None) -> dict:
    """The row of one class; with ``gate`` (the passes are scored) also its rate and verdict."""
    need = PASSES_HARD_STOP if tier == 1 else PASSES_OTHER
    days: dict[str, list[Pass]] = defaultdict(list)
    for p in passes:
        if len(days[p.day]) < need // DAYS:
            days[p.day].append(p)
    kept = [p for day in days.values() for p in day]
    spots = {p.spot for p in kept}
    turn = max(
        (abs((a.bearing_deg - b.bearing_deg + 180) % 360 - 180) for a in kept for b in kept),
        default=0.0,
    )
    missing = []
    if len(kept) < need:
        missing.append(f"{need - len(kept)} more approaches, at most {need // DAYS} a day")
    if len(spots) < SPOTS:
        missing.append(f"{SPOTS - len(spots)} more spots")
    if turn < DIRECTIONS_DEG:
        missing.append("approaches from the other side")
    row = {"counted": len(kept), "needed": need, "spots": sorted(spots), "missing": missing}
    row["days"] = {day: len(kept_that_day) for day, kept_that_day in sorted(days.items())}
    if gate is not None:
        row |= {"gate": gate, "verdict": "pending"}
        if kept:
            row["rate"] = sum(p.seen is not None for p in kept) / len(kept)
            row["interval"] = interval(
                [(sum(p.seen is not None for p in day), len(day)) for day in days.values()]
            )
            row["missed"] = [str(p.window[0].file) for p in kept if p.seen is None]
        if not missing:
            row["verdict"] = "passed" if row["rate"] >= gate else "failed"
    return row


def judge_clean(cleans: list[Clean], scored: bool) -> dict:
    minutes: dict[str, float] = defaultdict(float)
    for c in cleans:
        minutes[c.day] += c.minutes
    a_day = CLEAN_MINUTES / DAYS
    counted = sum(min(a_day, m) for m in minutes.values())
    missing = []
    if counted < CLEAN_MINUTES:
        more = math.ceil(CLEAN_MINUTES - counted)
        missing.append(f"{more} more minutes, at most {a_day:.0f} a day")
    row = {"minutes": round(counted, 1), "needed": CLEAN_MINUTES, "missing": missing}
    row["days"] = {day: round(m, 1) for day, m in sorted(minutes.items())}
    if scored:
        row["false_stops"] = [stop for c in cleans for stop in c.stops or []]
        few = len(row["false_stops"]) <= sum(minutes.values()) / MINUTES_PER_FALSE_STOP
        row["verdict"] = "pending" if missing else "passed" if few else "failed"
    return row


def judge(
    passes: list[Pass], cleans: list[Clean], tiers: dict[str, int], gates: dict[int, float] | None
) -> tuple[dict[str, dict], dict]:
    """The row of every class that was recorded or must be, and the clean lawn's."""
    must = [name for name, tier in tiers.items() if tier == 1 and name not in NOT_STAGED]
    names = must + sorted({p.subject for p in passes} - set(must))
    rows = {}
    for name in names:
        mine = [p for p in passes if p.subject == name]
        rows[name] = judge_class(mine, tiers[name], gates[tiers[name]] if gates else None)
    return rows, judge_clean(cleans, gates is not None)


def show(rows: dict[str, dict], clean: dict) -> None:
    def ending(row: dict) -> str:
        days = ", ".join(f"{day}: {n}" for day, n in row["days"].items())
        text = f" ({days})" if days else ""
        if "verdict" in row:
            text += f": {row['verdict'].upper()}"
        return text + (f"; still needed: {', '.join(row['missing'])}" if row["missing"] else "")

    for name, row in rows.items():
        line = f"{name}: {row['counted']} of {row['needed']} approaches"
        if "rate" in row:
            low, high = row["interval"]
            line += f", {row['rate']:.1%} seen in time ({low:.1%} to {high:.1%})"
            line += f", {row['gate']:.0%} needed"
        print(line + ending(row))
    line = f"clean lawn: {math.floor(clean['minutes'])} of {clean['needed']:.0f} minutes"
    if "false_stops" in clean:
        line += f", {len(clean['false_stops'])} false stops"
    print(line + ending(clean))


def show_left_out(left_out: Counter) -> None:
    for what, number in left_out.items():
        print(f"not counted: {number} {what}")


def column_aside(x: float, width: int) -> float:
    """The direction of a column of the picture in degrees, right of straight ahead."""
    share = 2 * x / width - 1  # -1 at the left edge of the picture, 1 at the right
    return math.degrees(math.atan(share * math.tan(math.radians(HFOV_DEG / 2))))


def on_subject(box: dict, frame: Frame, place: Place, view) -> bool:
    """Whether a box shows what lies at ``place``.

    The middle of the box is in the direction of the spot. Of a cord the middle says nothing: across
    the picture it is straight ahead, wherever the cart passes. Its box has to hold a piece of the
    computed line, no farther away than a cord can be made out.
    """
    import numpy as np

    if not box["on_ground"]:
        return False
    if place[0] == place[1]:
        return abs(box["aside_deg"] - frame.aside(place[0])) <= ASIDE_DEG
    line, far = view.pixels(np.array([frame.seen_from_here(point) for point in points(place)]))
    off = view.focal * math.tan(math.radians(OFF_DEG))
    x0, y0, x1, y1 = box["bbox"]
    held = (line >= (x0 - off, y0 - off)) & (line <= (x1 + off, y1 + off))
    return bool((held.all(1) & (far <= LEARN_FROM_M)).any())


async def look(
    a: argparse.Namespace, passes: list[Pass], cleans: list[Clean], tiers: dict[str, int]
) -> dict:
    """Run the model on the pictures that decide: what it saw goes into the passes and cleans."""
    sys.path[:0] = [str(REPO), str(REPO / "scripts")]
    import eval_detector as ed

    try:
        spec = ed._load_spec(a)
        unknown = sorted({p.subject for p in passes} - set(spec.class_names))
        if unknown:
            raise InputError(f"this model has no class {', '.join(unknown)}")
        async with ed._backend(a, spec) as backend:

            async def boxes(file: Path, wanted: set[str], setup: Setup) -> tuple[list[dict], XY]:
                rgb = ed._read_rgb(file)
                high, wide = rgb.shape[:2]
                found, _ = await backend.predict(rgb)
                rows = []
                for b in found:
                    if b["class"] in wanted:
                        x0, _, x1, bottom = b["bbox"]
                        row = {"file": str(file), **b}
                        row["aside_deg"] = round(column_aside((x0 + x1) / 2, wide), 1)
                        row["on_ground"] = bottom > setup.horizon(wide, high)
                        rows.append(row)
                return rows, (wide, high)

            for p in passes:
                for frame in p.window:
                    found, size = await boxes(frame.file, {p.subject}, p.setup)
                    view = p.setup.view(*size)
                    there = [b for b in found if on_subject(b, frame, p.place, view)]
                    if there:
                        p.seen, p.elsewhere = there[0], False
                        break
                    p.elsewhere = p.elsewhere or bool(found)
            hard_stops = {name for name, tier in tiers.items() if tier == 1}
            for c in cleans:
                c.stops, last = [], -math.inf
                for frame in c.frames:
                    found, _ = await boxes(frame.file, hard_stops, c.setup)
                    if found:
                        if frame.at - last > PAUSE_S:
                            c.stops.append(found[0])
                        last = frame.at
    except ed.SetupError as exc:
        raise InputError(f"the model did not run: {exc}") from exc
    return {"backend": a.backend, "tag": spec.tag, "conf": spec.conf_threshold}


def score(a: argparse.Namespace, roots: list[Path], tiers: dict[str, int]) -> int:
    from workshop.classes import RECALL_GATE

    left_out: Counter = Counter()
    passes, cleans, _ = collect(roots, left_out)
    model = asyncio.run(look(a, passes, cleans, tiers))
    if elsewhere := sum(p.elsewhere for p in passes):
        left_out["approaches as seen: the class was reported only away from the spot"] = elsewhere
    rows, clean = judge(passes, cleans, tiers, RECALL_GATE)
    show(rows, clean)
    show_left_out(left_out)
    body = {"schema": "approach-passes/1", "model": {"file": a.model, **model}}
    body |= {"classes": rows, "clean_lawn": clean}
    body["passes"] = [
        {"recording": p.recording, "spot": p.spot, "subject": p.subject, "seen": p.seen}
        | {"closest_m": round(p.closest_m, 2), "first_picture": str(p.window[0].file)}
        | {"elsewhere": p.elsewhere}
        for p in passes
    ]
    save(a.out, body)
    verdicts = {row["verdict"] for row in (*rows.values(), clean)}
    return 1 if "failed" in verdicts else 3 if "pending" in verdicts else 0


def count(roots: list[Path], tiers: dict[str, int]) -> None:
    left_out: Counter = Counter()
    passes, cleans, lessons = collect(roots, left_out)
    if passes or cleans or not lessons:
        show(*judge(passes, cleans, tiers, None))
    for subject, number in sorted(lessons.items()):
        print(f"to learn from: {number} pictures of {subject}")
    if lessons and not all(lessons.values()):
        print(
            "the cart has to move, and what you name has to come within "
            f"{LEARN_FROM_M:.0f} m in front of the camera"
        )
    show_left_out(left_out)


def other_setups(roots: list[Path], setup: dict) -> int:
    """How many rounds were recorded with another camera position than today's."""
    notes = (json.loads((root / NOTE).read_text(encoding="utf-8")) for root in roots)
    seen = {f.name for f in fields(Setup)} - {"antenna_ahead_m"}
    return sum(any(note["setup"].get(k) != setup.get(k) for k in seen) for note in notes)


def run(a: argparse.Namespace) -> int:
    site = read_site(a.folder)
    if a.command == "setup":
        setup = Setup(a.camera_to_front, a.antenna_ahead, a.camera_height, a.camera_tilt)
        for name, (what, low, high) in MEASURED.items():
            if not low <= (value := getattr(setup, name)) <= high:
                order = ", ".join(what for what, _, _ in MEASURED.values())
                raise InputError(f"{what}: {value} is not {low} to {high}. The order is: {order}")
        save(a.folder / SITE, site | {"setup": vars(setup)})
        ahead = a.camera_to_front - a.antenna_ahead
        print(f"the front edge counts as {ahead:.2f} m ahead of the antenna")
        return 0
    if a.command == "mark":
        if not a.spot.isalnum():
            raise InputError(
                f"{a.spot!r}: a spot is named with letters and digits only, such as B2"
            )
        readings, end = [], time.monotonic() + 15
        while time.monotonic() < end:
            readings.append(read_position(a.gps_url))
            time.sleep(0.5)
        said = mark_spot(site, a.spot, average_spot(readings))
        save(a.folder / SITE, site)
        print(said)
        return 0
    tiers = detector_classes()
    if a.command == "record":
        note = round_note(a.items, a.clean, site, tiers, a.training)
        state = read_position(a.gps_url).get("rtk_status")
        if state != "RTK_FIXED":
            says = f"the position is {state}" if state else "the receiver gives no position"
            raise InputError(f"{says}: without RTK_FIXED nothing would count")
        root = record(a.folder, note, a.minutes)
        print("\nThis round:")
        count([root], tiers)
        show_made_out(read_recording(root, Counter()))
        print("\nEverything so far:")
    roots = sorted(note.parent for note in a.folder.glob(f"*/{NOTE}"))
    if others := other_setups(roots, site.get("setup", {})):
        print(f"{others} rounds were recorded with another set-up than today's; they count too")
    if a.command == "score":
        return score(a, roots, tiers)
    count(roots, tiers)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("setup", help="where the camera and the antenna are")
    setup.add_argument("camera_to_front", type=float, help="on the mower: metres to its front edge")
    setup.add_argument("antenna_ahead", type=float, help="on the cart: metres ahead of the camera")
    setup.add_argument("camera_height", type=float, help="metres from the ground to the lens")
    setup.add_argument("camera_tilt", type=float, help="degrees the lens looks down")
    mark = sub.add_parser("mark", help="the antenna stands right above this spot")
    mark.add_argument("spot")
    rec = sub.add_parser("record", help="record one round, then count")
    rec.add_argument("items", nargs="*", metavar="SPOT=CLASS or END-END=CLASS")
    rec.add_argument("--clean", action="store_true", help="nobody and nothing is in view")
    rec.add_argument("--training", action="store_true", help="pictures to learn from, not a test")
    rec.add_argument("--minutes", type=float, default=0.0, help="stop by itself (0: Ctrl-C)")
    tally = sub.add_parser("count", help="what is recorded and what is still needed")
    scoring = sub.add_parser("score", help="run a model on the recordings and decide")
    scoring.add_argument("--backend", choices=("hef", "onnx"), required=True)
    scoring.add_argument("--model", required=True)
    scoring.add_argument("--spec")
    scoring.add_argument("--out", type=Path, required=True)
    for p in (setup, mark, rec, tally, scoring):
        p.add_argument("--folder", type=Path, default=FOLDER, help="where the recordings are")
    for p in (mark, rec):
        p.add_argument("--gps-url", default=GPS_URL)
    a, extra = ap.parse_known_args(argv)
    if extra:
        ap.error(f"{' '.join(extra)}: options such as --training go before the spots")
    try:
        return run(a)
    except (InputError, OSError) as exc:
        print(f"approach_passes: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
