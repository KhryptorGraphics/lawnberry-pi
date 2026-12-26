"""Label this mower's own pictures for the cut-line network, from where it drove and cut.

Input: recordings of the capture recorder (``backend/src/services/capture_service.py``), copied to
``DATA/captures`` with the ``trial.json`` that ``scripts/field_trial_results.py`` keeps beside each.
Run from the repo root in the ``training`` environment (``docs/gpu-machines.md``)::

    python -m workshop.cutline_autolabel mon-1+mon-2 thu-1 --data DATA --out CACHE/mower

``mon-1+mon-2`` are two recordings of the SAME growth, oldest first: what the first cut is still cut
in the second. Between them, and before the first, nothing may have been mown without a recording.
The last growth given is the validation one. ``OUT`` is a source as ``workshop.train_cutline
prepare`` caches them (``x.npy``, ``y.npy``, ``rows.jsonl``, ``done``), with ``report.json`` and
``sheet.jpg``: look at the sheet before anything is trained on it.

The rule. Every cell of the 40 x 40 grid is placed on the ground with the camera's geometry
(``backend/src/nav/camera_ground.py``), the RTK position and the recorded heading at the time the
picture was taken. It is ``cut`` when all of it was under the deck with the blade on before, and
``uncut`` when all of it is mown later and was not before. Everything else is ``IGNORE``:

- nearer to a strip's edge than the errors allow (``Errors``: position, offsets, heading, time,
  mount), or so far away that they allow more than half a metre;
- grass that taller grass in front of it may hide; the mower itself in the picture;
- ground that is not lawn on the map, and all that lies behind it: something there may stand up;
- lawn that no recording shows being mown. ``not_grass`` is never given: the track cannot show it.

A person, a toy or a pile of clippings on the lawn is not in the track. Keep the lawn empty while
recording, and take out what the sheet shows (``--skip``). Drawn pictures are refused: a recording
made in simulation is no training data.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

from backend.src.nav.camera_ground import CameraConfig, Mount, ground_points
from backend.src.nav.mower_outline import MowerOutline
from scripts.field_trial_results import (
    InputError,
    Lawn,
    Unusable,
    find,
    kept_with,
    read_recording,
    read_rows,
)

from .cutline_data import CUT, IGNORE, UNCUT, mower_pixels

REPO = Path(__file__).resolve().parents[1]
SIZE, GRID = 320, 40
CELL_M = 0.025  # of the ground raster
LEVEL_M, LEVELS = 0.05, 11  # ignore bands of 0 to 0.5 m; a point that needs a wider one is too far
GAP_S = 1.0  # positions farther apart in time are not joined
SPIN_UP_S, RUN_DOWN_S = 3.0, 10.0  # a blade surely cuts after, and may still cut until
FRAME_STEP_M = 0.3  # driven between two labelled pictures
MIN_SPEED_MPS, MAX_TURN_DPS = 0.15, 5.0
COURSE_M = 1.0  # of track before and after a picture, to check the heading against
MIN_CELLS = 40  # labelled cells a picture must have
VAL_SHARE, VAL_GAP_M = 0.3, 1.0  # the end of the yard kept for validation, and the strip between
OPEN_M = 0.25  # what is not lawn is taken this much wider when it may stand in the way
SHEET = 24

HIDDEN, FAR = "the mower itself", "too far, or no ground"
CLOSED, NEVER, EDGE = "not lawn, or behind it", "not seen being mown", "near an edge"


@dataclass(frozen=True)
class Errors:
    """How wrong each measurement may be. The ignore band is the root of the sum of their squares.
    ``docs/alta-cutline.md`` has the share of wrong labels this gives."""

    position_m: float = 0.03  # RTK fixed
    offset_m: float = 0.10  # antenna, deck and camera on the mower, by tape
    heading_deg: float = 2.0  # also how far heading and track may disagree
    time_s: float = 0.10  # between the picture and the position
    tilt_deg: float = 0.7  # camera pitch and roll, and ground that is not flat
    height_m: float = 0.03
    grass_m: float = 0.15  # tall grass hides this much times distance / camera height behind it


# --- one recording -----------------------------------------------------------------------------


@dataclass
class Drive:
    """The turning point's track: arrays over the RTK fixes that have a heading."""

    name: str
    folder: Path
    t: np.ndarray
    xy: np.ndarray
    heading: np.ndarray  # radians clockwise from north, unwrapped
    joined: np.ndarray  # [i]: fix i and i + 1 belong together
    surely_on: np.ndarray
    maybe_on: np.ndarray
    pictures: list[tuple[float | None, str]]  # when it was taken, its file
    start: float = 0.0  # added to t: the recordings of one growth, one after the other


def fix_times(seen: np.ndarray, read_at: list[str]) -> np.ndarray:
    """When each fix was read, on the recorder's clock. The rows repeat a reading at 10 Hz, so a
    row may be 0.1 s younger; the smallest lag within half a minute is the offset of the clocks."""
    utc = np.array([datetime.fromisoformat(r).timestamp() for r in read_at])
    lag = seen - utc
    low, high = np.searchsorted(seen, seen - 30), np.searchsorted(seen, seen + 30)
    return utc + np.array([lag[a:b].min() for a, b in zip(low, high, strict=True)])


def read_drive(data: Path, run: str, lawn: Lawn, outline: MowerOutline, by_hand: bool) -> Drive:
    folder = find(data, run)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("simulated") is not False or manifest["sources"]["camera"] == "injected":
        raise Unusable("it does not say that it was made on the mower, not in simulation")
    rec = read_recording(folder)
    fixes = [f for i, f in enumerate(rec.fixes) if i == 0 or f[1] != rec.fixes[i - 1][1]]
    state = [(t, r["heading"]) for t, r in zip(rec.state.t, rec.state.rows, strict=True)]
    state = [(t, h) for t, h in state if h is not None]
    if len(fixes) < 2 or len(state) < 2:
        raise Unusable("it has no RTK fixed positions with a fresh correction age, or no heading")
    t = fix_times(np.array([f[0] for f in fixes]), [f[1] for f in fixes])
    at, heading = np.array([s[0] for s in state]), np.unwrap(np.radians([s[1] for s in state]))
    after = np.searchsorted(at, t).clip(1, len(at) - 1)
    ok = (at[after] - at[after - 1] <= GAP_S) & (t >= at[0]) & (t <= at[-1])
    ok &= np.append(True, np.diff(t) > 0)
    t, fixes = t[ok], [f for f, good in zip(fixes, ok, strict=True) if good]
    turned = np.interp(t, at, heading)
    place = [
        outline.turning_point(lat, lon, math.degrees(h))
        for (_, _, lat, lon), h in zip(fixes, turned, strict=True)
    ]
    on = np.array([bool(r["blade"]) for r in rec.commands.rows])
    if by_hand:
        surely = maybe = np.ones(len(t), bool)
    else:
        if not on.any():
            raise Unusable("the blade was never commanded on (engaged by hand: --blade-by-hand)")
        ct = np.array(rec.commands.t)
        changed = np.flatnonzero(np.append(True, on[1:] != on[:-1]))
        since = ct[changed[np.searchsorted(changed, np.arange(len(ct)), "right") - 1]]
        row = (np.searchsorted(ct, t, "right") - 1).clip(0)
        known = (t >= ct[0]) & (t - ct[row] <= GAP_S)
        running = np.array([rec.state.at(x).get("engine") == "running" for x in t])
        surely = known & on[row] & (t - since[row] >= SPIN_UP_S) & running
        maybe = ~known | on[row] | ((t - since[row] < RUN_DOWN_S) & (changed[0] < row))
    camera = read_rows(folder / "camera.jsonl")
    return Drive(
        name=run,
        folder=folder,
        t=t,
        xy=np.array([lawn.metres(*p) for p in place]),
        heading=turned,
        joined=np.append(np.diff(t) <= GAP_S, False),
        surely_on=surely,
        maybe_on=maybe,
        pictures=[
            (None if r.get("cap_ms") is None else r["cap_ms"] / 1e3 - rec.zero_ns / 1e9, r["path"])
            for r in camera
        ],
    )


def picture_size(folder: Path) -> tuple[int, int]:
    row = read_rows(folder / "camera.jsonl")[0]
    return row["w"], row["h"]


# --- the ground --------------------------------------------------------------------------------


class Ground:
    """When each piece of the yard was mown in one growth, seconds, on a raster.

    ``sure``: the first time it was surely mown (inf: never); ``maybe``: the first time it may have
    been. What is not lawn has neither."""

    def __init__(self, lawn: Lawn) -> None:
        x0, y0, x1, y1 = lawn.yard.bounds
        self.origin = np.array([x0 - 1.0, y0 - 1.0])
        self.shape = (math.ceil((y1 - y0 + 2) / CELL_M), math.ceil((x1 - x0 + 2) / CELL_M))
        self.lawn = np.zeros(self.shape, np.uint8)
        green = lawn.yard.difference(lawn.bed)
        for part in getattr(green, "geoms", [green]):
            rings = [part.exterior, *part.interiors]
            cv2.fillPoly(self.lawn, [self._pixels(np.array(r.coords)) for r in rings], 1, shift=4)
        self.whole = [np.full(self.shape, np.inf, np.float32) for _ in range(2)]
        self.maybe = np.full(self.shape, np.inf, np.float32)

    def _pixels(self, xy: np.ndarray) -> np.ndarray:
        return np.round(((xy - self.origin) / CELL_M - 0.5) * 16).astype(np.int32)

    def _paint(self, raster: np.ndarray, corners: np.ndarray, t: float) -> None:
        hull = cv2.convexHull(self._pixels(corners))
        cv2.fillConvexPoly(raster, hull, float(t), shift=4)

    def mow(self, drives: list[Drive], outline: MowerOutline) -> None:
        """Paint the deck along every drive, the latest first, so that the earliest time stays.

        Where along the mower the blades are is not measured, only that it is between the drive
        wheels and the front end: surely mown is what a blade at either end would have mown."""
        half, front = outline.cutting_width_m / 2, outline.sides[0]
        for drive in reversed(drives):
            ahead = np.stack([np.sin(drive.heading), np.cos(drive.heading)], axis=-1)
            side = half * np.stack([-ahead[:, 1], ahead[:, 0]], axis=-1)
            t = drive.t + drive.start
            for i in range(len(t) - 2, -1, -1):
                pair = [i, i + 1]
                lines = [drive.xy[pair] + d * ahead[pair] for d in (0.0, front)]
                decks = [np.concatenate([line - side[pair], line + side[pair]]) for line in lines]
                if drive.joined[i]:
                    if drive.surely_on[pair].all():
                        for raster, deck in zip(self.whole, decks, strict=True):
                            self._paint(raster, deck, t[i + 1])
                    if drive.maybe_on[pair].any():
                        self._paint(self.maybe, np.concatenate(decks), t[i])
                elif drive.maybe_on[pair].any():  # it may have mown anywhere it could get to
                    reach = max(0.8 * (t[i + 1] - t[i]), math.dist(*drive.xy[pair])) / 2
                    middle = self._pixels(drive.xy[pair].mean(axis=0))
                    radius = round((reach + front + half) / CELL_M * 16)
                    cv2.circle(self.maybe, middle.tolist(), radius, float(t[i]), -1, shift=4)

    def widen(self) -> None:
        """For each ignore band: the latest sure and the earliest possible mowing within it."""
        self.sure = np.maximum(*self.whole)
        self.sure[self.lawn == 0] = np.inf
        self.maybe[self.lawn == 0] = -np.inf
        self.latest = np.empty((LEVELS, *self.shape), np.float32)
        self.earliest = np.empty_like(self.latest)
        self.latest[0], self.earliest[0] = self.sure, self.maybe
        r = round(LEVEL_M / CELL_M)
        y, x = np.mgrid[-r : r + 1, -r : r + 1]
        disc = (x * x + y * y <= (r + 0.25) ** 2).astype(np.uint8)
        for k in range(1, LEVELS):  # disc after disc is the wider disc
            cv2.dilate(self.latest[k - 1], disc, self.latest[k], borderValue=math.inf)
            cv2.erode(self.earliest[k - 1], disc, self.earliest[k], borderValue=-math.inf)
        self.open = cv2.erode(self.lawn, disc, iterations=round(OPEN_M / LEVEL_M)) > 0

    def index(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Row and column of each point; points off the raster get its corner, which is no lawn."""
        with np.errstate(invalid="ignore"):
            cells = np.floor((xy - self.origin) / CELL_M)
            off = ~((cells >= 0) & (cells < self.shape[::-1])).all(axis=-1)
        cells = np.where(off[..., None], 0, cells).astype(np.int64)
        return cells[..., 1], cells[..., 0]


# --- one picture -------------------------------------------------------------------------------


class View:
    """Where the 40 x 40 cells are on the ground beside the mower, and how unsure that is."""

    def __init__(
        self, camera: CameraConfig, outline: MowerOutline, err: Errors, band: float
    ) -> None:
        steps = (np.arange(GRID)[:, None] + np.array([0.02, 0.34, 0.66, 0.98])).ravel() / GRID
        u, v = np.meshgrid(steps, steps)
        cells = np.stack([u, v], axis=-1).reshape(GRID, 4, GRID, 4, 2).transpose(0, 2, 1, 3, 4)
        uv = cells.reshape(GRID, GRID, 16, 2)
        self.band, self.err = band, err
        self.ground = ground_points(uv, camera)
        mount = camera.mount

        def moved(**by: float) -> np.ndarray:
            other = Mount(**{k: getattr(mount, k) + by.get(k, 0.0) for k in Mount.model_fields})
            shift = ground_points(uv, camera.model_copy(update={"mount": other})) - self.ground
            return np.linalg.norm(shift, axis=-1)

        self.far = np.linalg.norm(self.ground, axis=-1)
        self.unsure2 = (
            2 * err.position_m**2  # now, and when the strip was cut
            + (2 * err.offset_m) ** 2  # the strip beside was cut in the other direction
            + ((self.far + outline.sides[0]) * math.radians(err.heading_deg)) ** 2
            + moved(pitch_down_deg=-err.tilt_deg) ** 2  # the far side of the error
            + moved(roll_deg=err.tilt_deg) ** 2
            + moved(height_m=err.height_m) ** 2
        )
        eye = np.array([mount.forward_m, mount.left_m])
        hides = min(err.grass_m / mount.height_m, 1.0)
        # The place itself, and where the line of sight dips under the tops of tall grass.
        self.seen = [eye + (self.ground - eye) * (1 - hides * k) for k in (0.0, 0.5, 1.0)]
        self.sight = [eye + (self.ground - eye) * k for k in np.linspace(0.15, 1.0, 12)]
        mask = np.zeros((SIZE, SIZE), np.uint8)
        for outline in camera.hidden or []:
            cv2.fillPoly(mask, [np.round(np.array(outline) * SIZE).astype(np.int32)], 1)
        mask = cv2.dilate(mask, np.ones((17, 17), np.uint8))  # a cell more on every side
        self.hidden = mask.reshape(GRID, 8, GRID, 8).any(axis=(1, 3))

    def label(
        self, ground: Ground, xy: np.ndarray, heading: float, t: float, speed: float, turn: float
    ) -> tuple[np.ndarray, dict[str, int], np.ndarray]:
        """The cells, how many are ignored for which reason, and the cells' ground positions."""
        ahead = np.array([math.sin(heading), math.cos(heading)])
        left = np.array([-ahead[1], ahead[0]])

        def world(points: np.ndarray) -> np.ndarray:
            return xy + points[..., :1] * ahead + points[..., 1:] * left

        late = (speed + abs(turn) * self.far) * self.err.time_s
        need = self.band * np.sqrt(self.unsure2 + late**2) / LEVEL_M
        far = ~(need <= LEVELS - 1)  # also where there is no ground
        level = np.ceil(np.where(far, 0, need)).astype(np.int64)
        places = [(level, *ground.index(world(points))) for points in self.seen]
        cut = ~far & np.all([ground.latest[at] < t for at in places], axis=0)
        # Tall grass here is tall grass in the picture, whatever stands in front of it.
        uncut = ~far & (ground.earliest[places[0]] > t) & np.isfinite(ground.latest[places[0]])
        free = np.ones(far.shape, bool)
        for points in self.sight:
            free &= ground.open[ground.index(world(points))]
        seen = ~self.hidden & free.all(axis=-1)
        cells = np.full((GRID, GRID), IGNORE, np.uint8)
        cells[seen & cut.all(axis=-1)] = CUT
        cells[seen & uncut.all(axis=-1)] = UNCUT
        here = world(self.ground)
        never = np.isinf(ground.sure[ground.index(here)]).any(axis=-1)
        left_over, why = cells == IGNORE, {}
        for reason, where in (
            (HIDDEN, self.hidden),
            (FAR, far.any(axis=-1)),
            (CLOSED, ~free.all(axis=-1)),
            (NEVER, never),
            (EDGE, np.ones((GRID, GRID), bool)),
        ):
            why[reason] = int((left_over & where).sum())
            left_over = left_over & ~where
        return cells, why, here.mean(axis=2)


@dataclass
class Labelled:
    drive: Drive
    file: str
    t: float
    cells: np.ndarray
    span: tuple[float, float]  # the labelled ground along the yard's longer side
    split: str = "train"


@dataclass
class Tally:
    pictures: Counter = field(default_factory=Counter)  # used, or why not
    ignored: Counter = field(default_factory=Counter)


def label_drive(
    drive: Drive, ground: Ground, view: View, along, tally: Tally, step_m: float = FRAME_STEP_M
) -> list[Labelled]:
    out: list[Labelled] = []
    way = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(drive.xy, axis=0), axis=1)))
    last = -math.inf
    for t, file in drive.pictures:
        if t is None:
            tally.pictures["the time it was taken was not recorded"] += 1
            continue
        i = int(np.searchsorted(drive.t, t, "right")) - 1
        if not 0 <= i < len(drive.t) - 1 or not drive.joined[i]:
            tally.pictures["no fresh RTK position or heading"] += 1
            continue
        share = (t - drive.t[i]) / (drive.t[i + 1] - drive.t[i])
        s = way[i] + share * (way[i + 1] - way[i])
        if s - last < step_m:
            continue
        a, b = np.searchsorted(way, s - COURSE_M, "right") - 1, np.searchsorted(way, s + COURSE_M)
        if a < 0 or b >= len(way) or not drive.joined[a:b].all():
            tally.pictures["too little track around it to check the heading"] += 1
            continue
        speed = (way[b] - way[a]) / (drive.t[b] - drive.t[a])
        # One heading is noisy: the line through all of this stretch.
        turn, heading = np.polyfit(drive.t[a : b + 1] - t, drive.heading[a : b + 1], 1)
        east, north = drive.xy[b] - drive.xy[a]
        astray = abs((math.degrees(math.atan2(east, north) - heading) + 180) % 360 - 180)
        if speed < MIN_SPEED_MPS:
            tally.pictures["standing"] += 1
        elif abs(math.degrees(turn)) > MAX_TURN_DPS or math.hypot(east, north) < 1.98 * COURSE_M:
            tally.pictures["turning"] += 1
        elif astray > view.err.heading_deg:
            tally.pictures["heading and track disagree"] += 1
        else:
            last = s
            xy = drive.xy[i] + share * (drive.xy[i + 1] - drive.xy[i])
            cells, why, where = view.label(ground, xy, heading, t + drive.start, speed, turn)
            tally.ignored.update(why)
            if (cells != IGNORE).sum() < MIN_CELLS:
                tally.pictures["nothing sure in it"] += 1
                continue
            reach = where[cells != IGNORE] @ along
            tally.pictures["used"] += 1
            out.append(Labelled(drive, file, t, cells, (reach.min(), reach.max())))
    return out


# --- the source --------------------------------------------------------------------------------


def split(labelled: list[Labelled], growth_of: dict[str, int], growths: int, lawn: Lawn, along):
    """Train and validation share neither a growth nor a piece of the yard: the last growth, and
    the last ``VAL_SHARE`` of the yard along its longer side, are validation."""
    if growths < 2:
        return labelled, 0
    x0, y0, x1, y1 = lawn.yard.bounds
    low, high = sorted((np.array([x0, y0]) @ along, np.array([x1, y1]) @ along))
    edge = high - VAL_SHARE * (high - low)
    kept = []
    for item in labelled:
        if growth_of[item.drive.name] == growths - 1:
            item.split = "val"
            good = item.span[0] > edge + VAL_GAP_M / 2
        else:
            good = item.span[1] < edge - VAL_GAP_M / 2
        if good:
            kept.append(item)
    return kept, len(labelled) - len(kept)


COLOURS = {CUT: (60, 130, 255), UNCUT: (255, 140, 0)}


def drawn_on(pixels: np.ndarray, cells: np.ndarray) -> Image.Image:
    picture = pixels.astype(float)
    big = cells.repeat(8, axis=0).repeat(8, axis=1)
    for code, colour in COLOURS.items():
        picture[big == code] = 0.55 * picture[big == code] + 0.45 * np.array(colour)
    return Image.fromarray(picture.astype(np.uint8))


def sheet(chosen: list[tuple[np.ndarray, np.ndarray, str]], path: Path) -> None:
    across = 6
    board = Image.new("RGB", (across * SIZE, math.ceil(len(chosen) / across) * (SIZE + 14)))
    pen = ImageDraw.Draw(board)
    for i, (pixels, cells, name) in enumerate(chosen):
        x, y = i % across * SIZE, i // across * (SIZE + 14)
        board.paste(drawn_on(pixels, cells), (x, y + 14))
        pen.text((x + 2, y + 1), name, fill="white")
    board.save(path, quality=85)


def write_look(folder: Path, out: Path) -> Path:
    """One picture with a grid of tenths, to read the outline of the mower off."""
    files = sorted((folder / "frames").glob("*.jpg"))
    with Image.open(files[len(files) // 2]) as picture:
        look = picture.convert("RGB")
    pen = ImageDraw.Draw(look)
    for k in range(1, 10):
        x, y = k * look.width / 10, k * look.height / 10
        pen.line([(x, 0), (x, look.height)], fill="yellow")
        pen.line([(0, y), (look.width, y)], fill="yellow")
        pen.text((x + 2, 2), f"{k / 10}", fill="yellow")
        pen.text((2, y + 2), f"{k / 10}", fill="yellow")
    look.save(out / "look.jpg", quality=90)
    return out / "look.jpg"


def missing(camera: CameraConfig, outline: MowerOutline) -> list[str]:
    """What has to be measured before one cell can be labelled."""
    out = []
    if camera.intrinsics is None:
        out.append("the lens: scripts/camera_calibrate.py lens (camera.intrinsics is null)")
    if camera.mount is None:
        out.append("the camera's mount: scripts/camera_calibrate.py mount (camera.mount is null)")
    if camera.hidden is None:
        out.append(
            "the mower's own outline in the picture, read off look.jpg (camera.hidden is null; "
            "[] when none of it is in view)"
        )
    if not outline.measured:
        out.append(
            "the antenna's place: antenna_ahead_m and antenna_right_m in config/limits.local.yaml "
            "(docs/coverage-and-fence.md)"
        )
    return out


def run(a: argparse.Namespace, band: float = 1.0) -> dict:
    """``band``: the ignore bands are this much of what the errors add up to (for the tests)."""
    err, growths = Errors(), [g.split("+") for g in a.growths]
    runs = [r for growth in growths for r in growth]
    if len(set(runs)) != len(runs):
        raise InputError("a recording is named twice")
    if (a.out / "done").exists():
        raise InputError(f"{a.out} already holds a source: name another folder")
    camera = CameraConfig(**yaml.safe_load(a.config.read_text(encoding="utf-8"))["camera"])
    outline = MowerOutline.load()
    a.out.mkdir(parents=True, exist_ok=True, mode=0o700)  # the pictures show the yard
    if lacking := missing(camera, outline):
        look = write_look(find(a.data, runs[0]), a.out)
        needed = "".join(f"\n  - {what}" for what in lacking)
        raise InputError(f"not measured:{needed}\nNothing is labelled. See {look}")
    for name in runs:
        if (size := picture_size(find(a.data, name))) != tuple(camera.frame):
            raise InputError(
                f"{name} has pictures of {size[0]} x {size[1]}, the lens was calibrated for "
                f"{camera.frame[0]} x {camera.frame[1]}: another size is another lens"
            )
    # One map for all, the last one, so that every recording is in the same metres.
    kept = kept_with(read_recording(find(a.data, runs[-1])), a.data)
    lawn = Lawn(kept["zones"], kept["settings"])
    x0, y0, x1, y1 = lawn.yard.bounds
    along = np.array([1.0, 0.0]) if x1 - x0 >= y1 - y0 else np.array([0.0, 1.0])

    view, tally = View(camera, outline, err, band), Tally()
    labelled: list[Labelled] = []
    for growth in growths:
        drives: list[Drive] = []
        for name in growth:
            try:
                drive = read_drive(a.data, name, lawn, outline, name in a.blade_by_hand)
            except Unusable as exc:
                # What it mowed is unknown, so nothing of this growth can be called uncut.
                raise InputError(f"{name}: {exc}") from exc
            drive.start = drives[-1].start + drives[-1].t[-1] + 1000 if drives else 0.0
            drives.append(drive)
        ground = Ground(lawn)
        ground.mow(drives, outline)
        ground.widen()
        for drive in drives:
            labelled += label_drive(drive, ground, view, along, tally)
    skipped = {tuple(s.split(":")) for s in a.skip}
    labelled = [i for i in labelled if (i.drive.name, Path(i.file).stem) not in skipped]
    growth_of = {name: g for g, growth in enumerate(growths) for name in growth}
    labelled, straddling = split(labelled, growth_of, len(growths), lawn, along)
    return write(a, labelled, tally, straddling, err)


def write(
    a: argparse.Namespace, labelled: list[Labelled], tally: Tally, straddling: int, err: Errors
) -> dict:
    n, out = len(labelled), a.out
    cells = {s: Counter() for s in ("train", "val")}
    for item in labelled:
        cells[item.split]["cut"] += int((item.cells == CUT).sum())
        cells[item.split]["uncut"] += int((item.cells == UNCUT).sum())
        cells[item.split]["pictures"] += 1
    ignored = sum(tally.ignored.values())
    looked_at = (tally.pictures["used"] + tally.pictures["nothing sure in it"]) * GRID * GRID
    report = {
        "schema": "cutline-autolabel-1",
        "growths": a.growths,
        "cells": {s: dict(c) for s, c in cells.items()},
        "ignored_percent": round(100 * ignored / looked_at, 1) if looked_at else None,
        "ignored_why_percent": {
            why: round(100 * count / ignored, 1) for why, count in tally.ignored.most_common()
        },
        "pictures": dict(tally.pictures.most_common()),
        "pictures_across_the_split": straddling,
        "errors": vars(err),
        "notes": [],
    }
    if len(a.growths) < 2:
        report["notes"].append("one growth: nothing to validate on; record another one")
    if labelled:
        shape = (n, SIZE, SIZE, 3)
        x = np.lib.format.open_memmap(out / "x.npy", "w+", np.uint8, shape)
        shown = set(np.linspace(0, n - 1, min(n, SHEET), dtype=int).tolist())
        chosen = []
        with (out / "rows.jsonl").open("w", encoding="utf-8") as rows:
            for k, item in enumerate(labelled):
                path = item.drive.folder / item.file
                x[k] = mower_pixels(path.read_bytes(), SIZE)
                name = f"{item.drive.name}:{path.stem}"
                row = {"image": str(path), "group": item.drive.name, "split": item.split}
                rows.write(json.dumps(row) + "\n")
                if k in shown:
                    chosen.append((np.array(x[k]), item.cells, f"{name} {item.split}"))
        x.flush()
        np.save(out / "y.npy", np.stack([item.cells for item in labelled]))
        sheet(chosen, out / "sheet.jpg")
        (out / "done").write_text(f"{n}\n")
    else:
        report["notes"].append("no picture could be labelled")
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="workshop.cutline_autolabel", description=__doc__.splitlines()[0]
    )
    parser.add_argument("growths", nargs="+", metavar="RUN[+RUN...]", help="one growth each")
    parser.add_argument("--data", type=Path, required=True, help="holds captures/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=REPO / "config" / "cutline.yaml")
    parser.add_argument(
        "--blade-by-hand",
        action="append",
        default=[],
        metavar="RUN",
        help="the blade was engaged at the mower's own switch before this recording began and "
        "until after it ended: the software cannot see that",
    )
    parser.add_argument("--skip", action="append", default=[], metavar="RUN:000123")
    a = parser.parse_args(argv)
    try:
        report = run(a)
    except (InputError, Unusable, OSError) as exc:
        print(f"cutline_autolabel: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=1))
    return 0 if (a.out / "done").exists() else 1


if __name__ == "__main__":
    sys.exit(main())
