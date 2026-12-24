#!/usr/bin/env python3
"""Results of the supervised field trials, from what the capture recorder wrote on the Pi.

The operator's page is docs/runbooks/field-trials.md. Nothing here moves the mower.

    field_trial_results.py boundary SURVEY.csv      # 7.2: the saved map against surveyed points
    field_trial_results.py inject gnss_loss         # 7.3: during a recording, with the fault
    field_trial_results.py faults RUN [RUN ...] --video pi_alta_link=0.55,0.9
    field_trial_results.py mow RUN                  # 7.4: coverage, cross-track error, breaches

RUN is the name given to ``POST /api/v2/capture/start``. The first ``faults`` or ``mow`` of a
recording keeps the saved map and the settings beside it (``trial.json``): run it before either is
changed.

A verdict is ``pass``, ``FAIL`` or ``not judged``. What was not recorded never helps a pass: it
counts as not mowed, off the line and outside the fence. A FAIL needs proof too: a result that could
still be good with everything missing counted as good is ``not judged``, with the reason.

* Coverage (R27): the strip of the real cutting width under the track, while the mower drove itself
  with the blade commanded on, as a share of the mowable area: the boundary less the exclusion zones
  and the fence margin (the definition the owner chose 97 % for).
* Cross-track (R28): every 0.10 m of each planned mowing leg, how far off it the mower crossed. The
  arrival radius at both ends, where it turns, is left out. 95 % must be within 0.25 m.
* Breach: with the antenna's place measured, any part of the machine (its outline at the recorded
  heading) closer to a boundary or an exclusion zone than the fence margin. Not measured: the
  antenna closer than the fence allows a standing mower (the machine's reach and the margin).

With the antenna measured, the track is that of the point the mower turns about, as in the software.
* Faults (R29): the recording has the commands, not the levers. It can show that a stop came too
  late or not at all; a pass needs the time read from the video.

The table and the JSON file hold no position. ``trial.json``, the recording and the survey do: keep
those private. Exit codes: 0 all passed, 1 something failed, 2 usage or input error, 3 nothing
failed but something is not judged.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from backend.src.nav.fence_limits import MAX_SPEED_MPS, FenceLimits, load_limits  # noqa: E402
from backend.src.nav.fix_limits import rtk_max_correction_age_s  # noqa: E402
from backend.src.nav.mower_outline import MowerOutline  # noqa: E402
from backend.src.nav.zone_coverage import load_zones  # noqa: E402
from backend.src.safety.obstacle_stop import MANUAL_SOURCES  # noqa: E402

DATA = Path(os.getenv("LAWNBERRY_DATA_DIR") or "/apps/lawnberry-pi/data")
MAP = "map_configuration_v2.json"
KEPT = "trial.json"  # beside the recording: the map and the settings of the run
MARKS = "faults.jsonl"  # beside the recording: when each fault was injected

COVERAGE = 0.97  # R27
BOUNDARY_M, CROSS_TRACK_M, CROSS_TRACK_SHARE = 0.10, 0.25, 0.95  # R28
# R29, with the times of R25 and R26. None: the owner has signed no time for this fault.
FAULTS: dict[str, tuple[str, str, tuple[tuple[str, float | None], ...]]] = {
    "gnss_loss": ("R29", "GNSS loss", (("safe state", None),)),
    "stale_corrections": ("R29", "Stale corrections", (("safe state", None),)),
    "imu_loss": ("R29", "IMU loss", (("safe state", None),)),
    "obstacle": ("R29", "Obstacle", (("safe state", None),)),
    "halow_loss": ("R29", "HaLow loss", (("safe state", None),)),
    "pi_alta_link": ("R25", "Pi-Alta link loss", (("detected", 0.7), ("safe state", 1.2))),
    "estop": (
        "R26",
        "E-stop",
        (("relay off", 0.1), ("safe value issued", 0.1), ("levers and throttle settled", 0.5)),
    ),
}

GAP_S = 1.5  # longer without a new RTK fixed position (or another row) is a hole
JUMP_MPS = 3.0  # faster than this between two positions is a jump, not a drive
STEP_M = 0.10  # how often a planned leg is looked at
SMOOTH_M = 0.03  # centimetre noise must not widen the mowed strip
MARK_S = 0.5  # a fault is noted by hand: the mark is this uncertain
SAFE_S, WATCH_S = 1.0, 10.0  # a stop lasts this long; it is watched this long for a restart
CLOCK_STEP_S = 1.0  # a wall clock that moved more against the recorder's clock has jumped
SURVEY_GAP_M, SURVEY_POINTS = 10.0, 4  # surveyed points no farther apart than this, and at least
EPS = 1e-6

PASS, FAIL, OPEN = "pass", "FAIL", "not judged"
XY = tuple[float, float]


class InputError(Exception):
    """The command or a file cannot be used; the message says what to do."""


class Unusable(Exception):
    """A recording that proves nothing: its rows are ``not judged``, with this reason."""


@dataclass
class Row:
    ruling: str
    what: str
    limit: str = ""
    measured: str = "-"
    verdict: str = OPEN
    why: str = ""
    numbers: dict = field(default_factory=dict)


# --- the recording -------------------------------------------------------------------------------


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        raise Unusable(f"{path.name} is missing")
    rows: list[dict] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for n, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except ValueError:
            if n == len(lines):  # the recorder died in the middle of its last row
                break
            raise Unusable(f"{path.name} cannot be read at row {n}") from None
        if rows and row["t_ns"] <= rows[-1]["t_ns"]:
            raise Unusable(f"the recorder's clock runs backwards at row {n} of {path.name}")
        rows.append(row)
    if len(rows) < 2:
        raise Unusable(f"{path.name} is empty")
    return rows


class Stream:
    """Rows in force until the next one, or for ``GAP_S`` when none comes."""

    def __init__(self, rows: list[dict], zero_ns: int) -> None:
        self.rows, self.t = rows, [(r["t_ns"] - zero_ns) / 1e9 for r in rows]

    def at(self, t: float) -> dict:
        i = bisect_right(self.t, t) - 1
        return self.rows[i] if i >= 0 and t - self.t[i] <= GAP_S else {}


class Commands(Stream):
    """The lever and blade commands (what was commanded, not what moved)."""

    def __init__(self, rows: list[dict], zero_ns: int) -> None:
        super().__init__(rows, zero_ns)
        itself = False  # the last lever command off neutral was not a person's
        for row in rows:
            row["moving"] = bool(row["left"] or row["right"])
            if row["moving"]:
                itself = row["source"] not in MANUAL_SOURCES
            row["itself"] = itself

    def driving_s(self, a: float, b: float, blade: bool = False) -> float:
        """Time in [a, b] the mower may have driven itself (``blade``: and cut)."""
        if b <= a:
            return 0.0
        total = max(0.0, min(b, self.t[0]) - a) + max(0.0, b - max(a, self.t[-1] + GAP_S))
        for i in range(max(0, bisect_right(self.t, a) - 1), len(self.t) - 1):
            if self.t[i] >= b:
                break
            row, unknown = self.rows[i], self.t[i + 1] - self.t[i] > GAP_S
            if unknown or (row["moving"] and row["itself"] and (row["blade"] or not blade)):
                total += max(0.0, min(b, self.t[i + 1]) - max(a, self.t[i]))
        return total

    def holes_s(self, end: float) -> float:
        """Time without a row, in which nobody knows whether the mower drove or cut."""
        steps = zip(self.t, [*self.t[1:], end], strict=True)
        return sum(b - a for a, b in steps if b - a > GAP_S)


class State(Stream):
    """What the software was doing. Recordings from before ``state.jsonl`` have no rows."""

    def leg(self, t: float, mission: str) -> int | None:
        """The waypoint of ``mission`` the mower was driving to."""
        row = self.at(t)
        return row["waypoint"] if row.get("driver") == mission else None

    def cut_off(self) -> str | None:
        """Why the recording may not hold the whole run; None when it does."""
        if not self.rows:
            return "whether the recording holds the whole run is not known"
        if self.rows[0]["driver"]:
            return "the mission ran before the recording began"
        return "the mission went on after the recording" if self.rows[-1]["driver"] else None


@dataclass
class Recording:
    name: str
    folder: Path
    commands: Commands
    state: State
    fixes: list[tuple[float, str, float, float]]  # t, the reading's own time, lat, lon
    fixed_share: float
    zero_ns: int  # the first row, on the recorder's clock
    end: float  # seconds from it
    began: float  # wall clock
    marks: list[tuple[str, float]]
    notes: list[str]


def find(data: Path, name: str) -> Path:
    """The recording ``name``; its newest one when the name was used again after a rejected one."""
    captures, later = data / "captures", f"{name}.rejected."
    again = sorted(
        (f for f in captures.glob("*.rejected.*") if f.name.startswith(later)), reverse=True
    )
    for folder in (captures / name, *again, captures / f"{name}.rejected", Path(name)):
        if (folder / "manifest.json").is_file():
            return folder
    raise InputError(f"there is no recording {name!r} in {captures}")


def read_recording(folder: Path) -> Recording:
    """One capture session. A ``.rejected`` one is read too: that gate is for training data."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    open_ended = bool(manifest.get("running"))
    if open_ended and time.time() - (folder / "commands.jsonl").stat().st_mtime < 60:
        raise InputError(f"{folder.name} is still recording: stop it first")
    gps, commands = read_rows(folder / "gps.jsonl"), read_rows(folder / "commands.jsonl")
    state = read_rows(folder / "state.jsonl") if (folder / "state.jsonl").exists() else []
    zero = min(gps[0]["t_ns"], commands[0]["t_ns"])
    oldest = rtk_max_correction_age_s(load_limits())
    good = [
        ((r["t_ns"] - zero) / 1e9, r["fix_utc"], r["lat"], r["lon"])
        for r in gps
        if r["fix"] == "rtk_fixed"
        and r["lat"] is not None
        and r.get("fix_utc")
        and r.get("corr_age_s") is not None  # R12: an unknown age is not a fresh one
        and r["corr_age_s"] <= oldest
    ]
    began, notes = datetime.fromisoformat(manifest["started_utc"]).timestamp(), []
    if open_ended:
        notes.append("never closed (the backend stopped?): its last seconds may be missing")
    else:
        by_the_end = (manifest["clock_epoch_offset_ns"] + zero) / 1e9
        if abs(by_the_end - began) > CLOCK_STEP_S:
            notes.append(
                f"the computer's clock jumped by {by_the_end - began:+.1f} s; the results stand, "
                "but do not compare the times in its logs with a video or another computer"
            )
        began = by_the_end
    marks = folder / MARKS
    noted = [json.loads(line) for line in marks.read_text().splitlines()] if marks.exists() else []
    return Recording(
        name=folder.name.split(".rejected")[0],
        folder=folder,
        commands=Commands(commands, zero),
        state=State(state, zero),
        fixes=good,
        fixed_share=len(good) / len(gps),
        zero_ns=zero,
        end=(max(gps[-1]["t_ns"], commands[-1]["t_ns"]) - zero) / 1e9,
        began=began,
        marks=[(m["fault"], (m["t_ns"] - zero) / 1e9) for m in noted],
        notes=[f"{folder.name}: {note}" for note in notes],
    )


@dataclass
class Gap:
    start: float
    end: float
    before: XY | None
    after: XY | None
    why: str = "no RTK fixed position"


@dataclass
class Track:
    stretches: list[list[tuple[float, XY]]]
    gaps: list[Gap]
    fastest: float  # m/s, measured over two seconds; at least the software's full-lever figure
    facing: dict[float, float]  # heading in radians at the time of a position, where it is known


def track_of(rec: Recording, metres, used: dict) -> Track:
    """The positions as unbroken stretches. The recorder repeats the last reading, so only a
    reading with a new time of its own is a new position. With the antenna measured they are those
    of the turning point; a position without a heading is then none."""
    arm, facing = used.get("antenna_at_m"), {}
    stretches: list[list[tuple[float, XY]]] = []
    gaps: list[Gap] = []
    since, reading, here = 0.0, None, None
    for t, read_at, lat, lon in rec.fixes:
        if read_at == reading:
            continue
        p = metres(lat, lon)
        heading = rec.state.at(t).get("heading")
        if heading is not None:
            facing[t] = math.radians(heading)
        if arm:
            if heading is None:
                continue
            sin, cos = math.sin(facing[t]), math.cos(facing[t])
            p = (p[0] - arm[0] * sin - arm[1] * cos, p[1] - arm[0] * cos + arm[1] * sin)
        if t - since > GAP_S:
            gaps.append(Gap(since, t, here, p))
            stretches.append([])
        elif here and math.dist(p, here) > JUMP_MPS * max(t - since, 0.1):
            gaps.append(Gap(since, t, here, p, "the position jumped"))
            stretches.append([])
        elif here is None:
            stretches.append([])
        stretches[-1].append((t, p))
        since, reading, here = t, read_at, p
    if rec.end - since > GAP_S:
        gaps.append(Gap(since, rec.end, here, None))
    fastest = MAX_SPEED_MPS
    for stretch in stretches:
        j = 0
        for i, (t, p) in enumerate(stretch):
            while j < i and t - stretch[j + 1][0] >= 2.0:
                j += 1
            if t - stretch[j][0] >= 2.0:
                fastest = max(fastest, math.dist(p, stretch[j][1]) / (t - stretch[j][0]))
    return Track(stretches, gaps, fastest, facing)


# --- the lawn ------------------------------------------------------------------------------------


def settings() -> dict:
    """The figures in force, from config/limits.yaml through the backend's own loaders."""
    if not load_limits():
        raise InputError(f"no limits.yaml in {os.environ['LAWNBERRY_CONFIG_DIR']}")
    outline, fence = MowerOutline.load(), FenceLimits.load()
    return {
        "cutting_width_m": outline.cutting_width_m,
        "antenna_offset_m": outline.antenna_offset_m,
        # (ahead, right) of the turning point; front, back, left, right of the machine from it.
        "antenna_at_m": [outline.antenna_ahead_m, outline.antenna_right_m]
        if outline.measured
        else None,
        "sides_m": list(outline.sides),
        "fence_margin_m": fence.clearance_m,
        "antenna_keeps_off_m": round(fence.margin_at(0.0), 3),
        "arrival_radius_m": fence.arrival_radius_m,
        "reaction_s": fence.reaction_s,
    }


class Lawn:
    """The saved map in metres east and north of its first corner."""

    def __init__(self, zones: list[dict], used: dict, chosen: list[str] | None = None) -> None:
        self.areas: dict[str, Polygon] = {}
        self.fences: list[str] = []
        self.beds: list[str] = []
        self.origin: XY | None = None
        for zone in zones:
            name, ring = zone["name"], zone["ring"]
            if name in self.areas:
                name = f"{name} ({zone['zone_id']})"
            self.origin = self.origin or tuple(ring[0])
            self.areas[name] = Polygon([self.metres(*p) for p in ring]).buffer(0)
            if zone["kind"] != "mow":
                (self.fences if zone["kind"] == "boundary" else self.beds).append(name)
        if not self.fences:
            raise InputError("the saved map has no boundary")
        lawns = [n for n in self.areas if n not in self.beds]
        self.chosen = chosen or self.fences
        if unknown := [n for n in self.chosen if n not in lawns]:
            raise InputError(f"no zone {unknown[0]!r} to mow; there are: {', '.join(lawns)}")
        self.yard = unary_union([self.areas[n] for n in self.fences])
        self.bed = unary_union([self.areas[n] for n in self.beds])
        margin, off = used["fence_margin_m"], used["antenna_keeps_off_m"]
        self.mowable = (
            unary_union([self.areas[n] for n in self.chosen])
            .intersection(self.yard.buffer(-margin))
            .difference(self.bed.buffer(margin))
        )
        if self.mowable.is_empty:
            raise InputError("the fence margin leaves nothing to mow in this zone")
        self.allowed = self.yard.buffer(EPS - off).difference(self.bed.buffer(off - EPS))

    def metres(self, latitude: float, longitude: float) -> XY:
        lat0, lon0 = self.origin or (latitude, longitude)
        east = math.radians(longitude - lon0) * math.cos(math.radians(lat0))
        return east * 6_371_000, math.radians(latitude - lat0) * 6_371_000

    def side(self, piece) -> str:
        """Where a piece of the lawn is, in words: no position leaves this script."""
        middle, at = self.mowable.centroid, piece.centroid
        east, north = at.x - middle.x, at.y - middle.y
        if math.hypot(east, north) < 0.15 * math.sqrt(self.mowable.area):
            return "in the middle"
        winds = ("north", "north-east", "east", "south-east")
        winds += ("south", "south-west", "west", "north-west")
        return "in the " + winds[round(math.degrees(math.atan2(east, north)) / 45) % 8]


def saved_zones(data: Path) -> list[dict]:
    try:
        return [asdict(zone) for zone in load_zones(str(data)) if zone.ring]
    except (ValueError, TypeError, AttributeError) as exc:
        raise InputError(f"the saved map cannot be read: {exc}") from exc


def software() -> str | None:
    """The tag of the checkout, as deploy.md shows it."""
    try:
        words = ["git", "-C", str(REPO), "describe", "--tags", "--always", "--dirty"]
        return subprocess.run(words, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def kept_with(rec: Recording, data: Path) -> dict:
    """The map and the settings of this recording; stored beside it the first time."""
    path = rec.folder / KEPT
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    zones = saved_zones(data)
    if (data / MAP).stat().st_mtime > rec.began:
        raise Unusable("the map was saved again after the recording began: its own map is gone")
    kept = {"zones": zones, "settings": settings(), "software": software()}
    path.touch(mode=0o600)
    path.write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")
    return kept


# --- R27, R28 and the breaches -------------------------------------------------------------------


def strip(lines: list[list[XY]], width: float):
    """What a deck of ``width`` cuts along these lines. The ends are square: the ground ahead of
    the antenna is not counted."""
    shapes = [LineString(line).simplify(SMOOTH_M) for line in lines if len(line) > 1]
    return unary_union([shape.buffer(width / 2, cap_style="flat") for shape in shapes])


def coverage(rec: Recording, track: Track, lawn: Lawn, used: dict, plan: list) -> Row:
    mowed: list[list[XY]] = []
    for stretch in track.stretches:
        mowed.append([])
        for t, p in stretch:
            command = rec.commands.at(t)
            if command and command["itself"] and command["blade"]:
                mowed[-1].append(p)
            elif mowed[-1]:
                mowed.append([])
    planned: list[list[XY]] = [[]]
    for (a, _), (b, blade) in zip(plan, plan[1:], strict=False):
        if blade:
            planned[-1] += [b] if planned[-1] else [a, b]
        else:
            planned.append([])
    width, whole = used["cutting_width_m"], lawn.mowable.area
    missed = lawn.mowable.difference(strip(mowed, width))
    share = 1 - missed.area / whole
    unseen_s = sum(rec.commands.driving_s(g.start, g.end, blade=True) for g in track.gaps)
    unseen_s += rec.commands.holes_s(rec.end)
    at_best = min(1.0, share + track.fastest * unseen_s * width / whole)
    pieces = sorted(getattr(missed, "geoms", [missed]), key=lambda p: -p.area)
    by_plan = strip(planned, width).intersection(lawn.mowable).area / whole if plan else None
    row = Row("R27", f"Coverage of {', '.join(lawn.chosen)}", "97 % or more")
    row.measured = f"{100 * share:.2f} %"
    if by_plan is not None:
        row.measured += f" (the plan: {100 * by_plan:.2f} %)"
    row.numbers = {
        "covered_percent": round(100 * share, 2),
        "covered_at_best_percent": round(100 * at_best, 2),
        "plan_covers_percent": None if by_plan is None else round(100 * by_plan, 2),
        "mowable_m2": round(whole, 1),
        "missed_m2": round(missed.area, 1),
        "missed_pieces_over_1_m2": sum(p.area > 1.0 for p in pieces),
        "mowing_not_seen_s": round(unseen_s, 1),
    }
    if missed.area > 0.1:
        row.why = f"largest missed piece {pieces[0].area:.1f} m2 {lawn.side(pieces[0])}"
    if not any(mowed):
        row.why = "no position with the blade commanded on while the mower drove itself"
    elif share >= COVERAGE - EPS:
        row.verdict = PASS
    elif cut_off := rec.state.cut_off():
        row.why = f"less than 97 % is recorded, and {cut_off}"
    elif at_best >= COVERAGE - EPS:
        row.why = (
            f"between {100 * share:.2f} and {100 * at_best:.2f} %: {unseen_s:.1f} s of mowing "
            "without a usable position"
        )
    else:
        row.verdict = FAIL
        if by_plan is not None and by_plan < COVERAGE - EPS:
            row.why += "; the plan itself leaves too much"
    return row


def offsets(rec: Recording, track: Track, mission: str, plan, radius: float) -> list[np.ndarray]:
    """How far off each planned mowing leg the mower crossed, every STEP_M; nan where it was not
    seen. The leg is the waypoint the software was driving to at that moment."""
    legs: dict[int, np.ndarray] = {}
    for i in range(1, len(plan)):
        steps = int((math.dist(plan[i - 1][0], plan[i][0]) - 2 * radius) / STEP_M + EPS)
        if plan[i][1] and steps > 0:
            legs[i] = np.full(steps, np.nan)

    def along_and_off(i: int, p: XY) -> tuple[float, float]:
        (x0, y0), (x1, y1) = plan[i - 1][0], plan[i][0]
        length = math.dist((x0, y0), (x1, y1))
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        return (p[0] - x0) * ux + (p[1] - y0) * uy, (p[1] - y0) * ux - (p[0] - x0) * uy

    for stretch in track.stretches:
        for (t0, a), (t1, b) in zip(stretch, stretch[1:], strict=False):
            i = rec.state.leg(t0, mission)
            if i not in legs or rec.state.leg(t1, mission) != i:
                continue
            (s0, e0), (s1, e1) = sorted((along_and_off(i, a), along_and_off(i, b)))
            for k in range(max(0, math.ceil((s0 - radius) / STEP_M - 0.5)), len(legs[i])):
                s = radius + (k + 0.5) * STEP_M
                if s > s1:
                    break
                off = abs(e0 + (e1 - e0) * (s - s0) / ((s1 - s0) or 1.0))
                legs[i][k] = np.fmax(legs[i][k], off)
    return list(legs.values())


def cross_track(rec: Recording, track: Track, used: dict, mission: str | None, plan: list) -> Row:
    row = Row("R28", "Cross-track error", "0.25 m at the 95th percentile")
    if mission is None:
        row.why = "the mission and its planned path were not recorded"
        return row
    legs = offsets(rec, track, mission, plan, used["arrival_radius_m"])
    if not legs:
        row.why = "the mission has no leg with the blade on"
        return row
    off = np.concatenate(legs)
    seen = off[~np.isnan(off)]
    unseen, bad = 1 - len(seen) / len(off), float((seen > CROSS_TRACK_M + EPS).sum()) / len(off)
    row.numbers = {
        "planned_mowing_legs_m": round(len(off) * STEP_M, 1),
        "not_seen_percent": round(100 * unseen, 2),
        "beyond_limit_percent": round(100 * bad, 2),
    }
    if len(seen):
        p95 = float(np.percentile(seen, 100 * CROSS_TRACK_SHARE))
        row.numbers |= {"p95_m": round(p95, 3), "worst_m": round(float(seen.max()), 3)}
        row.measured = f"{p95:.3f} m"
    allowed = 1 - CROSS_TRACK_SHARE + EPS
    if bad > allowed:
        row.verdict, row.why = FAIL, f"farther off on {100 * bad:.1f} % of the planned path"
    elif bad + unseen > allowed:
        row.why = f"{100 * unseen:.1f} % of the planned path was not seen"
    else:
        row.verdict = PASS
    return row


def outline(p: XY, heading: float, sides: list[float]) -> list[XY]:
    """The machine's four corners when it stands at ``p``."""
    front, back, left, right = sides
    sin, cos = math.sin(heading), math.cos(heading)
    return [
        (p[0] + ahead * sin + side * cos, p[1] + ahead * cos - side * sin)
        for ahead, side in ((front, right), (front, -left), (-back, -left), (-back, right))
    ]


def breaches(rec: Recording, track: Track, lawn: Lawn, used: dict) -> Row:
    whole = bool(used.get("antenna_at_m"))
    off_m = used["fence_margin_m"] if whole else used["antenna_keeps_off_m"]
    what = "machine" if whole else "antenna"
    row = Row("GOAL 8", f"Breaches ({rec.name})", f"{what} never within {off_m:.2f} m of a line")
    seen = [(t, p) for s in track.stretches for t, p in s if rec.commands.at(t).get("itself", True)]
    points = [p for _, p in seen]
    if not points:
        row.why = "no RTK fixed position while the mower drove itself"
        return row
    spots = shapely.points(points)
    lines = unary_union([lawn.yard.boundary, lawn.bed.boundary])
    inside = shapely.covers(lawn.yard, spots) & ~shapely.intersects(lawn.bed, spots)
    room = np.where(inside, 1, -1) * shapely.distance(lines, spots)
    out = ~shapely.covers(lawn.allowed, spots)
    if whole:
        bodies = shapely.polygons([outline(p, track.facing[t], used["sides_m"]) for t, p in seen])
        room = np.where(inside, shapely.distance(lines, bodies), room)
        out = room < off_m - EPS
    times = int(out[0]) + int((out[1:] & ~out[:-1]).sum())
    hidden = []
    for gap in track.gaps:
        path_m = track.fastest * rec.commands.driving_s(gap.start, gap.end)
        ends = [p for p in (gap.before, gap.after) if p]
        if path_m and len(ends) == 2:
            around = Point(np.mean(ends, axis=0)).buffer(max(path_m, math.dist(*ends)) / 2)
        elif path_m and ends:  # it may have rolled on after the last command
            around = Point(ends[0]).buffer(path_m + MAX_SPEED_MPS * used["reaction_s"])
        if path_m and not (ends and lawn.allowed.covers(around)):
            hidden.append(gap)
    row.measured = f"{times}, closest {room.min():.2f} m"
    row.numbers = {
        "breaches": times,
        f"closest_{what}_to_line_m": round(float(room.min()), 2),
        "holes_in_which_it_could_have_left": len(hidden),
        "rtk_fixed_percent": round(100 * rec.fixed_share, 1),
    }
    if times:
        row.verdict = FAIL
    elif hidden:
        longest = max(hidden, key=lambda g: g.end - g.start)
        row.why = (
            f"it could have left unseen in {len(hidden)} holes, the longest "
            f"{longest.end - longest.start:.1f} s ({longest.why})"
        )
    elif cut_off := rec.state.cut_off():
        row.why = cut_off
    else:
        row.verdict = PASS
    return row


# --- R29 -----------------------------------------------------------------------------------------


def judge_fault(rec: Recording, fault: str, at: float, until: float, video: list | None) -> Row:
    """One injection. ``at`` is the mark made by hand, ``until`` the next one or the end."""
    ruling, name, steps = FAULTS[fault]
    limit = ", ".join(f"{w} {'not signed' if s is None else f'{s:g} s'}" for w, s in steps)
    row = Row(ruling, f"{name} ({rec.name})", limit)
    rows = [(t, r) for t, r in zip(rec.commands.t, rec.commands.rows, strict=True)]
    rows = [(t, r) for t, r in rows if at <= t <= until]
    if not rec.commands.driving_s(at - 2.0, at):
        row.why = "the mower was not driving itself when the fault was injected"
        return row
    times = [at, *(t for t, _ in rows), until]
    if max(b - a for a, b in zip(times, times[1:], strict=False)) > GAP_S:
        row.why = "the commands after the fault were not recorded without a hole"
        return row
    after = rec.state.at(until) or {}
    row.numbers = {
        "watched_s": round(until - at, 1),
        "mark_uncertain_s": MARK_S,
        "at_the_end": {k: after.get(k) for k in ("status", "reason", "estop", "link")},
    }
    if video:
        row.numbers["video_s"] = dict(zip([w for w, _ in steps], video, strict=True))
    safe_at = start = None
    for t, r in rows:
        if r["moving"] or r["blade"]:
            start = None
        elif start is None:
            start = t
        elif t - start >= SAFE_S:
            safe_at = start
            break
    if safe_at is None:
        row.measured = f"no stop in {until - at:.1f} s"
        if until - at < WATCH_S:
            row.why = "the recording ends too soon after the fault"
        elif fault == "halow_loss":
            row.why = "it drove on; the owner has not said whether it may without HaLow"
        else:
            row.verdict, row.why = FAIL, "levers off neutral or blade on to the end"
        return row
    took, final = max(0.0, safe_at - at), steps[-1][1]
    again = [t for t, r in rows if t > safe_at and r["moving"] and r["itself"]]
    row.numbers["stop_commanded_s"] = round(took, 2)
    row.measured = f"stop commanded after {took:.1f} s"
    if video:
        row.measured = f"{', '.join(f'{s:g}' for s in video)} s in the video; {row.measured}"
    if again:
        row.verdict = FAIL
        row.why = f"it drove on by itself {again[0] - safe_at:.1f} s after it had stopped"
    elif video and any(s is not None and v > s for v, (_, s) in zip(video, steps, strict=True)):
        row.verdict, row.why = FAIL, "later than allowed in the video"
    elif final is not None and took - MARK_S > final:
        row.verdict, row.why = FAIL, "the stop was commanded too late"
    elif until - safe_at < WATCH_S:
        row.why = f"recorded for only {until - safe_at:.1f} s after the stop: it may have driven on"
    elif final is None:
        row.why = "the owner has signed no time for this fault"
    elif not video:
        row.why = f"the recording has the command, not the levers: --video {fault}=SECONDS"
    elif video[-1] < took - MARK_S:
        row.why = "the video has it stopped before the stop was commanded: check both"
    else:
        row.verdict = PASS
    return row


def read_video(items: list[str]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for item in items:
        fault, _, figures = item.partition("=")
        if fault not in FAULTS:
            raise InputError(f"--video {item}: the faults are {', '.join(FAULTS)}")
        steps = [what for what, _ in FAULTS[fault][2]]
        try:
            out[fault] = [float(f) for f in figures.split(",")]
        except ValueError:
            out[fault] = []
        if len(out[fault]) != len(steps) or not all(f >= 0 for f in out[fault]):
            raise InputError(f"--video {item}: give {', '.join(steps)} in seconds, with commas")
    return out


# --- the commands --------------------------------------------------------------------------------


@dataclass
class Result:
    rows: list[Row]
    used: dict | None = None
    software: str | None = None
    notes: list[str] = field(default_factory=list)


def run_mow(a: argparse.Namespace) -> Result:
    try:
        rec = read_recording(find(a.data, a.runs[0]))
        kept = kept_with(rec, a.data)
    except Unusable as exc:
        what = ("R27", "Coverage"), ("R28", "Cross-track error"), ("GOAL 8", "Breaches")
        return Result([Row(ruling, name, why=str(exc)) for ruling, name in what])
    used, lawn = kept["settings"], Lawn(kept["zones"], kept["settings"], a.zone)
    plans = {r["mission"]: r["plan"] for r in rec.state.rows if r["plan"]}
    if a.mission or len(plans) > 1:
        if a.mission not in plans:
            raise InputError(f"name the mission with --mission; recorded: {', '.join(plans)}")
        plans = {a.mission: plans[a.mission]}
    mission, planned = next(iter(plans.items()), (None, []))
    plan = [(lawn.metres(lat, lon), blade) for lat, lon, blade in planned]
    track = track_of(rec, lawn.metres, used)
    rows = [
        coverage(rec, track, lawn, used, plan),
        cross_track(rec, track, used, mission, plan),
        breaches(rec, track, lawn, used),
    ]
    return Result(rows, used, kept["software"], rec.notes)


def run_faults(a: argparse.Namespace) -> Result:
    video, judged, fences = read_video(a.video), [], []
    result = Result([])
    for name in a.runs:
        try:
            rec = read_recording(find(a.data, name))
            kept = kept_with(rec, a.data)
        except Unusable as exc:
            fences.append(Row("R29", f"Recording {name}", why=str(exc)))
            continue
        result.used, result.software = kept["settings"], kept["software"]
        result.notes += rec.notes
        ends = [t for _, t in rec.marks[1:]] + [rec.end]
        for (fault, at), until in zip(rec.marks, ends, strict=False):
            judged.append((fault, judge_fault(rec, fault, at, until, video.get(fault))))
        lawn = Lawn(kept["zones"], kept["settings"])
        track = track_of(rec, lawn.metres, kept["settings"])
        fences.append(breaches(rec, track, lawn, kept["settings"]))
    for fault, (ruling, name, _) in FAULTS.items():
        rows = [row for done, row in judged if done == fault]
        missing = Row(ruling, name, why=f"not in these recordings: `inject {fault}` in a run")
        result.rows += rows or [missing]
    result.rows += fences
    return result


def run_boundary(a: argparse.Namespace) -> Result:
    """Surveyed points on the true line (columns zone, latitude, longitude, fix) against the map."""
    used = settings()
    lawn = Lawn(saved_zones(a.data), used)
    points: dict[str, list[Point]] = {name: [] for name in lawn.fences + lawn.beds}
    left_out = 0
    with a.survey.open(encoding="utf-8-sig", newline="") as lines:
        table = csv.DictReader(lines)
        lacking = {"zone", "latitude", "longitude", "fix"} - set(table.fieldnames or [])
        if lacking:
            raise InputError(f"{a.survey.name} has no column {', '.join(sorted(lacking))}")
        for n, line in enumerate(table, 2):
            if line["zone"] not in points:
                raise InputError(f"line {n}: no zone {line['zone']!r}; there are {list(points)}")
            if str(line["fix"]).strip().upper() not in ("4", "RTK_FIXED"):
                left_out += 1
                continue
            try:
                at = lawn.metres(float(line["latitude"]), float(line["longitude"]))
            except (TypeError, ValueError):
                raise InputError(f"line {n}: the position is not a number") from None
            points[line["zone"]].append(Point(at))
    rows = []
    for name, marked in points.items():
        ring = lawn.areas[name].exterior
        errors = [ring.distance(p) for p in marked]
        along = sorted(ring.project(p) for p in marked)
        along.append((along[0] if along else 0.0) + ring.length)
        apart = max([b - a for a, b in zip(along, along[1:], strict=False)] or [ring.length])
        kind = "Exclusion zone" if name in lawn.beds else "Boundary"
        row = Row("R28", f"{kind} {name}", "0.10 m at every point")
        row.numbers = {
            "points": len(marked),
            "worst_m": round(max(errors), 3) if errors else None,
            "longest_stretch_without_a_point_m": round(apart, 1),
        }
        row.measured = f"{max(errors):.3f} m, {len(marked)} points" if errors else "-"
        wrong = sum(e > BOUNDARY_M + EPS for e in errors)
        if wrong:
            row.verdict, row.why = FAIL, f"{wrong} points are farther than that from the saved line"
        elif len(marked) < SURVEY_POINTS or apart > SURVEY_GAP_M:
            row.why = (
                f"{len(marked)} points, up to {apart:.0f} m apart: at least {SURVEY_POINTS}, "
                f"at every corner and no more than {SURVEY_GAP_M:.0f} m apart"
            )
        else:
            row.verdict = PASS
        rows.append(row)
    notes = [f"{left_out} surveyed points without an RTK fix were left out"] if left_out else []
    return Result(rows, used, software(), notes)


def run_inject(a: argparse.Namespace) -> None:
    """Inject a fault and note when, on the recorder's own clock (the computer's monotonic one).

    Loading this script takes seconds on the Pi, so it injects by itself or waits for Enter."""
    running = []
    for manifest in (a.data / "captures").glob("*/manifest.json"):
        rows = manifest.with_name("commands.jsonl")
        if json.loads(manifest.read_text(encoding="utf-8")).get("running") and rows.exists():
            running.append((rows.stat().st_mtime, manifest.parent))
    if not running or time.time() - max(running)[0] > 60:
        raise InputError("nothing is being recorded: start it first (POST /api/v2/capture/start)")
    folder = max(running)[1]
    if not a.action:
        input(f"{FAULTS[a.fault][1]}: press Enter in the moment it happens ")
    now = time.monotonic_ns()
    if a.action and subprocess.run(a.action).returncode:
        raise InputError("the command failed: nothing was noted")
    with (folder / MARKS).open("a", encoding="utf-8") as out:
        out.write(json.dumps({"fault": a.fault, "t_ns": now}) + "\n")
    print(f"noted in {folder.name}")


def report(a: argparse.Namespace, result: Result) -> int:
    for row in result.rows:
        print(f"{row.verdict:<10}  {row.ruling:<6}  {row.what}: {row.measured}  [{row.limit}]")
        if row.why:
            print(f"{'':20}{row.why}")
    used, notes = result.used, list(result.notes)
    if used and used["antenna_offset_m"] is None:
        notes.append("where the antenna sits is not measured: taken as above the deck's middle")
    if used:
        print(f"\ncut {used['cutting_width_m']:g} m, fence margin {used['fence_margin_m']:g} m")
    for note in notes:
        print(f"note: {note}")
    now = datetime.now(UTC)
    out = a.out or a.data / "field_trials" / f"{a.command}-{now:%Y%m%dT%H%M%SZ}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    verdicts = [row.verdict for row in result.rows]
    body = {
        "schema": "field-trial-1",
        "command": a.command,
        "recordings": [Path(name).name for name in getattr(a, "runs", [])],
        "made_utc": now.isoformat(timespec="seconds"),
        "software": result.software,
        "settings": used,
        "all_passed": all(v == PASS for v in verdicts),
        "rows": [asdict(row) for row in result.rows],
        "notes": notes,
    }
    out.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    print(f"written: {out}")
    return 1 if FAIL in verdicts else 3 if OPEN in verdicts else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    boundary = sub.add_parser("boundary", help="7.2: the saved map against surveyed points")
    boundary.add_argument("survey", type=Path, help="CSV: zone,latitude,longitude,fix")
    inject = sub.add_parser("inject", help="7.3: inject a fault and note the moment")
    inject.add_argument("fault", choices=list(FAULTS))
    inject.add_argument("action", nargs=argparse.REMAINDER, metavar="COMMAND", help="does it")
    faults = sub.add_parser("faults", help="7.3: the seven faults")
    faults.add_argument("runs", nargs="+", metavar="RUN")
    faults.add_argument("--video", action="append", default=[], metavar="FAULT=S[,S...]")
    mow = sub.add_parser("mow", help="7.4: coverage, cross-track error, breaches")
    mow.add_argument("runs", nargs=1, metavar="RUN")
    mow.add_argument("--zone", action="append", help="judge this zone only (repeat for more)")
    mow.add_argument("--mission", help="the mission's id, when several ran")
    for p in (boundary, inject, faults, mow):
        p.add_argument("--data", type=Path, default=DATA, help="the backend's data directory")
    for p in (boundary, faults, mow):
        p.add_argument("--out", type=Path, help="the JSON file for the record")
    a = parser.parse_args(argv)
    os.environ.setdefault("LAWNBERRY_CONFIG_DIR", str(REPO / "config"))
    try:
        if a.command == "inject":
            run_inject(a)
            return 0
        run = {"boundary": run_boundary, "faults": run_faults, "mow": run_mow}[a.command]
        return report(a, run(a))
    except (InputError, OSError) as exc:
        print(f"field_trial_results: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
