"""Thor-side coverage strategist (W6).

Turns a yard boundary plus no-go zones into an ordered waypoint plan, tracks coverage
progress from Pi uplinks, routes around what the mower's detector reports and persists
state so an interrupted mow resumes where it stopped. It decides *where* to go only:
safety (stop, hold) stays on the Pi, and a missing or stale strategist just leaves the Pi
in safe hold.

It keeps the Pi's own distances, from ``config/limits.yaml`` (``nav/fence_limits.py``,
``nav/mower_outline.py``), and plans rows and transits with the Pi's coverage planner, so
that the Pi's fence takes every leg.

Answering an uplink never waits for planning: a new plan is computed beside the answers,
which say "pause" and why (in ``plan_id``) until it is there. A plan that the mower or the
keep-outs have moved past meanwhile is thrown away. While the detector is ``live``, the
legs before the first one a keep-out reaches go on instead (and the way round a thing is
planned from where they end); every answer looks again, and the mower is sent nothing from
that leg on.

Geometry is local metres (equirectangular about the boundary centroid), adequate for a
~5 acre yard.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import time
from collections.abc import Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union

from workshop.classes import CLASSES

from ..models.thor_link import MAX_WAYPOINTS, Detection, Downlink, Uplink, Waypoint
from .coverage_planner import MAX_ROWS, CoverageError, zone_passes
from .coverage_route import TransitRouter
from .fence_limits import COVERAGE_SPEED_MPS, FenceLimits
from .mower_outline import MowerOutline

log = logging.getLogger(__name__)

LatLon = tuple[float, float]
XY = tuple[float, float]
_M_PER_DEG = 111_000.0  # as the Pi's fence measures (nav/geofence_validator.py)

# Ground a mower drives over (tier 4 of ``workshop/classes.py``): never a keep-out. Every other
# class of every tier, and any name that list does not have, is one.
SURFACES = frozenset({"path", "driveway", "mulch", "gravel", "stepping_stone"})
# What is drawn into the map: houses, fences, hedges, beds, trees. A box of one makes a keep-out
# only when the map has nothing there (``_on_map``).
STRUCTURES = frozenset(c.name for c in CLASSES if c.tier == 3)
# Wider above than where they stand: only the middle of their box says where that is.
CROWNS = frozenset({"tree", "umbrella", "clothesline"})
# Who walks away again: the hard-stop tier but for the cable, and the animals the stock COCO
# model names (the Pi runs it until the yard model is installed).
LIVING = frozenset(c.name for c in CLASSES if c.tier == 1 and c.name != "wire") | frozenset(
    "bird cat dog horse sheep cow elephant bear zebra giraffe".split()
)

# A longer gap between two reports counts only this much: nothing was watched in it (the Pi
# itself calls the link dead after 0.5 s).
_GAP_S = 0.5
# The wire rounds positions to about a centimetre: a leg the Pi must take keeps this spare.
_SPARE_M = 0.02
# A point on the edge of the free area counts as inside it, as for the Pi's transit router.
_EDGE_M = 0.01
_QUAD_SEGS = 4  # 16-sided keep-outs: few corners to route around
# A pause reason is logged when it changes, but not again within this time: a person walking
# about changes it several times a second.
_LOG_EVERY_S = 5.0


@dataclass(frozen=True)
class StrategyConfig:
    heading_deg: float = 0.0  # of the mowing rows
    # A thing's keep-out is its size here plus the room the Pi keeps from a fence. The size
    # includes how far out a box's place on flat ground may be.
    obstacle_radius_m: float = 1.0
    # Of a person or an animal: a walk (1.4 m/s) for the second from a camera frame to a
    # standing mower, and the box's place.
    living_radius_m: float = 2.0
    living_slack_m: float = 0.3  # planned round with this to spare: a standing person's box jitters
    follow_m: float = 1.5  # a box this near where someone was is them (a second's walk)
    # Only for an older Pi (no ``detector`` in its uplink): a newer one has applied each
    # class's own limit already.
    min_obstacle_conf: float = 0.5
    # Most keep-outs remembered; the longest unseen go first. Bounds the work and the file.
    max_obstacles: int = 256
    require_fix: str = "rtk_fixed"
    # How long someone is kept once no longer seen, in seconds of processed camera frames.
    living_linger_s: float = 3.0  # bridges the frames that miss somebody who is still there
    living_per_sighting_s: float = 0.25  # watched for longer: more likely still close by
    living_linger_max_s: float = 15.0  # gone is gone: at a walk they are 20 m off
    # A fixed thing goes only once its spot was in the picture and empty for this long.
    free_view_s: float = 2.0  # ten chances to see it again at 5 frames a second
    free_view_per_sighting_s: float = 0.1  # the more often it was there, the harder to doubt
    free_view_max_s: float = 6.0  # the mower can stand, look once and be done
    # Where an empty spot proves something. The Thor does not know how the camera sits, so
    # this is well inside its 66 degrees and starts far enough out to hold for a camera up to
    # a metre ahead of the antenna. It reaches no farther than the thing was ever found from,
    # and past 8 m a small thing is a few pixels.
    view_half_angle_deg: float = 20.0
    view_min_m: float = 2.5
    view_max_m: float = 8.0
    hidden_angle_deg: float = 10.0  # a nearer box within this bearing hides the spot
    # A structure this near the boundary or a no-go zone is the one on the map: so many metres,
    # and what 3 degrees of nod do to a place seen from 1.5 m up, which grows with the square of
    # its distance. One the map does not have is told from it in time: the rows keep the machine
    # 1.1 m from the map's edge, and what stands just farther in than that is known for what it is
    # from 4 m away, what stands 2 m farther in from 8 m.
    on_map_m: float = 0.5
    on_map_nod: float = 0.035
    # Standing inside a keep-out.
    way_out_wait_s: float = 5.0  # a false box has gone by then, or a person stepped aside
    way_out_spare_m: float = 2.0  # farther than the keep-out's size and this is a drive
    help_after_s: float = 60.0  # somebody who stays this long is not passing by
    stale_move_m: float = 0.5  # a plan for a place this far behind the mower is thrown away


@dataclass(frozen=True)
class _Room:
    """How far the mower's position stays from things, and the rows: the Pi's own figures."""

    plan: float  # planned legs, from the boundary and no-go zones, and from a thing's edge
    drive: float  # the nearest a leg may come as driven: the Pi's start check
    stand: float  # standing nearer than this to a thing's edge is standing in its keep-out
    rows: float  # between two mowing rows
    cut: float  # the width a row mows
    arrive: float  # the Pi counts a point reached this short of it
    outline: MowerOutline  # takes the antenna's position to the mower's, once it is measured

    @classmethod
    def load(cls) -> _Room:
        limits, outline = FenceLimits.load(), MowerOutline.load()
        return cls(
            plan=limits.coverage_inset_m(),
            drive=limits.margin_at(COVERAGE_SPEED_MPS) + _SPARE_M,
            stand=limits.margin_m,
            rows=outline.pass_spacing_m,
            cut=outline.cutting_width_m,
            arrive=limits.arrival_radius_m,
            outline=outline,
        )


@dataclass
class _Frame:
    lat0: float
    lon0: float

    def xy(self, p: LatLon) -> tuple[float, float]:
        k = _M_PER_DEG * math.cos(math.radians(self.lat0))
        return ((p[1] - self.lon0) * k, (p[0] - self.lat0) * _M_PER_DEG)

    def ll(self, x: float, y: float) -> LatLon:
        k = _M_PER_DEG * math.cos(math.radians(self.lat0))
        return (self.lat0 + y / _M_PER_DEG, self.lon0 + x / k)


@dataclass
class PlanLeg:
    x: float
    y: float
    blade: bool
    leaving: frozenset[int] = frozenset()  # a way-out leg: the keep-outs it starts inside


@dataclass
class KeepOut:
    """Something the detector reported, in local metres."""

    cls: str
    x: float
    y: float
    living: bool
    sightings: int = 1  # camera frames it was in
    unseen_s: float = 0.0  # living: since last seen; fixed: its spot empty in view since then
    close: bool = False  # last seen so near that it may now be under or beside the picture
    seen_from: float = 0.0  # the farthest the detector found it from
    id: int = 0


@dataclass
class CoverageState:
    plan_id: str
    next_index: int = 0  # first waypoint not yet reached
    keep_outs: list[KeepOut] = field(default_factory=list)


class PlanError(ValueError):
    """No valid plan exists for the given geometry."""


# ------------------------------------ planning ------------------------------------
# Pure functions of what they are given: they run beside the answers, on another thread.


@dataclass(frozen=True)
class _Disc:
    id: int
    x: float
    y: float
    r: float  # the mower's centre stays this far away


@dataclass(frozen=True)
class _Request:
    start: XY | None  # where the new legs start from
    next_index: int  # of the first new leg
    done: tuple[PlanLeg, ...]
    discs: tuple[_Disc, ...]
    at_cut: bool = False  # planned from farther on, while the mower drives up to there


@dataclass(frozen=True)
class _Result:
    request: _Request
    legs: list[PlanLeg] = field(default_factory=list)
    unreachable: bool = False  # part of the yard has no way to it
    problem: str | None = None


def _polygon(d: _Disc) -> Polygon:
    # Around the circle, not inside it: the whole circle is kept out.
    radius = d.r / math.cos(math.pi / (4 * _QUAD_SEGS))
    return Point(d.x, d.y).buffer(radius, quad_segs=_QUAD_SEGS)


def _line(a: XY, b: XY):
    return Point(a) if math.dist(a, b) < 1e-9 else LineString([a, b])


def _covered(cut: float, legs: Sequence[PlanLeg]):
    parts = [
        LineString([(p.x, p.y), (q.x, q.y)]).buffer(cut / 2, cap_style=2)
        for p, q in zip(legs, legs[1:], strict=False)
        if q.blade and (p.x, p.y) != (q.x, q.y)
    ]
    return unary_union(parts) if parts else None


def _way_out(cfg: StrategyConfig, near, free, request: _Request) -> tuple[XY, frozenset] | None:
    """The shortest straight line from where the mower is into the free area that the Pi takes
    (``near``), keeps off the other keep-outs, and never passes nearer to whatever it stands
    too close to."""
    here = request.start
    spot = Point(here)
    inside = [d for d in request.discs if math.dist(here, (d.x, d.y)) < d.r]
    others = [d for d in request.discs if d not in inside]
    core = free.buffer(-0.05)  # arrive inside, not on the line
    if core.is_empty:
        return None
    reach = max((d.r for d in inside), default=0.0) + cfg.way_out_spare_m

    def legal(q: XY) -> bool:
        if math.dist(here, q) > reach:
            return False
        dx, dy = q[0] - here[0], q[1] - here[1]
        if any(dx * (here[0] - d.x) + dy * (here[1] - d.y) < 0 for d in inside):
            return False
        line = _line(here, q)
        return near.covers(line) and all(line.distance(Point(d.x, d.y)) >= d.r for d in others)

    found = [nearest_points(core, spot)[0].coords[0]]
    for deg in range(0, 360, 5):
        ray = math.radians(deg)
        end = (here[0] + reach * math.sin(ray), here[1] + reach * math.cos(ray))
        hit = core.intersection(LineString([here, end]))
        if not hit.is_empty:
            found.append(nearest_points(hit, spot)[0].coords[0])
    for q in sorted(found, key=lambda q: math.dist(here, q)):
        if legal(q):
            return q, frozenset(d.id for d in inside)
    return None


def _plan(cfg: StrategyConfig, room: _Room, ground, near, request: _Request) -> _Result:
    """Legs for the uncovered remainder, from where the mower is."""
    free = ground
    if request.discs:
        free = ground.difference(unary_union([_polygon(d) for d in request.discs]))
    if free.is_empty:
        return _Result(request, problem="no free area")
    legs = list(request.done)
    pos = request.start or ((legs[-1].x, legs[-1].y) if legs else None)
    if request.start is not None and not free.buffer(1e-6).covers(Point(request.start)):
        if not near.covers(Point(request.start)):
            return _Result(request, problem="drive the mower inward")
        out = _way_out(cfg, near, free, request)
        if out is None:
            return _Result(request, problem="no way out")
        pos, left = out
        legs.append(PlanLeg(*pos, blade=False, leaving=left))
    try:
        rows, _ = zone_passes(free, room.rows, cfg.heading_deg, MAX_ROWS)
    except CoverageError:
        return _Result(request, problem="too many rows")
    covered = _covered(room.cut, request.done)
    if covered is not None:
        covered = covered.buffer(1e-3)
    router = TransitRouter(free, room.arrive)
    unreachable = False
    for a, b in rows:
        if covered is not None and covered.covers(LineString([a, b])):
            continue
        if pos is None:
            legs.append(PlanLeg(*a, blade=False))
        else:
            via = router.route(pos, a)
            if via is None:
                unreachable = True  # an island: also seen in coverage_fraction
                continue
            legs += [PlanLeg(*p, blade=False) for p in (*via, a)]
        legs.append(PlanLeg(*b, blade=True))
        pos = b
    return _Result(request, legs, unreachable)


def _distances(centres: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How far every centre is from every segment ``a[i] -> b[i]``: (centres, segments)."""
    ab = b - a
    length = np.einsum("ij,ij->i", ab, ab)
    rel = centres[:, None, :] - a[None, :, :]
    along = np.einsum("kij,ij->ki", rel, ab) / np.where(length > 0, length, 1.0)
    gap = rel - np.clip(along, 0.0, 1.0)[..., None] * ab[None, :, :]
    return np.hypot(gap[..., 0], gap[..., 1])


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


# ------------------------------------ strategist ------------------------------------


class ThorStrategist:
    def __init__(
        self,
        boundary: list[LatLon],
        no_go: list[list[LatLon]] | None = None,
        config: StrategyConfig | None = None,
        plan_id: str = "plan",
        executor: Executor | None = None,
    ) -> None:
        if len(boundary) < 3:
            raise PlanError("boundary needs >= 3 points")
        self.cfg = config or StrategyConfig()
        self.frame = _Frame(
            sum(p[0] for p in boundary) / len(boundary),
            sum(p[1] for p in boundary) / len(boundary),
        )
        self.boundary = Polygon([self.frame.xy(p) for p in boundary]).buffer(0)
        self.no_go = [Polygon([self.frame.xy(p) for p in z]).buffer(0) for z in (no_go or [])]
        self.room = _Room.load()
        self._mapped = unary_union([self.boundary.boundary, *self.no_go])
        self._ground = self._shrunk(self.room.plan)  # where plans are made
        self._near_ground = self._shrunk(self.room.drive)  # where the Pi takes a leg
        log.info(
            "rows %.2f m apart; the mower stays %.2f m from the boundary and no-go zones",
            self.room.rows,
            self.room.plan,
        )
        self.state = CoverageState(plan_id=plan_id)
        self.legs: list[PlanLeg] = []
        self._executor = executor
        self._ids = itertools.count(1)
        self._job: tuple | None = None  # (what was asked, its future)
        self._failed: tuple | None = None  # (what was asked, why there is no plan for it)
        self._wanted = False  # a new plan is owed
        self._avoided: frozenset[int] = frozenset()  # keep-outs the plan goes round
        self._unreachable = False
        self._sid: int | None = None
        self._t = 0.0
        self._frame_t: float | None = None
        self._waiting_for: frozenset[int] = frozenset()
        self._waited_s = 0.0
        self._someone_close: frozenset[int] = frozenset()  # keep-outs of those the mower is by
        self._someone_close_s = 0.0
        self._paused = True  # what the last answer said
        self._said: str | None = None
        self._logged: dict[str | None, float] = {}  # reason -> when it was last logged
        self.replan()

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)

    # ---- geometry ---------------------------------------------------------
    def _shrunk(self, by: float):
        """The yard ``by`` metres inside the boundary and off every no-go zone."""
        ground = self.boundary.buffer(-by)
        for zone in self.no_go:
            ground = ground.difference(zone.buffer(by))
        return ground

    def _size(self, k: KeepOut) -> float:
        return self.cfg.living_radius_m if k.living else self.cfg.obstacle_radius_m

    def _radius(self, k: KeepOut) -> float:
        """How far planned legs stay from the middle of a keep-out."""
        return self._size(k) + self.room.plan

    def keep_out(self):
        """Everything the mower centre must never enter."""
        zones = [z.buffer(self.room.plan) for z in self.no_go]
        zones += [_polygon(_Disc(k.id, k.x, k.y, self._radius(k))) for k in self.state.keep_outs]
        return unary_union(zones) if zones else None

    def free_area(self):
        area = self.boundary.buffer(-self.room.plan)
        ko = self.keep_out()
        return area.difference(ko) if ko is not None else area

    def leg_is_legal(self, a: tuple[float, float], b: tuple[float, float]) -> bool:
        return self.free_area().buffer(_EDGE_M).covers(_line(a, b))

    # ---- planning ---------------------------------------------------------
    def _request(self, start: XY | None, index: int) -> _Request:
        """A plan of everything from leg ``index`` on, which starts at ``start``."""
        discs = tuple(
            _Disc(k.id, k.x, k.y, self._radius(k) + self.cfg.living_slack_m * k.living)
            for k in self.state.keep_outs
        )
        at_cut = index > self.state.next_index
        return _Request(start, index, tuple(self.legs[:index]), discs, at_cut)

    def _planning(self, start: XY | None, index: int) -> tuple:
        return (self.cfg, self.room, self._ground, self._near_ground, self._request(start, index))

    def replan(self, start: tuple[float, float] | None = None) -> None:
        """(Re)build the plan at once: for start-up. While serving, plans are made beside it."""
        result = _plan(*self._planning(start, self.state.next_index))
        if result.problem is not None:
            raise PlanError(
                f"{result.problem}: the mower stays {self.room.plan:.2f} m from the boundary "
                "and no-go zones (config/limits.yaml)"
            )
        self._adopt(result)

    def _adopt(self, result: _Result) -> None:
        self.legs = result.legs
        self._avoided = frozenset(d.id for d in result.request.discs)
        self._unreachable = result.unreachable
        self._wanted, self._failed = False, None

    def _ask(self, start: XY, index: int, why: str) -> str:
        """Have the legs from ``index`` on, starting at ``start``, planned beside the answers;
        returns what to say meanwhile."""
        keep_outs = self.state.keep_outs
        situation = (index, frozenset(k.id for k in keep_outs))
        places = tuple(round(v, 1) for k in keep_outs for v in (k.x, k.y))
        asked = (situation, round(start[0], 1), round(start[1], 1), places)
        if self._job is None and (self._failed is None or self._failed[0] != asked):
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="thor-plan")
            self._job = (asked, self._executor.submit(_plan, *self._planning(start, index)))
        if self._failed is not None and self._failed[0][0] == situation:
            return self._failed[1]  # no plan last time, and nothing has come or gone since
        return why

    def _collect(self, here: XY) -> None:
        """Take a finished plan, unless the mower or the keep-outs have moved past it."""
        if self._job is None or not self._job[1].done():
            return
        (asked, job), self._job = self._job, None
        try:
            result = job.result()
        except Exception:
            log.exception("planning failed")
            self._failed = (asked, "help: planning failed")
            return
        request = result.request
        if request.at_cut:  # still ahead of the mower, on the same legs up to there
            old = (
                self.state.next_index > request.next_index
                or tuple(self.legs[: request.next_index]) != request.done
            )
        else:
            old = (
                self.state.next_index != request.next_index
                or math.dist(here, request.start) > self.cfg.stale_move_m
            )
        if old or not {d.id for d in request.discs} <= {k.id for k in self.state.keep_outs}:
            return  # asked again if still needed
        if result.problem is not None:
            self._failed = (asked, f"help: {result.problem}")
            return
        blocked = self._first_blocked(result.legs, here)
        if blocked is None or blocked[0] > request.next_index:  # it takes the mower farther
            self._adopt(result)

    def _first_blocked(self, legs: list[PlanLeg], here: XY) -> tuple[int, KeepOut] | None:
        """The first leg still to drive that comes too near a keep-out, and which one.

        Too near a thing: its size plus what the Pi itself asks of a leg it drives (the
        mower's reach, the clearance and the stopping distance). Planned legs keep more.
        Too near a person or an animal: anywhere inside their whole planned radius.
        """
        rest = legs[self.state.next_index :]
        keep_outs = self.state.keep_outs
        if not keep_outs or not rest:
            return None
        points = np.array([here] + [(leg.x, leg.y) for leg in rest])
        centres = np.array([(k.x, k.y) for k in keep_outs])
        need = np.array(
            [  # planned legs run along the edge of a radius: 2 cm of rounding
                self._radius(k) - 0.02 if k.living else self._size(k) + self.room.drive
                for k in keep_outs
            ]
        )
        hit = _distances(centres, points[:-1], points[1:]) < need[:, None]
        # A way-out leg starts inside the things it leaves (never a person or an animal).
        hit[:, 0] &= [k.living or k.id not in rest[0].leaving for k in keep_outs]
        if not hit.any():
            return None
        first = int(np.argmax(hit.any(axis=0)))
        return self.state.next_index + first, keep_outs[int(np.argmax(hit[:, first]))]

    # ---- what the detector saw --------------------------------------------
    def _linger_s(self, k: KeepOut) -> float:
        cfg = self.cfg
        if not k.living:
            grown = cfg.free_view_s + cfg.free_view_per_sighting_s * k.sightings
            return min(grown, cfg.free_view_max_s)
        if k.close:  # maybe under or beside the picture, not gone: the longest wait
            return cfg.living_linger_max_s
        grown = cfg.living_linger_s + cfg.living_per_sighting_s * k.sightings
        return min(grown, cfg.living_linger_max_s)

    def _may_be_gone(self, k: KeepOut, here: XY, heading: float | None, boxes: list) -> bool:
        """Does this frame, without it, count towards ``k`` being gone?

        Not if its spot is in the picture with something nearer in front. Out of the picture,
        only somebody who walks may have left: a thing has not.
        """
        if heading is None:
            return k.living
        dx, dy = k.x - here[0], k.y - here[1]
        away = math.hypot(dx, dy)
        bearing = _wrap(math.degrees(math.atan2(dx, dy)) - heading)
        if not (
            self.cfg.view_min_m <= away <= min(self.cfg.view_max_m, k.seen_from + 0.5)
            and abs(bearing) <= self.cfg.view_half_angle_deg
        ):
            return k.living
        return not any(
            d.range_m < away and abs(_wrap(d.bearing_deg - bearing)) < self.cfg.hidden_angle_deg
            for d in boxes
        )

    def _on_map(self, d: Detection, place: XY, heading: float) -> bool:
        """Is this a structure that the map keeps the mower off already?

        A fence beside the row is one box from next to the mower to far ahead, and the middle of
        its lower edge lies on the free lawn in front. But the fence goes on beside the mower: it
        is where the side of the picture cuts the box off. What stands in the way is not cut off
        until the mower is close, and has its keep-out by then.
        """
        if d.cls not in STRUCTURES:
            return False
        error = self.cfg.on_map_m + self.cfg.on_map_nod * d.range_m**2
        ahead = math.radians(heading)
        for aside in [0.0] if d.cls in CROWNS else [0.0, *(d.cut_m or ())]:
            spot = Point(place[0] + aside * math.cos(ahead), place[1] - aside * math.sin(ahead))
            if self._mapped.distance(spot) < error or not self.boundary.covers(spot):
                return True
        return False

    def _match(self, here: XY, heading: float, boxes: list, *, new_frame: bool) -> set[int]:
        """Give every box its keep-out; returns their ids. Where there is none it gets a new one,
        but for a structure that is on the map: the rows are planned beside it."""
        seen: set[int] = set()
        keep_outs = self.state.keep_outs
        for d in sorted(boxes, key=lambda d: d.range_m):  # the nearest is placed best
            angle = math.radians(heading + d.bearing_deg)
            x = here[0] + d.range_m * math.sin(angle)
            y = here[1] + d.range_m * math.cos(angle)
            living = d.cls in LIVING
            gate = self.cfg.follow_m if living else self.cfg.obstacle_radius_m
            near = [
                k
                for k in keep_outs
                if k.living == living
                and math.dist((k.x, k.y), (x, y)) < gate
                and not (living and k.id in seen)  # two in one picture are two
            ]
            if near:
                k = min(near, key=lambda k: math.dist((k.x, k.y), (x, y)))
                if living:
                    k.x, k.y, k.cls = x, y, d.cls
                if new_frame and k.id not in seen:
                    k.sightings += 1
                k.unseen_s = 0.0
                keep_outs.remove(k)  # the latest seen last: the cap drops from the front
            elif self._on_map(d, (x, y), heading):
                continue
            else:
                k = KeepOut(d.cls, x, y, living, id=next(self._ids))
                log.info("keep-out: %s, %.1f m from the mower", d.cls, d.range_m)
            keep_outs.append(k)
            k.close = d.range_m < self.cfg.view_min_m
            k.seen_from = max(k.seen_from, d.range_m)
            seen.add(k.id)
        del keep_outs[: -self.cfg.max_obstacles]
        return seen

    def _observe(self, up: Uplink, here: XY, watched_s: float) -> bool:
        """Bring the keep-outs up to date with one report; False: boxes that cannot be placed."""
        older = getattr(up, "detector", None) is None
        boxes = [
            d
            for d in up.detections
            if d.cls not in SURFACES and not (older and d.conf < self.cfg.min_obstacle_conf)
        ]
        if boxes and up.heading_deg is None:
            return False
        seen = self._match(here, up.heading_deg, boxes, new_frame=older or watched_s > 0)
        # Only new frames with a complete list show that something is gone.
        if watched_s and not up.detections_dropped:
            for k in self.state.keep_outs:
                if k.id not in seen and self._may_be_gone(k, here, up.heading_deg, boxes):
                    k.unseen_s += watched_s
            self.state.keep_outs = [
                k for k in self.state.keep_outs if k.unseen_s < self._linger_s(k)
            ]
        return True

    def clear_keep_outs(self) -> None:
        """An operator says the yard is clear: forget them all and plan the rest again."""
        self.state.keep_outs = []
        self._job = self._failed = None
        self._wanted = True

    # ---- coverage accounting ---------------------------------------------
    def coverage_fraction(self, upto: int | None = None) -> float:
        area = self.free_area()
        cov = _covered(self.room.cut, self.legs[: (len(self.legs) if upto is None else upto)])
        return 0.0 if cov is None or area.area == 0 else cov.intersection(area).area / area.area

    def violations(self) -> list[int]:
        """Legs still to be driven that leave the free area (must be empty)."""
        area = self.free_area().buffer(_EDGE_M)
        return [
            i
            for i in range(self.state.next_index + 1, len(self.legs))
            if not area.covers(
                _line((self.legs[i - 1].x, self.legs[i - 1].y), (self.legs[i].x, self.legs[i].y))
            )
        ]

    # ---- link -------------------------------------------------------------
    def _waypoint(self, leg: PlanLeg) -> Waypoint:
        lat, lon = self.frame.ll(leg.x, leg.y)
        return Waypoint(lat=lat, lon=lon, blade=leg.blade)

    def waypoints(self) -> list[Waypoint]:
        return [self._waypoint(leg) for leg in self.legs]

    def _elapsed(self, up: Uplink) -> tuple[float, float]:
        """(seconds since the last report, seconds of camera frames newly processed)."""
        now = up.t_ms / 1000.0
        same = up.sid == self._sid
        passed = min(max(now - self._t, 0.0), _GAP_S) if same else 0.0
        detector = getattr(up, "detector", None)
        frame = None
        if detector is not None and detector.state == "live" and detector.age_s is not None:
            frame = now - detector.age_s
        watched = 0.0
        if same and frame is not None and self._frame_t is not None:
            watched = min(max(frame - self._frame_t, 0.0), _GAP_S)
            frame = max(frame, self._frame_t)
        self._sid, self._t, self._frame_t = up.sid, now, frame
        return passed, watched

    def _off_ground(self, here: XY) -> bool:
        """Would the Pi refuse the straight line to the next point (boundary, no-go zones)?"""
        if self.state.next_index >= len(self.legs):
            return False
        leg = self.legs[self.state.next_index]
        return not self._near_ground.covers(_line(here, (leg.x, leg.y)))

    def _inside(self, k: KeepOut, here: XY, leaving: frozenset[int]) -> bool:
        away = math.dist(here, (k.x, k.y))
        if k.living:  # no leg from here is clear of their radius: and clearly out of it again
            slack = self.cfg.living_slack_m if k.id in self._someone_close else 0.0
            return away < self._radius(k) + slack
        return k.id not in leaving and away < self._size(k) + self.room.stand

    def _hold_for(self, here: XY, passed_s: float, live: bool) -> tuple[str | None, int | None]:
        """Why the mower may not move on now (None: it may), and the first leg it must not be
        sent yet. Asks for the plans that are owed."""
        i = self.state.next_index
        leaving = self.legs[i].leaving if i < len(self.legs) else frozenset()
        inside = [k for k in self.state.keep_outs if self._inside(k, here, leaving)]
        self._someone_close = frozenset(k.id for k in inside if k.living)
        someone = next((k for k in inside if k.living), None)
        if someone is not None:  # never drive off with somebody this close
            self._someone_close_s += passed_s
            self._waiting_for = frozenset()
            if self._someone_close_s >= self.cfg.help_after_s:
                return "help: someone stays close", None
            return f"waiting: {someone.cls} close", None
        self._someone_close_s = 0.0
        if inside:
            ids = frozenset(k.id for k in inside)
            if not ids <= self._waiting_for:  # something new: wait again
                self._waiting_for, self._waited_s = ids, 0.0
            self._waited_s += passed_s
            if self._waited_s < self.cfg.way_out_wait_s:
                return f"waiting: {inside[0].cls} close", None
            return self._ask(here, i, "planning: a way out"), None
        self._waiting_for = frozenset()
        blocked = self._first_blocked(self.legs, here)
        # Nothing clear to go on with, or (an older Pi) nobody says the camera is looking.
        if blocked is not None and (blocked[0] == i or not live):
            return self._ask(here, i, f"planning: {blocked[1].cls} ahead"), None
        if self._off_ground(here):
            return self._ask(here, i, "planning"), None
        if self._wanted and i < len(self.legs):  # a new plan is owed: make it before driving on
            return self._ask(here, i, "planning"), None
        if blocked is not None:  # drive up to it: nothing from there on is sent
            end, thing = blocked
            # Round a thing, plan on from there meanwhile. Whoever walks will most likely be
            # gone by then, and a plan round them would leave out the rows where they were.
            if not thing.living:
                before = self.legs[end - 1]
                self._ask((before.x, before.y), end, "planning")
            return None, end
        # A keep-out the plan goes round is gone: the next pause, or the end, takes it in.
        freed = not self._avoided <= {k.id for k in self.state.keep_outs}
        if i >= len(self.legs):
            if freed or self._wanted:
                return self._ask(here, i, "planning"), None
            return "help: rest unreachable" if self._unreachable else "done", None
        if freed and self._paused:
            self._wanted = True
            return self._ask(here, i, "planning"), None
        return None, None

    def _answer(self, up: Uplink, why: str | None, end: int | None = None) -> Downlink:
        """Answer ``up``: echo its ``sid``/``seq`` so the Pi can tell this reply is fresh.
        A pause says why in ``plan_id``, which the Pi does not otherwise read on a pause.
        ``end``: the first leg not to send yet."""
        self._paused = why is not None
        if why is None and end is None:
            self._failed = None
        if why != self._said:
            self._said = why
            self._log_reason(why)
        i = self.state.next_index
        stop = i + MAX_WAYPOINTS if end is None else min(i + MAX_WAYPOINTS, end)
        window = [] if why else [self._waypoint(leg) for leg in self.legs[i:stop]]
        return Downlink(
            sid=up.sid,
            ack=up.seq,
            plan_id=why[:32] if why else self.state.plan_id,
            start_index=i,
            waypoints=window,
            pause=why is not None,
        )

    def _log_reason(self, why: str | None) -> None:
        now = time.monotonic()
        if now - self._logged.get(why, -math.inf) < _LOG_EVERY_S:
            return
        self._logged[why] = now
        if why is None:
            log.info("moving on")
        else:
            log.log(logging.WARNING if why.startswith("help") else logging.INFO, "pause: %s", why)

    def on_uplink(self, up: Uplink) -> Downlink:
        """Take in a report and answer it at once: the next window, or a pause and why."""
        passed_s, watched_s = self._elapsed(up)
        if up.waypoint_index is not None:
            self.state.next_index = max(
                self.state.next_index, min(up.waypoint_index, len(self.legs))
            )
        if up.lat is None or up.lon is None or up.fix != self.cfg.require_fix:
            return self._answer(up, "no fix")
        # Boxes are placed from the antenna, which the Pi reports. Legs and distances are
        # about the mower's position: the turning point once the antenna's place is measured.
        antenna = here = self.frame.xy((up.lat, up.lon))
        if up.heading_deg is not None:
            turning = self.room.outline.turning_point(up.lat, up.lon, up.heading_deg)
            here = self.frame.xy(turning)
        detector = getattr(up, "detector", None)  # None: an older Pi, its state unknown
        state = None if detector is None else detector.state
        placed = True
        if state in (None, "live"):
            placed = self._observe(up, antenna, watched_s)
        self._collect(here)
        if up.estop or up.hold_fault:
            return self._answer(up, "estop" if up.estop else "hold fault")
        if state not in (None, "live"):
            return self._answer(up, f"detector {state}")
        if not placed:
            return self._answer(up, "no heading")
        return self._answer(up, *self._hold_for(here, passed_s, state == "live"))

    # ---- resume -----------------------------------------------------------
    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "plan_id": self.state.plan_id,
                    "next_index": self.state.next_index,
                    "keep_outs": [asdict(k) for k in self.state.keep_outs],
                    "legs": [[leg.x, leg.y, leg.blade] for leg in self.legs],
                }
            )
        )

    def load(self, path: Path) -> None:
        data = json.loads(path.read_text())
        known = [KeepOut(**k) for k in data.get("keep_outs", [])]
        # An older file knows places only: not what was there, nor from how far it was seen.
        known += [
            KeepOut("obstacle", x, y, living=False, seen_from=self.cfg.view_max_m)
            for x, y in data.get("obstacles_xy", [])
        ]
        for k in known:
            k.id = next(self._ids)
        self.state = CoverageState(data["plan_id"], data["next_index"], known)
        self.legs = [PlanLeg(x, y, b) for x, y, b in data["legs"]]
        self._avoided = frozenset(k.id for k in known)
        # An older file's plan may stop short (it dropped what it could not reach), and a
        # finished plan costs nothing to look at again.
        self._wanted = "keep_outs" not in data or self.state.next_index >= len(self.legs)
        self._job = self._failed = None
