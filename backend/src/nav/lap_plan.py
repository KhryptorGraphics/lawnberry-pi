"""The mow of a lawn by a mower with a measured antenna: edge laps first, then rows.

1. Laps beside the fence and round the beds (``edge_laps``), as many as the turns of the rows
   need: a row ends where the mower can turn on the spot, and what lies outside of that must be
   cut by then.
2. Straight passes through necks that no lap and no row reaches (``coverage_rows``). They are
   also the ways from one part of the lawn to another.
3. Rows over the rest.

Between them the mower drives with the blade off, inside the area where it can turn on the spot
or along a pass of step 2. Metres east and north; the path is that of the turning point.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .coverage_route import TransitRouter
from .coverage_rows import Pass, Span, ordered, passes_through, row_spans
from .edge_laps import Lap, LapPlanner, cut_by, polygons, shrink
from .outline_fence import OutlineFence
from .path_follower import stops

XY = tuple[float, float]
MAX_LAPS = 4
RUN_UP_M = 6.0


@dataclass(frozen=True)
class Step:
    """The mower drives to ``to``; ``mow``: with the blade on; ``slow``: beside the fence."""

    to: XY
    mow: bool = False
    slow: bool = False


class _Ways:
    """Transits: inside the parts of the lawn where the mower can turn, and over the straight
    links between those parts."""

    def __init__(self, turn: Any, corner_clearance_m: float) -> None:
        self._router = TransitRouter(turn, corner_clearance_m)
        # Two places the router has no way between are two parts, even where they touch.
        self.parts = [
            piece
            for part in polygons(turn)
            for piece in polygons(part.buffer(-corner_clearance_m, join_style=2)) or [part]
        ]
        self._links: list[Pass] = []

    def join(self, links: list[Pass]) -> None:
        """Straight ways from part to part, each in the direction it can be driven."""
        self._links += links

    def part_of(self, p: XY) -> int | None:
        from shapely.geometry import Point  # type: ignore

        away = [part.distance(Point(p)) for part in self.parts]
        nearest = int(np.argmin(away)) if away else 0
        return nearest if away and away[nearest] < 1.0 else None

    def groups(self) -> list[set[int]]:
        """The parts that can be reached from one another."""
        found = [{i} for i in range(len(self.parts))]
        for a, b in self._links:
            one, two = self.part_of(a), self.part_of(b)
            if one is None or two is None:
                continue
            first = next(g for g in found if one in g)
            second = next(g for g in found if two in g)
            if first is not second:
                first |= second
                found.remove(second)
        return found

    def route(self, a: XY, b: XY) -> list[XY] | None:
        """The turn points from ``a`` to ``b``; None when there is no way."""
        one, two = self.part_of(a), self.part_of(b)
        if one is not None and one == two:
            return self._router.route(a, b)
        # From link to link, shortest first; within a part the straight distance will do.
        count = itertools.count()
        heap: list[tuple[float, int, XY, list[XY]]] = [(0.0, next(count), a, [])]
        seen: set[int] = set()
        while heap:
            length, _, here, links = heapq.heappop(heap)
            if self.part_of(here) == two:
                path, at = [], a
                for start, end in zip([*links[::2], b], [*links[1::2], b], strict=True):
                    via = self._router.route(at, start)
                    if via is None:
                        return None
                    path += [*via, start, end]
                    at = end
                return path[:-2]
            for i, (start, end) in enumerate(self._links):
                if i in seen or self.part_of(start) != self.part_of(here):
                    continue
                seen.add(i)
                far = length + math.dist(here, start) + math.dist(start, end)
                heapq.heappush(heap, (far, next(count), end, [*links, start, end]))
        return None

    def length(self, a: XY, b: XY) -> float:
        via = self.route(a, b)
        if via is None:
            return math.inf
        points = [a, *via, b]
        return sum(math.dist(p, q) for p, q in zip(points, points[1:], strict=False))


class LapPlan:
    """``steps`` mow the zones; ``cut`` is what the deck covers; ``lost`` names the zones, or
    parts of them, that have no way for the mower to them."""

    def __init__(
        self,
        fence: OutlineFence,
        zones: list[tuple[str, Any]],
        spacing_m: float,
        angle_deg: float,
        speed_mps: float,
        edge_speed_mps: float,
    ) -> None:
        self.fence, self.spacing_m, self.angle_deg = fence, spacing_m, angle_deg
        self.speed_mps, self.edge_speed_mps = speed_mps, edge_speed_mps
        self.cut_m = fence.limits.outline.cutting_width_m
        self.steps: list[Step] = []
        self.rows = 0
        self.lost: list[str] = []
        limits = fence.limits
        self.turn_keep_m = limits.margin_m + limits.turn_overshoot_m
        self.turn = shrink(fence.free, self.turn_keep_m)
        middle, angle = fence.free.centroid, math.radians(angle_deg)
        self._pivot, self._sin, self._cos = (middle.x, middle.y), math.sin(angle), math.cos(angle)
        self.mowable = shrink(fence.free, limits.clearance_m)
        self._here: XY | None = None
        self._cut_off = False  # something of the zone being mowed had no way to it

        jobs = [(name, area, *self._lap_and_pass(area)) for name, area in zones]
        self.ways = _Ways(self.turn, limits.arrival_radius_m)
        self.ways.join(self._links([p for job in jobs for p in job[3]]))
        self._home = self._largest_group([area for _, area in zones])
        for name, area, laps, passes in jobs:
            self._mow(name, area, laps, passes)
        if self.steps:
            self._run_up()
            self._slow_where_tight()
        self.cut = self._cut()

    # ------------------------------------------------------------------- the parts

    def _lap_and_pass(self, area: Any) -> tuple[list[Lap], list[Pass]]:
        """The edge laps of a zone, and the passes through its necks."""
        planner = LapPlanner(self.fence, area, self.cut_m, self.edge_speed_mps)
        laps: list[Lap] = []
        for i in range(MAX_LAPS):
            inwards = i * self.spacing_m
            laps += planner.laps(inwards)
            # A row ends where the mower can turn, and has to reach the last lap from there.
            if planner.offset_m + inwards + self.spacing_m - self.cut_m / 2 >= self.turn_keep_m:
                break
        by_rows = self.turn.buffer(self.cut_m / 2.0)
        cut = cut_by([lap.points for lap in laps], self.cut_m)
        need = self.mowable.intersection(area).difference(by_rows).difference(cut)
        return laps, passes_through(need, self.fence, self.turn_keep_m, self.cut_m, self.speed_mps)

    def _links(self, passes: list[Pass]) -> list[Pass]:
        """Ways from part to part: the passes, back over them where the outline fits that way
        too, and any other straight way that fits both ways."""
        from shapely.ops import nearest_points  # type: ignore

        links = list(passes)
        links += [(b, a) for a, b in passes if self.fence.leg_ok(b, a, self.speed_mps)]
        for one, two in itertools.combinations(self.ways.parts, 2):
            a, b = (p.coords[0] for p in nearest_points(one, two))
            if self.fence.leg_ok(a, b, self.speed_mps) and self.fence.leg_ok(b, a, self.speed_mps):
                links += [(a, b), (b, a)]
        return links

    def _largest_group(self, areas: list[Any]) -> set[int]:
        """The parts of the lawn that one job can mow: the largest set with ways between."""
        from shapely.ops import unary_union  # type: ignore

        wanted, parts = unary_union(areas), self.ways.parts
        groups = self.ways.groups()
        sizes = [sum(parts[i].intersection(wanted).area for i in g) for g in groups]
        return groups[int(np.argmax(sizes))] if groups else set()

    # ----------------------------------------------------------------- the driving

    def _reachable(self, p: XY) -> bool:
        return self.ways.part_of(p) in self._home

    def _go(self, to: XY, area: Any) -> bool:
        """To a place where something begins, inside the zone ``area`` that is being mowed.

        Blade off, but not for a short step from one row to the next: the clutch does not cycle
        for it, and it lies on ground of this zone. False: there is no way.
        """
        import shapely  # type: ignore

        here = self._here
        if here is not None and here != to:
            via = self.ways.route(here, to)
            if via is None:
                self._cut_off = True
                return False
            step = shapely.linestrings([here, to]).buffer(self.cut_m / 2.0, cap_style="flat")
            on = bool(
                not via
                and self.steps[-1].mow
                and math.dist(here, to) <= 4.0 * self.spacing_m
                and area.covers(step)
            )
            self.steps += [Step(p) for p in via]
            self.steps.append(Step(to, mow=on))
        elif here is None:
            self.steps.append(Step(to))
        self._here = to
        return True

    def _along(self, points: Any, area: Any, slow: bool = False) -> bool:
        """Drive along ``points`` with the blade on; off for the way in and the way out as far
        as they lie outside the zone. False: there is no way to the first point."""
        import shapely  # type: ignore

        path = [(float(x), float(y)) for x, y in points]
        if not self._go(path[0], area):
            return False
        legs = shapely.linestrings(np.stack([path[:-1], path[1:]], axis=1))
        strips = shapely.buffer(legs, self.cut_m / 2.0, cap_style="flat")
        inside = np.flatnonzero(shapely.covers(area.buffer(0.1), strips))
        first, last = (inside[0], inside[-1]) if len(inside) else (len(legs), -1)
        self.steps += [
            Step(p, mow=bool(first <= i <= last), slow=slow) for i, p in enumerate(path[1:])
        ]
        self._here = path[-1]
        return True

    def _mow(self, name: str, area: Any, laps: list[Lap], passes: list[Pass]) -> None:
        """One part of the zone after the other: its laps, its rows, then a pass out of it."""
        part_of = self.ways.part_of
        spans = self._spans(area, laps)
        laps_in = _by_part(laps, lambda lap: part_of(tuple(lap.points[0])))
        spans_in = _by_part(spans, lambda span: part_of(self._back(span.way(True)[0])))
        left = [p for p in passes if self._reachable(p[0]) and self._reachable(p[1])]
        todo = {i for i in (*laps_in, *spans_in) if i in self._home}
        lost = any(i not in self._home for i in (*laps_in, *spans_in)) or len(left) < len(passes)
        before, self._cut_off = len(self.steps), False
        while todo or left:
            here = None if self._here is None else part_of(self._here)
            if here in todo or here is None or not any(part_of(p[0]) == here for p in left):
                if not todo:
                    here = part_of(left[0][0])
                elif here not in todo:
                    here = self._nearest_part(todo, laps_in, spans_in)
                todo.discard(here)
                self._mow_part(area, laps_in.get(here, []), spans_in.get(here, []))
            out = next((p for p in left if part_of(p[0]) == here), None)
            if out is not None and not (part_of(out[1]) == here and todo):
                left.remove(out)
                self._along(out, area)
            elif not todo and out is None and left:
                self._along(left.pop(0), area)
        if len(self.steps) == before:
            self.lost.append(name)
        elif lost or self._cut_off:
            self.lost.append(f"part of {name}")

    def _nearest_part(self, todo: set[int], laps: dict, spans: dict) -> int:
        def begins(i: int) -> XY:
            if laps.get(i):
                return tuple(laps[i][0].points[0])
            return self._back(spans[i][0].way(True)[0])

        if self._here is None:  # where most is to do
            return max(todo, key=lambda i: sum(s.x1 - s.x0 for s in spans.get(i, [])))
        here = self._here
        return min(todo, key=lambda i: self.ways.length(here, begins(i)))

    def _mow_part(self, area: Any, laps: list[Lap], spans: list[Span]) -> None:
        for beside_the_fence in (True, False):
            pending = [lap for lap in laps if lap.slow is beside_the_fence]
            while pending:
                pending = [lap.begun_near(self._here) for lap in pending]
                here = self._here or tuple(pending[0].points[0])
                pending.sort(key=lambda lap: math.dist(here, lap.points[0]))
                lap = pending.pop(0)
                self._along(lap.points, area, lap.slow)
        here = None if self._here is None else self._there(self._here)
        rows = ordered(spans, here, lambda a, b: self.ways.length(self._back(a), self._back(b)))
        for start, end in rows:
            if start != end and self._along((self._back(start), self._back(end)), area):
                self.rows += 1

    # The rows are laid out east-west in a frame turned by their angle about the lawn's middle.
    def _back(self, p: XY) -> XY:
        x, y = p[0] - self._pivot[0], p[1] - self._pivot[1]
        return (
            self._pivot[0] + x * self._cos - y * self._sin,
            self._pivot[1] + x * self._sin + y * self._cos,
        )

    def _there(self, p: XY) -> XY:
        x, y = p[0] - self._pivot[0], p[1] - self._pivot[1]
        return (
            self._pivot[0] + x * self._cos + y * self._sin,
            self._pivot[1] - x * self._sin + y * self._cos,
        )

    def _spans(self, area: Any, laps: list[Lap]) -> list[Span]:
        """Rows over what the laps leave and a row can reach."""
        from shapely.affinity import rotate  # type: ignore

        field = self.mowable.intersection(area).intersection(self.turn.buffer(self.cut_m / 2.0))
        need = field
        if laps:
            need = need.difference(cut_by([lap.points for lap in laps], self.cut_m))
        # Slivers cost a turn each and are thinner than the error of a row.
        need = need.buffer(-0.05).buffer(0.05 + self.cut_m - self.spacing_m).intersection(field)
        # No row leaves the zone: its edge is the laps' to cut.
        inside = shrink(area, self.cut_m / 2.0 - 0.02)
        turn = rotate(self.turn.intersection(inside), -self.angle_deg, origin=self._pivot)
        return [
            span
            for part in polygons(need)
            if part.area > 0.3
            for span in row_spans(
                rotate(part, -self.angle_deg, origin=self._pivot), turn, self.cut_m, self.spacing_m
            )
        ]

    def _run_up(self) -> None:
        """Begin with a straight stretch: on it the direction of travel corrects the heading
        sensor before the mower comes near the fence."""
        (x, y), (x1, y1) = self.steps[0].to, self.steps[1].to
        bearing = math.atan2(x1 - x, y1 - y)
        inside = self.turn.buffer(1e-6)
        for turn in (0.0, 0.4, -0.4, 0.8, -0.8, 1.2, -1.2, 1.57, -1.57, 2.4, -2.4):
            way = bearing + turn
            start = (x - RUN_UP_M * math.sin(way), y - RUN_UP_M * math.cos(way))
            if _covers(inside, start, (x, y)):
                self.steps.insert(0, Step(start))
                return

    def _slow_where_tight(self) -> None:
        """Legs driven through at full speed that only fit at the edge speed get that."""
        path = np.array([step.to for step in self.steps])
        halts = stops(path, self.fence.limits.pivot_enter_deg)
        speeds = np.where([s.slow for s in self.steps[1:]], self.edge_speed_mps, self.speed_mps)
        speeds = np.where(halts[1:], np.minimum(speeds, 0.1), speeds)
        tight = self.fence.path_room(path, speeds, halts) < self.fence.body_keeps_m + 0.05
        for i in np.flatnonzero(tight & ~halts[1:]):
            self.steps[i + 1] = replace(self.steps[i + 1], slow=True)

    def _cut(self) -> Any:
        """What the deck covers with the blade on: square at both ends of every stretch."""
        stretches: list[list[XY]] = []
        last: XY | None = None
        for step in self.steps:
            if step.mow and last is not None:
                if not stretches or stretches[-1][-1] != last:
                    stretches.append([last])
                stretches[-1].append(step.to)
            last = step.to
        return cut_by([np.array(s) for s in stretches if len(set(s)) > 1], self.cut_m)


def _covers(area: Any, a: XY, b: XY) -> bool:
    from shapely.geometry import LineString  # type: ignore

    return bool(area.covers(LineString([a, b])))


def _by_part(things: list, part_of: Callable[[Any], int | None]) -> dict[int | None, list]:
    out: dict[int | None, list] = {}
    for thing in things:
        out.setdefault(part_of(thing), []).append(thing)
    return out


__all__ = ["LapPlan", "Step"]
