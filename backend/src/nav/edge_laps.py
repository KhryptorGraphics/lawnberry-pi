"""Laps along the edge of a lawn and round its beds, for a mower with a measured antenna.

A zero-turn mower can only turn on the spot where the whole circle it sweeps is free, 2.4 m from
a fence. Nearer to it, it has to drive a curve that its outline fits. So a mow starts with laps,
always with the line on the mower's left, where the deck ends (the deflector is on the right),
and the turns of the later rows are made on what the laps have cut.

The path of a lap is that of the *turning point*. In a right-hand bend it is the front left
corner that comes nearest to the fence. There the corner is led along the fence, round the bend
in the smallest circle it can, and the rest of the machine follows it as a trailer follows its
hitch: nothing that only drives forwards gets closer.

Metres east and north, headings in radians clockwise from north. Pure geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .fence_limits import SPEED_ERROR_SHARE
from .outline_fence import OutlineFence, place
from .path_follower import stops

STEP_M = 0.1  # between two points of a path while it is worked out
TURN_RADIUS_M = 1.0  # the tightest curve a lap is planned with
_CALMER_M = (1.0, 1.5, 2.5, 4.0)  # and wider ones, for an edge that it does not fit
# The driven path is this near the one worked out: the first that has no sharp bend.
_SMOOTH_M = (0.015, 0.008, 0.004, 0.002)
_SHARPEST_DEG = 18.0  # bend at one point of a lap: well under ``pivot_enter_deg``
# In a bend the mower may be this much farther along its path than it should, or turn later.
_FRONT_SPARE_M = 0.15
_ENTRY_ANGLES = (20.0, 30.0, 40.0)
_EXITS = ((4.0, 25.0), (2.5, 35.0), (1.5, 50.0), (1.5, 80.0))  # (radius, angle) of the way out


@dataclass(frozen=True)
class Lap:
    """One lap as it is driven. ``points[0]`` and ``points[-1]`` are places to turn."""

    points: np.ndarray
    slow: bool  # beside the fence: driven at the edge speed, and begun where its way in is

    @property
    def length(self) -> float:
        return float(np.hypot(*np.diff(self.points, axis=0).T).sum())

    def begun_near(self, here: tuple[float, float] | None) -> Lap:
        """The same lap from the place on it nearest to ``here``."""
        import shapely  # type: ignore

        if self.slow or here is None:
            return self
        sides = shapely.linestrings(np.stack([self.points[:-1], self.points[1:]], axis=1))
        side = int(np.argmin(shapely.distance(sides, shapely.points(here))))
        at = shapely.line_interpolate_point(
            sides[side], shapely.line_locate_point(sides[side], shapely.points(here))
        )
        start = shapely.get_coordinates(at)
        around = np.concatenate([self.points[side + 1 : -1], self.points[: side + 1]])
        points = np.vstack([start, around, start])
        keep = np.concatenate([[True], np.hypot(*np.diff(points, axis=0).T) > 0.05])
        keep[-1] = True
        return Lap(points[keep], slow=False)


def shrink(region: Any, distance_m: float) -> Any:
    return region.buffer(-distance_m, quad_segs=16)


def _opened(region: Any, radius_m: float) -> Any:
    """``region`` without its parts narrower than two radii, its corners round."""
    return region.buffer(-radius_m, quad_segs=16).buffer(radius_m, quad_segs=16)


def polygons(region: Any) -> list[Any]:
    parts = getattr(region, "geoms", [region])
    return [g for g in parts if g.geom_type == "Polygon" and g.area > 1e-6]


def _with_outside_left(ring: Any, bed: bool) -> np.ndarray:
    """A closed ring in the direction that has the outside, or the bed, on the left."""
    xy = np.asarray(ring.coords)
    return xy if ring.is_ccw == bed else xy[::-1]


def rings(region: Any) -> list[np.ndarray]:
    """Every edge of a region, with the outside on the left: closed, last point = first."""
    return [
        _with_outside_left(ring, bed)
        for part in polygons(region)
        for ring, bed in ((part.exterior, False), *((r, True) for r in part.interiors))
    ]


def _even(ring: np.ndarray) -> np.ndarray:
    """Points ``STEP_M`` apart round a closed ring, without the repeated last one."""
    import shapely  # type: ignore

    line = shapely.linestrings(ring)
    count = max(12, int(line.length / STEP_M))
    at = np.linspace(0.0, line.length, count, endpoint=False)
    return shapely.get_coordinates(shapely.line_interpolate_point(line, at))


def _forwards(points: np.ndarray, headings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A closed path without the places where the mower would have to back up.

    There are some at the mouth of a neck too narrow for the lap: the front corner is led in
    and out again. A straight line across the mouth takes their place.
    """
    count = len(points)
    for reach in (0.5, 1.0, 1.5, 2.0, 3.0):
        step = np.roll(points, -1, 0) - points
        back = step[:, 0] * np.sin(headings) + step[:, 1] * np.cos(headings) < 0.0
        if not back.any():
            break
        margin = round(reach / STEP_M)
        near = np.convolve(np.tile(back, 3), np.ones(2 * margin + 1), "same")[count:-count] > 0.0
        if near.all():
            break
        kept = np.flatnonzero(~near)
        whole = np.arange(count)
        points = np.stack(
            [np.interp(whole, kept, points[kept, axis], period=count) for axis in (0, 1)], axis=1
        )
        headings = _headings(points)
    return points, headings


def _headings(points: np.ndarray) -> np.ndarray:
    """The direction of travel at each point of a closed path, without jumps."""
    way = np.roll(points, -1, 0) - np.roll(points, 1, 0)
    return np.unwrap(np.arctan2(way[:, 0], way[:, 1]))


class LapPlanner:
    """Laps of ``area`` (the zone to mow) inside ``fence``, driven at ``speed_mps``."""

    def __init__(self, fence: OutlineFence, area: Any, cut_m: float, speed_mps: float) -> None:
        self.fence, self.area, self.cut_m, self.speed_mps = fence, area, cut_m, speed_mps
        limits = fence.limits
        ahead = speed_mps * (limits.reaction_s + SPEED_ERROR_SHARE) + _FRONT_SPARE_M
        self.body = np.array(limits.outline.body(limits.heading_error_deg, ahead))
        # The body's leftmost point: the front left corner at the largest heading error.
        self._corner = self.body[np.argmin(self.body[:, 1])]
        self._keep = fence.body_keeps_m + limits.tracking_error_m
        # How far the turning point stays from the fence on the first lap.
        self.offset_m = self._keep - float(self._corner[1])
        # Where the mower may turn on the spot.
        self.turn_keep_m = limits.margin_m + limits.turn_overshoot_m

    def region(self, inwards_m: float) -> Any:
        """Where the turning point may be on a lap ``inwards_m`` inside the first one."""
        return shrink(self.fence.free, self.offset_m + inwards_m).intersection(
            shrink(self.area, self.cut_m / 2.0 + inwards_m)
        )

    def laps(self, inwards_m: float) -> list[Lap]:
        """One lap round each edge of ``region(inwards_m)``, as far as the mower fits there."""
        region = self.region(inwards_m)
        if self.offset_m + inwards_m >= self.turn_keep_m:
            return self._square_laps(region)
        out = []
        for part in polygons(_opened(region, TURN_RADIUS_M)):
            out += self._edge_laps(part.exterior, bed=False)
            for hole in part.interiors:
                out += self._edge_laps(hole, bed=True)
        return out

    def _edge_laps(self, ring: Any, bed: bool) -> list[Lap]:
        """The laps along one edge: at an edge too crooked for the mower along a calmer line,
        which cuts across the bays it cannot follow."""
        from shapely.geometry import Polygon  # type: ignore

        shape = Polygon(ring)
        best: list[Lap] = []
        for radius in _CALMER_M:
            if bed:  # the free side is outside
                calm = shape.buffer(radius, quad_segs=16).buffer(-radius, quad_segs=16)
            else:
                calm = _opened(shape, radius)
            tried = [
                self._round_lap(_with_outside_left(part.exterior, bed)) for part in polygons(calm)
            ]
            laps = [lap for lap in tried if lap is not None]
            if sum(lap.length for lap in laps) > sum(lap.length for lap in best) + 1.0:
                best = laps
            if len(laps) == len(tried):
                break
        return best

    # ------------------------------------------------- where it can turn on the spot

    def _square_laps(self, region: Any) -> list[Lap]:
        # Without the narrow tips and the wobble of a taught line: every bend costs a stop.
        tidy = region.buffer(-0.2, join_style=2).buffer(0.2, join_style=2).simplify(0.05)
        out = []
        for ring in rings(tidy.intersection(region.buffer(0.02))):
            steps = np.hypot(*np.diff(ring, axis=0).T)
            if steps.sum() < 2.0:
                continue
            start = int(np.argmax(steps))
            around = np.concatenate([ring[start:-1], ring[: start + 1]])
            out.append(Lap(around, slow=False))
        return out

    # --------------------------------------------------------------- beside the fence

    def _round_lap(self, ring: np.ndarray) -> Lap | None:
        """The lap that keeps closest to the fence; None when no lap fits."""
        path = _even(ring)
        keep = self._keep
        for _ in range(4):
            led, headings = _forwards(*self._lead_corner(path, keep))
            room = self.fence.body_room(self.body, led, headings).min()
            short = self.fence.body_keeps_m + 0.7 * self.fence.limits.tracking_error_m - room
            if short <= 0.0:
                if self._driven(np.vstack([led, led[:1]])) is None:
                    return None
                points = self._with_ways(led, headings)
                return None if points is None else Lap(points, slow=True)
            keep += min(0.2, short + 0.01)
        return None

    def _corner_at(self, points: np.ndarray, headings: np.ndarray) -> np.ndarray:
        return place(self._corner[None, :], points, headings)[:, 0]

    def _lead_corner(self, path: np.ndarray, keep: float) -> tuple[np.ndarray, np.ndarray]:
        """The closed path pulled in where its front left corner would come too close."""
        import shapely  # type: ignore

        headings = _headings(path)
        corner = self._corner_at(path, headings)
        ahead, left = float(self._corner[0]), -float(self._corner[1])
        room = _opened(shrink(self.fence.free, keep), math.hypot(TURN_RADIUS_M + left, ahead))
        spots = shapely.points(corner)
        out = ~shapely.covers(room.buffer(1e-3), spots)
        if room.is_empty or not out.any():
            return path, headings
        corner[out] = shapely.get_coordinates(shapely.shortest_line(room, spots[out]))[::2]
        led, headings = self._trail(np.tile(corner, (2, 1)), float(headings[0]))
        return led[len(corner) :], headings[len(corner) :]  # the second time it has settled

    def _trail(self, corner: np.ndarray, heading: float) -> tuple[np.ndarray, np.ndarray]:
        """Where the turning point goes, and how the mower faces, when its front left corner is
        led along ``corner`` and it starts facing ``heading``."""
        ahead = float(self._corner[0])
        steps = np.diff(corner, axis=0, prepend=corner[:1])
        headings = np.empty(len(corner))
        for i, (east, north) in enumerate(steps.tolist()):
            heading += (east * math.cos(heading) - north * math.sin(heading)) / ahead
            headings[i] = heading
        arm = place(self._corner[None, :], np.zeros_like(corner), headings)[:, 0]
        return corner - arm, headings

    # ---------------------------------------------------------- onto the lap and off it

    def _fits(self, points: np.ndarray, headings: np.ndarray) -> bool:
        return bool(
            self.fence.body_room(self.body, points, headings).min()
            >= self.fence.body_keeps_m + 0.5 * self.fence.limits.tracking_error_m
        )

    def _with_ways(self, lap: np.ndarray, headings: np.ndarray) -> np.ndarray | None:
        """From a place to turn onto the closed lap, once round, a little on, and off again."""
        corner = self._corner_at(lap, headings)
        count = len(lap)
        for start in self._starts(headings):
            order = (start + np.arange(count)) % count
            for angle in _ENTRY_ANGLES:
                entry = self._entry(corner[start], headings[start] - math.radians(angle))
                if entry is None:
                    continue
                led = np.vstack([entry, corner[order], corner[order]])
                points, facing = self._trail(led, headings[start] - math.radians(angle))
                on = len(entry)
                if not self._fits(points[: on + 80], facing[: on + 80]):
                    continue
                # The second time round starts where the first came onto the lap: go on until
                # it has cut what the way in left out.
                gap = np.hypot(*(points[on : on + count] - points[on + count :]).T)
                late = np.nonzero(gap > 0.03)[0]
                end = on + count + (int(late[-1]) + 1 if len(late) else 0)
                away = self._way_off(points, facing, end)
                if away is not None:
                    driven = self._driven(np.vstack([points[: away[0] + 1], away[1]]))
                    if driven is not None:
                        return driven
        return None

    def _driven(self, points: np.ndarray) -> np.ndarray | None:
        """The path with only the points it needs. None when the mower could not drive it as
        the start check and the fence see it: without a stop, and with room all along."""
        import shapely  # type: ignore

        line = shapely.linestrings(points)
        for near in _SMOOTH_M:
            path = shapely.get_coordinates(line.simplify(near))
            if not stops(path, _SHARPEST_DEG)[1:-1].any():
                break
        else:
            return None
        halts = np.zeros(len(path), dtype=bool)
        halts[[0, -1]] = True
        room = self.fence.path_room(path, self.speed_mps, halts).min()
        return path if room >= self.fence.body_keeps_m + 0.02 else None

    @staticmethod
    def _starts(headings: np.ndarray) -> np.ndarray:
        """Places on the lap to try, straightest stretch ahead first, a metre apart."""
        count = len(headings)
        step = max(1, round(1.0 / STEP_M))
        at = np.arange(0, count, step)
        whole = np.concatenate([headings, headings + (headings[-1] - headings[0])])
        ahead = min(count - 1, round(8.0 / STEP_M))
        bend = np.array([np.ptp(whole[i : i + ahead]) for i in at])
        return at[np.argsort(np.round(bend, 1), kind="stable")][:40]

    def _turns_at(self, points: np.ndarray) -> np.ndarray:
        return self.fence.spot_room(points) >= self.turn_keep_m

    def _entry(self, corner: np.ndarray, heading: float) -> np.ndarray | None:
        """The straight way of the front left corner to its place on the lap, from the nearest
        spot where the mower can turn."""
        back = np.arange(1, round(12.0 / STEP_M)) * STEP_M
        way = corner - back[:, None] * np.array([math.sin(heading), math.cos(heading)])
        arm = place(self._corner[None, :], np.zeros((1, 2)), np.array([heading]))[0, 0]
        free = np.nonzero(self._turns_at(way - arm))[0]
        return way[: free[0] + 1][::-1] if len(free) else None

    def _way_off(
        self, points: np.ndarray, headings: np.ndarray, end: int
    ) -> tuple[int, np.ndarray] | None:
        """(where the lap is left, the way from there to a spot where the mower can turn)."""
        for leave in range(end, min(len(points), end + round(25.0 / STEP_M)), 5):
            for radius, angle in _EXITS:
                bend = np.arange(1, max(2, round(radius * math.radians(angle) / STEP_M)) + 1)
                facing = headings[leave] + np.minimum(bend * STEP_M / radius, math.radians(angle))
                straight = np.full(round(8.0 / STEP_M), facing[-1])
                facing = np.concatenate([facing, straight])
                way = points[leave] + STEP_M * np.cumsum(
                    np.stack([np.sin(facing), np.cos(facing)], axis=1), axis=0
                )
                free = np.nonzero(self._turns_at(way))[0]
                free = free[free >= len(bend)]
                if len(free) and self._fits(way[: free[0] + 1], facing[: free[0] + 1]):
                    return leave, way[: free[0] + 1]
        return None


def cut_by(paths: list[np.ndarray], cut_m: float) -> Any:
    """What the deck cuts along these paths."""
    import shapely  # type: ignore

    lines = shapely.linestrings
    shapes = [shapely.buffer(lines(p), cut_m / 2.0, cap_style="flat") for p in paths]
    return shapely.union_all(shapes)


__all__ = ["Lap", "LapPlanner", "cut_by", "polygons", "rings", "shrink"]
