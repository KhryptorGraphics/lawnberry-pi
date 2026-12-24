"""How much room the whole machine has inside the fence, at a position and a heading.

For a mower whose antenna is measured (``mower_outline``): its position is the point it turns
about, so its outline can be laid on the map. A mower that turns on the spot is a circle; one
that drives is its outline at its heading, widened by the errors of heading and position and by
the way it still rolls after a stop. The drive loop, the start check and the coverage planner
all ask here.

Coordinates are metres east and north, headings radians clockwise from north. Pure geometry.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from .fence_limits import FenceLimits
from .path_follower import Polyline

XY = tuple[float, float]
# The body of a driving mower is checked this often along a leg.
_STEP_M = 0.2


class OutlineFence:
    """``yard``: everything inside the boundaries. ``beds``: the exclusion zones (shapely)."""

    def __init__(self, yard: Any, beds: Sequence[Any], limits: FenceLimits) -> None:
        from shapely import prepare  # type: ignore
        from shapely.ops import unary_union  # type: ignore

        self.limits = limits
        self.free = yard.difference(unary_union(beds)) if beds else yard
        # Every line counts, also that of a bed that lies on the boundary or outside it.
        self.lines = unary_union([yard.boundary, *(bed.boundary for bed in beds)])
        prepare(self.free)
        prepare(self.lines)
        self._bodies: dict[float, np.ndarray] = {}

    # ------------------------------------------------------------- distances

    def spot_room(self, points: Sequence[XY] | np.ndarray) -> np.ndarray:
        """Distance from each point to the nearest line; -1 for one outside or on a bed."""
        import shapely  # type: ignore

        xy = np.asarray(points, dtype=float).reshape(-1, 2)
        inside = shapely.contains_xy(self.free, xy[:, 0], xy[:, 1])
        return np.where(inside, shapely.distance(self.lines, shapely.points(xy)), -1.0)

    def body_room(self, body: np.ndarray, points: Any, headings: Any) -> np.ndarray:
        """Distance from the body at each pose to the nearest line; -1 when it crosses one or
        its position is outside."""
        import shapely  # type: ignore

        xy = np.asarray(points, dtype=float).reshape(-1, 2)
        shapes = shapely.polygons(place(body, xy, np.asarray(headings, dtype=float).reshape(-1)))
        room = shapely.distance(self.lines, shapes)
        inside = shapely.contains_xy(self.free, xy[:, 0], xy[:, 1])
        return np.where(inside & (room > 0.0), room, -1.0)

    def _body(self, speed_mps: float) -> np.ndarray:
        speed = round(abs(speed_mps), 2)
        if speed not in self._bodies:
            self._bodies[speed] = np.array(self.limits.body(speed))
        return self._bodies[speed]

    @property
    def body_keeps_m(self) -> float:
        """What the outline of a driving mower keeps from every line, errors included."""
        return self.limits.clearance_m + self.limits.pose_error_m

    # ---------------------------------------------------------------- checks

    def moving_room(
        self, at: XY, heading: float, left_mps: float, right_mps: float, drift_m: float = 0.0
    ) -> float:
        """The room of a mower that drives on under these wheel speeds until it has stopped.

        ``drift_m``: how much farther along it may be than ``at``. Both ways to go on are
        covered: the curve the speeds make and straight ahead, should one side not follow.
        """
        import shapely  # type: ignore

        speed, reaction = (left_mps + right_mps) / 2.0, self.limits.reaction_s
        turn = (left_mps - right_mps) / self.limits.outline.track_m
        body = np.array(
            self.limits.outline.body(
                self.limits.heading_error_deg, abs(speed) * reaction + max(0.0, drift_m)
            )
        )
        xy, headings = [at], [heading]
        if speed and turn:
            for t in (reaction / 2.0, reaction):
                chord = 2.0 * speed / turn * math.sin(turn * t / 2.0)
                along = heading + turn * t / 2.0
                xy.append((at[0] + chord * math.sin(along), at[1] + chord * math.cos(along)))
                headings.append(heading + turn * t)
            still = np.array(self.limits.outline.body(self.limits.heading_error_deg, drift_m))
            bent = place(still, np.array(xy[1:]), np.array(headings[1:]))
            straight = place(body, np.array(xy[:1]), np.array(headings[:1]))
            corners = np.concatenate([bent.reshape(-1, 2), straight.reshape(-1, 2)])
        else:
            corners = place(body, np.array(xy), np.array(headings)).reshape(-1, 2)
        hull = shapely.convex_hull(shapely.multipoints(corners))
        room = float(shapely.distance(self.lines, hull))
        return room if room > 0.0 and shapely.contains_xy(self.free, *at) else -1.0

    def leg_ok(self, a: XY, b: XY, speed_mps: float) -> bool:
        """The straight leg ``a`` -> ``b`` can be driven at this speed."""
        return bool(self.path_room([a, b], speed_mps)[0] >= self.body_keeps_m - 1e-6)

    def path_room(self, points: Any, speeds: Any, stop: np.ndarray | None = None) -> np.ndarray:
        """The least room of the driving body on each leg of a path (``speeds``: per leg).

        ``stop``: the points where the mower stops and turns (default: all). Through the others
        it drives, and faces along the path as ``PathFollower`` smooths it.
        """
        path = np.asarray(points, dtype=float).reshape(-1, 2)
        legs = len(path) - 1
        speed = np.round(np.abs(np.broadcast_to(np.asarray(speeds, dtype=float), legs)), 2)
        halts = np.arange(legs + 1) if stop is None else np.flatnonzero(stop)
        spots, headings, owners, straight = [], [], [], []
        for first, last in zip(halts[:-1], halts[1:], strict=True):
            line = Polyline(path[first : last + 1])
            if line.length < 1e-3:
                continue
            if last - first == 1:
                straight.append(first)
                continue
            at = np.linspace(0.0, line.length, max(2, math.ceil(line.length / _STEP_M) + 1))
            spots.append(line.at(at))
            headings.append(line.heading(at))
            owners.append(first + line.leg(at))
        room = np.full(legs, math.inf)
        if straight:
            room[straight] = self._straight_room(path, np.array(straight), speed)
        if not spots:
            return room
        xy, facing, owner = np.concatenate(spots), np.concatenate(headings), np.concatenate(owners)
        for v in np.unique(speed[owner]):
            here = speed[owner] == v
            got = self.body_room(self._body(float(v)), xy[here], facing[here])
            np.minimum.at(room, owner[here], got)
        return room

    def _straight_room(self, path: np.ndarray, legs: np.ndarray, speed: np.ndarray) -> np.ndarray:
        """The room of whole legs driven straight: the body at both ends and all between."""
        import shapely  # type: ignore

        out = np.empty(len(legs))
        for v in np.unique(speed[legs]):
            here = speed[legs] == v
            a, b = path[legs[here]], path[legs[here] + 1]
            facing = np.arctan2(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])
            body = self._body(float(v))
            corners = np.concatenate([place(body, a, facing), place(body, b, facing)], axis=1)
            swept = shapely.convex_hull(
                shapely.multipoints(
                    corners.reshape(-1, 2), indices=np.repeat(np.arange(len(a)), corners.shape[1])
                )
            )
            room = shapely.distance(self.lines, swept)
            inside = shapely.contains_xy(self.free, a[:, 0], a[:, 1])
            out[here] = np.where(inside & (room > 0.0), room, -1.0)
        return out


def place(body: np.ndarray, xy: np.ndarray, headings: np.ndarray) -> np.ndarray:
    """The body's corners (ahead, right) at each pose: (poses, corners, 2)."""
    sin, cos = np.sin(headings)[:, None], np.cos(headings)[:, None]
    ahead, right = body[None, :, 0], body[None, :, 1]
    return np.stack(
        [xy[:, :1] + ahead * sin + right * cos, xy[:, 1:2] + ahead * cos - right * sin], axis=-1
    )


__all__ = ["OutlineFence", "place"]
