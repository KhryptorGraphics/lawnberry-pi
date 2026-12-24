"""Steering along a path of waypoints, for a mower whose turning point is known.

The mower drives *on the line* between the waypoints, not merely towards the next one: the rows
of a plan leave nothing uncut only if each is near its line (R28), and beside a fence the line
is where the outline fits. It stops and turns on the spot where the path bends sharply, and
drives through every gentler bend.

``PathFollower.look`` answers the heading to steer for, from the direction of the path and the
distance to the line, and the turn the path itself makes a moment ahead; ``effort`` makes a
difference between the wheels of it. ``trim_deg`` is learned
on straight stretches: a heading sensor that is off by a few degrees, or a slope, would
otherwise hold the mower beside its line. Pure: no clock, no services.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from .pose_tracker import LAG_S

_M_PER_DEG = math.pi / 180.0 * 6_371_000.0
_BACK_TO_LINE_M = 1.2  # the way over which a distance to the line is steered out, at least,
_BACK_TO_LINE_S = 3.5  # and as a time
_SMOOTH_M = 0.3  # corners of the polyline are rounded over this much to either side
_TRIM_S = 30.0
_MAX_TRIM_DEG = 5.0
_DAMPING = 0.6


class Look(NamedTuple):
    steer_deg: float  # heading to steer for
    turn: float  # of the path itself, 1/m, clockwise positive
    off_m: float  # beside the line, positive to its right
    passed: bool  # the waypoint is reached
    stop: bool  # and it is one to stop at
    to_stop_m: float  # along the path to the next stop


def wrap180(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def stops(points: np.ndarray, turn_deg: float) -> np.ndarray:
    """For each point of a path in metres: does the mower stop there? It does at both ends and
    where the path bends by more than ``turn_deg``."""
    out = np.ones(len(points), dtype=bool)
    steps = np.diff(points, axis=0)
    legs = np.flatnonzero(np.hypot(steps[:, 0], steps[:, 1]) > 1e-3)
    if not len(legs):
        return out
    facing = np.degrees(np.arctan2(steps[legs, 0], steps[legs, 1]))
    bends = np.abs((np.diff(facing) + 180.0) % 360.0 - 180.0)
    out[1:-1] = False
    out[legs[1:][bends > turn_deg]] = True
    return out


class Polyline:
    """A stretch of a path that is driven without a stop, in metres."""

    def __init__(self, points: np.ndarray) -> None:
        steps = np.diff(points, axis=0)
        lengths = np.hypot(steps[:, 0], steps[:, 1])
        self._used = np.flatnonzero(lengths > 1e-6)  # legs that have a direction
        self._points = np.concatenate([points[:1], points[1:][self._used]])
        self._ends = np.concatenate([[0.0], np.cumsum(lengths[self._used])])
        self.length = float(self._ends[-1])

    def leg(self, s: np.ndarray) -> np.ndarray:
        """Which leg of the path each distance along it is on."""
        i = np.searchsorted(self._ends, s, side="left") - 1
        return self._used[np.clip(i, 0, len(self._used) - 1)]

    def at(self, s: Any) -> np.ndarray:
        """Points at distances along the stretch; beyond its ends it goes straight on."""
        s = np.atleast_1d(np.asarray(s, dtype=float))
        i = np.clip(np.searchsorted(self._ends, s) - 1, 0, len(self._ends) - 2)
        share = (s - self._ends[i]) / (self._ends[i + 1] - self._ends[i])
        return self._points[i] + share[:, None] * (self._points[i + 1] - self._points[i])

    def heading(self, s: Any) -> np.ndarray:
        """The way it runs there, in radians clockwise from north, its corners rounded."""
        s = np.atleast_1d(np.asarray(s, dtype=float))
        way = self.at(s + _SMOOTH_M) - self.at(s - _SMOOTH_M)
        return np.arctan2(way[:, 0], way[:, 1])


class PathFollower:
    """``points``: (lat, lon) from where the mower is, over every waypoint still to come."""

    def __init__(
        self, points: Sequence[tuple[float, float]], turn_deg: float, track_m: float
    ) -> None:
        self._lat0, self._lon0 = points[0]
        self._track_m = track_m
        self._seen_at: float | None = None
        self._heading = self._rate = 0.0  # degrees; radians a second, clockwise
        self._k = _M_PER_DEG * math.cos(math.radians(self._lat0))
        self.path = np.array([self._xy(lat, lon) for lat, lon in points])
        steps = np.diff(self.path, axis=0)
        self._along = np.concatenate([[0.0], np.cumsum(np.hypot(steps[:, 0], steps[:, 1]))])
        self.stops = stops(self.path, turn_deg)
        self.leg = 1  # the point being driven to
        self.trim_deg = 0.0
        self._stretch: tuple[int, int, Polyline] | None = None

    def _xy(self, lat: float, lon: float) -> tuple[float, float]:
        return (lon - self._lon0) * self._k, (lat - self._lat0) * _M_PER_DEG

    def _line(self) -> tuple[int, int, Polyline]:
        """The points between which the mower drives now without a stop, and the line."""
        if self._stretch is None or not self._stretch[0] < self.leg <= self._stretch[1]:
            first = int(np.flatnonzero(self.stops[: self.leg])[-1])
            last = self.leg + int(np.flatnonzero(self.stops[self.leg :])[0])
            self._stretch = first, last, Polyline(self.path[first : last + 1])
        return self._stretch

    def look(self, lat: float, lon: float, speed_mps: float, tolerance_m: float) -> Look:
        """What to do from here to reach point ``leg``. ``tolerance_m``: a stop is reached
        this short of it."""
        x, y = self._xy(lat, lon)
        first, _, line = self._line()
        a, b = self.path[self.leg - 1], self.path[self.leg]
        length = float(self._along[self.leg] - self._along[self.leg - 1])
        done = 0.0
        if length > 1e-6:
            done = float((x - a[0]) * (b[0] - a[0]) + (y - a[1]) * (b[1] - a[1])) / length
        stop = bool(self.stops[self.leg])
        passed = length - done <= (tolerance_m if stop else 0.0)
        s = float(self._along[self.leg - 1] - self._along[first]) + done
        to_stop = max(0.0, line.length - s)
        s = min(max(s, 0.0), line.length)
        if line.length < 1e-6:
            return Look(0.0, 0.0, 0.0, True, stop, 0.0)
        # The wheels answer late: the turn is that of the path where the mower is by then.
        soon = min(s + speed_mps * LAG_S, line.length)
        way, before, after = line.heading([s, soon - _SMOOTH_M, soon + _SMOOTH_M])
        abeam = line.at(s)[0]
        off = float((x - abeam[0]) * math.cos(way) - (y - abeam[1]) * math.sin(way))
        turn = math.radians(wrap180(math.degrees(after - before))) / (2.0 * _SMOOTH_M)
        back = max(_BACK_TO_LINE_M, _BACK_TO_LINE_S * speed_mps)
        steer = math.degrees(way - math.atan2(off, back)) - self.trim_deg
        return Look(steer % 360.0, turn, off, passed, stop, to_stop)

    def effort(
        self, look: Look, heading_deg: float, error_deg: float, speed_mps: float, now: float
    ) -> float:
        """How differently the two wheels turn, -1 to 1 (right): the mean speed times
        ``1 + effort`` on the left and ``1 - effort`` on the right.

        The path's own turn is steered ahead and the heading error only corrects it. The wheels
        answer late, so what the mower turns already is taken off: without that it swings past
        its heading, and beside a fence that swing costs room.
        """
        dt = now - self._seen_at if self._seen_at is not None else 0.0
        if 0.0 < dt <= 1.0:
            rate = math.radians(wrap180(heading_deg - self._heading)) / dt
            self._rate += 0.5 * (rate - self._rate)
            self._learn(look, error_deg, dt)
        elif dt > 1.0:
            self._rate = 0.0
        self._seen_at, self._heading = now, heading_deg
        per_turn = self._track_m / 2.0
        wanted = speed_mps * look.turn
        damping = _DAMPING * (wanted - self._rate) / max(speed_mps, 0.1)
        effort = error_deg / 45.0 + per_turn * (look.turn + damping)
        return max(-1.0, min(1.0, effort))

    def _learn(self, look: Look, error_deg: float, dt: float) -> None:
        """Adjust the trim: on a straight stretch, near the line."""
        if abs(look.turn) > 0.05 or abs(look.off_m) > 0.5 or abs(error_deg) > 10.0:
            return
        rate = math.degrees(math.atan2(look.off_m, _BACK_TO_LINE_M)) / _TRIM_S
        self.trim_deg = max(-_MAX_TRIM_DEG, min(_MAX_TRIM_DEG, self.trim_deg + rate * dt))


__all__ = ["Look", "PathFollower", "Polyline", "stops"]
