"""Where the mower is between two GPS fixes, as the point it turns about.

An RTK rover of the LC29H kind gives one position a second, and gives that of its antenna. With
the antenna's place measured (``mower_outline``) each fix is taken to the turning point with the
heading of the moment it was made; from there the position is carried on along the heading with
the speed the levers command. What the levers command and what the mower does differ (nothing
measures the wheels), so the ratio of the two is learned from fix to fix.

With the antenna not measured the position is the last fix of the antenna, never carried on.
Pure: the caller passes every time.
"""

from __future__ import annotations

import math
from collections import deque

from .mower_outline import MowerOutline

_M_PER_DEG = math.pi / 180.0 * 6_371_000.0
LAG_S = 1.0  # the wheels follow the levers with this delay, ASSUMED
_SCALE = (0.3, 3.0)  # of the speed a lever is taken to command
_LEARN_FROM_M = 0.15  # commanded way between two fixes that says something about the speed
_LEARN = 0.3
# A fix is noise to a centimetre or three, and the position carried on is as good after a second:
# the two are averaged. One farther off than this is taken as it is.
_KEEP, _JUMP_M = 0.5, 0.25


class PoseTracker:
    def __init__(self, outline: MowerOutline) -> None:
        self.outline = outline
        self.scale = 1.0  # speed over ground / speed the levers command
        self.at_turning_point = False  # else the position is the antenna's
        self._fix: tuple[float, float] | None = None
        self._speed = 0.0  # what the levers command, delayed as the wheels are
        self._command = 0.0
        self._heading: float | None = None
        self._noted_at: float | None = None
        self._east = self._north = self._way = 0.0  # commanded since the fix, not scaled
        self._headings: deque[tuple[float, float]] = deque(maxlen=20)

    def note(self, now: float, speed_mps: float, heading_deg: float | None) -> None:
        """The levers command ``speed_mps`` from now on; the mower faces ``heading_deg``."""
        if self._noted_at is not None and now > self._noted_at:
            dt = now - self._noted_at
            before = self._speed
            self._speed += (self._command - self._speed) * (1.0 - math.exp(-dt / LAG_S))
            heading = self._heading if heading_deg is None else heading_deg
            if heading is not None:
                self._move((before + self._speed) / 2.0 * dt, heading)
        self._noted_at, self._command = now, speed_mps
        if heading_deg is not None:
            self._heading = heading_deg
            if not self._headings or now > self._headings[-1][0]:
                self._headings.append((now, heading_deg))

    def _move(self, way: float, heading_deg: float) -> None:
        self._east += way * math.sin(math.radians(heading_deg))
        self._north += way * math.cos(math.radians(heading_deg))
        self._way += abs(way)

    def fix(
        self, now: float, made_at: float, lat: float, lon: float, heading_deg: float | None
    ) -> tuple[float, float]:
        """A new antenna position, made at ``made_at``: the mower's position at that time."""
        known = self.outline.measured and heading_deg is not None
        if known:
            _, heading = min(
                self._headings or [(now, heading_deg)], key=lambda s: abs(s[0] - made_at)
            )
            lat, lon = self.outline.turning_point(lat, lon, heading)
        if known and self.at_turning_point and self._fix is not None:
            self._learn(lat, lon)
            expected = self.here()
            off = _metres(expected, (lat, lon))
            if off < _JUMP_M:  # noise; a farther one is news
                lat += _KEEP * (expected[0] - lat)
                lon += _KEEP * (expected[1] - lon)
        self._fix, self.at_turning_point = (lat, lon), known
        self._east = self._north = self._way = 0.0
        if known and self._heading is not None:
            self._move(self._speed * max(0.0, now - made_at), self._heading)
        return lat, lon

    def _learn(self, lat: float, lon: float) -> None:
        assert self._fix is not None
        way = math.hypot(self._east, self._north)
        if way < _LEARN_FROM_M:
            return
        north = (lat - self._fix[0]) * _M_PER_DEG
        east = (lon - self._fix[1]) * _M_PER_DEG * math.cos(math.radians(lat))
        ratio = (east * self._east + north * self._north) / way / way
        self.scale += _LEARN * (max(_SCALE[0], min(_SCALE[1], ratio)) - self.scale)

    @property
    def carried_m(self) -> float:
        """The way added to the last fix."""
        return self._way * self.scale if self.at_turning_point else 0.0

    def here(self) -> tuple[float, float] | None:
        """The mower's position now; None before the first fix."""
        if self._fix is None or not self.at_turning_point:
            return self._fix
        lat, lon = self._fix
        k = _M_PER_DEG * math.cos(math.radians(lat))
        return lat + self._north * self.scale / _M_PER_DEG, lon + self._east * self.scale / k


def _metres(a: tuple[float, float], b: tuple[float, float]) -> float:
    east = (a[1] - b[1]) * math.cos(math.radians(a[0]))
    return math.hypot(a[0] - b[0], east) * _M_PER_DEG


__all__ = ["LAG_S", "PoseTracker"]
