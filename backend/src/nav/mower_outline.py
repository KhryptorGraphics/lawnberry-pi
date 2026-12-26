"""How big the mower is, how wide it cuts, and where its GPS antenna sits.

The mower turns about the middle between its drive wheels, the *turning point*. Two cases:

* The antenna's place is not measured. The only position is the antenna's, and every fence
  distance starts with ``reach_m``: no part of the machine is farther from the antenna than
  that, wherever the antenna sits and whichever way the mower faces.
* It is measured (``antenna_ahead_m`` and ``antenna_right_m``). The position is then taken to
  the turning point with the heading (``turning_point``), ``reach_m`` is the circle the machine
  sweeps in a turn on the spot, and ``body`` is its true outline for a mower that drives.

The nominal sizes are the manufacturer's for model 77603 (manual 3473-450C, page 3-4).
``docs/coverage-and-fence.md`` says how each value is measured. Pure: no service imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# The mounting guide puts the antenna behind or above the seat, near the drive wheels
# (hardware/mounts/INSTALL.md section 8). Only room in a plan; the fence does not rest on it.
ASSUMED_SWING_M = 0.3
# Half the manual's width with the deflector up (155 cm): the deck is centred between the
# wheels, and nothing sticks out on the left.
LEFT_M = 0.775
# Rows are set so close that a mower at the accuracy limit leaves at most this share between them.
STRIPS_LEFT = 0.005
_M_PER_DEG = math.pi / 180.0 * 6_371_000.0


def strips_left(cut_m: float, overlap_m: float, cross_track_m: float) -> float:
    """The share of the ground left uncut between rows ``cut_m - overlap_m`` apart.

    Each row is off its line by a normally distributed error that stays inside
    ``cross_track_m`` 95 % of the time, which is how R28 states it. A strip is left where two
    neighbours are off by more than their overlap in opposite directions.
    """
    if cross_track_m <= 0.0:
        return 0.0
    sigma = cross_track_m / 1.96 * math.sqrt(2.0)  # of the difference of two rows
    z = overlap_m / sigma
    density = math.exp(-z * z / 2.0) / math.sqrt(2.0 * math.pi)
    width = sigma * (density - z * 0.5 * math.erfc(z / math.sqrt(2.0)))
    return width / (cut_m - overlap_m)


@dataclass(frozen=True)
class MowerOutline:
    cutting_width_m: float = 1.524  # mower_cutting_width_m: the 60 inch deck
    width_m: float = 1.82  # mower_width_m: with the discharge deflector down, as it mows
    length_m: float = 2.03  # mower_length_m
    # mower_front_m: from the line through both drive wheels to the front end. None: not
    # measured, and taken as the whole length.
    front_m: float | None = None
    track_m: float = 1.0  # mower_track_m: between the middles of the drive wheels, ASSUMED
    # From the turning point to the point under the antenna. None: not measured.
    antenna_ahead_m: float | None = None
    antenna_right_m: float | None = None
    cross_track_m: float = 0.25  # coverage_cross_track_m: 95 % of a row is this near its line

    @property
    def measured(self) -> bool:
        """The antenna's place is known, so positions are those of the turning point."""
        return self.antenna_ahead_m is not None and self.antenna_right_m is not None

    @property
    def antenna_offset_m(self) -> float | None:
        """From the turning point to the antenna; None: not measured."""
        if self.antenna_ahead_m is None or self.antenna_right_m is None:
            return None
        return math.hypot(self.antenna_ahead_m, self.antenna_right_m)

    @property
    def sides(self) -> tuple[float, float, float, float]:
        """(front, back, left, right): how far the machine reaches from its turning point.

        The deck is centred between the wheels and the deflector sticks out on the right.
        """
        front = self.length_m if self.front_m is None else self.front_m
        # A front end nobody measured is at least a metre ahead (the schema's lower bound).
        back = self.length_m - (1.0 if self.front_m is None else self.front_m)
        half_cut = self.cutting_width_m / 2.0
        return front, max(back, 0.0), max(LEFT_M, half_cut), max(half_cut, self.width_m - half_cut)

    @property
    def reach_m(self) -> float:
        """No part of the machine is farther from the mower's position than this.

        Measured: from the turning point to the farthest corner. Not measured: the outline's
        diagonal, which holds for an antenna anywhere on the machine.
        """
        if not self.measured:
            return math.hypot(self.width_m, self.length_m)
        front, back, left, right = self.sides
        return math.hypot(max(front, back), max(left, right))

    @property
    def blind_reach_m(self) -> float:
        """No part of the machine is farther from the antenna than this, heading unknown."""
        diagonal = math.hypot(self.width_m, self.length_m)
        return min(diagonal, self.reach_m + (self.antenna_offset_m or 0.0))

    @property
    def swing_m(self) -> float:
        """How far the mower's position moves sideways when it turns on the spot."""
        return 0.0 if self.measured else ASSUMED_SWING_M

    @property
    def pass_spacing_m(self) -> float:
        """Distance between two neighbouring passes: the largest at which a mower that is off
        its line as far as R28 allows leaves no more than ``STRIPS_LEFT`` uncut."""
        low, high = 0.0, self.cutting_width_m * 0.5
        for _ in range(30):
            overlap = (low + high) / 2.0
            if strips_left(self.cutting_width_m, overlap, self.cross_track_m) > STRIPS_LEFT:
                low = overlap
            else:
                high = overlap
        return self.cutting_width_m - high

    @property
    def overlap(self) -> float:
        """The share of the cut that each pass repeats of the one before it."""
        return 1.0 - self.pass_spacing_m / self.cutting_width_m

    def turning_point(self, lat: float, lon: float, heading_deg: float) -> tuple[float, float]:
        """The point the mower turns about, from the antenna's position and the heading.

        The antenna's own position when its place is not measured.
        """
        if self.antenna_ahead_m is None or self.antenna_right_m is None:
            return lat, lon
        sin, cos = math.sin(math.radians(heading_deg)), math.cos(math.radians(heading_deg))
        east = self.antenna_ahead_m * sin + self.antenna_right_m * cos
        north = self.antenna_ahead_m * cos - self.antenna_right_m * sin
        return (
            lat - north / _M_PER_DEG,
            lon - east / (_M_PER_DEG * math.cos(math.radians(lat))),
        )

    def body(
        self, heading_error_deg: float = 0.0, ahead_m: float = 0.0
    ) -> list[tuple[float, float]]:
        """Corners of the smallest convex shape that holds the machine, as (ahead, right).

        ``heading_error_deg``: also when it faces up to that much to either side of the
        heading. ``ahead_m``: also everywhere it gets to when it rolls on that far.
        """
        from shapely.geometry import MultiPoint  # type: ignore

        front, back, left, right = self.sides
        points = []
        # Between two of these headings a corner bulges out by less than a millimetre.
        steps = max(1, math.ceil(abs(heading_error_deg) / 2.0))
        for i in range(-steps, steps + 1):
            turn = math.radians(heading_error_deg * i / steps)
            sin, cos = math.sin(turn), math.cos(turn)
            for ahead in (front + max(0.0, ahead_m), -back):
                for side in (right, -left):
                    points.append((ahead * cos - side * sin, ahead * sin + side * cos))
        return [(float(x), float(y)) for x, y in MultiPoint(points).convex_hull.exterior.coords][
            :-1
        ]

    @classmethod
    def from_limits(cls, limits: dict[str, Any]) -> MowerOutline:
        """Defaults overridden by the keys present in ``limits``.

        A value that is not a usable number keeps the default; for the antenna that is
        "not measured", the larger distance.
        """

        def number(key: str, lo: float, hi: float) -> float | None:
            try:
                value = float(limits[key])
            except (KeyError, TypeError, ValueError):
                return None
            return value if lo <= value <= hi else None  # false for NaN too

        cross_track = number("coverage_cross_track_m", 0.0, 1.0)
        return cls(
            cutting_width_m=number("mower_cutting_width_m", 0.1, 5.0) or cls.cutting_width_m,
            width_m=number("mower_width_m", 0.1, 5.0) or cls.width_m,
            length_m=number("mower_length_m", 0.1, 10.0) or cls.length_m,
            front_m=number("mower_front_m", 0.1, 10.0),
            track_m=number("mower_track_m", 0.3, 3.0) or cls.track_m,
            antenna_ahead_m=number("antenna_ahead_m", -3.0, 3.0),
            antenna_right_m=number("antenna_right_m", -3.0, 3.0),
            cross_track_m=cls.cross_track_m if cross_track is None else cross_track,
        )

    @classmethod
    def load(cls) -> MowerOutline:
        """The outline in force: ``config/limits.yaml``, ``limits.local.yaml`` over it."""
        from .fence_limits import load_limits  # fence_limits is built on this module

        return cls.from_limits(load_limits())


__all__ = ["ASSUMED_SWING_M", "MowerOutline", "strips_left"]
