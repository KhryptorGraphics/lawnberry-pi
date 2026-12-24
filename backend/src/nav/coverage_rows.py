"""Rows across what the edge laps leave, and single passes through narrow places.

``row_spans`` lays rows over the ground still to be cut; each may start and end only where the
mower can turn on the spot. ``ordered`` puts them in the order they are driven: always the
nearest next, which on a plain lawn is up and down the field, and beside a bed first one side
and then the other. ``passes_through`` finds straight passes for ground that no row reaches,
such as the neck between two lawns.

Metres east and north. Pure geometry.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .edge_laps import polygons
from .outline_fence import OutlineFence

XY = tuple[float, float]
Pass = tuple[XY, XY]

# A row begins on cut ground, so that the blade turns and the mower is on its line when it comes
# to the uncut: at most this far before it. It ends as far behind it.
RUN_IN_M, RUN_OUT_M = 0.8, 0.3
_JOIN_M = 4.0  # over a shorter piece of cut ground a row drives on
_SCAN_M = 0.25


@dataclass(frozen=True)
class Span:
    """One row: where it must cut, and how far the mower may go to either side of that."""

    y: float
    x0: float
    x1: float
    low: float
    high: float

    def way(self, eastward: bool) -> Pass:
        if eastward:
            start, end = max(self.low, self.x0 - RUN_IN_M), min(self.high, self.x1 + RUN_OUT_M)
        else:
            start, end = min(self.high, self.x1 + RUN_IN_M), max(self.low, self.x0 - RUN_OUT_M)
        return (start, self.y), (end, self.y)


def _intervals(shape: Any) -> list[tuple[float, float]]:
    """The extent from west to east of each piece of ``shape``, those that touch as one."""
    pieces = getattr(shape, "geoms", [shape])
    out: list[tuple[float, float]] = []
    for low, high in sorted((g.bounds[0], g.bounds[2]) for g in pieces if not g.is_empty):
        if out and low <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], max(high, out[-1][1]))
        else:
            out.append((low, high))
    return out


def row_spans(need: Any, turn: Any, cut_m: float, spacing_m: float) -> list[Span]:
    """East-west rows, at most ``spacing_m`` apart, that cut ``need``.

    ``turn`` is where the mower may turn on the spot; a row stays inside it. What of ``need``
    lies too far outside for that is left out.
    """
    from shapely.geometry import LineString, box  # type: ignore

    spans: list[Span] = []
    for part in polygons(need):
        west, south, east, north = part.bounds
        room = max(0.0, north - south - cut_m)
        count = math.ceil(room / spacing_m - 1e-9) + 1
        first = south + cut_m / 2.0 if room else (south + north) / 2.0
        for i in range(count):
            y = first + (room * i / (count - 1) if count > 1 else 0.0)
            band = box(west - 1.0, y - cut_m / 2.0, east + 1.0, y + cut_m / 2.0)
            line = LineString([(west - 50.0, y), (east + 50.0, y)])
            wanted = _intervals(part.intersection(band))
            for low, high in _intervals(turn.intersection(line)):
                pieces = [(max(a, low), min(b, high)) for a, b in wanted]
                joined: list[list[float]] = []
                for a, b in pieces:
                    if b - a < 0.05:
                        continue
                    if joined and a - joined[-1][1] < _JOIN_M:
                        joined[-1][1] = b
                    else:
                        joined.append([a, b])
                spans.extend(Span(y, a, b, low, high) for a, b in joined)
    return spans


def ordered(spans: list[Span], here: XY | None, length_of: Callable[[XY, XY], float]) -> list[Pass]:
    """The rows in the order and direction they are driven, from ``here``.

    ``length_of``: the way between two places (infinite: there is none).
    """
    if not spans:
        return []
    ways = [(s.way(True), s.way(False)) for s in spans]
    starts = np.array([[w[0] for w in pair] for pair in ways])  # (rows, 2 directions, xy)
    left = np.ones(len(spans), dtype=bool)
    heights = np.array([s.y for s in spans])
    out: list[Pass] = []
    while left.any():
        if here is None:
            row, direction = int(np.argmin(np.where(left, heights, math.inf))), 0
        else:
            gap = np.hypot(starts[:, :, 0] - here[0], starts[:, :, 1] - here[1])
            gap[~left] = math.inf
            if not out:  # begin at one side of the field, not in the middle
                edge = (heights == heights.min()) | (heights == heights.max())
                gap[~edge] = math.inf
            best, row, direction = math.inf, -1, 0
            for i in np.argsort(gap, axis=None)[:8]:
                r, d = divmod(int(i), 2)
                if gap[r, d] >= best:
                    break
                way = length_of(here, ways[r][d][0])
                if way < best:
                    best, row, direction = way, r, d
            if row < 0:  # no way to any of these: whoever calls leaves it out
                row, direction = divmod(int(np.argmin(gap)), 2)
        left[row] = False
        out.append(ways[row][direction])
        here = out[-1][1]
    return out


def passes_through(
    need: Any, fence: OutlineFence, turn_keep_m: float, cut_m: float, speed_mps: float
) -> list[Pass]:
    """Straight passes over pieces of ``need`` that the machine fits along, lengthwise.

    Each starts and ends where the mower can turn on the spot: it never enters a place that it
    could only leave backwards. A neck wide enough is mowed one way along one side and the other
    way along the other.
    """
    from shapely.geometry import LineString  # type: ignore

    out: list[Pass] = []
    body = np.array(fence.limits.body(speed_mps))
    keep = fence.body_keeps_m + fence.limits.tracking_error_m
    # Without the strip along the fence, which is there on every lawn and too thin for a pass.
    thick = need.buffer(-cut_m / 4.0).buffer(cut_m / 4.0)
    for piece in polygons(thick):
        if piece.area < 2.0:
            continue
        corners = np.asarray(piece.minimum_rotated_rectangle.exterior.coords)
        sides = np.diff(corners[:3], axis=0)
        size = np.hypot(sides[:, 0], sides[:, 1])
        long, wide = sides[int(np.argmax(size))] / size.max(), float(size.min())
        reach = float(size.max()) / 2.0 + 8.0
        along = np.arange(-reach, reach, _SCAN_M)[:, None] * long + corners[:4].mean(axis=0)
        left = np.array([-long[1], long[0]])
        found: list[tuple[Pass, Any]] = []
        for sense in (1.0, -1.0):
            heading = math.atan2(sense * long[0], sense * long[1])
            # From the left-hand side of this direction inwards: the deck ends there.
            for shift in np.arange(wide / 2.0, -wide / 2.0, -0.1):
                line = along + shift * sense * left
                fits = fence.body_room(body, line, np.full(len(line), heading)) >= keep
                spots = np.flatnonzero(fits & (fence.spot_room(line) >= turn_keep_m))
                for low, high in _runs(fits):
                    a, b = _round(spots[(spots >= low) & (spots < high)], line, piece)
                    if b > a:
                        way = (tuple(line[a].tolist()), tuple(line[b].tolist()))
                        strip = LineString(way).buffer(cut_m / 2.0, cap_style="flat")
                        found.append((way if sense > 0 else way[::-1], strip))
        rest = piece
        while found:
            gains = [rest.intersection(strip).area for _, strip in found]
            best = int(np.argmax(np.round(gains, 1)))
            if gains[best] < 0.3 * cut_m * wide or gains[best] < 1.0:
                break
            way, strip = found.pop(best)
            out.append(way)
            rest = rest.difference(strip)
    return out


def _runs(good: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], good.astype(int), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _round(spots: np.ndarray, line: np.ndarray, piece: Any) -> tuple[int, int]:
    """The two of ``spots`` nearest to the part of ``line`` inside ``piece``, one on either side."""
    import shapely  # type: ignore

    inside = np.flatnonzero(shapely.contains_xy(piece, line[:, 0], line[:, 1]))
    if len(spots) < 2 or not len(inside):
        return 0, 0
    before, after = spots[spots <= inside[0]], spots[spots >= inside[-1]]
    return (
        int(before[-1]) if len(before) else int(spots[0]),
        int(after[0]) if len(after) else int(spots[-1]),
    )


__all__ = ["Pass", "RUN_IN_M", "Span", "ordered", "passes_through", "row_spans"]
