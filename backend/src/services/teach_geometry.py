"""Pure geometry for taught tracks: no I/O, no state, plain Python (no shapely).

Positions are ``(lat, lon)`` in degrees. Metric work happens in a local
equirectangular frame around the track centroid (``LocalFrame``); over a
garden-sized area its error is far below RTK noise. Point-in-polygon is the
repo's own ``nav.geoutils.point_in_polygon`` (an edge counts as inside).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ..nav.geoutils import point_in_polygon

LatLon = tuple[float, float]
XY = tuple[float, float]

EARTH_RADIUS_M = 6371000.0  # the same sphere as nav.geoutils.haversine_m


@dataclass(frozen=True)
class LocalFrame:
    """Equirectangular metres (x east, y north) around ``(lat0, lon0)``."""

    lat0: float
    lon0: float

    def to_xy(self, lat: float, lon: float) -> XY:
        """Degrees to local metres."""
        x = math.radians(lon - self.lon0) * EARTH_RADIUS_M * math.cos(math.radians(self.lat0))
        return (x, math.radians(lat - self.lat0) * EARTH_RADIUS_M)

    def to_latlon(self, x: float, y: float) -> LatLon:
        """Local metres back to degrees."""
        lat = self.lat0 + math.degrees(y / EARTH_RADIUS_M)
        lon = self.lon0 + math.degrees(x / (EARTH_RADIUS_M * math.cos(math.radians(self.lat0))))
        return (lat, lon)

    def project(self, points: Sequence[LatLon]) -> list[XY]:
        """Project a list of positions."""
        return [self.to_xy(lat, lon) for lat, lon in points]


def frame_for(points: Sequence[LatLon]) -> LocalFrame:
    """The local frame centred on the centroid of ``points`` (which must not be empty)."""
    n = len(points)
    return LocalFrame(sum(p[0] for p in points) / n, sum(p[1] for p in points) / n)


def _dist(a: XY, b: XY) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _point_segment_distance(p: XY, a: XY, b: XY) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 <= 0.0:
        return _dist(p, a)
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2))
    return _dist(p, (a[0] + t * dx, a[1] + t * dy))


def polyline_length(xy: Sequence[XY], closed: bool = False) -> float:
    """Length in metres; ``closed`` adds the segment from the last point to the first."""
    total = sum(_dist(a, b) for a, b in zip(xy, xy[1:], strict=False))
    if closed and len(xy) > 2:
        total += _dist(xy[-1], xy[0])
    return total


def polygon_area(ring: Sequence[XY]) -> float:
    """Unsigned area in square metres of a ring (not repeated at the end); 0 below 3 points."""
    if len(ring) < 3:
        return 0.0
    twice = sum(
        _cross(a[0], a[1], b[0], b[1]) for a, b in zip(ring, [*ring[1:], ring[0]], strict=True)
    )
    return abs(twice) / 2.0


def reject_outliers(
    xy: Sequence[XY],
    times: Sequence[float | None] | None = None,
    *,
    max_speed_mps: float = 5.0,
    min_jump_m: float = 1.0,
    untimed_jump_m: float = 10.0,
) -> list[int]:
    """Indices of the points to KEEP after removing single-point position spikes.

    The rule, for an interior point ``i`` with the previous kept point ``p`` and
    the next point ``n``: both jumps ``p -> i`` and ``i -> n`` are longer than
    ``min_jump_m`` (1 m) AND both imply a speed above ``max_speed_mps`` (5 m/s,
    well above what the mower can drive), i.e. the mower cannot have been there.
    When a timestamp is missing the speed cannot be judged; the point is then an
    outlier only when both jumps and its distance from the line ``p - n`` all
    exceed ``untimed_jump_m`` (10 m).

    The first and last point are never removed (with one neighbour there is no
    telling which of the two is wrong), and two bad points in a row are not
    caught: this removes isolated spikes, nothing else.
    """
    n = len(xy)
    if n < 3:
        return list(range(n))

    def impossible(i: int, j: int) -> bool | None:
        """Whether i -> j is too fast to be real; None when it cannot be judged."""
        if times is None or times[i] is None or times[j] is None:
            return None
        dt = abs(times[j] - times[i])  # type: ignore[operator]
        return _dist(xy[i], xy[j]) > max_speed_mps * dt

    keep = [0]
    for i in range(1, n - 1):
        prev = keep[-1]
        d_in, d_out = _dist(xy[prev], xy[i]), _dist(xy[i], xy[i + 1])
        fast_in, fast_out = impossible(prev, i), impossible(i, i + 1)
        if fast_in is None or fast_out is None:
            spike = (
                min(d_in, d_out) > untimed_jump_m
                and _point_segment_distance(xy[i], xy[prev], xy[i + 1]) > untimed_jump_m
            )
        else:
            spike = min(d_in, d_out) > min_jump_m and fast_in and fast_out
        if not spike:
            keep.append(i)
    keep.append(n - 1)
    return keep


def douglas_peucker(xy: Sequence[XY], tolerance_m: float) -> list[int]:
    """Indices kept by Douglas-Peucker; a tolerance of 0 (or less) keeps every point.

    The first and last point are always kept. Iterative, so a long track cannot
    hit the recursion limit.
    """
    n = len(xy)
    if tolerance_m <= 0.0 or n < 3:
        return list(range(n))
    keep = {0, n - 1}
    stack = [(0, n - 1)]
    while stack:
        first, last = stack.pop()
        worst, worst_d = -1, tolerance_m
        for i in range(first + 1, last):
            d = _point_segment_distance(xy[i], xy[first], xy[last])
            if d > worst_d:
                worst, worst_d = i, d
        if worst >= 0:
            keep.add(worst)
            stack.extend(((first, worst), (worst, last)))
    return sorted(keep)


def segment_intersection(a: XY, b: XY, c: XY, d: XY) -> XY | None:
    """Where segments ``a-b`` and ``c-d`` meet, or None. Touching counts as meeting.

    For collinear overlapping segments the start of the overlap along ``a-b`` is returned.
    """
    rx, ry = b[0] - a[0], b[1] - a[1]
    sx, sy = d[0] - c[0], d[1] - c[1]
    qx, qy = c[0] - a[0], c[1] - a[1]
    denom = _cross(rx, ry, sx, sy)
    scale = max(math.hypot(rx, ry) * math.hypot(sx, sy), 1e-12)
    if abs(denom) <= 1e-12 * scale:  # parallel
        if abs(_cross(qx, qy, rx, ry)) > 1e-9 * max(math.hypot(rx, ry), 1e-12):
            return None
        rr = rx * rx + ry * ry
        if rr <= 0.0:
            return a if _point_segment_distance(a, c, d) <= 1e-9 else None
        t0 = (qx * rx + qy * ry) / rr
        t1 = t0 + (sx * rx + sy * ry) / rr
        lo, hi = max(0.0, min(t0, t1)), min(1.0, max(t0, t1))
        return None if lo > hi else (a[0] + lo * rx, a[1] + lo * ry)
    t = _cross(qx, qy, sx, sy) / denom
    u = _cross(qx, qy, rx, ry) / denom
    if -1e-12 <= t <= 1.0 + 1e-12 and -1e-12 <= u <= 1.0 + 1e-12:
        return (a[0] + t * rx, a[1] + t * ry)
    return None


def _edges(xy: Sequence[XY], closed: bool) -> list[tuple[XY, XY]]:
    edges = list(zip(xy, xy[1:], strict=False))
    if closed and len(xy) > 2:
        edges.append((xy[-1], xy[0]))
    return edges


def first_self_intersection(ring: Sequence[XY]) -> XY | None:
    """Where a closed ring (not repeated at the end) first crosses or touches itself.

    Edges are tested in track order, so the result is the first crossing met when
    driving the ring. Neighbouring edges share a vertex and are not compared.
    """
    # ponytail: O(n^2) edge pairs; fine for a simplified ring (hundreds of
    # points). Use a sweep line if rings ever reach tens of thousands of points.
    edges = _edges(ring, closed=True)
    n = len(edges)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # the closing edge is a neighbour of the first one
            hit = segment_intersection(*edges[i], *edges[j])
            if hit is not None:
                return hit
    return None


def first_crossing(
    xy: Sequence[XY], closed: bool, ring: Sequence[XY], ring_closed: bool = True
) -> XY | None:
    """Where the polyline ``xy`` first crosses or touches an edge of ``ring``; None if never."""
    ring_edges = _edges(ring, ring_closed)
    for a, b in _edges(xy, closed):
        hits = [hit for c, d in ring_edges if (hit := segment_intersection(a, b, c, d))]
        if hits:
            return min(hits, key=lambda hit: _dist(a, hit))
    return None


def _inside(point: XY, ring: Sequence[XY]) -> bool:
    """``nav.geoutils.point_in_polygon`` on local metres (an edge counts as inside).

    In metres on purpose: its on-edge tolerance is an absolute number, and fed
    degrees it would count a point about a metre outside a 10 m edge as inside.
    """
    return point_in_polygon(point[1], point[0], [(y, x) for x, y in ring])


def _first_contact(
    points: Sequence[LatLon], closed: bool, ring: Sequence[LatLon], want_inside: bool
) -> LatLon | None:
    frame = frame_for(ring)
    xy, ring_xy = frame.project(points), frame.project(ring)
    for point, p in zip(points, xy, strict=True):
        if _inside(p, ring_xy) != want_inside:
            return point
    hit = first_crossing(xy, closed, ring_xy)
    return None if hit is None else frame.to_latlon(*hit)


def leaves_ring(points: Sequence[LatLon], closed: bool, ring: Sequence[LatLon]) -> LatLon | None:
    """Where ``points`` is not inside ``ring``: the first vertex outside it, else the
    first place an edge crosses or touches the ring. None when it lies inside."""
    return _first_contact(points, closed, ring, want_inside=True)


def enters_ring(points: Sequence[LatLon], closed: bool, ring: Sequence[LatLon]) -> LatLon | None:
    """Where ``points`` is inside or touches ``ring``: the first vertex in it, else the
    first place an edge crosses it. None when it stays outside."""
    return _first_contact(points, closed, ring, want_inside=False)


def rings_overlap(a: Sequence[LatLon], b: Sequence[LatLon]) -> LatLon | None:
    """Where two rings overlap or touch (a shared point), or None when they are apart."""
    return enters_ring(a, True, b) or enters_ring(b[:1], False, a)


__all__ = [
    "EARTH_RADIUS_M",
    "LatLon",
    "LocalFrame",
    "XY",
    "douglas_peucker",
    "enters_ring",
    "first_crossing",
    "first_self_intersection",
    "frame_for",
    "leaves_ring",
    "polygon_area",
    "polyline_length",
    "reject_outliers",
    "rings_overlap",
    "segment_intersection",
]
