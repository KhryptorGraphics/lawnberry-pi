from __future__ import annotations

"""Coverage path planner for lawn mowing: parallel passes joined inside the lawn.

Generates parallel scanlines across the boundary polygon (shrunk by the fence inset) and
subtracts exclusion polygons (grown by it). The passes are driven in serpentine order;
a join that would leave the mowable region is routed round the obstacle with the blade
off (``coverage_route.TransitRouter``).

The scanlines are plain interval arithmetic; the inset and the routing use shapely.
"""

import importlib.util  # noqa: E402
import math  # noqa: E402
from collections.abc import Iterable  # noqa: E402
from typing import Any  # noqa: E402

from .coverage_route import TransitRouter  # noqa: E402
from .fence_limits import FenceLimits  # noqa: E402
from .geoutils import haversine_m, point_in_polygon  # noqa: E402

LatLng = tuple[float, float]
Interval = tuple[float, float]


def _rotate_points(points: Iterable[LatLng], pivot: LatLng, theta_deg: float) -> list[LatLng]:
    """Rotate lat/lng points about a pivot by theta degrees.

    Uses an equirectangular scaling (longitude scaled by cos(lat)) so the
    rotation preserves real-world distances for a local area.
    """
    lat0, lng0 = pivot
    coslat = math.cos(math.radians(lat0)) or 1e-9
    theta = math.radians(theta_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    rotated: list[LatLng] = []
    for lat, lng in points:
        x = (lng - lng0) * coslat
        y = lat - lat0
        xr = x * cos_t - y * sin_t
        yr = x * sin_t + y * cos_t
        rotated.append((lat0 + yr, lng0 + xr / coslat))
    return rotated


def _horizontal_intersections(polygon: Iterable[LatLng], y: float) -> list[float]:
    """Compute longitudes where a horizontal scanline at latitude y intersects the polygon.

    Uses half-open edge inclusion to avoid double counting at vertices.
    """
    pts = list(polygon)
    n = len(pts)
    xs: list[float] = []
    for i in range(n):
        (y1, x1) = pts[i]
        (y2, x2) = pts[(i + 1) % n]
        # Skip horizontal edges
        if y1 == y2:
            continue
        # Check if scanline crosses the edge in half-open sense [min, max)
        ymin = min(y1, y2)
        ymax = max(y1, y2)
        if not (y >= ymin and y < ymax):
            continue
        t = (y - y1) / (y2 - y1)
        x = x1 + t * (x2 - x1)
        xs.append(x)
    xs.sort()
    return xs


def _intervals_from_intersections(xs: list[float]) -> list[Interval]:
    """Pair sorted intersections into inside intervals along scanline."""
    intervals: list[Interval] = []
    for i in range(0, len(xs) - 1, 2):
        a, b = xs[i], xs[i + 1]
        if b > a:
            intervals.append((a, b))
    return intervals


def _subtract_intervals(source: list[Interval], holes: list[list[Interval]]) -> list[Interval]:
    """Subtract hole intervals from source boundary intervals (1D on scanline).

    Args:
        source: list of non-overlapping [a,b] with a<b
        holes: list of lists of non-overlapping [a,b] intervals to subtract
    Returns:
        list of non-overlapping intervals with holes removed
    """
    result = source[:]
    for hole_list in holes:
        new_result: list[Interval] = []
        for a, b in result:
            cur: list[Interval] = [(a, b)]
            for h1, h2 in hole_list:
                tmp: list[Interval] = []
                for s1, s2 in cur:
                    # No overlap
                    if h2 <= s1 or h1 >= s2:
                        tmp.append((s1, s2))
                    else:
                        # Cut out the overlapping part
                        if h1 > s1:
                            tmp.append((s1, min(h1, s2)))
                        if h2 < s2:
                            tmp.append((max(h2, s1), s2))
                cur = [(x1, x2) for (x1, x2) in tmp if x2 > x1]
            new_result.extend(cur)
        # Normalize/merge adjacent small gaps
        new_result.sort()
        merged: list[Interval] = []
        for seg in new_result:
            if not merged:
                merged.append(seg)
            else:
                (m1, m2) = merged[-1]
                if abs(seg[0] - m2) < 1e-12:  # touch
                    merged[-1] = (m1, seg[1])
                elif seg[0] > m2:
                    merged.append(seg)
        result = merged
    return result


_M_PER_DEG = 111_320.0


class CoverageError(ValueError):
    """No coverage path can be planned; the message is written for the operator."""


def default_edge_inset_m() -> float:
    """How far passes stay inside the boundary and off every exclusion zone.

    The fence margin in force at coverage speed plus the worst simulated turn overshoot
    (``nav/fence_limits.py``, ``config/limits.yaml``). Applied here, in the one planner,
    so the coverage preview shows the path a mission drives.
    """
    return FenceLimits.load().coverage_inset_m()


def _offset_ring(ring: list[LatLng], by_m: float) -> list[LatLng]:
    """``ring`` grown (``by_m`` > 0) or shrunk (< 0); ``[]`` when nothing is left.

    A ring that splits when shrunk keeps its largest piece.
    """
    from shapely.geometry import Polygon  # type: ignore

    lat0, lon0 = ring[0]
    kx = _M_PER_DEG * math.cos(math.radians(lat0))
    poly = Polygon([((lon - lon0) * kx, (lat - lat0) * _M_PER_DEG) for lat, lon in ring])
    poly = poly.buffer(0).buffer(by_m, join_style=2)
    if poly.is_empty:
        return []
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    return [(lat0 + y / _M_PER_DEG, lon0 + x / kx) for x, y in poly.exterior.coords]


def _scan_rows(
    boundary: list[LatLng], holes: list[list[LatLng]], spacing_m: float, max_rows: int
) -> tuple[list[tuple[LatLng, LatLng]], int]:
    """East-west passes across ``boundary`` less ``holes``, in serpentine order.

    Returns (passes as (start, end), rows scanned).
    """
    ys = [p[0] for p in boundary]
    y_min, y_max = min(ys), max(ys)
    dy = (spacing_m if spacing_m > 0 else 0.6) / _M_PER_DEG
    segments: list[tuple[LatLng, LatLng]] = []
    row_idx = 0
    y = y_min
    while y <= y_max + 1e-12 and row_idx < max_rows:
        intervals = _intervals_from_intersections(_horizontal_intersections(boundary, y))
        if holes:
            intervals = _subtract_intervals(
                intervals,
                [_intervals_from_intersections(_horizontal_intersections(h, y)) for h in holes],
            )
        if row_idx % 2 == 0:  # left -> right
            segments.extend(((y, xa), (y, xb)) for xa, xb in intervals)
        else:  # right -> left
            segments.extend(((y, xb), (y, xa)) for xa, xb in reversed(intervals))
        row_idx += 1
        y += dy
    return segments, row_idx


def _zone_passes(
    ring: list[LatLng],
    exclusions: list[list[LatLng]],
    spacing_m: float,
    angle_deg: float,
    max_rows: int,
    inset_m: float,
) -> tuple[list[tuple[LatLng, LatLng]], int]:
    """The passes of one zone, ``inset_m`` inside it and off every exclusion zone."""
    holes = exclusions
    if inset_m > 0:
        ring = _offset_ring(ring, -inset_m)
        if len(ring) < 3:
            return [], 0  # narrower than twice the inset: nothing to mow safely
        holes = [g for p in exclusions if len(g := _offset_ring(p, inset_m)) >= 3]
    if abs(angle_deg) <= 1e-6:
        return _scan_rows(ring, holes, spacing_m, max_rows)
    # Rotate the field so passes run east-west, plan, then rotate back.
    pivot = (sum(p[0] for p in ring) / len(ring), sum(p[1] for p in ring) / len(ring))
    segments, rows = _scan_rows(
        _rotate_points(ring, pivot, -angle_deg),
        [_rotate_points(h, pivot, -angle_deg) for h in holes],
        spacing_m,
        max_rows,
    )
    back = _rotate_points([pt for seg in segments for pt in seg], pivot, angle_deg)
    return list(zip(back[0::2], back[1::2], strict=True)), rows


class _Transits:
    """Joins between passes inside the mowable region, in (lat, lng)."""

    def __init__(
        self,
        yard: list[list[LatLng]],
        exclusions: list[list[LatLng]],
        inset_m: float,
        corner_clearance_m: float,
    ) -> None:
        from shapely.geometry import Polygon  # type: ignore
        from shapely.ops import unary_union  # type: ignore

        self._lat0, self._lon0 = yard[0][0]
        self._kx = _M_PER_DEG * math.cos(math.radians(self._lat0))

        def poly(ring: list[LatLng]):
            return Polygon([self._xy(p) for p in ring]).buffer(0)

        region = unary_union([poly(r) for r in yard])
        holes = [poly(h) for h in exclusions]
        if inset_m > 0:
            region = region.buffer(-inset_m, join_style=2)
            holes = [h.buffer(inset_m, join_style=2) for h in holes]
        if holes:
            region = region.difference(unary_union(holes))
        self._router = TransitRouter(region, corner_clearance_m)

    def _xy(self, p: LatLng) -> tuple[float, float]:
        return ((p[1] - self._lon0) * self._kx, (p[0] - self._lat0) * _M_PER_DEG)

    def route(self, a: LatLng, b: LatLng) -> list[LatLng] | None:
        """Turn points between ``a`` and ``b``: [] for a straight join, None for no route."""
        via = self._router.route(self._xy(a), self._xy(b))
        if via is None:
            return None
        return [(self._lat0 + y / _M_PER_DEG, self._lon0 + x / self._kx) for x, y in via]


def plan_zones(
    zones: list[tuple[str, list[LatLng]]],
    exclusion_polys: list[list[LatLng]] | None = None,
    spacing_m: float = 0.6,
    angle_deg: float = 0.0,
    max_rows: int = 2000,
    edge_inset_m: float | None = None,
    yard: list[list[LatLng]] | None = None,
) -> tuple[list[tuple[float, float, bool]], int, float]:
    """One coverage path over ``zones`` ((zone id, boundary ring), mowed in that order).

    Returns (points as (lat, lng, mow), rows, mowed length in m). ``mow`` says whether
    the blade is on for the leg that ENDS at the point: on along a pass and for the short
    step to the next pass, off for the leg to the first point and for every transit (a
    join longer than two spacings, or one that had to be routed round something).

    Passes stay ``edge_inset_m`` (default: ``default_edge_inset_m``) inside their zone and
    off every exclusion zone. Joins that would leave that region are routed inside it;
    ``yard`` lists every boundary ring a transit may use (default: the zones themselves).
    Raises ``CoverageError`` naming the zone when a zone is too narrow to hold a pass or a
    pass cannot be reached.
    """
    limits = FenceLimits.load()
    inset = limits.coverage_inset_m() if edge_inset_m is None else max(0.0, float(edge_inset_m))
    exclusions = [list(p) for p in exclusion_polys or [] if len(p) >= 3]
    # The mower turns one arrival radius short of a waypoint: transit corners keep that clear.
    transits = _Transits(
        [list(r) for r in yard or [r for _, r in zones]],
        exclusions,
        inset,
        limits.arrival_radius_m,
    )
    points: list[tuple[float, float, bool]] = []
    rows, length_m, reached = 0, 0.0, None
    for zone_id, ring in zones:
        passes, zone_rows = _zone_passes(
            list(ring), exclusions, spacing_m, angle_deg, max_rows, inset
        )
        if not passes:
            raise CoverageError(
                f"Zone {zone_id!r} is too narrow to mow: passes stay {inset:.2f} m inside "
                f"the boundary and off every exclusion zone, and nothing is left. It needs "
                f"to be more than {2 * inset:.1f} m wide."
            )
        rows += zone_rows
        for start, end in passes:
            if not points:
                points.append((*start, False))  # the mower's own way to the first pass
            elif points[-1][:2] != start:
                last = points[-1][:2]
                via = transits.route(last, start)
                if via is None:
                    where = (
                        f"Part of zone {zone_id!r} cannot be reached from the rest of it"
                        if reached == zone_id
                        else f"Zone {zone_id!r} cannot be reached from zone {reached!r}"
                    )
                    raise CoverageError(
                        f"{where} without leaving the mowing boundary or coming within "
                        f"{inset:.2f} m of its edge or of an exclusion zone. Mow it as a "
                        "separate job, or redraw the map so the parts connect."
                    )
                step = not via and haversine_m(*last, *start) <= 2.0 * max(spacing_m, 0.1)
                points.extend((lat, lng, False) for lat, lng in via)
                points.append((*start, step))
            points.append((*end, True))
            length_m += haversine_m(*start, *end)
            reached = zone_id
    return points, rows, length_m


def plan_coverage(
    boundary: list[LatLng],
    exclusion_polys: list[list[LatLng]] | None = None,
    spacing_m: float = 0.6,
    angle_deg: float = 0.0,
    max_rows: int = 2000,
    edge_inset_m: float | None = None,
) -> tuple[list[LatLng], int, float]:
    """Compute a serpentine coverage path across boundary with optional holes.

    ``angle_deg`` rotates the pass direction; 0 produces east-west passes.
    ``edge_inset_m`` keeps the path that far inside the boundary and off the holes
    (default: ``default_edge_inset_m``). Joins between passes are routed round the holes.
    Returns (path_points, row_count, length_m); ``([], 0, 0.0)`` when no path can be
    planned (``plan_zones`` says why).
    """
    if not boundary or len(boundary) < 3:
        return ([], 0, 0.0)
    try:
        points, rows, length_m = plan_zones(
            [("", list(boundary))], exclusion_polys, spacing_m, angle_deg, max_rows, edge_inset_m
        )
    except CoverageError:
        return ([], 0, 0.0)
    return ([(lat, lng) for lat, lng, _ in points], rows, length_m)


# --- Pattern registry and geometry helpers (read by api/routers/coverage.py) ----------------
# Additive: nothing above this line reads these names.

# What nav/zone_coverage.py uses for the mission pipeline. zone_coverage imports this module, so
# it cannot be imported here; tests/unit/test_coverage_preview.py fails if these drift.
DEFAULT_SWATH_M = 0.6
DEFAULT_OVERLAP = 0.1
MAX_ROWS = 2000  # plan_coverage's default max_rows: rows past it are silently not planned


def _param(name: str, lo: float, hi: float, default: float, unit: str, description: str) -> dict:
    return {
        "name": name,
        "min": lo,
        "max": hi,
        "default": default,
        "unit": unit,
        "description": description,
    }


PATTERN_REGISTRY: dict[str, dict[str, Any]] = {
    "serpentine": {
        "name": "Parallel passes (serpentine)",
        "used_by_missions": True,
        "previewable": True,
        "requires": None,
        "parameters": [
            _param(
                "spacing_m",
                0.1,
                5.0,
                round(DEFAULT_SWATH_M * (1.0 - DEFAULT_OVERLAP), 3),
                "m",
                "Distance between passes. When omitted it is swath_m x (1 - overlap).",
            ),
            _param(
                "angle_deg",
                -180.0,
                180.0,
                0.0,
                "deg",
                "Pass direction; 0 runs east-west. The mission pipeline always uses 0.",
            ),
            _param(
                "overlap",
                0.0,
                0.5,
                DEFAULT_OVERLAP,
                "fraction",
                "Fraction of the swath each pass overlaps the last. Ignored if spacing_m is set.",
            ),
        ],
    },
    "boustrophedon_shapely": {
        "name": "Parallel passes (shapely clipping)",
        "used_by_missions": False,
        "previewable": False,
        "requires": "shapely",
        "parameters": [
            _param("swath_width_m", 0.1, 2.0, 0.4, "m", "Cutting width (CoverageConfig default)."),
            _param("overlap", 0.0, 0.9, 0.1, "fraction", "Overlap between passes."),
            _param("heading_deg", -180.0, 180.0, 0.0, "deg", "Pass direction."),
        ],
    },
}

UNSUPPORTED_PARAMETERS: list[dict[str, str]] = [
    {"name": "headland_passes", "reason": "The planner has no headland pass."},
    {
        "name": "turn_radius",
        "reason": "Passes are straight lines joined by straight moves; turns are not modelled.",
    },
]


def module_available(name: str) -> bool:
    """True when ``name`` can be imported on this host (probed, never imported)."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def pattern_availability(pattern_id: str) -> tuple[bool, str | None]:
    """(available, reason) for a registry pattern, probed at call time."""
    entry = PATTERN_REGISTRY[pattern_id]
    need = entry.get("requires")
    if need and not module_available(need):
        return False, f"The '{need}' package is not installed on this host."
    return True, None


def polygon_area_m2(ring: list[LatLng]) -> float:
    """Area of a (lat, lng) ring: local equirectangular projection, then the shoelace formula."""
    if len(ring) < 3:
        return 0.0
    lat0, lng0 = ring[0]
    ky = 111320.0
    kx = ky * math.cos(math.radians(lat0))
    pts = [((lng - lng0) * kx, (lat - lat0) * ky) for lat, lng in ring]
    twice = sum(
        pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
        for i in range(len(pts))
    )
    return abs(twice) / 2.0


def ring_touches(ring: list[LatLng], boundary: list[LatLng]) -> tuple[bool, bool]:
    """(any vertex of ring inside boundary, every vertex inside boundary)."""
    inside = [point_in_polygon(lat, lng, boundary) for lat, lng in ring]
    return any(inside), all(inside)
