from __future__ import annotations

"""Simple coverage path planner for lawn mowing (angle=0 only).

Generates parallel scanlines across the boundary polygon and subtracts
exclusion polygons. Returns a serpentine polyline path for visualization
or basic movement testing.

No heavy geometry deps; uses horizontal line intersection against polygon
edges and interval subtraction to avoid holes.
"""

import importlib.util  # noqa: E402
import math  # noqa: E402
from collections.abc import Iterable  # noqa: E402
from typing import Any  # noqa: E402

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


# Passes stay this far inside the boundary and this far off every exclusion zone. The
# drive loop latches the E-stop within geofence_margin_m (0.5 m, config/limits.yaml) of
# the boundary and the start check refuses a path that comes inside it; a waypoint counts
# as reached within 0.5 m. Applied here, in the one planner, so the coverage preview
# still shows exactly the path the mission drives.
# ponytail: a constant; read geofence_margin_m if that limit is ever raised above 0.5.
EDGE_INSET_M = 1.0
_M_PER_DEG = 111_320.0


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


def plan_coverage(
    boundary: list[LatLng],
    exclusion_polys: list[list[LatLng]] | None = None,
    spacing_m: float = 0.6,
    angle_deg: float = 0.0,
    max_rows: int = 2000,
    edge_inset_m: float = EDGE_INSET_M,
) -> tuple[list[LatLng], int, float]:
    """Compute a serpentine coverage path across boundary with optional holes.

    ``angle_deg`` rotates the pass direction; 0 produces east-west passes.
    ``edge_inset_m`` keeps the path that far inside the boundary and off the holes.
    Returns (path_points, row_count, length_m).
    """
    if not boundary or len(boundary) < 3:
        return ([], 0, 0.0)
    if edge_inset_m > 0:
        inner = _offset_ring(list(boundary), -edge_inset_m)
        if len(inner) < 3:
            return ([], 0, 0.0)  # narrower than twice the inset: nothing to mow safely
        holes = [
            grown
            for poly in exclusion_polys or []
            if len(poly) >= 3 and len(grown := _offset_ring(list(poly), edge_inset_m)) >= 3
        ]
        return plan_coverage(inner, holes or None, spacing_m, angle_deg, max_rows, 0.0)
    if abs(angle_deg) > 1e-6:
        # Rotate the field so passes run east-west, plan, then rotate back.
        pivot = (
            sum(p[0] for p in boundary) / len(boundary),
            sum(p[1] for p in boundary) / len(boundary),
        )
        rot_boundary = _rotate_points(boundary, pivot, -angle_deg)
        rot_excl = [_rotate_points(poly, pivot, -angle_deg) for poly in (exclusion_polys or [])]
        path, rows, length_m = plan_coverage(
            rot_boundary, rot_excl or None, spacing_m, 0.0, max_rows, 0.0
        )
        return (_rotate_points(path, pivot, angle_deg), rows, length_m)

    ys = [p[0] for p in boundary]
    xs = [p[1] for p in boundary]
    y_min, y_max = min(ys), max(ys)
    _x_min, _x_max = min(xs), max(xs)

    # Convert spacing (m) to degrees latitude (approx 111320 m per deg)
    if spacing_m <= 0:
        spacing_m = 0.6
    dy = spacing_m / 111320.0
    if dy <= 0:
        dy = 0.000005

    path: list[LatLng] = []
    row_idx = 0
    length_m = 0.0

    y = y_min
    while y <= y_max + 1e-12 and row_idx < max_rows:
        # Boundary intersections
        bxs = _horizontal_intersections(boundary, y)
        b_intervals = _intervals_from_intersections(bxs)

        # Subtract exclusion intervals
        hole_intervals: list[list[Interval]] = []
        if exclusion_polys:
            for hole in exclusion_polys:
                hxs = _horizontal_intersections(hole, y)
                hole_intervals.append(_intervals_from_intersections(hxs))

        intervals = (
            _subtract_intervals(b_intervals, hole_intervals) if hole_intervals else b_intervals
        )
        # Traverse intervals in serpentine order
        if row_idx % 2 == 0:
            # left -> right per interval order
            for xa, xb in intervals:
                a = (y, xa)
                b = (y, xb)
                # Add points
                if not path or path[-1] != a:
                    path.append(a)
                path.append(b)
                length_m += haversine_m(a[0], a[1], b[0], b[1])
        else:
            # right -> left reverse intervals
            for xa, xb in reversed(intervals):
                a = (y, xb)
                b = (y, xa)
                if not path or path[-1] != a:
                    path.append(a)
                path.append(b)
                length_m += haversine_m(a[0], a[1], b[0], b[1])

        row_idx += 1
        y += dy

    return (path, row_idx, length_m)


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
