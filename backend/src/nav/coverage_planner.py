"""Coverage path planner for lawn mowing, as the missions and the preview use it.

The planner moves the mower's *position*: the point it turns about, or its GPS antenna while
the antenna's place on the mower is not measured (``mower_outline``).

* Measured: laps along the edges with the outline of the machine just clear of them, then rows
  that turn on what the laps have cut (``lap_plan``).
* Not measured: rows only, inside the boundary shrunk by the fence inset and off the exclusion
  zones grown by it (``fence_limits``), which holds whichever way the mower faces. A pass lies
  along every level edge, so nothing is left out between the last pass and the edge.

Rows are driven in serpentine order; a join that would leave the allowed ground is routed round
the obstacle with the blade off (``coverage_route.TransitRouter``).
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from typing import Any, NamedTuple

from .coverage_route import TransitRouter
from .fence_limits import COVERAGE_SPEED_MPS, FenceLimits
from .geoutils import point_in_polygon
from .lap_plan import LapPlan, Step
from .mower_outline import MowerOutline
from .outline_fence import OutlineFence

LatLng = tuple[float, float]
XY = tuple[float, float]
Pass = tuple[XY, XY]

_M_PER_DEG = 111_320.0
# Corners of a shrunk or grown polygon stay square; one sharper than about 84 degrees is cut
# off, still outside the distance, so a narrow tip does not close off half the lawn.
_SQUARE = {"join_style": 2, "mitre_limit": 1.5}
MAX_ROWS = 2000
# Laps beside the fence are driven slower: the mower needs less room to stop.
EDGE_SPEED_MPS = 0.24


class CoverageError(ValueError):
    """No coverage path can be planned; the message is written for the operator."""


class _Frame:
    """Metres east and north of a point of the yard."""

    def __init__(self, origin: LatLng) -> None:
        self._lat0, self._lon0 = origin
        self._kx = _M_PER_DEG * math.cos(math.radians(self._lat0))

    def polygon(self, ring: list[LatLng]) -> Any:
        from shapely.geometry import Polygon  # type: ignore

        points = [
            ((lon - self._lon0) * self._kx, (lat - self._lat0) * _M_PER_DEG) for lat, lon in ring
        ]
        return Polygon(points).buffer(0)

    def latlng(self, p: XY) -> LatLng:
        return self._lat0 + p[1] / _M_PER_DEG, self._lon0 + p[0] / self._kx


def _parts(region: Any) -> list[Any]:
    """The separate polygons of a region, south to north."""
    parts = [
        g for g in getattr(region, "geoms", [region]) if g.geom_type == "Polygon" and g.area > 1e-6
    ]
    return sorted(parts, key=lambda g: g.bounds[1::-1])


def _row_heights(part: Any, spacing_m: float) -> list[float]:
    """One height along every level edge of ``part``, and evenly spaced ones between them,
    never more than ``spacing_m`` apart."""
    _, low, _, high = part.bounds
    level = {low, high}
    for ring in (part.exterior, *part.interiors):
        points = list(ring.coords)
        for (_, y0), (_, y1) in zip(points, points[1:], strict=False):
            if abs(y0 - y1) < 1e-3:
                level.add(y0)
    heights = [low]
    for y in sorted(level)[1:]:
        below = heights[-1]
        gap = y - below
        if gap < 1e-3:
            continue
        steps = max(1, math.ceil(gap / spacing_m - 1e-9))
        heights.extend(below + gap * i / steps for i in range(1, steps + 1))
    return heights


def _spans(part: Any, y: float) -> list[tuple[float, float]]:
    """Where the height ``y`` lies inside ``part``: (from, to), west to east."""
    from shapely.geometry import LineString  # type: ignore

    west, south, east, north = part.bounds
    y = min(max(y, south + 1e-6), north - 1e-6)  # on the edge itself rounding decides
    cut = part.intersection(LineString([(west - 1.0, y), (east + 1.0, y)]))
    lines = [g for g in getattr(cut, "geoms", [cut]) if g.geom_type == "LineString"]
    spans: list[tuple[float, float]] = []
    for a, b in sorted((g.bounds[0], g.bounds[2]) for g in lines if not g.is_empty):
        if spans and a - spans[-1][1] < 1e-6:  # split where the line touches a corner
            spans[-1] = (spans[-1][0], max(b, spans[-1][1]))
        else:
            spans.append((a, b))
    return [(a, b) for a, b in spans if b - a > 1e-3]


def zone_passes(
    region: Any, spacing_m: float, angle_deg: float, max_rows: int
) -> tuple[list[Pass], int]:
    """(passes across ``region`` in serpentine order, rows)."""
    from shapely.affinity import rotate  # type: ignore
    from shapely.geometry import MultiPoint  # type: ignore

    if region.is_empty:
        return [], 0
    # The field is turned so that the passes run east-west, and the passes are turned back.
    pivot = region.centroid
    turned = rotate(region, -angle_deg, origin=pivot) if abs(angle_deg) > 1e-6 else region
    passes: list[Pass] = []
    rows = 0
    for part in _parts(turned):
        heights = _row_heights(part, spacing_m)
        if rows + len(heights) > max_rows:
            raise CoverageError(
                f"This needs more than {max_rows} passes. Use a larger spacing, or draw smaller "
                "mowing zones and mow them one after the other."
            )
        for i, y in enumerate(heights):
            spans = _spans(part, y)
            if i % 2 == 0:
                passes.extend(((a, y), (b, y)) for a, b in spans)
            else:
                passes.extend(((b, y), (a, y)) for a, b in reversed(spans))
        rows += len(heights)
    if turned is not region and passes:
        back = rotate(MultiPoint([p for leg in passes for p in leg]), angle_deg, origin=pivot)
        points = [(p.x, p.y) for p in back.geoms]
        passes = list(zip(points[0::2], points[1::2], strict=True))
    return passes, rows


class PlanPoint(NamedTuple):
    lat: float
    lng: float
    mow: bool  # the blade is on for the leg that ENDS here
    slow: bool = False  # a lap beside the fence, driven at the edge speed


@dataclass(frozen=True)
class CoveragePlan:
    """A path and what comes of it. ``mowable_m2``: the zones less the exclusion zones and the
    margin the mower's outline keeps (R27 is about this area); ``cut_m2``: what the deck
    covers of it; ``lost``: zones, or parts of them, with no way for the mower to them."""

    points: list[PlanPoint]
    rows: int
    length_m: float  # driven with the blade on
    mowable_m2: float
    cut_m2: float
    lost: list[str]
    antenna_measured: bool
    clearance_m: float

    @property
    def share(self) -> float:
        return self.cut_m2 / self.mowable_m2 if self.mowable_m2 > 0.0 else 0.0

    def summary(self) -> str:
        """What the operator gets, in one or a few sentences."""
        said = (
            f"This mows {100.0 * self.share:.0f} % of the mowable area ({self.cut_m2:.0f} of "
            f"{self.mowable_m2:.0f} m2; {self.clearance_m:g} m along every edge does not count). "
            "The rest is a strip along the edges and the corners, which the mower cannot reach "
            "without a part of it coming too close."
        )
        if self.lost:
            said += (
                f" There is no way for the mower to {' and '.join(self.lost)}: the way there is "
                "too narrow, or there is none. Mow it as a separate job."
            )
        if not self.antenna_measured:
            said += (
                " Much more is possible once the antenna's place on the mower is measured "
                "(antenna_ahead_m and antenna_right_m in config/limits.local.yaml)."
            )
        return said


def _too_narrow(name: str, inset_m: float, zone_inset_m: float, outline: MowerOutline) -> str:
    unmeasured = (
        ""
        if outline.measured
        else " This distance is large because the antenna's place on the mower is not measured yet "
        "(antenna_ahead_m and antenna_right_m in config/limits.local.yaml)."
    )
    return (
        f"Zone {name!r} is too narrow to mow: to turn, the mower stays {inset_m:.2f} m inside the "
        "boundary and off every exclusion zone, so that no part of it crosses them, and "
        f"nothing is left. A lawn needs to be more than {2 * inset_m:.1f} m wide, and a mowing "
        f"zone inside it more than {2 * zone_inset_m:.1f} m.{unmeasured}"
    )


def plan_zones(
    zones: list[tuple[str, list[LatLng]]],
    exclusion_polys: list[list[LatLng]] | None = None,
    spacing_m: float | None = None,
    angle_deg: float = 0.0,
    max_rows: int = MAX_ROWS,
    edge_inset_m: float | None = None,
    yard: list[list[LatLng]] | None = None,
    speed_mps: float = COVERAGE_SPEED_MPS,
) -> CoveragePlan:
    """One coverage path over ``zones`` ((name, ring), mowed in that order).

    With the antenna measured: laps along the edges, then rows (``lap_plan``). Not measured (or
    turning in arcs), or with ``edge_inset_m`` given: rows only, that far inside the yard and
    off every exclusion zone (default: ``FenceLimits.coverage_inset_m`` at ``speed_mps``).

    ``yard`` lists every boundary ring (default: the zones themselves). What is cut stays
    inside the zones. The blade is on along a pass and for a short step to the next one, off
    for the way to the first pass and for every transit round something. ``spacing_m``: the
    largest distance between passes (default: ``MowerOutline.pass_spacing_m``).

    Ground the mower cannot get to is left out and named in the plan. Raises ``CoverageError``
    when nothing at all can be mowed, or when more than ``max_rows`` rows would be needed.
    """
    from shapely.ops import unary_union  # type: ignore

    limits = FenceLimits.load()
    outline = limits.outline
    spacing = max(spacing_m or outline.pass_spacing_m, 0.1)
    rings = [list(r) for r in yard or [r for _, r in zones]]
    frame = _Frame(rings[0][0])
    whole = unary_union([frame.polygon(r) for r in rings])
    beds = [frame.polygon(p) for p in exclusion_polys or [] if len(p) >= 3]
    areas = [(name, frame.polygon(ring)) for name, ring in zones]
    south, north = whole.bounds[1::2]
    if (north - south) / spacing > max_rows:
        raise CoverageError(
            f"This needs more than {max_rows} passes. Use a larger spacing, or draw smaller "
            "mowing zones and mow them one after the other."
        )
    if limits.follows_line and edge_inset_m is None:
        fence = OutlineFence(whole, beds, limits)
        edge_speed = min(speed_mps, EDGE_SPEED_MPS)
        done = LapPlan(fence, areas, spacing, angle_deg, speed_mps, edge_speed)
        inset, steps, rows, lost, cut = (
            done.turn_keep_m,
            done.steps,
            done.rows,
            done.lost,
            done.cut,
        )
    else:
        inset = limits.coverage_inset_m(speed_mps) if edge_inset_m is None else edge_inset_m
        inset = max(0.0, float(inset))
        steps, rows, lost, cut = _plain_rows(
            whole, beds, areas, inset, spacing, angle_deg, max_rows, limits
        )
    if not any(step.mow for step in steps):
        zone_inset = min(inset, outline.cutting_width_m / 2.0)
        raise CoverageError(_too_narrow(zones[0][0], inset, zone_inset, outline))
    mowable = unary_union([a for _, a in areas]).intersection(whole.buffer(-limits.clearance_m))
    if beds:
        mowable = mowable.difference(unary_union(beds).buffer(limits.clearance_m))
    return CoveragePlan(
        points=[PlanPoint(*frame.latlng(s.to), s.mow, s.slow) for s in steps],
        rows=rows,
        length_m=sum(
            math.dist(a.to, b.to) for a, b in zip(steps, steps[1:], strict=False) if b.mow
        ),
        mowable_m2=mowable.area,
        cut_m2=mowable.intersection(cut).area,
        lost=lost,
        antenna_measured=outline.measured,
        clearance_m=limits.clearance_m,
    )


def _plain_rows(
    whole: Any,
    beds: list[Any],
    areas: list[tuple[str, Any]],
    inset: float,
    spacing: float,
    angle_deg: float,
    max_rows: int,
    limits: FenceLimits,
) -> tuple[list[Step], int, list[str], Any]:
    """Rows wherever the mower may be at any heading: (steps, rows, lost, what is cut)."""
    import shapely  # type: ignore
    from shapely.geometry import LineString, Point  # type: ignore
    from shapely.ops import unary_union  # type: ignore

    cut_m = limits.outline.cutting_width_m
    allowed = whole.buffer(-inset, **_SQUARE)
    if beds:
        allowed = allowed.difference(unary_union(beds).buffer(inset, **_SQUARE))
    # The mower turns one arrival radius short of a waypoint: transit corners keep that clear.
    router = TransitRouter(allowed, limits.arrival_radius_m)
    parts = [part.buffer(0.02) for part in _parts(allowed)]
    jobs = []
    length_in = [0.0] * len(parts)
    for name, area in areas:
        region = area.buffer(-min(inset, cut_m / 2.0), **_SQUARE).intersection(allowed)
        passes, _ = zone_passes(region, spacing, angle_deg, max_rows)
        placed = [
            (next((i for i, p in enumerate(parts) if p.covers(Point(start))), -1), (start, end))
            for start, end in passes
        ]
        for part, (start, end) in placed:
            if part >= 0:
                length_in[part] += math.dist(start, end)
        jobs.append((name, region.buffer(0.01), placed))
    # One job stays in one part of the lawn: there is no way from it to another.
    home = max(range(len(parts)), key=length_in.__getitem__, default=-1)

    steps: list[Step] = []
    lost: list[str] = []
    rows = 0
    for name, inside, placed in jobs:
        mine = [leg for part, leg in placed if part == home]
        if len(mine) < len(placed) or not mine:
            lost.append(f"part of {name}" if mine else name)
        rows += len({round(start[1], 3) for start, _ in mine}) if angle_deg == 0.0 else len(mine)
        for start, end in mine:
            last = steps[-1].to if steps else None
            if last is None:
                steps.append(Step(start))
            elif last != start:
                via = router.route(last, start) or []
                step = (
                    not via
                    and math.dist(last, start) <= 2.0 * spacing
                    and inside.covers(LineString([last, start]))
                )
                steps += [Step(p) for p in via]
                steps.append(Step(start, mow=step))
            steps.append(Step(end, mow=True))
    cut = shapely.union_all(
        [
            LineString([a.to, b.to]).buffer(cut_m / 2.0, cap_style="flat")
            for a, b in zip(steps, steps[1:], strict=False)
            if b.mow and a.to != b.to
        ]
    )
    return steps, rows, lost, cut


# --- Pattern registry and geometry helpers (read by api/routers/coverage.py) ----------------

_NOMINAL = MowerOutline()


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
                round(_NOMINAL.pass_spacing_m, 3),
                "m",
                "Largest distance between passes. When omitted it is swath_m x (1 - overlap).",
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
                round(_NOMINAL.overlap, 3),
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
    {
        "name": "headland_passes",
        "reason": "The planner lays as many laps along the edge as the turns of the rows need.",
    },
    {
        "name": "turn_radius",
        "reason": "The mower turns on the spot between rows; the laps bend as tightly as it fits.",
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


def pattern_parameters(pattern_id: str) -> list[dict[str, Any]]:
    """The parameters of a registry pattern; the one missions use shows the configured defaults."""
    entry = PATTERN_REGISTRY[pattern_id]
    outline = MowerOutline.load()
    configured = (
        {"spacing_m": round(outline.pass_spacing_m, 3), "overlap": round(outline.overlap, 3)}
        if entry["used_by_missions"]
        else {}
    )
    return [{**p, "default": configured.get(p["name"], p["default"])} for p in entry["parameters"]]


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
