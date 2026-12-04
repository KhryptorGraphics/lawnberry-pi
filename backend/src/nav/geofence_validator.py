"""Geofence validation and enforcement helpers.

- Validates polygons using shapely
- Enforces the boundary pulled *inward* by a safety margin (``inset_m``); the fence is never grown
- Supports exclusion ("no-go") polygons inside the fence
- Provides point-in-geofence checks, straight-segment checks and whole-path checks for plan legs
- ``Containment`` / ``transit_blocker``: the per-tick and start-of-run checks of a mission or AI run
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from shapely.geometry import Polygon  # type: ignore

from ..models import Geofence, LatLng
from .fence_limits import fence_margin_m


@dataclass(frozen=True)
class GeofenceShape:
    """A fence in one local metric frame.

    ``polygon`` is the boundary as given. ``enforced`` is the polygon every point and leg must
    stay inside: the boundary pulled in by ``inset_m`` and never larger than it, so no waypoint
    outside the boundary can pass. ``no_go`` are exclusion polygons in the same frame; nothing may
    be inside or touch them.
    """

    polygon: Polygon
    enforced: Polygon
    origin_lat: float
    origin_lon: float
    no_go: tuple[Polygon, ...] = ()


def _deg_lat_m() -> float:
    return 111_000.0


def _deg_lon_m_at_lat(lat: float) -> float:
    from math import cos, radians

    return 111_000.0 * cos(radians(lat))


def _to_xy(lat: float, lon: float, olat: float, olon: float) -> tuple[float, float]:
    return ((lon - olon) * _deg_lon_m_at_lat(olat), (lat - olat) * _deg_lat_m())


def _to_ll(x: float, y: float, olat: float, olon: float) -> tuple[float, float]:
    return (olat + y / _deg_lat_m(), olon + x / _deg_lon_m_at_lat(olat))


def _polygon_from_latlngs(points: Sequence[LatLng], origin: tuple[float, float] | None = None):
    from shapely.geometry import Polygon  # type: ignore

    if len(points) < 3:
        raise ValueError("Geofence must have >= 3 points")
    olat, olon = origin if origin is not None else (points[0].latitude, points[0].longitude)
    xy = [_to_xy(p.latitude, p.longitude, olat, olon) for p in points]
    poly = Polygon(xy)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if not poly.is_valid or poly.area <= 0:
        raise ValueError("Invalid geofence polygon")
    return poly, olat, olon


def build_shape(
    geofence: Geofence,
    *,
    no_go: Sequence[Sequence[LatLng]] | None = None,
    inset_m: float = 0.0,
) -> GeofenceShape:
    """Create the shapely polygons for the geofence, its inward-margin version and its no-go zones.

    ``inset_m`` (finite, >= 0) pulls the enforced boundary inwards as a safety margin; a margin
    that leaves no area is an error, never a silent fall-back to the unshrunk boundary.
    ``no_go`` adds exclusion polygons (each >= 3 points).

    ``geofence.buffer_distance_m`` is deliberately not applied. It grows the boundary outwards, a
    tolerance for deciding that something has *violated* the fence; used here it would let a plan
    leave the fence by that much (a 5 m buffer accepted a waypoint 3 m outside). Only ``inset_m``
    changes what is enforced, and only inwards.
    """
    if not math.isfinite(inset_m) or inset_m < 0:
        raise ValueError("inset_m must be a finite number >= 0")
    base, olat, olon = _polygon_from_latlngs(geofence.boundary)
    enforced = base.buffer(-inset_m) if inset_m else base
    if enforced.is_empty:
        raise ValueError(f"inset_m={inset_m} leaves no area inside the geofence")
    zones = tuple(_polygon_from_latlngs(z, (olat, olon))[0] for z in (no_go or ()))
    return GeofenceShape(
        polygon=base, enforced=enforced, origin_lat=olat, origin_lon=olon, no_go=zones
    )


def contains(shape: GeofenceShape, point: LatLng, use_margin: bool = True) -> bool:
    """True if ``point`` is inside the fence (inset by its margin) and outside every no-go zone.

    ``use_margin=False`` tests the boundary as given instead of the margin-reduced one.
    """
    from shapely.geometry import Point as SPoint  # type: ignore

    x, y = _to_xy(point.latitude, point.longitude, shape.origin_lat, shape.origin_lon)
    poly = shape.enforced if use_margin else shape.polygon
    pt = SPoint(x, y)
    return poly.covers(pt) and not any(z.intersects(pt) for z in shape.no_go)


def segment_within(shape: GeofenceShape, a: LatLng, b: LatLng, use_margin: bool = True) -> bool:
    """True if the straight leg ``a`` -> ``b`` stays inside the fence and clear of every no-go zone.

    A waypoint check alone is not enough: with a concave fence or an exclusion zone, two
    inside points can still be joined by a line that leaves the fence or crosses a zone.
    """
    from shapely.geometry import LineString  # type: ignore

    ax, ay = _to_xy(a.latitude, a.longitude, shape.origin_lat, shape.origin_lon)
    bx, by = _to_xy(b.latitude, b.longitude, shape.origin_lat, shape.origin_lon)
    leg = LineString([(ax, ay), (bx, by)]) if (ax, ay) != (bx, by) else None
    poly = shape.enforced if use_margin else shape.polygon
    if leg is None:
        return contains(shape, a, use_margin=use_margin)
    return poly.covers(leg) and not any(z.intersects(leg) for z in shape.no_go)


def path_within(shape: GeofenceShape, points: Sequence[LatLng], use_margin: bool = True) -> bool:
    """True if every point of ``points`` and every straight leg between consecutive ones is allowed.

    This is the check for a plan window: each waypoint inside the fence and each leg joining two
    of them inside it too and clear of the no-go zones. An empty path is trivially allowed; the
    leg from the mower's own position to the first waypoint is not part of it (the follower checks
    that one against the live position).
    """
    if not all(contains(shape, p, use_margin=use_margin) for p in points):
        return False
    return all(
        segment_within(shape, a, b, use_margin=use_margin)
        for a, b in zip(points, points[1:], strict=False)
    )


class Containment:
    """Where the mower may be while it drives itself: checked on every drive tick.

    Inside the union of the saved boundary polygons and at least the margin from its
    edge (so a breach is caught, and the mower stopped, while it is still that far
    inside the line), and at least the same margin outside every exclusion zone. The
    margin in force is ``margin_m`` plus the distance covered in ``reaction_s`` at the
    commanded ground speed (``fence_limits.fence_margin_m``). Built once per run; a
    check is a few point-to-polygon distances. Without a usable boundary it cannot be
    built: nothing is driven unchecked.

    The position is the GPS antenna's: how far the deck reaches past it is NOT modelled.
    """

    def __init__(
        self,
        boundaries: Sequence[Sequence[LatLng]],
        exclusions: Sequence[Sequence[LatLng]],
        margin_m: float,
        reaction_s: float = 0.0,
    ) -> None:
        from shapely.geometry import Polygon  # type: ignore
        from shapely.ops import unary_union  # type: ignore

        rings = [b for b in boundaries if len(b) >= 3]
        if not rings:
            raise ValueError("no usable mowing boundary")
        self._olat, self._olon = rings[0][0].latitude, rings[0][0].longitude
        self.margin_m = max(0.0, float(margin_m))
        self.reaction_s = max(0.0, float(reaction_s))

        def _poly(points: Sequence[LatLng]):
            poly = Polygon(
                [_to_xy(p.latitude, p.longitude, self._olat, self._olon) for p in points]
            )
            return poly if poly.is_valid else poly.buffer(0)

        self._yard = unary_union([_poly(b) for b in rings])
        if self._yard.buffer(-self.margin_m).is_empty:
            raise ValueError(f"the mowing boundary is narrower than its {self.margin_m:g} m margin")
        self._excluded = [_poly(z) for z in exclusions if len(z) >= 3]

    def breach(self, lat: float, lon: float, speed_mps: float = 0.0) -> str | None:
        """Why this position is out of bounds at this commanded speed; None while inside."""
        from shapely.geometry import Point as SPoint  # type: ignore

        margin = fence_margin_m(self.margin_m, speed_mps, self.reaction_s)
        point = SPoint(_to_xy(lat, lon, self._olat, self._olon))
        if not self._yard.covers(point) or self._yard.boundary.distance(point) < margin:
            return (
                "outside the mowing boundary"
                if margin == 0.0
                else f"within {round(margin, 2):g} m of the mowing boundary or outside it"
            )
        for zone in self._excluded:
            if zone.intersects(point):
                return "inside an exclusion zone"
            if zone.distance(point) < margin:
                return f"within {round(margin, 2):g} m of an exclusion zone"
        return None


def transit_blocker(
    boundaries: Sequence[Sequence[LatLng]],
    exclusions: Sequence[Sequence[LatLng]],
    start: LatLng,
    end: LatLng,
    margin_m: float = 0.0,
) -> str | None:
    """Why the straight transit ``start`` -> ``end`` may not be driven; None when it may.

    The whole segment must lie inside the union of the boundary polygons shrunk by
    ``margin_m`` (never enlarged: a buffer outwards would add allowed area) and must
    stay ``margin_m`` clear of every exclusion zone. ``margin_m`` is the per-tick
    containment margin at the speed the leg is driven at, so a mission the start check
    accepts is not one the drive loop will latch on.
    """
    from shapely.geometry import LineString, Polygon  # type: ignore
    from shapely.geometry import Point as SPoint
    from shapely.ops import unary_union  # type: ignore

    olat, olon = start.latitude, start.longitude

    def _poly(points: Sequence[LatLng]):
        poly = Polygon([_to_xy(p.latitude, p.longitude, olat, olon) for p in points])
        return poly if poly.is_valid else poly.buffer(0)

    allowed = unary_union([_poly(b) for b in boundaries if len(b) >= 3])
    if margin_m > 0:
        allowed = allowed.buffer(-margin_m)
    if allowed.is_empty:
        return "no usable mowing boundary"
    a = _to_xy(start.latitude, start.longitude, olat, olon)
    b = _to_xy(end.latitude, end.longitude, olat, olon)
    path = SPoint(a) if a == b else LineString([a, b])
    if not allowed.covers(path):
        if margin_m > 0:
            return (
                "the transit to the saved waypoint leaves the mowing boundary "
                f"or comes within {round(margin_m, 2):g} m of it"
            )
        return "the transit to the saved waypoint leaves the mowing boundary"
    for zone in exclusions:
        if len(zone) < 3:
            continue
        if _poly(zone).intersects(path):
            return "the transit to the saved waypoint crosses an exclusion zone"
        if _poly(zone).distance(path) < margin_m:
            return (
                "the transit to the saved waypoint comes within "
                f"{round(margin_m, 2):g} m of an exclusion zone"
            )
    return None


__all__ = [
    "Containment",
    "GeofenceShape",
    "build_shape",
    "contains",
    "path_within",
    "segment_within",
    "transit_blocker",
]
