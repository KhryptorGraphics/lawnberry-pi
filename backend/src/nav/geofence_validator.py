"""Geofence validation and enforcement helpers.

- Validates polygons using shapely
- Supports buffer zones (positive -> expansion, negative -> contraction)
- Provides point-in-geofence checks and violation detection
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from shapely.geometry import Polygon  # type: ignore

from ..models import Geofence, LatLng


@dataclass(frozen=True)
class GeofenceShape:
    polygon: Polygon
    buffered: Polygon
    origin_lat: float
    origin_lon: float


def _deg_lat_m() -> float:
    return 111_000.0


def _deg_lon_m_at_lat(lat: float) -> float:
    from math import cos, radians

    return 111_000.0 * cos(radians(lat))


def _to_xy(lat: float, lon: float, olat: float, olon: float) -> tuple[float, float]:
    return ((lon - olon) * _deg_lon_m_at_lat(olat), (lat - olat) * _deg_lat_m())


def _to_ll(x: float, y: float, olat: float, olon: float) -> tuple[float, float]:
    return (olat + y / _deg_lat_m(), olon + x / _deg_lon_m_at_lat(olat))


def _polygon_from_latlngs(points: Sequence[LatLng]):
    from shapely.geometry import Polygon  # type: ignore

    if len(points) < 3:
        raise ValueError("Geofence must have >= 3 points")
    olat, olon = points[0].latitude, points[0].longitude
    xy = [_to_xy(p.latitude, p.longitude, olat, olon) for p in points]
    poly = Polygon(xy)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if not poly.is_valid or poly.area <= 0:
        raise ValueError("Invalid geofence polygon")
    return poly, olat, olon


def build_shape(geofence: Geofence) -> GeofenceShape:
    """Create a shapely polygon for the geofence and its buffered version."""
    base, olat, olon = _polygon_from_latlngs(geofence.boundary)
    buffered = base
    if geofence.buffer_distance_m and geofence.buffer_distance_m != 0.0:
        buffered = base.buffer(geofence.buffer_distance_m)
        if buffered.is_empty:
            buffered = base
    return GeofenceShape(polygon=base, buffered=buffered, origin_lat=olat, origin_lon=olon)


def contains(shape: GeofenceShape, point: LatLng, use_buffer: bool = True) -> bool:
    from shapely.geometry import Point as SPoint  # type: ignore

    x, y = _to_xy(point.latitude, point.longitude, shape.origin_lat, shape.origin_lon)
    poly = shape.buffered if use_buffer else shape.polygon
    return poly.covers(SPoint(x, y))


class Containment:
    """Where the mower may be while it drives itself: checked on every drive tick.

    Inside the union of the saved boundary polygons shrunk by ``margin_m`` (so a breach
    is caught, and the mower stopped, while it is still that far inside the line) and
    outside every exclusion zone as drawn. Built once per run; a check is one
    point-in-polygon test. Without a usable boundary it cannot be built: nothing is
    driven unchecked.
    """

    def __init__(
        self,
        boundaries: Sequence[Sequence[LatLng]],
        exclusions: Sequence[Sequence[LatLng]],
        margin_m: float,
    ) -> None:
        from shapely.geometry import Polygon  # type: ignore
        from shapely.ops import unary_union  # type: ignore

        rings = [b for b in boundaries if len(b) >= 3]
        if not rings:
            raise ValueError("no usable mowing boundary")
        self._olat, self._olon = rings[0][0].latitude, rings[0][0].longitude
        self.margin_m = max(0.0, float(margin_m))

        def _poly(points: Sequence[LatLng]):
            poly = Polygon(
                [_to_xy(p.latitude, p.longitude, self._olat, self._olon) for p in points]
            )
            return poly if poly.is_valid else poly.buffer(0)

        self._allowed = unary_union([_poly(b) for b in rings]).buffer(-self.margin_m)
        if self._allowed.is_empty:
            raise ValueError(f"the mowing boundary is narrower than its {self.margin_m:g} m margin")
        self._excluded = [_poly(z) for z in exclusions if len(z) >= 3]

    def breach(self, lat: float, lon: float) -> str | None:
        """Why this position is out of bounds; None while it is inside."""
        from shapely.geometry import Point as SPoint  # type: ignore

        point = SPoint(_to_xy(lat, lon, self._olat, self._olon))
        if not self._allowed.covers(point):
            return (
                "outside the mowing boundary"
                if self.margin_m == 0.0
                else f"within {self.margin_m:g} m of the mowing boundary or outside it"
            )
        if any(zone.intersects(point) for zone in self._excluded):
            return "inside an exclusion zone"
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
    not touch any exclusion zone. ``margin_m`` is the per-tick containment margin, so a
    mission the start check accepts is not one the drive loop will latch on.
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
                f"or comes within {margin_m:g} m of it"
            )
        return "the transit to the saved waypoint leaves the mowing boundary"
    for zone in exclusions:
        if len(zone) >= 3 and _poly(zone).intersects(path):
            return "the transit to the saved waypoint crosses an exclusion zone"
    return None


__all__ = ["Containment", "GeofenceShape", "build_shape", "contains", "transit_blocker"]
