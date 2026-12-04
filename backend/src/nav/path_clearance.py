"""How close a path comes to the edge of the mowing boundary and to each exclusion zone.

The mission start check (``geofence_validator.transit_blocker``) refuses a leg that comes
within the fence margin of either; the teach review uses this to warn about a taught path
before it is saved rather than at every start. Pure: (lat, lon) in, metres out.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .geofence_validator import _to_ll, _to_xy

LatLon = tuple[float, float]


@dataclass(frozen=True)
class Approach:
    distance_m: float  # 0 when the path touches or crosses it
    where: LatLon  # the point of the path closest to it


def _nearest(path, edge, olat: float, olon: float) -> Approach:
    from shapely.ops import nearest_points  # type: ignore

    on_path, _ = nearest_points(path, edge)
    return Approach(float(path.distance(edge)), _to_ll(on_path.x, on_path.y, olat, olon))


def closest_approach(
    path: Sequence[LatLon],
    boundaries: Sequence[Sequence[LatLon]],
    exclusions: Sequence[Sequence[LatLon]] = (),
) -> tuple[Approach | None, Approach | None]:
    """(closest approach to the boundary's edge, closest approach to an exclusion zone).

    The boundary edge is that of the union of the boundary rings. Either is None when
    there is nothing to measure against (fewer than two path points, no usable ring).
    """
    from shapely.geometry import LineString, Polygon  # type: ignore
    from shapely.ops import unary_union  # type: ignore

    if len(path) < 2:
        return None, None
    olat, olon = path[0]

    def poly(ring: Sequence[LatLon]):
        shape = Polygon([_to_xy(lat, lon, olat, olon) for lat, lon in ring])
        return shape if shape.is_valid else shape.buffer(0)

    line = LineString([_to_xy(lat, lon, olat, olon) for lat, lon in path])
    rings = [r for r in boundaries if len(r) >= 3]
    edge = None
    if rings:
        yard = unary_union([poly(r) for r in rings])
        if not yard.is_empty:
            edge = _nearest(line, yard.boundary, olat, olon)
    zones = [poly(z) for z in exclusions if len(z) >= 3]
    near = min(
        (_nearest(line, zone, olat, olon) for zone in zones if not zone.is_empty),
        key=lambda a: a.distance_m,
        default=None,
    )
    return edge, near


__all__ = ["Approach", "closest_approach"]
