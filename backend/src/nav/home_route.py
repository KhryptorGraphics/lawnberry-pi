"""Where Home is, and the way there: turn points that stay inside the fence.

Home is the point saved on the map (the Maps page), read each time it is needed; there is no
second copy of it. The route is the transit router's (``coverage_route``) on the saved
boundary and exclusion zones, with the distances of ``fence_limits``: legs keep the inset a
coverage plan keeps, and only the first and the last leg may come as close to the edge as
the margin the drive loop enforces at that speed. Pure: no service imports.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

from ..models import LatLng
from .coverage_route import TransitRouter
from .fence_limits import FenceLimits
from .geofence_validator import Containment, _to_ll, _to_xy
from .zone_coverage import _config_path

LatLon = tuple[float, float]


class HomeError(ValueError):
    """Home cannot be used or reached; the message is for the operator."""


class HomeNotSaved(HomeError):
    """The map has no Home."""


def _point(lat: Any, lon: Any) -> LatLon | None:
    try:
        point = float(lat), float(lon)
    except (TypeError, ValueError):
        return None
    return point if all(math.isfinite(v) for v in point) else None


def load_home(data_dir: str | None = None) -> LatLon | None:
    """(lat, lon) of the Home saved on the map; None when none is saved.

    The map page saves Home as a marker and as a ``home`` zone (a GeoJSON point), and shows
    the marker when both are there; so does this. Raises ``HomeError`` for a map that cannot
    be read or a Home without a usable position.
    """
    path = _config_path(data_dir)
    if not path.exists():
        return None
    try:
        config = json.loads(path.read_text())
        zones = [z for z in config.get("zones") or [] if z.get("zone_type") == "home"]
        markers = config.get("markers")
        homes: list[LatLon | None] = []
        for zone in zones:
            lon, lat = [*((zone.get("geometry") or {}).get("coordinates") or ()), None, None][:2]
            homes.append(_point(lat, lon))
        for marker in markers if isinstance(markers, list) else ():
            if (
                marker.get("is_home")
                or marker.get("marker_type") == "home"
                or (marker.get("metadata") or {}).get("is_home")
            ):
                at = marker.get("position") or {}
                homes.append(_point(at.get("latitude"), at.get("longitude")))
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        raise HomeError(f"the saved map cannot be read ({exc})") from exc
    usable = [home for home in homes if home is not None]
    if homes and not usable:
        raise HomeError("the Home on the map has no usable position: set it again (Maps page)")
    return usable[-1] if usable else None


def plan_home_route(
    here: LatLon,
    boundaries: Sequence[Sequence[LatLon]],
    exclusions: Sequence[Sequence[LatLon]],
    limits: FenceLimits,
    speed_mps: float,
    data_dir: str | None = None,
) -> list[LatLon]:
    """The points to drive to, one after the other, from ``here``; the last one is Home.

    ``boundaries`` / ``exclusions`` are ``zone_coverage.load_zone_rings``'s. Raises
    ``HomeError`` when there is no Home, the mower or Home is outside the fence or too close
    to its edge for ``speed_mps``, or no way round the exclusion zones exists.
    """
    home = load_home(data_dir)
    if home is None:
        raise HomeNotSaved("no Home is saved on the map: set one on the Maps page")
    if not boundaries:
        raise HomeError("no mowing boundary is saved, so no way home can be checked")
    margin = limits.margin_at(speed_mps)
    edge = (
        f"closer than {margin:.1f} m to the mowing boundary or an exclusion zone, and the mower "
        "keeps that distance"
    )
    rings = [
        [[LatLng(latitude=lat, longitude=lon) for lat, lon in ring] for ring in group]
        for group in (boundaries, exclusions)
    ]
    line = Containment(*rings, margin_m=0.0)
    fence = Containment(*rings, margin_m=margin)
    for name, point, remedy in (
        ("Home", home, "move Home on the Maps page"),
        ("the mower", here, "drive it further in by hand"),
    ):
        if (outside := line.breach(*point)) is not None:
            raise HomeError(f"{name} is {outside}: {remedy}")
        if fence.breach(*point) is not None:
            raise HomeError(f"{name} is {edge}: {remedy}")
    return _route(here, home, boundaries, exclusions, limits, speed_mps)


def _route(
    here: LatLon,
    home: LatLon,
    boundaries: Sequence[Sequence[LatLon]],
    exclusions: Sequence[Sequence[LatLon]],
    limits: FenceLimits,
    speed_mps: float,
) -> list[LatLon]:
    from shapely.geometry import Polygon  # type: ignore
    from shapely.ops import unary_union  # type: ignore

    def poly(ring: Sequence[LatLon]) -> Any:
        return Polygon([_to_xy(lat, lon, *here) for lat, lon in ring]).buffer(0)

    yard = unary_union([poly(r) for r in boundaries if len(r) >= 3])
    zones = unary_union([poly(z) for z in exclusions if len(z) >= 3])

    def inside_by(distance_m: float) -> Any:
        return yard.buffer(-distance_m, join_style=2).difference(
            zones.buffer(distance_m, join_style=2)
        )

    inset = limits.coverage_inset_m(speed_mps)
    router = TransitRouter(inside_by(inset), limits.arrival_radius_m)
    reach = inside_by(limits.margin_at(speed_mps))
    via = router.route_from_edge((0.0, 0.0), _to_xy(*home, *here), reach)
    if via is None:
        raise HomeError(
            f"there is no way home that stays {inset:.1f} m inside the mowing boundary and off "
            "every exclusion zone: drive the mower back by hand"
        )
    return [*(_to_ll(x, y, *here) for x, y in via), home]


__all__ = ["HomeError", "HomeNotSaved", "load_home", "plan_home_route"]
