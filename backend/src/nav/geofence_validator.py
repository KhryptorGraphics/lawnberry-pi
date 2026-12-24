"""Geofence validation and enforcement helpers.

- Validates polygons using shapely
- Enforces the boundary pulled *inward* by a safety margin (``inset_m``); the fence is never grown
- Supports exclusion ("no-go") polygons inside the fence
- Provides point-in-geofence checks, straight-segment checks and whole-path checks for plan legs
- ``Containment`` / ``transit_blocker``: the per-tick and start-of-run checks of a mission or AI run
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:  # pragma: no cover
    from shapely.geometry import Polygon  # type: ignore

from ..models import Geofence, LatLng
from .fence_limits import FenceLimits, fence_margin_m
from .outline_fence import OutlineFence
from .path_follower import stops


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


class Pose(NamedTuple):
    """Where a measured mower is and what its levers command (``services/navigation_*``)."""

    heading_deg: float
    left_mps: float  # commanded wheel speeds, forward positive
    right_mps: float
    drift_m: float = 0.0  # how much farther along it may be than the position says
    turning: bool = False  # it turns on the spot, or did so a moment ago


class Containment:
    """Where the mower may be while it drives itself: checked on every drive tick.

    Inside the union of the saved boundary polygons and at least the margin from its
    edge (so a breach is caught, and the mower stopped, while it is still that far
    inside the line), and at least the same margin outside every exclusion zone. Built once
    per run; a check is a few distances. Without a usable boundary it cannot be built:
    nothing is driven unchecked.

    ``limits`` says what the margin is. A mower whose antenna is measured is checked with its
    outline at its heading while it drives (``outline_fence``) and with the circle it sweeps
    when it turns on the spot. Any other is a circle round its antenna, always:
    ``FenceLimits.margin_m`` plus the distance covered in ``reaction_s`` at the commanded
    ground speed. ``margin_m`` alone gives a plain fence line for a point.
    """

    def __init__(
        self,
        boundaries: Sequence[Sequence[LatLng]],
        exclusions: Sequence[Sequence[LatLng]],
        margin_m: float = 0.0,
        reaction_s: float = 0.0,
        limits: FenceLimits | None = None,
    ) -> None:
        from shapely.geometry import Polygon  # type: ignore
        from shapely.ops import unary_union  # type: ignore

        rings = [b for b in boundaries if len(b) >= 3]
        if not rings:
            raise ValueError("no usable mowing boundary")
        self._olat, self._olon = rings[0][0].latitude, rings[0][0].longitude
        if limits is not None:
            margin_m, reaction_s = limits.margin_m, limits.reaction_s
        self.margin_m = max(0.0, float(margin_m))
        self.reaction_s = max(0.0, float(reaction_s))

        def _poly(points: Sequence[LatLng]):
            poly = Polygon(
                [_to_xy(p.latitude, p.longitude, self._olat, self._olon) for p in points]
            )
            return poly if poly.is_valid else poly.buffer(0)

        self._yard = unary_union([_poly(b) for b in rings])
        if self._yard.buffer(-self.margin_m).is_empty:
            raise ValueError(
                "the mowing boundary is too narrow for the mower to stay "
                f"{round(self.margin_m, 2):g} m inside it"
            )
        self._excluded = [_poly(z) for z in exclusions if len(z) >= 3]
        self._limits = limits
        self.outline: OutlineFence | None = None
        if limits is not None and limits.outline.measured:
            self.outline = OutlineFence(self._yard, self._excluded, limits)

    def _xy(self, lat: float, lon: float) -> tuple[float, float]:
        return _to_xy(lat, lon, self._olat, self._olon)

    def breach(
        self, lat: float, lon: float, speed_mps: float = 0.0, pose: Pose | None = None
    ) -> str | None:
        """Why this position is out of bounds at this commanded speed; None while inside.

        With a ``pose`` the position is the turning point's. Without one, the heading is not
        known and the position may be the antenna's: the circle for that.
        """
        at, base = self._xy(lat, lon), self.margin_m
        if self.outline is not None and pose is not None:
            turning = self._circle_breach(at, base) if pose.turning else None
            return turning or self._outline_breach(at, pose)
        if self.outline is not None and self._limits is not None:
            base = max(base, self._limits.blind_margin_m)
        return self._circle_breach(at, fence_margin_m(base, speed_mps, self.reaction_s))

    def _circle_breach(self, at: tuple[float, float], margin: float) -> str | None:
        from shapely.geometry import Point as SPoint  # type: ignore

        point = SPoint(at)
        measured_at = (
            "the point the mower turns about" if self.outline is not None else "the GPS antenna"
        )
        if not self._yard.covers(point) or self._yard.boundary.distance(point) < margin:
            return (
                "outside the mowing boundary"
                if margin == 0.0
                else f"within {round(margin, 2):g} m of the mowing boundary or outside it "
                f"(measured at {measured_at})"
            )
        for zone in self._excluded:
            if zone.intersects(point):
                return "inside an exclusion zone"
            if zone.distance(point) < margin:
                return (
                    f"within {round(margin, 2):g} m of an exclusion zone "
                    f"(measured at {measured_at})"
                )
        return None

    def _outline_breach(self, at: tuple[float, float], pose: Pose) -> str | None:
        assert self.outline is not None
        if not math.isfinite(pose.heading_deg):
            return "at an unknown heading"
        room = self.outline.moving_room(
            at, math.radians(pose.heading_deg), pose.left_mps, pose.right_mps, pose.drift_m
        )
        if room >= self.outline.body_keeps_m:
            return None
        return (
            f"about to come within {self.outline.limits.clearance_m:g} m of the mowing boundary "
            "or an exclusion zone (measured at the mower's own outline)"
        )

    def may_turn(self, lat: float, lon: float) -> bool:
        """The mower has room here to turn on the spot, whichever way it faces."""
        return self._circle_breach(self._xy(lat, lon), self.margin_m) is None

    def path_blocker(
        self,
        points: Sequence[LatLng],
        speeds_mps: Sequence[float],
        heading_deg: float,
        approach_mps: float,
    ) -> tuple[int, str] | None:
        """(leg, why) of the first leg of a path that a measured mower may not drive.

        ``points`` starts where the mower is, facing ``heading_deg``. It turns on the spot
        where the path bends sharply (``pivot_enter_deg``), coming up to that place no faster
        than ``approach_mps``, and drives through every other point at its leg's speed.
        """
        import numpy as np

        assert self.outline is not None and self._limits is not None
        turn_deg = self._limits.pivot_enter_deg
        path = np.array([self._xy(p.latitude, p.longitude) for p in points])
        steps = np.diff(path, axis=0)
        legs = np.flatnonzero(np.hypot(steps[:, 0], steps[:, 1]) > 1e-3)
        if not len(legs):
            return None
        stop = stops(path, turn_deg)
        first = math.degrees(math.atan2(*steps[legs[0]]))
        turns = legs[stop[legs]]
        if abs((first - heading_deg + 180.0) % 360.0 - 180.0) <= turn_deg:
            turns = turns[turns != legs[0]]  # it faces that way already
        speeds = np.asarray(speeds_mps, dtype=float)
        speeds = np.where(stop[1:], np.minimum(speeds, approach_mps), speeds)
        clearance = f"{self._limits.clearance_m:g} m"
        found: list[tuple[int, str]] = []
        for leg, room in zip(turns, self.outline.spot_room(path[turns]), strict=True):
            if room < self.margin_m:
                why = (
                    f"starts with a turn that brings the mower within {clearance} of the mowing "
                    "boundary or an exclusion zone, or outside"
                )
                found.append((int(leg), why))
                break
        rooms = self.outline.path_room(path, speeds, stop)
        narrow = legs[rooms[legs] < self.outline.body_keeps_m - 1e-6]
        if len(narrow):
            why = (
                f"brings the mower within {clearance} of the mowing boundary or an exclusion "
                "zone, or outside"
            )
            found.append((int(narrow[0]), why))
        return min(found) if found else None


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
    containment margin at the speed the leg is driven at (``FenceLimits.margin_at``, the
    machine's size included), so a mission the start check accepts is not one the drive loop
    will latch on.
    """
    found = first_blocked_leg(boundaries, exclusions, [start, end], [margin_m])
    return found[1] if found else None


def first_blocked_leg(
    boundaries: Sequence[Sequence[LatLng]],
    exclusions: Sequence[Sequence[LatLng]],
    points: Sequence[LatLng],
    margins_m: Sequence[float],
) -> tuple[int, str] | None:
    """(leg, why) of the first leg of a path that ``transit_blocker`` refuses; None: all may be
    driven. ``margins_m`` has one margin per leg.

    All legs at once: a mission has hundreds, and the check runs on the event loop.
    """
    import numpy as np
    import shapely  # type: ignore

    olat, olon = points[0].latitude, points[0].longitude

    def _xy(line: Sequence[LatLng]):
        return np.array([_to_xy(p.latitude, p.longitude, olat, olon) for p in line])

    def _poly(ring: Sequence[LatLng]):
        poly = shapely.Polygon(_xy(ring))
        return poly if poly.is_valid else poly.buffer(0)

    yard = shapely.union_all([_poly(b) for b in boundaries if len(b) >= 3])
    margins = np.asarray(margins_m, dtype=float)
    path = _xy(points)
    known = np.isfinite(path).all(axis=1)
    path[~known] = 0.0  # a leg from or to an unknown place is refused below
    legs = shapely.linestrings(np.stack([path[:-1], path[1:]], axis=1))
    still = (path[:-1] == path[1:]).all(axis=1)
    legs[still] = shapely.points(path[:-1][still])

    found: list[tuple[int, str]] = []  # in the order in which one leg's reasons are given

    def _refuse(blocked, why: Callable[[str], str]) -> None:
        if blocked.any():
            leg = int(np.argmax(blocked))
            found.append((leg, why(f"{round(float(margins[leg]), 2):g} m")))

    # Refused until found inside.
    no_room, outside = np.zeros(len(legs), dtype=bool), np.ones(len(legs), dtype=bool)
    for margin in np.unique(margins):
        here = margins == margin
        allowed = yard.buffer(-float(margin)) if margin > 0 else yard
        shapely.prepare(allowed)
        no_room[here] = allowed.is_empty
        outside[here] = ~shapely.covers(allowed, legs[here])
    outside |= ~(known[:-1] & known[1:])
    _refuse(no_room, lambda _: "no usable mowing boundary")
    _refuse(
        outside & (margins > 0),
        lambda m: (
            "the transit to the saved waypoint leaves the mowing boundary "
            f"or comes within {m} of it"
        ),
    )
    _refuse(
        outside & ~(margins > 0),
        lambda _: "the transit to the saved waypoint leaves the mowing boundary",
    )
    for zone in (_poly(z) for z in exclusions if len(z) >= 3):
        shapely.prepare(zone)
        _refuse(
            shapely.intersects(zone, legs),
            lambda _: "the transit to the saved waypoint crosses an exclusion zone",
        )
        _refuse(
            shapely.distance(zone, legs) < margins,
            lambda m: f"the transit to the saved waypoint comes within {m} of an exclusion zone",
        )
    return min(found, key=lambda refusal: refusal[0]) if found else None


__all__ = [
    "Containment",
    "GeofenceShape",
    "Pose",
    "build_shape",
    "contains",
    "first_blocked_leg",
    "path_within",
    "segment_within",
    "transit_blocker",
]
