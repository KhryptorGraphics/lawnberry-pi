"""Turn a recorded track into reviewed geometry and a list of problems. No I/O, apart
from reading the fence limits for the start margin when the caller does not give it.

``review_track`` is what ``POST /api/v2/teach/recordings/{id}/review`` returns and
what a save re-runs before it writes anything. A blocking problem refuses the save.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..nav.fence_limits import MAX_SPEED_MPS, FenceLimits
from ..nav.path_clearance import closest_approach
from . import teach_geometry as geo
from .teach_geometry import LatLon
from .teach_store import PATH_WAYPOINT_SPEED

Ring = Sequence[LatLon]


@dataclass(frozen=True)
class ReviewLimits:
    """Thresholds of the review. All in metres / square metres / metres per second."""

    max_closing_gap_m: float = 5.0  # a ring whose ends are further apart is refused
    closed_gap_m: float = 0.5  # with close=false the ends must already meet this closely
    min_area_m2: float = 4.0
    max_speed_mps: float = 5.0  # outlier rule, see teach_geometry.reject_outliers
    outlier_min_jump_m: float = 1.0
    outlier_untimed_jump_m: float = 10.0


@dataclass(frozen=True)
class TrackPoint:
    """One stored point: position, ``"fixed"`` or ``"float"``, and when (epoch s, if known)."""

    lat: float
    lon: float
    quality: str = "fixed"
    t: float | None = None


def _problem(code: str, message: str, where: LatLon | None = None, blocking: bool = True) -> dict:
    return {
        "code": code,
        "message": message,
        "where": None if where is None else [where[0], where[1]],
        "blocking": blocking,
    }


def path_start_margin_m() -> float:
    """The margin the mission start check applies to a taught path's legs: the fence
    margin at the speed a taught path is driven at (``nav/fence_limits.py``)."""
    return FenceLimits.load().margin_at(PATH_WAYPOINT_SPEED / 100.0 * MAX_SPEED_MPS)


def _margin_warnings(
    points: list[LatLon], boundaries: Sequence[Ring], exclusions: Sequence[Ring], margin_m: float
) -> list[dict]:
    """Non-blocking: a path inside the start margin saves, and every start is refused."""
    edge, zone = closest_approach(points, boundaries, exclusions)
    warnings = []
    for code, what, near in (
        ("near_boundary", "the edge of the mowing boundary", edge),
        ("near_exclusion", "an exclusion zone", zone),
    ):
        if near is not None and near.distance_m < margin_m:
            warnings.append(
                _problem(
                    code,
                    f"The path comes {near.distance_m:.2f} m from {what}. A mission start "
                    f"refuses a leg within {margin_m:.1f} m of it, so a mission on this "
                    "path will be refused. Record it further from the edge.",
                    near.where,
                    blocking=False,
                )
            )
    return warnings


def _containment_problems(
    kind: str,
    points: list[LatLon],
    boundaries: Sequence[Ring],
    exclusions: Sequence[Ring],
    map_error: str | None,
) -> list[dict]:
    """Where the geometry sits relative to the saved map; ``points`` is a ring unless a path."""
    closed = kind != "path"
    if kind == "boundary":
        for ring in boundaries:
            where = geo.rings_overlap(points, ring)
            if where is not None:
                return [
                    _problem(
                        "overlaps_zone",
                        "The new boundary overlaps a boundary that is already on the map. "
                        "Remove or change that boundary in the map editor first.",
                        where,
                    )
                ]
        return []
    what = "exclusion zone" if kind == "exclusion" else "path"
    if map_error:
        return [_problem("no_boundary", f"The saved map could not be read: {map_error}.")]
    if not boundaries:
        return [
            _problem(
                "no_boundary",
                f"There is no mowing boundary on the map, so the {what} cannot be checked. "
                "Save a boundary first.",
            )
        ]
    problems: list[dict] = []
    # ponytail: inside ONE boundary ring, not inside the union of several. Stricter than
    # the mission start gate when two boundaries touch; use a union if that ever matters.
    outside = [geo.leaves_ring(points, closed, ring) for ring in boundaries]
    if all(where is not None for where in outside):
        problems.append(
            _problem(
                "outside_boundary",
                f"The {what} is not completely inside the mowing boundary.",
                outside[0],
            )
        )
    for ring in exclusions:
        if kind == "path":
            where = geo.enters_ring(points, False, ring)
            if where is not None:
                problems.append(
                    _problem("inside_exclusion", "The path enters an exclusion zone.", where)
                )
                break
        else:
            where = geo.rings_overlap(points, ring)
            if where is not None:
                problems.append(
                    _problem(
                        "overlaps_zone",
                        "The new exclusion zone overlaps an exclusion zone that is already "
                        "on the map.",
                        where,
                    )
                )
                break
    return problems


def review_track(
    *,
    recording_id: str,
    kind: str,
    state: str,
    track: Sequence[TrackPoint],
    simplify_tolerance_m: float = 0.10,
    close: bool = True,
    boundaries: Sequence[Ring] = (),
    exclusions: Sequence[Ring] = (),
    map_error: str | None = None,
    limits: ReviewLimits | None = None,
    start_margin_m: float | None = None,
) -> dict[str, Any]:
    """Outliers out, simplify, measure, and list everything that is wrong.

    Args:
        recording_id, kind, state: of the recording; ``kind`` is boundary, exclusion or path.
        track: the stored points in order.
        simplify_tolerance_m: Douglas-Peucker tolerance; 0 keeps every point.
        close: for a boundary or exclusion, join the last point to the first. With
            ``False`` the ends must already meet within ``limits.closed_gap_m``.
        boundaries, exclusions: rings (lat, lon) of the saved map, for containment.
        map_error: why the saved map could not be read, if it could not.
        limits: thresholds; the defaults when omitted.
        start_margin_m: a path closer than this to the boundary's edge or an exclusion
            zone gets a non-blocking warning; default ``path_start_margin_m()``.

    Returns:
        The review dict of the contract. ``can_save`` is true when no problem is blocking.
    """
    limits = limits or ReviewLimits()
    is_ring = kind != "path"
    problems: list[dict] = []
    if state in ("recording", "paused"):
        problems.append(
            _problem(
                "still_recording",
                "This recording is not stopped yet. This is a preview; stop it to save.",
            )
        )

    raw = [(p.lat, p.lon) for p in track]
    result: dict[str, Any] = {
        "recording_id": recording_id,
        "kind": kind,
        "simplify_tolerance_m": simplify_tolerance_m,
        "raw_points": len(raw),
        "outliers_removed": 0,
        "points": len(raw),
        "float_points": sum(1 for p in track if p.quality == "float"),
        "geometry": [[lat, lon] for lat, lon in raw],
        "closing_gap_m": None,
        "closing_segment": None,
        "area_m2": None,
        "perimeter_m": None,
        "length_m": None,
        "problems": problems,
        "can_save": False,
    }
    need = 3 if is_ring else 2

    def too_few(count: int) -> dict[str, Any]:
        problems.append(
            _problem(
                "too_few_points",
                f"Only {count} usable point(s) were recorded; a {kind} needs at least {need}.",
            )
        )
        return result

    if len(raw) < need:
        return too_few(len(raw))

    frame = geo.frame_for(raw)
    xy = frame.project(raw)
    kept = geo.reject_outliers(
        xy,
        [p.t for p in track],
        max_speed_mps=limits.max_speed_mps,
        min_jump_m=limits.outlier_min_jump_m,
        untimed_jump_m=limits.outlier_untimed_jump_m,
    )
    result["outliers_removed"] = len(raw) - len(kept)
    result["float_points"] = sum(1 for i in kept if track[i].quality == "float")
    clean = [xy[i] for i in kept]
    simple = [clean[i] for i in geo.douglas_peucker(clean, simplify_tolerance_m)]
    points = [frame.to_latlon(x, y) for x, y in simple]
    result["points"] = len(points)
    result["geometry"] = [[lat, lon] for lat, lon in points]
    if len(points) < need:
        return too_few(len(points))

    if result["float_points"]:
        problems.append(
            _problem(
                "float_points",
                f"{result['float_points']} point(s) were recorded with RTK float and are "
                "less accurate than RTK fixed.",
                blocking=False,
            )
        )

    if not is_ring:
        result["length_m"] = round(geo.polyline_length(simple), 3)
    else:
        gap = geo.polyline_length([simple[-1], simple[0]])
        result["closing_gap_m"] = round(gap, 3)
        limit = limits.max_closing_gap_m if close else limits.closed_gap_m
        if gap > limit:
            hint = (
                "Drive back to where the recording started."
                if close
                else "Allow closing, or drive back to where the recording started."
            )
            problems.append(
                _problem(
                    "gap_too_large",
                    f"The track ends {gap:.2f} m from where it started (limit {limit:g} m). "
                    + hint,
                    points[-1],
                )
            )
        elif close:
            result["closing_segment"] = [list(points[-1]), list(points[0])]
        area = geo.polygon_area(simple)
        result["area_m2"] = round(area, 3)
        result["perimeter_m"] = round(geo.polyline_length(simple, closed=True), 3)
        crossing = geo.first_self_intersection(simple)
        if crossing is not None:
            problems.append(
                _problem(
                    "self_intersection",
                    f"The {kind} crosses itself. Record it again without crossing the track.",
                    frame.to_latlon(*crossing),
                )
            )
        if area < limits.min_area_m2:
            problems.append(
                _problem(
                    "area_too_small",
                    f"The enclosed area is {area:.2f} m2; "
                    f"the minimum is {limits.min_area_m2:g} m2.",
                )
            )

    contained = _containment_problems(kind, points, boundaries, exclusions, map_error)
    problems.extend(contained)
    if kind == "path" and boundaries and not contained:  # outside or through: already said
        margin = path_start_margin_m() if start_margin_m is None else start_margin_m
        problems.extend(_margin_warnings(points, boundaries, exclusions, margin))
    result["can_save"] = not any(p["blocking"] for p in problems)
    return result


__all__ = ["ReviewLimits", "TrackPoint", "path_start_margin_m", "review_track"]
