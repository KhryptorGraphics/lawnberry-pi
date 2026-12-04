"""Generate mission coverage waypoints from the persisted map configuration.

Shared by the jobs scheduler and the autonomy service so both derive identical
coverage paths from the operator's zones (boundaries + exclusions).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ..models.mission import MissionWaypoint
from .coverage_planner import CoverageError, plan_zones
from .fence_limits import MAX_SPEED_MPS, FenceLimits

# Nominal cutting swath (m) before overlap, and a safety cap on total waypoints.
BASE_SWATH_M = 0.6
MAX_WAYPOINTS = 2000


def _config_path(data_dir: str | None = None) -> Path:
    base = data_dir or os.getenv("LAWNBERRY_DATA_DIR", "./data")
    return Path(base) / "map_configuration_v2.json"


def _ring_latlng(zone: dict) -> list[tuple[float, float]]:
    """Convert a zone's GeoJSON ring ([lng, lat]) to (lat, lng) tuples."""
    coords = (zone.get("geometry") or {}).get("coordinates") or []
    ring = coords[0] if coords and isinstance(coords[0], list) else coords
    return [
        (float(p[1]), float(p[0])) for p in ring if isinstance(p, (list, tuple)) and len(p) >= 2
    ]


def load_zone_rings(
    data_dir: str | None = None,
) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    """(boundary rings, exclusion rings) as (lat, lng) from the operator's saved map.

    Both lists are empty when nothing is saved. Anything it cannot fully read
    raises, so a zone is never silently dropped: an unreadable file, a boundary
    or exclusion zone without a usable ring, or geometry in the legacy
    ``boundaries`` / ``exclusion_zones`` sections (which the maps route still
    stores but whose coordinate order is not defined). The caller decides, and
    for a safety check that means refuse.
    """
    path = _config_path(data_dir)
    if not path.exists():
        return [], []
    config = json.loads(path.read_text())
    for legacy in ("boundaries", "exclusion_zones"):
        if config.get(legacy):
            raise ValueError(f"the saved map has geometry under '{legacy}', which is not read")
    rings: dict[str, list[list[tuple[float, float]]]] = {"boundary": [], "exclusion": []}
    for zone in config.get("zones") or []:
        kind = zone.get("zone_type")
        if kind not in rings:
            continue
        ring = _ring_latlng(zone)
        if len(ring) < 3:
            raise ValueError(f"{kind} zone {zone.get('zone_id')!r} has no usable polygon")
        rings[kind].append(ring)
    return rings["boundary"], rings["exclusion"]


def waypoints_from_map_config(
    zone_ids: list[str] | None = None,
    *,
    overlap_factor: float = 0.1,
    speed: int = 50,
    data_dir: str | None = None,
    edge_inset_m: float | None = None,
) -> list[MissionWaypoint]:
    """Build serpentine coverage waypoints for the selected boundary zones.

    Matches ``zone_ids`` against the persisted map config (all boundary zones
    when ``zone_ids`` is empty/None), treats exclusion zones as holes, and mows the
    matching boundaries one after the other. Returns ``[]`` when no geometry is
    available. ``plan_zones`` keeps the passes ``edge_inset_m`` inside each boundary and
    off each exclusion zone (default: the fence margin in force at this speed plus the
    turn overshoot, ``FenceLimits.coverage_inset_m``), so the mission passes the start
    check and does not trip the drive loop's containment margin. Joins between passes
    are routed inside the lawn; a waypoint's ``blade_on`` is off for those transits and
    for the way to the first pass.

    Raises ``CoverageError`` (a ``ValueError`` whose message is for the operator) when a
    zone is too narrow to mow or a part of the plan cannot be reached.
    """
    try:
        path = _config_path(data_dir)
        if not path.exists():
            return []
        config = json.loads(path.read_text())
        zones = config.get("zones") or []

        wanted = set(zone_ids or [])
        yard = [
            (str(z.get("zone_id")), ring)
            for z in zones
            if z.get("zone_type") == "boundary" and len(ring := _ring_latlng(z)) >= 3
        ]
        chosen = [(zone_id, ring) for zone_id, ring in yard if not wanted or zone_id in wanted]
        if not chosen:
            return []
        exclusions = [
            ring
            for z in zones
            if z.get("zone_type") == "exclusion" and len(ring := _ring_latlng(z)) >= 3
        ]

        overlap = min(max(float(overlap_factor or 0.0), 0.0), 0.5)
        spacing = max(BASE_SWATH_M * (1.0 - overlap), 0.1)
        if edge_inset_m is None:
            edge_inset_m = FenceLimits.load().coverage_inset_m(speed / 100.0 * MAX_SPEED_MPS)
        points, _, _ = plan_zones(
            chosen,
            exclusions or None,
            spacing_m=spacing,
            edge_inset_m=edge_inset_m,
            yard=[ring for _, ring in yard],
        )
        return [
            MissionWaypoint(lat=lat, lon=lng, blade_on=mow, speed=speed)
            for lat, lng, mow in points[:MAX_WAYPOINTS]
        ]
    except CoverageError:
        raise
    except Exception:
        return []
