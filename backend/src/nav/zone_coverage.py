"""Generate mission coverage waypoints from the persisted map configuration.

Shared by the jobs scheduler and the autonomy service so both derive identical
coverage paths from the operator's zones (boundaries, mowing zones, exclusions).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from ..models.mission import MissionWaypoint
from .coverage_planner import EDGE_SPEED_MPS, CoverageError, CoveragePlan, plan_zones
from .fence_limits import MAX_SPEED_MPS

MAX_WAYPOINTS = 2000  # a longer plan is refused, never cut off


class LegacyMapError(ValueError):
    """The saved map still has the old sections, whose coordinate order is not defined."""


@dataclass(frozen=True)
class MapZone:
    zone_id: str
    name: str  # what the operator called it; the id when it has no name
    kind: str  # boundary | exclusion | mow
    ring: list[tuple[float, float]]  # (lat, lng)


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


def load_zones(data_dir: str | None = None) -> list[MapZone]:
    """Every boundary, exclusion and mowing zone of the operator's saved map; ``[]`` when
    nothing is saved.

    Anything it cannot fully read raises, so a zone is never silently dropped: an unreadable
    file, a boundary or exclusion zone without a usable ring, or geometry in the legacy
    ``boundaries`` / ``exclusion_zones`` sections (which the maps route still stores but whose
    coordinate order is not defined). A mowing zone without a usable ring has an empty one: it
    cannot be mowed, and it is no reason to stop anything else.
    """
    path = _config_path(data_dir)
    if not path.exists():
        return []
    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("the map file is not a JSON object")
    for legacy in ("boundaries", "exclusion_zones"):
        if config.get(legacy):
            raise LegacyMapError(f"the saved map has geometry under '{legacy}', which is not read")
    zones: list[MapZone] = []
    for zone in config.get("zones") or []:
        kind = zone.get("zone_type")
        if kind not in ("boundary", "exclusion", "mow"):
            continue
        ring = _ring_latlng(zone)
        if len(ring) < 3:
            if kind != "mow":
                raise ValueError(f"{kind} zone {zone.get('zone_id')!r} has no usable polygon")
            ring = []
        zone_id = str(zone.get("zone_id"))
        zones.append(MapZone(zone_id, str(zone.get("name") or zone_id), kind, ring))
    return zones


def load_zone_rings(
    data_dir: str | None = None,
) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    """(boundary rings, exclusion rings) as (lat, lng) from the operator's saved map.

    Both lists are empty when nothing is saved. Raises like ``load_zones``: the caller
    decides, and for a safety check that means refuse.
    """
    zones = load_zones(data_dir)
    return (
        [z.ring for z in zones if z.kind == "boundary"],
        [z.ring for z in zones if z.kind == "exclusion"],
    )


def choose_zones(zones: list[MapZone], zone_ids: list[str] | None) -> list[MapZone]:
    """The zones to mow, in map order: the named boundaries and mowing zones, or every
    boundary when none is named. Raises ``CoverageError`` for a name that cannot be mowed."""
    if not zone_ids:
        return [z for z in zones if z.kind == "boundary"]
    by_id = {z.zone_id: z for z in zones}
    for zone_id in zone_ids:
        zone = by_id.get(zone_id)
        if zone is None:
            raise CoverageError(f"Zone {zone_id!r} is not on the saved map.")
        if zone.kind == "exclusion":
            raise CoverageError(f"Zone {zone.name!r} is an exclusion zone; it is never mowed.")
        if not zone.ring:
            raise CoverageError(f"Mowing zone {zone.name!r} has fewer than three corners.")
    return [z for z in zones if z.zone_id in set(zone_ids)]


def mission_plan(
    zone_ids: list[str] | None = None, *, speed: int = 50
) -> tuple[list[MissionWaypoint], CoveragePlan | None]:
    """The coverage mission of the selected zones of the saved map, and what it mows.

    ``zone_ids`` names boundaries and mowing zones; empty or None is the whole yard, every
    boundary. Exclusion zones are left out, and the zones are mowed one after the other.
    ``([], None)`` when no boundary is saved. The path keeps the distances the start check and
    the drive loop ask for (``fence_limits``). ``speed`` (percent) is that of the rows; laps
    beside the fence are slower. A waypoint's ``blade_on`` is off for transits and for the way
    to the first pass.

    Ground the mower cannot get to is left out: the plan says how much, and which zones. Raises
    ``CoverageError`` (a ``ValueError`` whose message is for the operator) when the map cannot
    be read, a zone is not on it, nothing can be mowed, or the plan is longer than
    ``MAX_WAYPOINTS``.
    """
    try:
        zones = load_zones()
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise CoverageError(f"The saved map cannot be read: {exc}.") from exc
    yard = [z.ring for z in zones if z.kind == "boundary"]
    if not yard:
        return [], None
    plan = plan_zones(
        [(z.name, z.ring) for z in choose_zones(zones, zone_ids)],
        [z.ring for z in zones if z.kind == "exclusion"],
        yard=yard,
        speed_mps=speed / 100.0 * MAX_SPEED_MPS,
    )
    if len(plan.points) > MAX_WAYPOINTS:
        raise CoverageError(
            f"Mowing this takes {len(plan.points)} waypoints and a mission holds {MAX_WAYPOINTS}. "
            "Draw smaller mowing zones and mow them one after the other."
        )
    slow = min(speed, round(EDGE_SPEED_MPS / MAX_SPEED_MPS * 100.0))
    return [
        MissionWaypoint(lat=p.lat, lon=p.lng, blade_on=p.mow, speed=slow if p.slow else speed)
        for p in plan.points
    ], plan
