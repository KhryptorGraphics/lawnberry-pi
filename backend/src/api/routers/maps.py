"""Map configuration endpoints (v2).

``GET/PUT /api/v2/map/configuration`` manage the operator's map setup: boundary
and exclusion zones, mowing zones, marker placement (home), and the active
map provider with OSM fallback metadata. A map whose zones contradict each other is
refused with the reason in words the operator can act on; exclusion and mowing zones
inside the boundary are what a map is for.
"""

from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse

from ...core.off_loop import store
from ..deps import require_operator_auth

router = APIRouter()

_CONFIG_FILE = "map_configuration_v2.json"


def _data_dir() -> Path:
    path = Path(os.getenv("LAWNBERRY_DATA_DIR", "./data"))
    try:
        path.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return path


def _default_config() -> dict[str, Any]:
    return {
        "zones": [],
        "provider": "google-maps",
        "updated_by": "system",
        "updated_at": datetime.now(UTC).isoformat(),
        "fallback": {"active": False, "reason": None, "provider": "google-maps"},
    }


def _stored_config() -> dict[str, Any] | None:
    """The saved map; None when there is none or the file is not readable as one."""
    try:
        data = json.loads((_data_dir() / _CONFIG_FILE).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _load_config() -> dict[str, Any]:
    return {**_default_config(), **(_stored_config() or {})}


_save_lock = threading.Lock()


def save_config(config: dict[str, Any]) -> None:
    """Replace the map configuration. Raises ``OSError`` when it cannot; the old map stays."""
    path = _data_dir() / _CONFIG_FILE
    tmp = path.with_suffix(".tmp")
    with _save_lock:
        try:
            with tmp.open("w") as fh:
                fh.write(json.dumps(config, indent=2, default=str))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except OSError:
            tmp.unlink(missing_ok=True)
            raise


# --- Do the zones fit together? ------------------------------------------------------------

# About 5 cm: a corner drawn onto the boundary line counts as inside it.
_TOLERANCE_DEG = 5e-7
_KIND_NAMES = {
    "boundary": "Boundary",
    "exclusion": "Exclusion zone",
    "mow": "Mowing zone",
}


@dataclass(frozen=True)
class _Zone:
    zone_id: str
    label: str  # what the operator sees, e.g. "Exclusion zone 'Pond'"
    kind: str
    ring: list[tuple[float, float]] | None  # None: not a polygon


def _ring_from_coords(coords: Any) -> list[tuple[float, float]] | None:
    """Extract an outer polygon ring from GeoJSON or flat coordinate lists."""
    if not isinstance(coords, (list, tuple)) or not coords:
        return None
    first = coords[0]
    # GeoJSON Polygon: [[[x, y], ...]] -> take the outer ring.
    if isinstance(first, (list, tuple)) and first and isinstance(first[0], (list, tuple)):
        coords = first
    points: list[tuple[float, float]] = []
    for pt in coords:
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError, IndexError, KeyError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        points.append((x, y))
    return points if len(set(points)) >= 3 else None


def _zone_groups(payload: dict[str, Any]) -> list[list[_Zone]]:
    """The polygons of ``zones``, and those of the two legacy sections. The two groups are not
    compared with each other: the coordinate order of the legacy sections is not defined."""

    def group(items: list[tuple[str, dict[str, Any], Any]]) -> list[_Zone]:
        found = []
        for kind, item, coords in items:
            zone_id = str(item.get("zone_id") or item.get("name") or item.get("zone_type") or kind)
            label = f"{_KIND_NAMES[kind]} '{item.get('name') or zone_id}'"
            found.append(_Zone(zone_id, label, kind, _ring_from_coords(coords)))
        return found

    return [
        group(
            [
                (z["zone_type"], z, (z.get("geometry") or {}).get("coordinates"))
                for z in payload.get("zones") or []
                if isinstance(z, dict) and z.get("zone_type") in _KIND_NAMES
            ]
        ),
        group(
            [
                (kind, item, item.get("coordinates"))
                for section, kind in (("boundaries", "boundary"), ("exclusion_zones", "exclusion"))
                for item in payload.get(section) or []
                if isinstance(item, dict)
            ]
        ),
    ]


def _map_problem(zones: list[_Zone]) -> dict[str, Any] | None:
    """Why these zones cannot be saved (the body of a 400 answer); None when they can.

    Valid: any number of boundaries that do not overlap (separate lawns), and exclusion and
    mowing zones that lie inside the boundary. While there is no boundary there is nothing to
    compare them with, and no mission starts without one.
    """
    from shapely.geometry import Polygon  # type: ignore
    from shapely.ops import unary_union  # type: ignore

    def refusal(code: str, wrong: list[_Zone], detail: str) -> dict[str, Any]:
        return {"error_code": code, "conflicts": [z.zone_id for z in wrong], "detail": detail}

    shapes: list[tuple[_Zone, Any]] = []
    for zone in zones:
        if zone.ring is None:
            return refusal(
                "BAD_POLYGON", [zone], f"{zone.label} needs at least three corners. Draw it again."
            )
        drawn = Polygon(zone.ring)
        shape = drawn if drawn.is_valid else drawn.buffer(0)
        # A ring that crosses itself loses or gains area here; one that only touches does not.
        if shape.area <= 0 or abs(shape.area - drawn.area) > 1e-3 * shape.area:
            return refusal(
                "BAD_POLYGON",
                [zone],
                f"The outline of {zone.label[0].lower()}{zone.label[1:]} crosses itself or "
                "encloses nothing. Move its corners so that no two sides cross.",
            )
        shapes.append((zone, shape))

    boundaries = [(z, p) for z, p in shapes if z.kind == "boundary"]
    for (zone_a, a), (zone_b, b) in combinations(boundaries, 2):
        if a.intersection(b.buffer(-_TOLERANCE_DEG)).area > 0:
            return refusal(
                "GEOMETRY_OVERLAP",
                [zone_a, zone_b],
                f"{zone_a.label} and {zone_b.label[0].lower()}{zone_b.label[1:]} overlap. Change "
                "or delete one of them.",
            )
    if not boundaries:
        return None
    yard = unary_union([p for _, p in boundaries]).buffer(_TOLERANCE_DEG, join_style=2)
    outside = [z for z, p in shapes if z.kind != "boundary" and not yard.covers(p)]
    if outside:
        return refusal(
            "ZONE_OUTSIDE_BOUNDARY",
            outside,
            " ".join(f"{z.label} is not completely inside the mowing boundary." for z in outside)
            + " Move the corners inside it, or delete the zone.",
        )
    return None


# --- Endpoints ---------------------------------------------------------------


@router.get("/map/configuration")
@store.route
def get_map_configuration(
    simulate_fallback: str | None = Query(default=None),
) -> dict[str, Any]:
    config = _load_config()
    # Always surface a fallback envelope with the canonical keys.
    config.setdefault("fallback", {"active": False, "reason": None, "provider": config["provider"]})

    if simulate_fallback == "google_maps_unavailable":
        config = dict(config)
        config["provider"] = "osm"
        config["fallback"] = {
            "active": True,
            "reason": "GOOGLE_MAPS_UNAVAILABLE",
            "provider": "osm",
        }
    return config


@router.put("/map/configuration", dependencies=[Depends(require_operator_auth)])
@store.route
def put_map_configuration(payload: dict, request: Request) -> JSONResponse:
    """Save the whole map. ``based_on`` (optional) is the ``updated_at`` of the map the caller
    edited: when another map was saved since, for example a taught zone, the answer is 409 and
    nothing is written, so the older copy does not delete the newer zone."""
    for zones in _zone_groups(payload):
        problem = _map_problem(zones)
        if problem is not None:
            return JSONResponse(status_code=400, content=problem)
    based_on, stored = payload.get("based_on"), _stored_config()
    if based_on is not None and stored is not None and based_on != stored.get("updated_at"):
        return JSONResponse(
            status_code=409,
            content={
                "error_code": "MAP_CHANGED",
                "detail": "The map on the mower was changed after this page loaded it. Load it "
                "again, then make your change on the current map.",
            },
        )

    updated_at = datetime.now(UTC).isoformat()
    config = _default_config()
    # Preserve any recognised sections from the incoming payload.
    for key in ("zones", "markers", "boundaries", "exclusion_zones", "provider", "updated_by"):
        if key in payload:
            config[key] = payload[key]
    config["updated_at"] = updated_at
    config["fallback"] = {
        "active": False,
        "reason": None,
        "provider": config.get("provider", "google-maps"),
    }
    try:
        save_config(config)
    except OSError as exc:
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "SAVE_FAILED",
                "detail": f"The map could not be written on the mower ({exc.strerror or exc}). "
                "The map saved before is unchanged.",
            },
        )
    return JSONResponse(status_code=200, content={"status": "accepted", "updated_at": updated_at})
