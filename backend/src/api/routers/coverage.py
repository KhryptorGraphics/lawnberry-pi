"""Coverage-plan preview (v2). Read-only: it plans a path on paper and moves nothing.

- ``GET  /coverage/patterns`` the patterns the planner module really has (its registry).
- ``POST /coverage/preview``  the path the serpentine planner would produce for the saved map.

A mission (``nav.zone_coverage.mission_plan``) uses the same planner at angle 0 with the row
distance of ``MowerOutline.pass_spacing_m``. ``matches_mission_path`` is true only when the
preview used exactly those; a plan a mission would be refused for is refused here with the same
sentence. ``share_percent`` is what of the mowable area (R27) the plan cuts.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from ...core.off_loop import Lane, bulk
from ...nav import coverage_planner as cp
from ...nav import zone_coverage as zc
from ...nav.geoutils import haversine_m
from ...nav.mower_outline import MowerOutline
from ..deps import require_operator_auth

router = APIRouter()

_PLANS = Lane("coverage-plan")  # seconds of geometry; the other pages do not wait for it

MAX_PREVIEW_POINTS = 5000
_MIN_AREA_M2 = 1.0
_STATEMENT = "This is a plan, not a recording."
_SPEED = (0.1, 3.0)
_SWATH = (0.1, 3.0)


class PreviewError(Exception):
    """One or more validation failures, answered as HTTP 422."""

    def __init__(self, code: str, field: str | None, message: str):
        super().__init__(message)
        self.errors = [{"code": code, "field": field, "message": message}]


def _fail(errors: list[dict[str, Any]]) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"ok": False, "detail": errors[0]["message"], "errors": errors},
    )


def _num(body: dict[str, Any], key: str, lo: float, hi: float, default: float | None):
    """A float in [lo, hi]; ``None``/absent gives ``default``. Raises PreviewError."""
    value = body.get(key)
    if value is None:
        return default
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if not ok or not lo <= float(value) <= hi:
        raise PreviewError(
            "parameter_out_of_range", key, f"{key} must be a number from {lo} to {hi}."
        )
    return float(value)


# --- GET /coverage/patterns ----------------------------------------------------------------


@router.get("/coverage/patterns")
@bulk.route
def get_patterns() -> dict[str, Any]:
    patterns = []
    for pid, entry in cp.PATTERN_REGISTRY.items():
        available, reason = cp.pattern_availability(pid)
        row: dict[str, Any] = {
            "id": pid,
            "name": entry["name"],
            "available": available,
            "used_by_missions": entry["used_by_missions"],
            "previewable": entry["previewable"],
            "parameters": cp.pattern_parameters(pid),
        }
        if reason:
            row["reason"] = reason
        patterns.append(row)
    return {
        "patterns": patterns,
        "unsupported_parameters": list(cp.UNSUPPORTED_PARAMETERS),
        "note": (
            "Missions use only the serpentine planner, with spacing = swath x (1 - overlap) at "
            "angle 0. Other patterns are listed for completeness and are not used by missions."
        ),
    }


# --- POST /coverage/preview ----------------------------------------------------------------

_KNOWN_KEYS = {
    "zone_id",
    "pattern",
    "spacing_m",
    "overlap",
    "angle_deg",
    "ground_speed_ms",
    "swath_m",
}


def _read_map() -> list[zc.MapZone]:
    """The zones of the saved map. Refuses what it cannot fully read, or a map with no boundary."""
    try:
        zones = zc.load_zones()
    except zc.LegacyMapError as exc:
        raise PreviewError("legacy_map_sections", None, f"The preview cannot run: {exc}.") from exc
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise PreviewError("unreadable_map", None, f"The saved map cannot be read: {exc}.") from exc
    if not any(z.kind == "boundary" for z in zones):
        raise PreviewError(
            "no_boundary", None, "No boundary is saved on the map, so there is nothing to plan."
        )
    return zones


def _parameters(body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """(parameters actually used, overlap was ignored because spacing_m was given)."""
    spec = {p["name"]: p for p in cp.PATTERN_REGISTRY["serpentine"]["parameters"]}
    overlap_in = _num(body, "overlap", spec["overlap"]["min"], spec["overlap"]["max"], None)
    spacing_in = _num(body, "spacing_m", spec["spacing_m"]["min"], spec["spacing_m"]["max"], None)
    angle = _num(body, "angle_deg", -180.0, 180.0, 0.0)
    outline = MowerOutline.load()
    swath = _num(body, "swath_m", *_SWATH, outline.cutting_width_m)
    speed = _num(body, "ground_speed_ms", *_SPEED, 0.8)
    if spacing_in is not None:
        spacing, source, overlap = spacing_in, "explicit", None
    else:
        overlap = outline.overlap if overlap_in is None else overlap_in
        spacing = max(swath * (1.0 - overlap), 0.1)  # as MowerOutline.pass_spacing_m
        source = "swath_m x (1 - overlap)"
    return {
        "spacing_m": round(spacing, 6),
        "spacing_source": source,
        "overlap": overlap,
        "swath_m": swath,
        "angle_deg": angle,
        "ground_speed_ms": speed,
        "max_rows": cp.MAX_ROWS,
    }, spacing_in is not None and overlap_in is not None


def _check_body(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise PreviewError(
            "parameter_out_of_range", None, "The request body must be a JSON object."
        )
    for key in body:
        if key not in _KNOWN_KEYS:
            unsupported = {u["name"]: u["reason"] for u in cp.UNSUPPORTED_PARAMETERS}
            why = unsupported.get(key, f"Supported: {', '.join(sorted(_KNOWN_KEYS))}.")
            raise PreviewError(
                "parameter_out_of_range", key, f"Unsupported parameter '{key}'. {why}"
            )
    zone_id = body.get("zone_id")
    if zone_id is not None and not isinstance(zone_id, str):
        raise PreviewError("parameter_out_of_range", "zone_id", "zone_id must be a string or null.")
    pattern = body.get("pattern", "serpentine")
    entry = cp.PATTERN_REGISTRY.get(pattern) if isinstance(pattern, str) else None
    if entry is None:
        raise PreviewError("unknown_pattern", "pattern", f"Unknown pattern {pattern!r}.")
    available, reason = cp.pattern_availability(pattern)
    if not entry["previewable"] or not available:
        why = reason or "the preview supports the serpentine planner only"
        raise PreviewError(
            "unknown_pattern", "pattern", f"Pattern {pattern!r} cannot be previewed: {why}"
        )
    return body


def _plan(body: dict[str, Any]) -> dict[str, Any]:
    body = _check_body(body)
    params, overlap_ignored = _parameters(body)
    zones = _read_map()
    zone_id = body.get("zone_id")
    if zone_id is not None and not any(
        z.zone_id == zone_id and z.kind != "exclusion" for z in zones
    ):
        raise PreviewError(
            "zone_not_found", "zone_id", f"No boundary or mowing zone has the id {zone_id!r}."
        )
    field = "zone_id" if zone_id else None
    exclusions = [z.ring for z in zones if z.kind == "exclusion"]
    try:
        chosen = zc.choose_zones(zones, [zone_id] if zone_id else None)
        area_m2 = 0.0
        for zone in chosen:
            gross = cp.polygon_area_m2(zone.ring)
            if gross < _MIN_AREA_M2:
                raise PreviewError("zone_too_small", field, f"Zone {zone.name!r} is under 1 m2.")
            inside = [
                hole
                for hole in exclusions
                if cp.ring_touches(hole, zone.ring)[0] or cp.ring_touches(zone.ring, hole)[0]
            ]
            area_m2 += max(gross - sum(cp.polygon_area_m2(h) for h in inside), 0.0)
        plan = cp.plan_zones(
            [(z.name, z.ring) for z in chosen],
            exclusions,
            spacing_m=params["spacing_m"],
            angle_deg=params["angle_deg"],
            yard=[z.ring for z in zones if z.kind == "boundary"],
        )
    except cp.CoverageError as exc:
        raise PreviewError("no_path", field, str(exc)) from exc
    path = [(p.lat, p.lng) for p in plan.points]

    notes: list[str] = []
    travel = sum(haversine_m(*a, *b) for a, b in zip(path, path[1:], strict=False))
    total = len(path)
    truncated = total > MAX_PREVIEW_POINTS
    matches = (
        params["angle_deg"] == 0.0
        and abs(params["spacing_m"] - MowerOutline.load().pass_spacing_m) < 1e-6
        and total <= zc.MAX_WAYPOINTS
    )
    if total > zc.MAX_WAYPOINTS:
        notes.append(
            f"A mission holds {zc.MAX_WAYPOINTS} waypoints and this plan has {total}: a mission "
            "of it would be refused. Draw smaller mowing zones and mow them one after the other."
        )
    if overlap_ignored:
        notes.append("overlap was ignored because spacing_m was given.")
    notes.append(
        "The area subtracts an exclusion as a whole polygon when any corner of it lies inside "
        "the zone."
    )
    notes.append(
        "length_m and estimated_time_s cover mowing only, without the turns; the moves between "
        "passes are in travel_length_m, and laps beside the fence are driven slower."
    )
    if truncated:
        notes.append(f"path holds the first {MAX_PREVIEW_POINTS} of {total} points.")
    return {
        "zone_ids": [z.zone_id for z in chosen],
        "pattern": "serpentine",
        "parameters": params,
        "path": [[lat, lng] for lat, lng in path[:MAX_PREVIEW_POINTS]],
        "truncated": truncated,
        "path_points_total": total,
        "rows": plan.rows,
        "length_m": round(plan.length_m, 2),
        "travel_length_m": round(travel, 2),
        "area_m2": round(area_m2, 2),
        "mowable_m2": round(plan.mowable_m2, 2),
        "cut_m2": round(plan.cut_m2, 2),
        "share_percent": round(100.0 * plan.share, 1),
        "left_out": plan.lost,
        "summary": plan.summary(),
        "estimated_time_s": round(plan.length_m / params["ground_speed_ms"], 1),
        "ground_speed_ms": params["ground_speed_ms"],
        "matches_mission_path": matches,
        "notes": list(dict.fromkeys(notes)),
    }


@router.post("/coverage/preview", dependencies=[Depends(require_operator_auth)])
async def post_preview(request: Request) -> JSONResponse:
    raw = await request.body()
    try:
        body = json.loads(raw) if raw.strip() else {}
    except ValueError:
        return _fail(
            [
                {
                    "code": "parameter_out_of_range",
                    "field": None,
                    "message": "The request body is not valid JSON.",
                }
            ]
        )
    try:
        plan = await _PLANS.run(_plan, body)
    except PreviewError as exc:
        return _fail(exc.errors)
    return JSONResponse(
        {
            "ok": True,
            "plan": plan,
            "statement": _STATEMENT,
            "generated_at": datetime.now(UTC).isoformat(),
        }
    )
