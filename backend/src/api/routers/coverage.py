"""Coverage-plan preview (v2). Read-only: it plans a path on paper and moves nothing.

- ``GET  /coverage/patterns`` the patterns the planner module really has (its registry).
- ``POST /coverage/preview``  the path the serpentine planner would produce for the saved map.

The mission pipeline (``nav.zone_coverage.waypoints_from_map_config``) uses only the serpentine
scanline planner with spacing = 0.6 x (1 - overlap) at angle 0. ``matches_mission_path`` is true
only when the preview used exactly those parameters.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from ...nav import coverage_planner as cp
from ...nav import zone_coverage as zc
from ...nav.geoutils import haversine_m

router = APIRouter()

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
async def get_patterns() -> dict[str, Any]:
    patterns = []
    for pid, entry in cp.PATTERN_REGISTRY.items():
        available, reason = cp.pattern_availability(pid)
        row: dict[str, Any] = {
            "id": pid,
            "name": entry["name"],
            "available": available,
            "used_by_missions": entry["used_by_missions"],
            "previewable": entry["previewable"],
            "parameters": [dict(p) for p in entry["parameters"]],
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


def _read_map() -> tuple[list[dict], list[list[cp.LatLng]]]:
    """(boundary zones as {zone_id, ring}, exclusion rings). Refuses what it cannot fully read."""
    path = zc._config_path()
    if not path.exists():
        raise PreviewError("no_boundary", None, "No map is saved, so there is no boundary to plan.")
    try:
        config = json.loads(path.read_text())
        if not isinstance(config, dict):
            raise ValueError("the map file is not a JSON object")
    except (OSError, ValueError) as exc:
        raise PreviewError("unreadable_map", None, f"The saved map cannot be read: {exc}") from exc
    for legacy in ("boundaries", "exclusion_zones"):
        if config.get(legacy):
            raise PreviewError(
                "legacy_map_sections",
                None,
                f"The saved map has geometry under '{legacy}', which the planner does not read.",
            )
    boundaries: list[dict] = []
    exclusions: list[list[cp.LatLng]] = []
    for zone in config.get("zones") or []:
        kind = zone.get("zone_type")
        if kind not in ("boundary", "exclusion"):
            continue
        ring = zc._ring_latlng(zone)
        if len(ring) < 3:
            raise PreviewError(
                "unreadable_map",
                None,
                f"The {kind} zone {zone.get('zone_id')!r} has no usable polygon.",
            )
        if kind == "boundary":
            boundaries.append({"zone_id": zone.get("zone_id"), "ring": ring})
        else:
            exclusions.append(ring)
    if not boundaries:
        raise PreviewError("no_boundary", None, "The saved map has no boundary zone to plan.")
    return boundaries, exclusions


def _parameters(body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """(parameters actually used, overlap was ignored because spacing_m was given)."""
    spec = {p["name"]: p for p in cp.PATTERN_REGISTRY["serpentine"]["parameters"]}
    overlap_in = _num(body, "overlap", spec["overlap"]["min"], spec["overlap"]["max"], None)
    spacing_in = _num(body, "spacing_m", spec["spacing_m"]["min"], spec["spacing_m"]["max"], None)
    angle = _num(body, "angle_deg", -180.0, 180.0, 0.0)
    swath = _num(body, "swath_m", *_SWATH, zc.BASE_SWATH_M)
    speed = _num(body, "ground_speed_ms", *_SPEED, 0.8)
    if spacing_in is not None:
        spacing, source, overlap = spacing_in, "explicit", None
    else:
        overlap = cp.DEFAULT_OVERLAP if overlap_in is None else overlap_in
        spacing = max(swath * (1.0 - overlap), 0.1)  # the same formula zone_coverage uses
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
    boundaries, exclusions = _read_map()
    zone_id = body.get("zone_id")
    if zone_id is not None:
        chosen = [z for z in boundaries if z["zone_id"] == zone_id]
        if not chosen:
            raise PreviewError(
                "zone_not_found", "zone_id", f"No boundary zone has the id {zone_id!r}."
            )
    else:
        chosen = boundaries

    notes: list[str] = []
    path: list[cp.LatLng] = []
    rows = 0
    length_m = 0.0
    area_m2 = 0.0
    used_ids: list[str] = []
    skipped: list[tuple[str, str]] = []  # (code, message)
    for zone in chosen:
        ring = zone["ring"]
        gross = cp.polygon_area_m2(ring)
        if gross < _MIN_AREA_M2:
            skipped.append(("zone_too_small", f"Zone {zone['zone_id']!r} is under 1 m2."))
            continue
        inside = []
        for hole in exclusions:
            any_in, all_in = cp.ring_touches(hole, ring)
            covers = cp.ring_touches(ring, hole)[0]  # the exclusion swallows a corner of the zone
            if any_in or covers:
                inside.append(hole)
                if not all_in:
                    notes.append(
                        f"An exclusion crosses the boundary of zone {zone['zone_id']!r}; it is "
                        "subtracted in full, so the area may be under-stated."
                    )
        zone_path, zone_rows, zone_len = cp.plan_coverage(
            ring,
            exclusion_polys=exclusions or None,
            spacing_m=params["spacing_m"],
            angle_deg=params["angle_deg"],
        )
        if len(zone_path) < 2:
            code = "no_path" if inside else "zone_too_small"
            skipped.append((code, f"The planner found no pass inside zone {zone['zone_id']!r}."))
            continue
        if zone_rows >= cp.MAX_ROWS:
            notes.append(
                f"Zone {zone['zone_id']!r} reached the planner's {cp.MAX_ROWS}-row limit, so the "
                "far side of the zone is not planned."
            )
        path.extend(zone_path)
        rows += zone_rows
        length_m += zone_len
        area_m2 += max(gross - sum(cp.polygon_area_m2(h) for h in inside), 0.0)
        used_ids.append(zone["zone_id"])
    if not path:
        code, message = skipped[0] if skipped else ("no_path", "The planner produced no path.")
        if any(c == "no_path" for c, _ in skipped):
            code, message = next((c, m) for c, m in skipped if c == "no_path")
        raise PreviewError(code, "zone_id" if zone_id else None, message)
    for _, message in skipped:
        notes.append(f"Skipped: {message}")

    travel = sum(haversine_m(*a, *b) for a, b in zip(path, path[1:], strict=False))
    total = len(path)
    truncated = total > MAX_PREVIEW_POINTS
    matches = (
        params["angle_deg"] == 0.0
        and abs(params["spacing_m"] - max(zc.BASE_SWATH_M * (1.0 - cp.DEFAULT_OVERLAP), 0.1)) < 1e-9
        and total <= zc.MAX_WAYPOINTS
    )
    if not matches and total > zc.MAX_WAYPOINTS:
        notes.append(
            f"A mission stops at {zc.MAX_WAYPOINTS} waypoints; this plan has {total}, so a "
            "mission would cover only the first part of it."
        )
    if overlap_ignored:
        notes.append("overlap was ignored because spacing_m was given.")
    notes.append(
        "Exclusions are subtracted as whole polygons: an exclusion counts in full when any "
        "corner lies inside the boundary."
    )
    notes.append(
        "length_m and estimated_time_s cover the passes only; the short moves between passes "
        "are in travel_length_m."
    )
    if truncated:
        notes.append(f"path holds the first {MAX_PREVIEW_POINTS} of {total} points.")
    return {
        "zone_ids": used_ids,
        "pattern": "serpentine",
        "parameters": params,
        "path": [[lat, lng] for lat, lng in path[:MAX_PREVIEW_POINTS]],
        "truncated": truncated,
        "path_points_total": total,
        "rows": rows,
        "length_m": round(length_m, 2),
        "travel_length_m": round(travel, 2),
        "area_m2": round(area_m2, 2),
        "estimated_time_s": round(length_m / params["ground_speed_ms"], 1),
        "ground_speed_ms": params["ground_speed_ms"],
        "matches_mission_path": matches,
        "notes": list(dict.fromkeys(notes)),
    }


@router.post("/coverage/preview")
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
        plan = _plan(body)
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
