"""Navigation API: waypoint, mode and status endpoints under /api/v2/nav, plus simulation-only GPS
and geofence injection under /api/v2/debug.
"""

from __future__ import annotations
# ruff: noqa: I001

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ..core.robot_state_manager import get_robot_state_manager
from ..core.simulation import is_simulation_mode
from ..models.geofence import Geofence, LatLng
from ..models.robot_state import NavigationMode
from ..nav.geoutils import haversine_m, point_in_polygon
from ..safety.estop_handler import estop_active, stop_failure_detail, trigger_emergency_stop
from .deps import require_operator_auth


router = APIRouter()


# In-memory debug state (simulation/testing only)
_debug_position: dict[str, float | None] | None = None  # {latitude, longitude, accuracy_m}
_active_geofence: Geofence | None = None
_waypoints: list[dict[str, Any]] = []
_waypoint_reached: bool | None = None
_current_waypoint_id: str | None = None


def _require_simulation() -> None:
    """The debug routes fake the position and the geofence: SIM_MODE only."""
    if not is_simulation_mode():
        raise HTTPException(status_code=404, detail="Not found")


class GPSInject(BaseModel):
    latitude: float
    longitude: float
    accuracy_m: float | None = None


@router.post("/api/v2/debug/gps/inject", dependencies=[Depends(require_operator_auth)])
async def debug_gps_inject(pos: GPSInject):
    global _debug_position
    _require_simulation()
    # An injection without an accuracy has an unknown one (None), never a made-up figure.
    _debug_position = {
        "latitude": pos.latitude,
        "longitude": pos.longitude,
        "accuracy_m": pos.accuracy_m,
    }
    # Update RobotState immediately
    mgr = get_robot_state_manager()
    st = mgr.get_state()
    st.position.latitude = pos.latitude
    st.position.longitude = pos.longitude
    st.position.accuracy_m = pos.accuracy_m
    st.touch()
    await _update_geofence_and_waypoint()
    return {"ok": True}


class GeofenceIn(BaseModel):
    geofence_id: str = "default"
    boundary: list[LatLng]
    buffer_distance_m: float = 0.0


@router.post("/api/v2/debug/geofence", dependencies=[Depends(require_operator_auth)])
async def debug_geofence_set(f: GeofenceIn):
    global _active_geofence
    _require_simulation()
    _active_geofence = Geofence(
        geofence_id=f.geofence_id,
        boundary=f.boundary,
        buffer_distance_m=f.buffer_distance_m,
    )
    await _update_geofence_and_waypoint()
    return {"ok": True}


class WaypointIn(BaseModel):
    waypoint_id: str
    latitude: float
    longitude: float
    arrival_threshold_m: float = Field(1.0, ge=0.1, le=10.0)


class WaypointList(BaseModel):
    waypoints: list[WaypointIn]


@router.post("/api/v2/nav/waypoints", dependencies=[Depends(require_operator_auth)])
async def set_waypoints(wps: WaypointList):
    global _waypoints, _waypoint_reached, _current_waypoint_id
    _waypoints = [w.model_dump() for w in wps.waypoints]
    _waypoint_reached = False
    _current_waypoint_id = _waypoints[0]["waypoint_id"] if _waypoints else None
    await _update_geofence_and_waypoint()
    return {"ok": True, "count": len(_waypoints)}


class ModeIn(BaseModel):
    mode: NavigationMode


@router.post("/api/v2/nav/mode")
async def set_mode(m: ModeIn, request: Request):
    # The stop never needs a login; any other mode is a write like the rest.
    if m.mode != NavigationMode.EMERGENCY_STOP:
        await require_operator_auth(request)
    mgr = get_robot_state_manager()
    st = mgr.get_state()
    # The EMERGENCY_STOP label is derived from the shared latch, never set alone.
    if m.mode == NavigationMode.EMERGENCY_STOP:
        # Same contract as the other stop routes: never rate limited (see
        # middleware/rate_limiting.py) and never a 2xx for a partial stop.
        detail = stop_failure_detail(await trigger_emergency_stop("nav_mode"))
        st.touch()
        if detail:
            raise HTTPException(status_code=500, detail=detail)
        return {"ok": True, "mode": str(st.navigation_mode), "status": "emergency_stop"}
    elif estop_active():
        raise HTTPException(
            status_code=409, detail="Emergency stop active - clear it before changing mode"
        )
    else:
        st.navigation_mode = m.mode
    st.touch()
    return {"ok": True, "mode": str(st.navigation_mode)}


@router.get("/api/v2/nav/status")
async def get_nav_status():
    mgr = get_robot_state_manager()
    st = mgr.get_state()
    # Compute latest inside_geofence if applicable
    if _active_geofence and st.position.latitude is not None and st.position.longitude is not None:
        pts = [(p.latitude, p.longitude) for p in _active_geofence.boundary]
        st.inside_geofence = point_in_polygon(st.position.latitude, st.position.longitude, pts)
    # Response conforms to FR-034 expectations
    return {
        "mode": str(st.navigation_mode),
        "position": {
            "latitude": st.position.latitude,
            "longitude": st.position.longitude,
            "accuracy_m": st.position.accuracy_m,
        },
        "geofence": {
            "active": _active_geofence is not None,
            "inside": st.inside_geofence,
        },
        "waypoint": {
            "current_id": st.current_waypoint_id,
            "distance_m": st.distance_to_waypoint_m,
            "reached": _waypoint_reached,
            "queue_len": len(_waypoints),
        },
    }


async def _update_geofence_and_waypoint() -> None:
    """Recompute inside_geofence and waypoint arrival flag from current state."""
    global _waypoint_reached
    mgr = get_robot_state_manager()
    st = mgr.get_state()

    # Geofence breach is a safety event: leaving the boundary forces EMERGENCY_STOP.
    if _active_geofence and st.position.latitude is not None and st.position.longitude is not None:
        pts = [(p.latitude, p.longitude) for p in _active_geofence.boundary]
        inside = point_in_polygon(st.position.latitude, st.position.longitude, pts)
        st.inside_geofence = inside
        if not inside and not estop_active():
            await trigger_emergency_stop("geofence_breach")

    # Waypoint arrival
    if _waypoints and st.position.latitude is not None and st.position.longitude is not None:
        wp = _waypoints[0]
        dist = haversine_m(
            st.position.latitude,
            st.position.longitude,
            wp["latitude"],
            wp["longitude"],
        )
        thr = float(wp.get("arrival_threshold_m") or 1.0)
        if dist <= thr:
            _waypoint_reached = True
        else:
            _waypoint_reached = False
        st.current_waypoint_id = wp.get("waypoint_id")
        st.distance_to_waypoint_m = dist
    else:
        st.current_waypoint_id = None
        st.distance_to_waypoint_m = None
