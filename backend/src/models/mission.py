"""Pydantic models for missions: waypoints, mission records, creation requests, status, status
reasons and the obstacle stop's hold of a run.
"""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from ..core.site import site


class MissionReason(StrEnum):
    """Why a mission was refused, paused or failed."""

    ESTOP = "estop"
    OPERATOR = "operator"
    ENGINE_NOT_RUNNING = "engine_not_running"
    NOT_AUTHORIZED = "not_authorized"  # the tractor is not authorised (or was revoked)
    GEOFENCE = "geofence"  # boundary/exclusion check, or a geofence breach
    RESUME_REFUSED = "resume_refused"
    INVALID_STATE = "invalid_state"  # refusals only: wrong state for the action
    # Only one thing may drive: another mission's task or the AI loop is live.
    ANOTHER_MISSION_ACTIVE = "another_mission_active"
    LOW_BATTERY = "low_battery"  # the battery interlock is in force: no start, no going on
    INTERLOCK = "interlock"  # another safety interlock is active (too hot): likewise
    WEATHER = "weather"  # rain or wind past the planning advice: no start
    # R17: no operator attestation in force that the area is clear: no start or resume.
    ATTESTATION_REQUIRED = "attestation_required"
    HEADING_UNAVAILABLE = "heading_unavailable"  # no heading: refused, or lost mid-mission
    POSITION_UNAVAILABLE = "position_unavailable"  # no position fix: likewise
    # A distance sensor of the obstacle stop has no usable data: no start (on the way: a hold).
    OBSTACLE_SENSOR_UNAVAILABLE = "obstacle_sensor_unavailable"
    NOT_MOVING = "not_moving"  # told to move and does not: stuck, or the wheels spin
    ERROR = "error"


class MissionWaypoint(BaseModel):
    """A single waypoint in a mission."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    # A NaN is refused with the rest: the steering's min() and max() would make full speed of it.
    lat: float = Field(..., ge=-90, le=90, description="Latitude of the waypoint.")
    lon: float = Field(..., ge=-180, le=180, description="Longitude of the waypoint.")
    blade_on: bool = Field(
        default=False, description="Whether the blade is active for this waypoint."
    )
    speed: int = Field(
        default=50, ge=0, le=100, description="Mower speed at this waypoint (0-100%)."
    )


class Mission(BaseModel):
    """Represents a sequence of waypoints for the mower to follow."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = Field(..., description="Name of the mission.")
    waypoints: list[MissionWaypoint] = Field(
        default_factory=list, description="List of waypoints in the mission."
    )
    created_at: str = Field(description="ISO 8601 timestamp of when the mission was created.")


class MissionCreationRequest(BaseModel):
    name: str
    waypoints: list[MissionWaypoint] = Field(..., min_length=1)


class ObstacleHold(BaseModel):
    """A run that drives by itself, standing still because of the obstacle stop.

    Nothing is paused or latched: the mower drives on by itself when the cause is gone.
    """

    run: Literal["mission", "return_home", "ai", "thor_plan"]
    cause: Literal["obstacle", "sensor", "clearing"]
    detail: str = Field(description="The sentence for the operator.")
    distance_m: float | None = None  # cause "obstacle": the nearest one
    sensors: list[str] = Field(default_factory=list)  # cause "sensor": the sources without data
    since: datetime = Field(description="When this hold began (UTC).")
    #: For run "thor_plan": whose plan it is, as the dashboard names that machine.
    gpu_host_name: str = Field(default_factory=lambda: site().gpu_host_name)


class MissionStatus(BaseModel):
    mission_id: str
    status: str  # e.g., "running", "paused", "completed", "aborted"
    current_waypoint_index: int | None = None
    completion_percentage: float = 0.0
    # Set while paused / failed; ``reason_detail`` is the sentence for the operator.
    pause_reason: MissionReason | None = None
    failure_reason: MissionReason | None = None
    reason_detail: str | None = None
    # Set while the run is "running" and the obstacle stop keeps the mower standing.
    obstacle_hold: ObstacleHold | None = None
