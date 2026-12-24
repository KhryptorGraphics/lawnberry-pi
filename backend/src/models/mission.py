"""Pydantic models for missions: waypoints, mission records, creation requests, status and status
reasons.
"""

import uuid
from enum import StrEnum

from pydantic import BaseModel, Field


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
    NOT_MOVING = "not_moving"  # told to move and does not: stuck, or the wheels spin
    ERROR = "error"


class MissionWaypoint(BaseModel):
    """A single waypoint in a mission."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    lat: float = Field(..., description="Latitude of the waypoint.")
    lon: float = Field(..., description="Longitude of the waypoint.")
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


class MissionStatus(BaseModel):
    mission_id: str
    status: str  # e.g., "running", "paused", "completed", "aborted"
    current_waypoint_index: int | None = None
    completion_percentage: float = 0.0
    # Set while paused / failed; ``reason_detail`` is the sentence for the operator.
    pause_reason: MissionReason | None = None
    failure_reason: MissionReason | None = None
    reason_detail: str | None = None
