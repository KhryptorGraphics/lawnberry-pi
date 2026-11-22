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
    waypoints: list[MissionWaypoint]


class MissionStatus(BaseModel):
    mission_id: str
    status: str  # e.g., "running", "paused", "completed", "aborted"
    current_waypoint_index: int | None = None
    completion_percentage: float = 0.0
    # Set while paused / failed; ``reason_detail`` is the sentence for the operator.
    pause_reason: MissionReason | None = None
    failure_reason: MissionReason | None = None
    reason_detail: str | None = None
