"""Request models and value types of the teach-and-repeat feature.

The operator drives the mower by hand while the backend records RTK positions,
then saves the track as a boundary, an exclusion zone or a repeatable path.
Responses are plain dicts built by ``services/teach_service.py``; their field
names are the contract in ``plan/2026-11-22-alignment/08-teach-and-repeat.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class TeachKind(StrEnum):
    """What a recording is saved as."""

    BOUNDARY = "boundary"
    EXCLUSION = "exclusion"
    PATH = "path"


class TeachState(StrEnum):
    """State of the service (idle..stopped) or of one recording (recording..saved)."""

    IDLE = "idle"
    RECORDING = "recording"
    PAUSED = "paused"
    STOPPED = "stopped"
    SAVED = "saved"


REJECTION_REASONS = (
    "no_position",
    "stale",
    "no_fix",
    "rtk_float",
    "accuracy",
    "accuracy_unknown",
)


@dataclass(frozen=True)
class PositionSample:
    """One position reading handed to the teach service.

    Every field may be missing; missing is ``None``, never a number.
    """

    lat: float | None = None
    lon: float | None = None
    rtk_status: str | None = None  # the receiver's own word, e.g. "RTK_FIXED"
    accuracy_m: float | None = None  # horizontal 1-sigma
    fix_state: str | None = None  # fresh | stale | unavailable | simulated
    age_s: float | None = None  # seconds since the receiver produced the fix
    stale: bool = False
    simulated: bool = False
    t: float | None = None  # when the receiver produced the fix (epoch seconds), if known


def _clean_name(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        raise ValueError("name must not be blank")
    return value


class TeachStartRequest(BaseModel):
    """Body of ``POST /api/v2/teach/start``."""

    kind: TeachKind
    name: str = Field(min_length=1, max_length=80)
    allow_float: bool = False
    min_spacing_m: float = Field(default=0.25, ge=0.05, le=5.0)
    max_accuracy_m: float = Field(default=0.05, ge=0.01, le=1.0)

    _strip_name = field_validator("name")(_clean_name)


class TeachReviewRequest(BaseModel):
    """Body of ``POST /api/v2/teach/recordings/{id}/review``."""

    simplify_tolerance_m: float = Field(default=0.10, ge=0.0, le=2.0)
    close: bool = True


class TeachSaveRequest(TeachReviewRequest):
    """Body of ``POST /api/v2/teach/recordings/{id}/save``."""

    name: str | None = Field(default=None, max_length=80)

    _strip_name = field_validator("name")(_clean_name)


__all__ = [
    "REJECTION_REASONS",
    "PositionSample",
    "TeachKind",
    "TeachReviewRequest",
    "TeachSaveRequest",
    "TeachStartRequest",
    "TeachState",
]
