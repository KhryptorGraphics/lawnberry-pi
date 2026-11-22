"""Mowing schedules (v2): reminders that never start the mower.

A schedule names days, a 24 h local time, an IANA timezone and the job to
prepare (a planning job, or a set of zones). At the scheduled instant the
schedule runner raises a due reminder; the operator starts the job from the
dashboard through the normal confirmed flow.
"""

from __future__ import annotations

import re
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")  # index == date.weekday()
DueStatus = Literal["due", "acknowledged", "started", "skipped", "expired", "missed"]
OPEN_STATUSES = frozenset({"due", "acknowledged"})

DUE_WINDOW_DEFAULT = 60
DUE_WINDOW_MIN = 5
DUE_WINDOW_MAX = 720

_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def zone_or_none(name: str) -> ZoneInfo | None:
    """The zone for an IANA name, or None when the name is not one."""
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):  # OSError: e.g. "America" is a dir
        return None


class JobRef(BaseModel):
    """What a schedule prepares: a planning job, or zones (with an optional pattern)."""

    model_config = ConfigDict(extra="ignore")

    planning_job_id: str | None = None
    zones: list[str] = Field(default_factory=list)
    pattern: str | None = None

    @field_validator("planning_job_id", "pattern")
    @classmethod
    def _blank_is_none(cls, value: str | None) -> str | None:
        return (value or "").strip() or None

    @field_validator("zones")
    @classmethod
    def _strip_zones(cls, value: list[str]) -> list[str]:
        return [z.strip() for z in value if z.strip()]

    @model_validator(mode="after")
    def _needs_a_target(self) -> JobRef:
        if not self.planning_job_id and not self.zones:
            raise ValueError("Choose a planning job or at least one zone.")
        return self


class SkipIf(BaseModel):
    """Weather rules; each is accepted only when the weather service reports it."""

    model_config = ConfigDict(extra="ignore")

    raining: bool = False
    wind_above_ms: float | None = Field(default=None, gt=0, le=60)


class ScheduleFields(BaseModel):
    """The editable fields of a schedule (the body of POST and PUT)."""

    model_config = ConfigDict(extra="ignore")

    name: str
    enabled: bool = True
    days: list[str]
    time: str
    timezone: str | None = None  # None: the router fills in the default timezone
    job: JobRef
    skip_if: SkipIf = Field(default_factory=SkipIf)

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        value = value.strip()
        if not 1 <= len(value) <= 80:
            raise ValueError("Give the schedule a name of 1 to 80 characters.")
        return value

    @field_validator("days")
    @classmethod
    def _days(cls, value: list[str]) -> list[str]:
        days = [d.strip().lower() for d in value]
        if not days:
            raise ValueError("Pick at least one day.")
        unknown = [d for d in days if d not in DAYS]
        if unknown:
            raise ValueError(
                f"{unknown[0]!r} is not a day; use mon, tue, wed, thu, fri, sat or sun."
            )
        if len(set(days)) != len(days):
            raise ValueError("Each day may appear only once.")
        return sorted(days, key=DAYS.index)

    @field_validator("time")
    @classmethod
    def _time(cls, value: str) -> str:
        value = value.strip()
        if not _HHMM.match(value):
            raise ValueError("Use 24-hour HH:MM, for example 07:30.")
        return value

    @field_validator("timezone")
    @classmethod
    def _timezone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if zone_or_none(value) is None:
            raise ValueError(f"{value!r} is not an IANA timezone name, such as Europe/London.")
        return value


class Schedule(ScheduleFields):
    id: str
    timezone: str
    created_at: str
    updated_at: str


class DueStart(BaseModel):
    """What the operator started for a reminder (recorded, never performed here)."""

    planning_job_id: str
    mission_id: str | None = None


class DueItem(BaseModel):
    id: str
    schedule_id: str
    schedule_name: str
    job: JobRef
    due_at_utc: str
    due_at_local: str
    timezone: str
    expires_at_utc: str
    status: DueStatus
    status_at_utc: str
    note: str | None = None
    started: DueStart | None = None


class EnabledBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool


class StartedBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    planning_job_id: str = Field(min_length=1)
    mission_id: str | None = None


class ScheduleSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    due_window_minutes: int = Field(ge=DUE_WINDOW_MIN, le=DUE_WINDOW_MAX)
