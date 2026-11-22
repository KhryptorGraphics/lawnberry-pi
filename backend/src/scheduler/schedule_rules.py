"""When a mowing schedule fires. Pure functions: no I/O, no clock (it is passed in).

A schedule fires on each of its days at its ``HH:MM`` wall time in its own IANA
timezone. The day is the LOCAL weekday in that timezone, not the UTC one: 23:30
on a Monday in America/Los_Angeles is 07:30 UTC on Tuesday, and still a Monday
occurrence. Every comparison is made between aware UTC datetimes.

DST rule (both cases are PEP 495 ``fold=0`` with :mod:`zoneinfo`):

* Spring forward - the wall time does not exist that day. It fires at the wall
  time shifted forward by the gap: in America/New_York on the spring-forward
  Sunday, 02:30 fires at 03:30 EDT (07:30 UTC) and 02:00 at 03:00 EDT.
* Fall back - the wall time happens twice. It fires once, at the first
  occurrence: 01:30 in America/New_York fires at 01:30 EDT (05:30 UTC), not
  again at 01:30 EST.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from typing import Protocol
from zoneinfo import ZoneInfo

from ..models.schedule import DAYS


class Timed(Protocol):
    enabled: bool
    days: list[str]
    time: str
    timezone: str


def _utc(value: datetime, name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime")
    return value.astimezone(UTC)


def fire_time(schedule: Timed, day: date) -> datetime | None:
    """The UTC instant ``schedule`` fires on local date ``day``; None if not one of its days."""
    if DAYS[day.weekday()] not in schedule.days:
        return None
    hour, minute = (int(part) for part in schedule.time.split(":"))
    local = datetime.combine(day, time(hour, minute), tzinfo=ZoneInfo(schedule.timezone))
    return local.astimezone(UTC)  # fold=0: the DST rule in the module docstring


def occurrences_between(
    schedule: Timed, start_utc_exclusive: datetime, end_utc_inclusive: datetime
) -> list[datetime]:
    """Every instant in (start, end] the schedule fires, oldest first. None when disabled."""
    start = _utc(start_utc_exclusive, "start_utc_exclusive")
    end = _utc(end_utc_inclusive, "end_utc_inclusive")
    if not schedule.enabled or end <= start:
        return []
    zone = ZoneInfo(schedule.timezone)
    # One local day either side, so a fire shifted by DST is never missed.
    day = start.astimezone(zone).date() - timedelta(days=1)
    last = end.astimezone(zone).date() + timedelta(days=1)
    found = []
    while day <= last:
        fire = fire_time(schedule, day)
        if fire is not None and start < fire <= end:
            found.append(fire)
        day += timedelta(days=1)
    return found


def next_occurrence(schedule: Timed, after_utc: datetime) -> datetime | None:
    """The first instant strictly after ``after_utc`` the schedule fires; None when disabled."""
    after = _utc(after_utc, "after_utc")
    found = occurrences_between(schedule, after, after + timedelta(days=8))
    return found[0] if found else None
