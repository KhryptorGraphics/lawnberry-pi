"""Schedule time maths: local weekdays, DST gaps and overlaps, disabled schedules."""

from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from backend.src.scheduler.schedule_rules import (
    fire_time,
    next_occurrence,
    occurrences_between,
)


def sched(days, at, tz, enabled=True):
    return SimpleNamespace(days=days, time=at, timezone=tz, enabled=enabled)


def transition_day(tz: str, year: int, month: int) -> date:
    """The day in ``month`` whose UTC offset at noon differs from the day before (from zoneinfo)."""
    zone = ZoneInfo(tz)
    day = date(year, month, 1)
    while day.month == month:
        noon = datetime(day.year, day.month, day.day, 12, tzinfo=zone).utcoffset()
        prev = day - timedelta(days=1)
        before = datetime(prev.year, prev.month, prev.day, 12, tzinfo=zone).utcoffset()
        if noon != before:
            return day
        day += timedelta(days=1)
    raise AssertionError(f"no DST transition in {tz} {year}-{month:02d}")


def utc(*args):
    return datetime(*args, tzinfo=UTC)


DAY_NAMES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


@pytest.mark.parametrize(
    ("tz", "month", "at", "expected_local"),
    [
        ("America/New_York", 3, "02:30", "03:30"),  # 02:00-03:00 does not exist
        ("America/New_York", 3, "02:00", "03:00"),
        ("Europe/London", 3, "01:30", "02:30"),  # 01:00-02:00 does not exist
        ("Europe/London", 3, "01:00", "02:00"),
    ],
)
def test_spring_forward_fires_shifted_forward_by_the_gap(tz, month, at, expected_local):
    day = transition_day(tz, 2026, month)
    s = sched([DAY_NAMES[day.weekday()]], at, tz)
    fire = fire_time(s, day)
    local = fire.astimezone(ZoneInfo(tz))
    assert local.date() == day
    assert local.strftime("%H:%M") == expected_local
    # one fire that day, found by both entry points
    start = datetime(day.year, day.month, day.day, tzinfo=ZoneInfo(tz)).astimezone(UTC)
    assert occurrences_between(s, start, start + timedelta(days=1)) == [fire]
    assert next_occurrence(s, start) == fire


def test_spring_forward_new_york_utc_instant():
    day = transition_day("America/New_York", 2026, 3)
    assert day == date(2026, 3, 8)
    s = sched(["sun"], "02:30", "America/New_York")
    assert fire_time(s, day) == utc(2026, 3, 8, 7, 30)


@pytest.mark.parametrize(
    ("tz", "month", "at", "first_utc_hour"),
    [
        ("America/New_York", 11, "01:30", 5),  # 01:30 EDT = 05:30Z (EST would be 06:30Z)
        ("Europe/London", 10, "01:30", 0),  # 01:30 BST = 00:30Z (GMT would be 01:30Z)
    ],
)
def test_fall_back_fires_once_at_the_first_occurrence(tz, month, at, first_utc_hour):
    day = transition_day(tz, 2026, month)
    s = sched([DAY_NAMES[day.weekday()]], at, tz)
    start = datetime(day.year, day.month, day.day, tzinfo=ZoneInfo(tz)).astimezone(UTC)
    fires = occurrences_between(s, start, start + timedelta(hours=25))
    assert len(fires) == 1
    assert fires[0] == utc(day.year, day.month, day.day, first_utc_hour, 30)
    assert fires[0].astimezone(ZoneInfo(tz)).fold == 0
    # just after the first occurrence: the second 01:30 does not fire; next is a week later
    nxt = next_occurrence(s, fires[0])
    assert nxt - fires[0] >= timedelta(days=6, hours=23)


def test_weekday_is_local_los_angeles_monday_night_is_tuesday_utc():
    s = sched(["mon"], "23:30", "America/Los_Angeles")
    # Monday 2026-06-01 23:30 PDT = Tuesday 2026-06-02 06:30Z
    after = utc(2026, 6, 1, 12, 0)  # Monday noon UTC
    fire = next_occurrence(s, after)
    assert fire == utc(2026, 6, 2, 6, 30)
    assert fire.weekday() == 1  # Tuesday in UTC
    assert fire.astimezone(ZoneInfo("America/Los_Angeles")).weekday() == 0  # Monday locally
    # a "tue" schedule at the same time is NOT due then
    tue = sched(["tue"], "23:30", "America/Los_Angeles")
    assert next_occurrence(tue, after) == utc(2026, 6, 3, 6, 30)


def test_weekday_is_local_east_of_utc_tokyo_monday_morning_is_sunday_utc():
    s = sched(["mon"], "06:00", "Asia/Tokyo")
    # Monday 2026-06-01 06:00 JST = Sunday 2026-05-31 21:00Z
    fire = next_occurrence(s, utc(2026, 5, 31, 0, 0))
    assert fire == utc(2026, 5, 31, 21, 0)
    assert fire.weekday() == 6  # Sunday in UTC
    assert fire.astimezone(ZoneInfo("Asia/Tokyo")).weekday() == 0


def test_disabled_schedule_has_no_next_run_and_no_occurrences():
    s = sched(["mon", "tue", "wed", "thu", "fri", "sat", "sun"], "08:00", "UTC", enabled=False)
    assert next_occurrence(s, utc(2026, 6, 1)) is None
    assert occurrences_between(s, utc(2026, 6, 1), utc(2026, 7, 1)) == []


def test_occurrences_are_start_exclusive_end_inclusive_and_ordered():
    s = sched(["mon", "wed"], "08:00", "UTC")
    fires = occurrences_between(s, utc(2026, 6, 1, 8, 0), utc(2026, 6, 8, 8, 0))
    assert fires == [utc(2026, 6, 3, 8, 0), utc(2026, 6, 8, 8, 0)]
    assert next_occurrence(s, utc(2026, 6, 1, 8, 0)) == utc(2026, 6, 3, 8, 0)


def test_naive_datetimes_are_refused():
    s = sched(["mon"], "08:00", "UTC")
    with pytest.raises(ValueError):
        next_occurrence(s, datetime(2026, 6, 1))
