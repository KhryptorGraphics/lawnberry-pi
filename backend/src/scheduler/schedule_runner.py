"""Raises due reminders for mowing schedules. It never starts the mower.

Every tick (20 s) the runner turns each schedule occurrence since the last tick
into a reminder (a ``DueItem``), expires reminders whose window has passed and
records the time it evaluated. The operator starts the job from the dashboard;
``POST /api/v2/schedules/due/{id}/started`` only records that afterwards.

Rules:

* Never fire late. On the first evaluation after the process starts, every
  occurrence since the persisted last-evaluated time is recorded as ``missed``
  and no reminder is raised. Later, an occurrence whose window has already
  passed (the clock stepped forward, the loop stalled) is ``missed`` too.
* At most one open (``due``/``acknowledged``) reminder per schedule; a further
  occurrence while one is open is recorded as ``skipped``.
* A skip_if weather rule can only be saved when the weather service reports
  the measurement (``SKIP_MEASUREMENTS``); the tick applies it to each new
  reminder, and a reading that is missing at that moment skips nothing.

Persistence is JSON in the data directory, written atomically (temp file +
``os.replace``). An unreadable file is an error, never read as empty, so a
later save cannot wipe the operator's schedules.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import tempfile
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from ..models.schedule import (
    DUE_WINDOW_DEFAULT,
    DUE_WINDOW_MAX,
    DUE_WINDOW_MIN,
    OPEN_STATUSES,
    DueItem,
    Schedule,
    ScheduleFields,
)
from .schedule_rules import occurrences_between

logger = logging.getLogger(__name__)

SCHEDULES_FILE = "schedules_v2.json"
DUE_FILE = "schedule_due_v2.json"
STATE_FILE = "schedule_state_v2.json"
DUE_HISTORY_MAX = 200
TICK_S = 20.0
TOPIC = "schedules.due"

MISSED_NOTE = "The backend was not running at the scheduled time."
LATE_NOTE = "The reminder window had passed before the reminder could be raised."
STILL_OPEN_NOTE = "The previous reminder for this schedule was still open."
EXPIRED_NOTE = "The reminder window passed without the job being started."
WEATHER_UNKNOWN_NOTE = "The weather could not be checked, so the skip rule was not applied."

# skip_if option -> (weather snapshot key, words for the operator). Defined once:
# the capability check and the tick both read it.
SKIP_MEASUREMENTS = {"raining": ("raining", "rain"), "wind_above_ms": ("wind_speed_ms", "wind")}

Publisher = Callable[[str, dict[str, Any]], Awaitable[None]]


class StoreError(RuntimeError):
    """A data file could not be read or saved. ``str()`` is a sentence for the operator."""


# ------------------------------------------------------------------ storage


def data_dir() -> Path:
    return Path(os.getenv("LAWNBERRY_DATA_DIR", "./data"))


def load_json(name: str, default: dict | list) -> Any:
    """The file's JSON, ``default`` when it does not exist; StoreError when unreadable."""
    try:
        text = (data_dir() / name).read_text()
    except FileNotFoundError:
        return default
    except OSError as exc:
        raise StoreError(f"{name} could not be read ({exc.strerror or exc}).") from exc
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise StoreError(f"{name} is not valid JSON; repair or remove it, then retry.") from exc
    if not isinstance(data, type(default)):
        raise StoreError(f"{name} does not hold a JSON {type(default).__name__}.")
    return data


def save_json(name: str, data: Any) -> None:
    """Replace the file atomically; StoreError (never swallowed) when it cannot be saved.

    No fsync: this runs on the event loop that also feeds the tractor watchdog
    (1 s timeout), and an SD-card fsync can stall for longer than that.
    ponytail: a power cut can lose the last write; move saves to a thread if that matters.
    """
    try:
        directory = data_dir()
        directory.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=directory)
        try:
            os.fchmod(fd, 0o644)  # mkstemp makes 0600; keep the file readable like the others
            with os.fdopen(fd, "w") as handle:
                json.dump(data, handle, indent=2, default=str)
            os.replace(tmp, directory / name)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
    except OSError as exc:
        raise StoreError(f"{name} could not be saved ({exc.strerror or exc}).") from exc


def load_schedules() -> dict[str, dict[str, Any]]:
    return load_json(SCHEDULES_FILE, {})


def save_schedules(schedules: dict[str, dict[str, Any]]) -> None:
    save_json(SCHEDULES_FILE, schedules)


def load_due() -> list[dict[str, Any]]:
    return load_json(DUE_FILE, [])


def save_due(items: list[dict[str, Any]]) -> None:
    save_json(DUE_FILE, trim_due(items))


def load_state() -> dict[str, Any]:
    return load_json(STATE_FILE, {})


def save_state(state: dict[str, Any]) -> None:
    save_json(STATE_FILE, state)


def due_window_minutes(state: dict[str, Any]) -> int:
    value = state.get("due_window_minutes")
    if isinstance(value, int) and DUE_WINDOW_MIN <= value <= DUE_WINDOW_MAX:
        return value
    return DUE_WINDOW_DEFAULT


def iso(value: datetime) -> str:
    return value.isoformat()


def parse_utc(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo else None


def valid_schedules(raw: dict[str, dict[str, Any]]) -> list[Schedule]:
    schedules = []
    for schedule_id, data in raw.items():
        try:
            schedules.append(Schedule.model_validate(data))
        except ValidationError:
            logger.warning("Ignoring stored schedule %s: it no longer validates", schedule_id)
    return schedules


def expire_open(items: list[dict[str, Any]], now: datetime) -> list[dict[str, Any]]:
    """Mark open reminders whose window has passed as expired; return those changed."""
    changed = []
    for item in items:
        expires = parse_utc(item.get("expires_at_utc"))
        if item.get("status") in OPEN_STATUSES and expires is not None and expires <= now:
            item.update(status="expired", status_at_utc=iso(now), note=EXPIRED_NOTE)
            changed.append(item)
    return changed


def trim_due(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the newest ``DUE_HISTORY_MAX`` items; open reminders are never dropped."""
    excess = len(items) - DUE_HISTORY_MAX
    if excess <= 0:
        return items
    kept = []
    for item in items:  # oldest first
        if excess > 0 and item.get("status") not in OPEN_STATUSES:
            excess -= 1
            continue
        kept.append(item)
    return kept


# ------------------------------------------------------------------ weather


async def weather_snapshot() -> dict[str, Any]:
    """The weather service's current snapshot, {} when it cannot answer."""
    try:
        from ..services.weather_service import weather_service

        snapshot = await weather_service.get_current_async()
    except Exception:
        logger.debug("Weather snapshot unavailable", exc_info=True)
        return {}
    return snapshot if isinstance(snapshot, dict) else {}


def skip_capabilities(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each skip_if option: available when the snapshot carries its measurement."""
    reported = sorted(k for k in snapshot if k not in {"timestamp", "source"})
    said = ", ".join(reported) if reported else "nothing"
    return {
        option: (
            {"available": True, "reason": None}
            if key in snapshot
            else {
                "available": False,
                "reason": f"The weather service does not report {words}; it reports {said}.",
            }
        )
        for option, (key, words) in SKIP_MEASUREMENTS.items()
    }


def uses_skip_rules(schedule: ScheduleFields) -> bool:
    return schedule.skip_if.raining or schedule.skip_if.wind_above_ms is not None


def weather_skip(schedule: Schedule, snapshot: dict[str, Any]) -> tuple[bool, str | None]:
    """(skip?, note) for a new reminder under the schedule's skip_if rules."""
    rules = schedule.skip_if
    rain = snapshot.get(SKIP_MEASUREMENTS["raining"][0])
    wind = snapshot.get(SKIP_MEASUREMENTS["wind_above_ms"][0])
    if rules.raining and rain is True:
        return True, "Skipped: it was raining."
    limit = rules.wind_above_ms
    if limit is not None and isinstance(wind, int | float) and wind > limit:
        return True, f"Skipped: the wind was {wind:.1f} m/s, above {limit:g} m/s."
    unknown = (rules.raining and not isinstance(rain, bool)) or (
        limit is not None and not isinstance(wind, int | float)
    )
    return False, WEATHER_UNKNOWN_NOTE if unknown else None


# ------------------------------------------------------------------ runner


async def _hub_publish(topic: str, data: dict[str, Any]) -> None:
    from ..services.websocket_hub import websocket_hub

    await websocket_hub.broadcast_to_topic(topic, data)


class ScheduleRunner:
    """Background task that raises due reminders; see the module docstring."""

    def __init__(self, interval_s: float = TICK_S, publish: Publisher | None = None) -> None:
        self.interval_s = interval_s
        self._publish = publish or _hub_publish
        self._task: asyncio.Task | None = None
        self._first = True  # the first evaluation after process start marks missed

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> None:
        if not self.running:
            self._task = asyncio.create_task(self._run(), name="schedule-runner")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _run(self) -> None:
        while True:
            try:
                await self.tick(datetime.now(UTC))
            except Exception:
                logger.exception("Schedule tick failed")
            await asyncio.sleep(self.interval_s)

    async def tick(self, now_utc: datetime) -> list[DueItem]:
        """One evaluation, then best-effort notifications. Awaits only outside the
        load-modify-save in ``evaluate``, which is what serialises it with the routes."""
        needs_weather = any(uses_skip_rules(s) for s in valid_schedules(load_schedules()))
        snapshot = await weather_snapshot() if needs_weather else {}
        changed = self.evaluate(now_utc, snapshot)
        for item in changed:
            if item.status in {"due", "expired", "missed"}:
                try:
                    await self._publish(TOPIC, {"event": item.status, "item": item.model_dump()})
                except Exception:
                    logger.warning("Publishing %s on %s failed", item.status, TOPIC, exc_info=True)
        return changed

    def evaluate(self, now_utc: datetime, weather: dict[str, Any] | None = None) -> list[DueItem]:
        """Raise, skip, miss and expire reminders up to ``now_utc``; return what changed."""
        if now_utc.tzinfo is None:
            raise ValueError("now_utc must be a timezone-aware datetime")
        now = now_utc.astimezone(UTC)
        state = load_state()
        items = load_due()
        window = timedelta(minutes=due_window_minutes(state))
        changed = expire_open(items, now)

        last = parse_utc(state.get("last_evaluated_utc"))
        if last is not None and last < now:
            seen = {(i.get("schedule_id"), i.get("due_at_utc")) for i in items}
            fires = []
            for schedule in valid_schedules(load_schedules()):
                since = max(last, parse_utc(schedule.updated_at) or last)  # none before an edit
                fires += [(fire, schedule) for fire in occurrences_between(schedule, since, now)]
            for fire, schedule in sorted(fires, key=lambda pair: (pair[0], pair[1].id)):
                if (schedule.id, iso(fire)) in seen:
                    continue  # already recorded (e.g. a state write failed last tick)
                status, note = self._classify(schedule, fire, now, window, items, weather or {})
                item = self._item(schedule, fire, window, status, note, now)
                items.append(item)
                changed.append(item)
                seen.add((schedule.id, iso(fire)))

        if changed:  # due before state: a failed state write is caught by ``seen``
            save_due(items)
        state["last_evaluated_utc"] = iso(max(now, last) if last else now)
        save_state(state)
        self._first = False
        return [DueItem.model_validate(item) for item in changed]

    def _classify(
        self,
        schedule: Schedule,
        fire: datetime,
        now: datetime,
        window: timedelta,
        items: list[dict[str, Any]],
        weather: dict[str, Any],
    ) -> tuple[str, str | None]:
        if self._first:
            return "missed", MISSED_NOTE
        if fire + window <= now:
            return "missed", LATE_NOTE
        if any(
            i.get("schedule_id") == schedule.id and i.get("status") in OPEN_STATUSES for i in items
        ):
            return "skipped", STILL_OPEN_NOTE
        if uses_skip_rules(schedule):
            skip, note = weather_skip(schedule, weather)
            return ("skipped" if skip else "due"), note
        return "due", None

    @staticmethod
    def _item(
        schedule: Schedule,
        fire: datetime,
        window: timedelta,
        status: str,
        note: str | None,
        now: datetime,
    ) -> dict[str, Any]:
        return DueItem(
            id=str(uuid.uuid4()),
            schedule_id=schedule.id,
            schedule_name=schedule.name,
            job=schedule.job,
            due_at_utc=iso(fire),
            due_at_local=iso(fire.astimezone(ZoneInfo(schedule.timezone))),
            timezone=schedule.timezone,
            expires_at_utc=iso(fire + window),
            status=status,
            status_at_utc=iso(now),
            note=note,
        ).model_dump()


_runner: ScheduleRunner | None = None


def get_schedule_runner() -> ScheduleRunner:
    global _runner
    if _runner is None:
        _runner = ScheduleRunner()
    return _runner
