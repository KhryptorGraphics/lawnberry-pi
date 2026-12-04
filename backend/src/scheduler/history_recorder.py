"""Job history: one record per mission run, kept in ``job_history_v2.json``.

``MissionService`` keeps missions in memory only and nothing stores a finished run, so
this recorder keeps them. It listens to the mission lifecycle events
(``mission_service.add_mission_listener``: started, paused, resumed, completed, aborted,
failed), so a run that starts and ends between two looks is still recorded, with the time
it really ended. It never commands anything and never raises into the mission path: the
listener only updates in-memory lists and reads no file; the planning job is looked up and
the file written afterwards, off the event loop, by the recorder's own task.

A mission is tracked from its first ``started``/``resumed``/``paused`` event (a pause and
resume is still one run) and recorded once, at ``completed``/``aborted``/``failed``.

``poll()`` stays as a safety net, every ``interval_s`` (read only, in memory): it tracks a
mission that was already running when the recorder started, records one that vanished
while tracked as ``unknown``, and retries a save that failed. A start the mission service
refuses removes the mission at once and never emits ``started``: it did not run.

``waypoints_reached`` is the highest index seen: the status's ``current_waypoint_index``
(an event carries it), or the navigation state's while that mission is the one driving.

Distance is stored as null: navigation exposes only a process-lifetime GPS odometer, not
a per-run figure.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from ..services.mission_service import (
    MissionEvent,
    add_mission_listener,
    remove_mission_listener,
)
from .schedule_runner import StoreError, iso, load_json, parse_utc, save_json

logger = logging.getLogger(__name__)

HISTORY_FILE = "job_history_v2.json"
HISTORY_MAX = 500
POLL_S = 2.0
ACTIVE = frozenset({"running", "paused"})
FINISHED = frozenset({"completed", "aborted", "failed"})
VANISHED_DETAIL = "The mission was removed before it finished."


def _current_mission_service() -> Any:
    from ..services.mission_service import current_mission_service

    return current_mission_service()


def _planning_job_for(mission_id: str) -> dict[str, Any] | None:
    try:
        from ..api.routers.planning import load_jobs

        jobs = load_jobs()
    except Exception:
        return None
    return next((j for j in jobs.values() if j.get("mission_id") == mission_id), None)


def _value(reason: Any) -> str | None:
    return None if reason is None else str(getattr(reason, "value", reason))


def load_history() -> list[dict[str, Any]]:
    return load_json(HISTORY_FILE, [])


class HistoryRecorder:
    def __init__(
        self, interval_s: float = POLL_S, service_getter: Callable[[], Any] | None = None
    ) -> None:
        self.interval_s = interval_s
        self._getter = service_getter or _current_mission_service
        self._active: dict[str, dict[str, Any]] = {}
        self._pending: list[dict[str, Any]] = []  # finished, not yet saved
        self._task: asyncio.Task | None = None
        self._dirty = asyncio.Event()  # a record is waiting to be saved
        self.method = "events"  # what feeds the recorder; poll() is only the safety net

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> None:
        if not self.running:
            add_mission_listener(self.on_event)
            self._task = asyncio.create_task(self._run(), name="history-recorder")

    async def stop(self) -> None:
        remove_mission_listener(self.on_event)
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _run(self) -> None:
        while True:
            try:
                self.poll(datetime.now(UTC), save=False)
                await self.flush()
            except Exception:
                logger.exception("Job history poll failed")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._dirty.wait(), timeout=self.interval_s)
            self._dirty.clear()

    def on_event(self, event: MissionEvent) -> None:
        """A mission lifecycle event. In-memory only: no file I/O, nothing that can wait."""
        service = self._getter()
        if service is None:
            return
        mission_id = event.mission_id
        track = self._active.get(mission_id)
        if event.kind in ("started", "resumed", "paused"):
            if track is None:
                track = self._active[mission_id] = self._begin(service, mission_id, event.at)
            track["waypoints_reached"] = max(track["waypoints_reached"], event.waypoint_index or 0)
        elif track is not None and event.kind in FINISHED:
            del self._active[mission_id]
            status = service.mission_statuses.get(mission_id)
            self._pending.append(self._finish(track, event.at, event.kind, status))
            self._dirty.set()

    async def flush(self) -> None:
        """Write the finished records; the file is read and written off the event loop."""
        if not self._pending:
            return
        batch, self._pending = self._pending, []
        try:
            await asyncio.to_thread(self._write, batch)
        except StoreError:
            logger.exception("Job history not saved; retrying")
            self._pending = batch + self._pending

    @staticmethod
    def _attach_jobs(batch: list[dict[str, Any]]) -> None:
        """Name each record's planning job. Reads the jobs file: never on the event loop
        from a listener (``_write`` runs in a worker thread; ``poll(save=True)`` is the
        synchronous caller's own choice)."""
        for record in batch:
            if record.get("planning_job_id") is None:
                job = _planning_job_for(record["mission_id"])
                if job:
                    record["planning_job_id"] = job.get("id")
                    record["planning_job_name"] = job.get("name")
                    record["zones"] = list(job.get("zones") or [])

    @staticmethod
    def _write(batch: list[dict[str, Any]]) -> None:
        HistoryRecorder._attach_jobs(batch)
        save_json(HISTORY_FILE, (load_history() + batch)[-HISTORY_MAX:])

    def poll(self, now_utc: datetime, save: bool = True) -> list[dict[str, Any]]:
        """Track active missions and return the records finished at this poll.

        ``save=False`` leaves the records pending for ``flush()`` (the recorder's task).
        """
        now = now_utc.astimezone(UTC)
        service = self._getter()
        finished = []
        if service is not None:
            statuses = dict(service.mission_statuses)
            for mission_id, status in statuses.items():
                track = self._active.get(mission_id)
                if status.status in ACTIVE:
                    if track is None:
                        track = self._active[mission_id] = self._begin(service, mission_id, now)
                    seen = self._index(service, mission_id, status)
                    track["waypoints_reached"] = max(track["waypoints_reached"], seen)
                elif track is not None and status.status in FINISHED:
                    del self._active[mission_id]
                    finished.append(self._finish(track, now, status.status, status))
            for mission_id in [m for m in self._active if m not in statuses]:
                finished.append(self._finish(self._active.pop(mission_id), now, "unknown", None))
        self._pending += finished
        if self._pending and save:
            try:
                self._write(self._pending)
                self._pending = []
            except StoreError:
                logger.exception("Job history not saved; retrying at the next poll")
        return finished

    @staticmethod
    def _index(service: Any, mission_id: str, status: Any) -> int:
        index = status.current_waypoint_index or 0
        if status.status == "running":
            with contextlib.suppress(Exception):
                if service.driver() == mission_id:
                    live = service.nav_service.navigation_state.current_waypoint_index
                    index = max(index, int(live))
        return index

    @staticmethod
    def _begin(service: Any, mission_id: str, now: datetime) -> dict[str, Any]:
        mission = service.missions.get(mission_id)
        return {
            "mission_id": mission_id,
            "mission_name": getattr(mission, "name", None),
            "waypoints_total": len(getattr(mission, "waypoints", None) or []),
            "waypoints_reached": 0,
            "started_at_utc": iso(now),
        }

    @staticmethod
    def _finish(track: dict[str, Any], now: datetime, outcome: str, status: Any) -> dict[str, Any]:
        total = track["waypoints_total"]
        reached = total if outcome == "completed" else min(track["waypoints_reached"], total)
        started = parse_utc(track["started_at_utc"]) or now
        if status is None:
            reason, detail = None, VANISHED_DETAIL
        else:
            raw = status.failure_reason if outcome == "failed" else status.pause_reason
            reason, detail = _value(raw), status.reason_detail
        return {
            "id": str(uuid.uuid4()),
            "mission_id": track["mission_id"],
            "mission_name": track["mission_name"],
            # Filled by _attach_jobs when the record is written: the lookup reads a file.
            "planning_job_id": None,
            "planning_job_name": None,
            "zones": None,
            "pattern": None,
            "pattern_note": "not recorded",
            "started_at_utc": track["started_at_utc"],
            "ended_at_utc": iso(now),
            "duration_s": round((now - started).total_seconds(), 1),
            "outcome": outcome,
            "reason": reason,
            "reason_detail": detail,
            "waypoints_total": total,
            "waypoints_reached": reached,
            "completion_percentage": round(100.0 * reached / total, 1) if total else 0.0,
            "distance_m": None,
            "distance_note": "not reported by navigation",
        }


_recorder: HistoryRecorder | None = None


def get_history_recorder() -> HistoryRecorder:
    global _recorder
    if _recorder is None:
        _recorder = HistoryRecorder()
    return _recorder
