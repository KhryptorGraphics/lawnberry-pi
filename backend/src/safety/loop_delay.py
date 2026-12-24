"""Notices an event loop that stood still.

The tilt check, the deadman and the stops run on the event loop. When something holds it they come
late, and nothing else says so: the watchdogs only see a heartbeat that is missing for longer. This
records that it happened and for how long. It stops nothing.
"""

from __future__ import annotations

import asyncio
import logging

from ..core.observability import observability
from ..core.tasks import end_task

logger = logging.getLogger(__name__)

#: The tilt check has 200 ms from the breach to the blade stop, the E-stop path 100 ms.
LATE_S = 0.1
_BEAT_S = 0.05
#: At most one event in this time; it carries the longest delay and how many there were.
_REPORT_EVERY_S = 1.0


class LoopDelayWatch:
    """Wakes every 50 ms and records an event when it wakes more than ``late_s`` too late."""

    def __init__(self, late_s: float = LATE_S) -> None:
        self.late_s = late_s
        self.longest_s = 0.0  # since the start
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name="loop-delay-watch")

    async def stop(self) -> None:
        task, self._task = self._task, None
        await end_task(task, "Loop delay watch")

    async def _run(self) -> None:
        clock = asyncio.get_running_loop().time
        reported_at = -_REPORT_EVERY_S
        longest, count = 0.0, 0
        while True:
            due = clock() + _BEAT_S
            await asyncio.sleep(_BEAT_S)
            now = clock()
            late = now - due
            if late > self.late_s:
                longest, count = max(longest, late), count + 1
                self.longest_s = max(self.longest_s, late)
            if count and now - reported_at >= _REPORT_EVERY_S:
                self._report(longest, count)
                reported_at, longest, count = now, 0.0, 0

    def _report(self, longest: float, count: int) -> None:
        try:
            observability.record_event(
                event_type="performance",
                level="WARNING",
                origin="event_loop",
                message=f"The event loop stood still for {longest * 1000:.0f} ms: the tilt check "
                "and the stops were late by that much",
                metadata={
                    "late_ms": round(longest * 1000, 1),
                    "times": count,
                    "limit_ms": round(self.late_s * 1000),
                },
            )
        except Exception:  # the watch goes on
            logger.exception("A late event loop could not be recorded")


__all__ = ["LATE_S", "LoopDelayWatch"]
