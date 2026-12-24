"""Threads for slow work, so that nothing holds the event loop.

The tilt check, the deadman and the stops run on the event loop, and systemd ends a backend whose
loop stands still (``core/service_manager.py``). So nothing there may wait for a disk, a database,
a password check or another program. ``asyncio.to_thread`` is no place for such work either: the
servo board's set-up, the sensor reads and the controller link's latch need those shared threads,
and a few slow requests would take them all.

Start a program here with ``subprocess``. ``asyncio.create_subprocess_exec`` starts it on the loop,
and under uvloop that holds the loop while the page tables are copied (50 to 200 ms at 500 MB).

One C call that works on a lot of data (``json.loads``, ``msgpack.unpack``) holds the loop from a
thread as well, because it keeps the interpreter lock: take the data in pieces.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
from collections.abc import Awaitable, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Generic, ParamSpec, TypeVar

_P = ParamSpec("_P")
_T = TypeVar("_T")
_V = TypeVar("_V")


class Lane:
    """One thread that does its work in the order it was given.

    The loop did the same: two requests that each read, change and write the same file cannot get
    between one another when each does all three in one piece of work.
    """

    def __init__(self, name: str) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)

    def submit(self, work: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> Future[_T]:
        """Queue ``work`` and go on; whoever needs its result or its error keeps the future."""
        return self._pool.submit(contextvars.copy_context().run, work, *args, **kwargs)

    async def run(self, work: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        """Do ``work`` in the thread and wait for it without holding the loop."""
        return await asyncio.wrap_future(self.submit(work, *args, **kwargs))

    def route(self, handler: Callable[_P, _T]) -> Callable[_P, Awaitable[_T]]:
        """A plain ``def`` route handler that does all its work in this lane."""

        @functools.wraps(handler)
        async def in_lane(*args: Any, **kwargs: Any) -> Any:
            return await self.run(handler, *args, **kwargs)

        return in_lane


class Latest(Generic[_V]):
    """A file that a periodic loop reads again and again, without ever waiting long for it.

    ``get`` starts a reading, or finds the last one still going, and returns what it says when that
    comes at once, else what the file said before. ``first`` stands in until the first reading.
    """

    def __init__(self, lane: Lane, read: Callable[[], _V], first: _V, wait_s: float = 0.05) -> None:
        self._lane, self._read, self._wait_s = lane, read, wait_s
        self._value = first
        self._reading: asyncio.Future[_V] | None = None

    async def get(self) -> _V:
        reading = self._reading
        if reading is None or reading.get_loop() is not asyncio.get_running_loop():
            reading = self._reading = asyncio.ensure_future(self._lane.run(self._read))
        await asyncio.wait({reading}, timeout=self._wait_s)
        if reading.done():
            self._reading = None
            self._value = reading.result()
        return self._value


#: Small files and the database: settings, schedules, jobs, audit rows.
store = Lane("store")
#: What reads or builds a lot for one page: recordings, logs, the documentation bundle.
bulk = Lane("bulk")

__all__ = ["Lane", "Latest", "bulk", "store"]
