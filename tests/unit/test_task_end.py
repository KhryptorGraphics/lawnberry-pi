"""A background task has ended when its stop returns, also when it swallows a cancel.

Python 3.11's ``wait_for`` can lose a cancellation that arrives together with the result it waits
for. A stop that cancels once and then waits for the task waits for ever, and the backend's clean
shutdown runs into systemd's 30 s.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from backend.src.core.tasks import end_task
from backend.src.services.websocket_hub import WebSocketHub


async def _deaf_for(cancels: int) -> None:
    while True:
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            if cancels <= 0:
                raise
            cancels -= 1


async def _started(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    await asyncio.sleep(0)
    return task


async def test_the_telemetry_loop_ends_although_it_loses_the_first_cancel(monkeypatch):
    hub = WebSocketHub()
    monkeypatch.setattr(hub, "_telemetry_loop", lambda: _deaf_for(1))
    monkeypatch.setattr(hub, "_start_navigation_feed", lambda: None)
    await hub.start_telemetry_loop()
    task = hub._telemetry_task
    await asyncio.sleep(0)
    started = time.monotonic()
    # wait_for's own cancel at the end would end the task too, so the time is what tells.
    await asyncio.wait_for(hub.stop_telemetry_loop(), timeout=10)
    assert time.monotonic() - started < 5
    assert task.done() and hub._telemetry_task is None


async def test_a_task_that_never_ends_is_given_up_and_named(caplog):
    task = await _started(_deaf_for(5))
    assert await end_task(task, "the deaf one", tries=3, wait_s=0.01) is False
    assert "the deaf one" in caplog.text
    assert await end_task(task, "the deaf one", wait_s=0.01) is True


async def test_a_task_that_failed_is_no_failure_of_the_stop():
    async def fails():
        raise ValueError("broken")

    task = await _started(fails())
    assert await end_task(task, "broken one") is True


async def test_no_task_and_the_own_task_are_nothing_to_wait_for():
    assert await end_task(None, "none") is True
    assert await end_task(asyncio.current_task(), "self") is True


async def test_the_caller_can_still_be_cancelled():
    task = await _started(_deaf_for(1000))
    stopping = await _started(end_task(task, "deaf", tries=1000, wait_s=0.05))
    await asyncio.sleep(0.01)
    stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping
    assert await end_task(task, "deaf", tries=2000, wait_s=0.001) is True
