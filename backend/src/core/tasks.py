"""Ending background tasks."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


async def end_task(
    task: asyncio.Task | None, name: str, *, tries: int = 20, wait_s: float = 0.25
) -> bool:
    """Cancel ``task`` until it has ended; False (and an error in the log) when it does not.

    One cancel is not enough: Python 3.11's ``wait_for`` can lose one that arrives together with
    the result it waits for, and ``await task`` would then wait for a loop that never ends.
    """
    if task is None or task is asyncio.current_task():
        return True
    for _ in range(tries):
        if not task.done():
            task.cancel()
            await asyncio.wait({task}, timeout=wait_s)
        if task.done():
            if not task.cancelled():
                task.exception()  # retrieved, so it is not reported as never awaited
            return True
    logger.error("%s did not end after %d cancellations", name, tries)
    return False


__all__ = ["end_task"]
