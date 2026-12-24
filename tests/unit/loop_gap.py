"""How long the event loop stood still while something ran."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable
from typing import TypeVar

_T = TypeVar("_T")
_BEAT_S = 0.002


async def longest_gap(work: Awaitable[_T]) -> tuple[float, _T]:
    """The longest time between two turns of the loop during ``work``, and what it returned."""
    longest = 0.0

    async def beat() -> None:
        nonlocal longest
        last = time.perf_counter()
        while True:
            await asyncio.sleep(_BEAT_S)
            now = time.perf_counter()
            longest = max(longest, now - last - _BEAT_S)
            last = now

    beating = asyncio.create_task(beat())
    await asyncio.sleep(_BEAT_S)
    try:
        result = await work
        await asyncio.sleep(_BEAT_S)  # a hold in the last turn counts too
    finally:
        beating.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await beating
    return longest, result
