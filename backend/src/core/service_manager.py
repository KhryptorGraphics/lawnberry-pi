"""What systemd hears from the backend: started, and still turning (sd_notify, one datagram each).

``systemd/lawnberry-backend.service`` is ``Type=notify`` with a ``WatchdogSec=``: when the beats
stop it kills this process, writes the safe outputs without it (``cli/safe_outputs.py``) and starts
it again. The beat runs on the event loop that also runs the stops, the self-checks and the
software watchdog, because that loop is what must not hang. Outside systemd nothing is sent.

The unit's limit is short because levers may be off neutral. While nothing is driven the backend
asks for ``IDLE_LIMIT_S`` instead: harmless work then blocks the loop for longer than that, and a
restart costs more than it saves (it takes the camera service along).

On the mower the same beat goes to the outputs guard (``cli/outputs_guard.py``), which is faster
than systemd can be, and a guard that is lost while the mower may move stops it.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..cli.outputs_guard import GuardLink

logger = logging.getLogger(__name__)

#: The event loop may be held for the limits (config/limits.yaml outputs_guard_timeout_ms, and
#: the unit's WatchdogSec) less this.
BEAT_S = 0.1
#: The limit while no output is driven. The longest known block is loading libraries from a cold
#: disk after the start (1.6 s seen); slow work of the routes runs in threads (``off_loop.py``).
IDLE_LIMIT_S = 60.0


def notify(message: str) -> bool:
    """Send ``message`` to the service manager; False when there is none or it did not take it."""
    path = os.environ.get("NOTIFY_SOCKET", "")
    if not path:
        return False
    if path.startswith("@"):  # an abstract socket
        path = "\0" + path[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK) as sock:
            sock.sendto(message.encode(), path)
    except OSError:
        return False
    return True


async def beat(
    in_use: Callable[[], bool],
    guard: GuardLink | None = None,
    stop: Callable[[], Awaitable[object]] | None = None,
) -> None:
    """Tell systemd and the outputs guard that this event loop turns, until cancelled.

    ``in_use`` says whether an output is, or may at any moment be, off its safe state: then the
    unit's own limit (``WATCHDOG_USEC``) applies, else ``IDLE_LIMIT_S``; and then ``stop`` is
    called when the guard is gone or answers nothing any more.
    """
    unit_limit = os.environ.get("WATCHDOG_USEC")
    asked = None
    stopping: asyncio.Future | None = None
    while unit_limit or guard:
        used = in_use()
        if guard is not None:
            guard.beat(used)
            lost = guard.refusal() if used else None
            if lost and stop is not None and (stopping is None or stopping.done()):
                logger.critical("Stopping the mower: %s", lost)
                stopping = asyncio.ensure_future(stop())
        if unit_limit:
            limit = unit_limit if used else str(int(IDLE_LIMIT_S * 1_000_000))
            message = "WATCHDOG=1" if limit == asked else f"WATCHDOG=1\nWATCHDOG_USEC={limit}"
            if notify(message):
                asked = limit
        await asyncio.sleep(BEAT_S)


__all__ = ["BEAT_S", "IDLE_LIMIT_S", "beat", "notify"]
