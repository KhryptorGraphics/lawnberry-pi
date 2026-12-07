"""A fixed-rate sensor feed for navigation, independent of telemetry clients.

Today the only regular caller of ``NavigationService.update_navigation_state`` is the
WebSocket hub's telemetry loop, whose period is ``1 / telemetry_cadence_hz`` and which
any client could set to 1 Hz with ``set_cadence`` (``websocket_hub.py``; 5 Hz is the floor
since R1): that alone was the 1.0 s heading limit. ``start_sensor_feed`` is the navigation
side of the fix: a task that
reads only the position and heading sensors at ``nav_feed_hz`` (``config/limits.yaml``,
default 5) and feeds the service itself. Whoever owns the sensor manager starts it: the
WebSocket hub does, together with its telemetry loop (``_start_navigation_feed``), and
stops it with that loop. Building a NavigationService alone starts nothing, so a test or
a second process never grows a hidden reader. See docs/heading-and-fix-rules.md.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from ..models import SensorData

logger = logging.getLogger(__name__)

SensorSource = Callable[[], Awaitable[SensorData | None]]


async def read_nav_sample(manager: Any) -> SensorData:
    """Position and heading sensors only (no ToF, power or camera): cheap enough for 5 Hz."""
    gps, imu = await asyncio.gather(
        manager.gps.read_gps(), manager.imu.read_imu(), return_exceptions=True
    )
    return SensorData(
        gps=None if isinstance(gps, BaseException) else gps,
        imu=None if isinstance(imu, BaseException) else imu,
    )


class SensorFeedMixin:
    """``start_sensor_feed`` / ``stop_sensor_feed`` for NavigationService."""

    nav_feed_hz: float = 5.0
    _feed_task: asyncio.Task | None = None

    def start_sensor_feed(self, read: SensorSource, hz: float | None = None) -> None:
        """Feed ``update_navigation_state`` from ``read()`` at a fixed rate until stopped."""
        task = self._feed_task
        # A task left on another (closed) event loop is not a running feed.
        if task is not None and not task.done() and task.get_loop() is asyncio.get_running_loop():
            return
        period = 1.0 / max(float(hz or self.nav_feed_hz), 0.5)
        self._feed_task = asyncio.create_task(self._sensor_feed_loop(read, period))

    async def stop_sensor_feed(self) -> None:
        task, self._feed_task = self._feed_task, None
        if task is not None and task.get_loop() is asyncio.get_running_loop():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _sensor_feed_loop(self, read: SensorSource, period: float) -> None:
        failures = 0
        while True:
            try:
                data = await read()
                if data is not None:
                    await self.update_navigation_state(data)  # type: ignore[attr-defined]
                failures = 0
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # a failed read is a missing sample, never a dead feed
                failures += 1
                if failures in (1, 10, 100):
                    logger.warning("Navigation sensor feed read failed (%d): %s", failures, exc)
            await asyncio.sleep(period)
