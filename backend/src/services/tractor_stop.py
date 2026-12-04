"""Stop / neutral machinery of the zero-turn actuation service.

Moved out of ``tractor_service.py`` unchanged (file-size limit): the stop
bookkeeping (what a stop could not confirm, and the background retry), the safe
stop, the E-stop and the shutdown park. ``TractorControlService`` mixes this in;
every attribute used here is set up in its ``__init__``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from ..safety.estop_handler import (
    latch_durable,
    latch_estop,
    latch_persist_error,
    run_to_completion,
)

# The service's logger, so log records keep their name across the move.
logger = logging.getLogger(__package__ + ".tractor_service")

SERVOS = ("left_lever", "right_lever", "throttle")


class TractorStopMixin:
    """Stops: bookkeeping, safe stop, emergency stop, park."""

    @property
    def stop_unconfirmed(self) -> bool:
        """True while a stop has not been confirmed for every output it wrote."""
        return bool(self._unconfirmed)

    @property
    def stop_pending(self) -> bool:
        """A stop is running or unconfirmed: no motion command is accepted."""
        return self._stops_running > 0 or bool(self._unconfirmed)

    def _begin_stop(self) -> None:
        """A stop was requested. Synchronous: call before the first ``await``.

        From here neutral/idle is the only pulse the writer will put on the
        three channels (a queued motion pulse is superseded), and a command
        already in flight sees the new epoch and re-asserts neutral.
        """
        self._stops_running += 1
        self._stop_epoch += 1
        self._disarm_deadman()  # the stop writes neutral/idle itself
        hold = getattr(self._pca9685, "hold", None)  # a test double has no write queue
        for name, us in self._safe_us.items() if hold else ():
            hold(getattr(self, name).cal.channel, us)

    def _end_stop(self, failed: list[str]) -> None:
        self._stops_running -= 1
        self._unconfirmed.update(failed)
        if failed:
            self._touch()
            try:
                if self._retry_task is None or self._retry_task.done():
                    self._retry_task = asyncio.get_running_loop().create_task(self._retry_stop())
            except RuntimeError:  # no loop: the next stop request retries
                pass
        self._confirmed()

    def _confirmed(self, name: str | None = None) -> None:
        """``name`` was written safe (by anyone); drop the holds once no stop is pending."""
        if name in self._unconfirmed:
            self._unconfirmed.discard(name)
            self._touch()
            if not self._unconfirmed:
                logger.warning("Tractor stop CONFIRMED: every output a stop wrote is safe")
        if not self.stop_pending and hasattr(self._pca9685, "release"):
            self._pca9685.release()

    async def _retry_stop(self) -> None:
        """Keep re-asserting an unconfirmed stop until it lands; bounded."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.stop_retry_max_s
        while self._unconfirmed and loop.time() < deadline:
            await asyncio.sleep(self.stop_retry_interval_s)
            names = sorted(self._unconfirmed)
            if not names:
                break
            logger.error("Tractor stop still NOT CONFIRMED for: %s; retrying", ", ".join(names))
            if "starter" in names and self._guarded("starter", lambda: self.starter.set(False), []):
                self._confirmed("starter")
            if "blade_pto" in names:
                self._blade_off([])
            await self._servos_neutral(tuple(n for n in names if n in SERVOS))
        if self._unconfirmed:
            logger.error(
                "Tractor stop NOT CONFIRMED after %.0f s of retries for: %s. Motion stays "
                "refused; stop the mower at the machine.",
                self.stop_retry_max_s,
                ", ".join(sorted(self._unconfirmed)),
            )

    def _blade_off(self, failed: list[str]) -> None:
        if self._guarded("blade_pto", lambda: self.blade_pto.set(False), failed):
            self.state.blade_engaged = False
            self._confirmed("blade_pto")

    async def safe_stop(self, source: str = "operator") -> list[str]:
        """PTO off, both levers neutral, throttle idle; returns what was not confirmed.

        The end state of every stop-like path that is not an E-stop: no latch,
        and the authorisation is left as it is. The PTO relay drops before the
        first ``await``; the servo writes go straight to the bus in their own
        task, which also finishes when the caller is cancelled. A write that
        was not confirmed in time stays queued and is retried in the background
        (``stop_unconfirmed``); no motion command is accepted until it lands.
        """
        self._begin_stop()
        failed: list[str] = []
        self._blade_off(failed)
        return await self._run_to_completion(self._finish_stop("safe stop", source, failed))

    async def _finish_stop(self, what: str, source: str | None, failed: list[str]) -> list[str]:
        """The servo half of a stop, in its own task: writes, bookkeeping, log."""
        servos = list(SERVOS)
        try:
            servos = await self._servos_neutral()
        finally:
            failed = failed + servos
            self._end_stop(failed)
        self._touch()  # after the last write, so neutral levers carry a newer stamp
        if source is not None:
            self._notify(
                what.lower().replace(" ", "_"),
                source,
                left=self.state.left_lever,
                right=self.state.right_lever,
                throttle=self.state.throttle,
                blade=self.state.blade_engaged,
            )
        if failed:
            logger.error("Tractor %s NOT CONFIRMED for: %s", what, ", ".join(failed))
        return failed

    def _guarded(self, name: str, action: Callable[[], Any], failed: list[str]) -> bool:
        """Run one synchronous safing step; retry once; never raise."""
        for attempt in (1, 2):
            try:
                action()
                return True
            except Exception:
                logger.exception("Tractor safing: %s failed (attempt %d of 2)", name, attempt)
        failed.append(name)
        return False

    def _relays_off(self, crank_end_reason: str = "emergency_stop") -> list[str]:
        """Starter and blade/PTO relays off. Synchronous; returns the ones that failed.

        Each step is guarded on its own, so one dead GPIO never skips the other
        relay or the servo writes that follow.
        """
        failed: list[str] = []
        self._deauthorize("shutdown" if crank_end_reason == "shutdown" else None)
        # Crank bookkeeping only: its failure is covered by the relay write below.
        self._guarded("starter crank bookkeeping", lambda: self._end_crank(crank_end_reason), [])
        if self._guarded("starter", lambda: self.starter.set(False), failed):
            self._confirmed("starter")
        self._blade_off(failed)
        return failed

    async def _servos_neutral(self, names: tuple[str, ...] = SERVOS) -> list[str]:
        """Both levers to neutral and the throttle to idle; returns the ones not confirmed.

        Writes straight to the bus (not through ``set_levers``, which refuses
        while latched). All are queued at once and waited for together, each
        with its own timeout, so one hung write costs one timeout, not three.
        """
        done = await asyncio.gather(*(self._neutral(name) for name in names))
        return [name for name, ok in zip(names, done, strict=True) if not ok]

    async def _neutral(self, name: str) -> bool:
        """One channel to its safe pulse, confirmed within the timeout.

        The write is shielded: on a timeout the caller is told "not confirmed"
        but the neutral stays queued and lands when the bus recovers (a second
        attempt would only wait on the same queued write). A write that FAILED
        is retried once.
        """
        for attempt in (1, 2):
            write = asyncio.ensure_future(self._apply_servo(getattr(self, name), 0.0, name))
            self._safing_tasks.add(write)
            write.add_done_callback(self._safing_done)
            try:
                await asyncio.wait_for(asyncio.shield(write), self.safing_write_timeout_s)
                return True
            except TimeoutError:
                logger.error(
                    "Tractor safing: %s to neutral not confirmed in %.1f s (still queued)",
                    name,
                    self.safing_write_timeout_s,
                )
                return False
            except Exception:
                logger.exception(
                    "Tractor safing: %s to neutral failed (attempt %d of 2)", name, attempt
                )
        return False

    def _safing_done(self, task: asyncio.Task) -> None:
        self._safing_tasks.discard(task)
        if not task.cancelled():
            task.exception()  # retrieved: it was logged by the stop that waited for it

    async def _run_to_completion(self, coro: Any) -> Any:
        """Run ``coro`` in its own task and wait for it, whatever happens to the caller."""
        return await run_to_completion(coro)

    async def emergency_stop(self, source: str = "operator") -> dict[str, Any]:
        """Disengage the blade and center/idle the drive; leave the engine running.

        Order: in-memory latch (which also halts autonomy), relays off -- all
        before the first ``await`` -- then the servo writes in their own task,
        then wait for the latch to be on disk. Every actuator is guarded on its
        own and retried once. ``status`` is ``emergency_stop`` when all were
        confirmed and ``partial`` (with ``failed``) when one was not; state is
        only marked safe for the actuators that were.

        Sets the shared latch itself, so callers that reach the tractor
        directly (watchdog timeout, navigation) latch the same one state.
        """
        latch_estop(source)  # before the first await
        self._begin_stop()
        self.state.last_updated = datetime.now(UTC)
        failed = self._relays_off()
        return await self._run_to_completion(self._finish_emergency_stop(source, failed))

    async def _finish_emergency_stop(self, source: str, failed: list[str]) -> dict[str, Any]:
        self.state.interlock_reason = "emergency_stop"
        failed = await self._finish_stop("EMERGENCY STOP", source, failed)
        await latch_durable()  # after the actuators: the commit must not delay them
        error = latch_persist_error()
        latch = {"latch_persisted": error is None, "latch_error": error}
        engine = self.state.engine.value
        if failed:
            return {"status": "partial", "failed": failed, "engine": engine, **latch}
        logger.warning("Tractor EMERGENCY STOP: blade off, levers neutral, throttle idle")
        return {"status": "emergency_stop", "failed": [], "engine": engine, **latch}

    async def park(self) -> list[str]:
        """Safe outputs for a graceful shutdown: same writes as a stop, no latch.

        The PCA9685 holds its last pulse and the relays their last level when
        this process exits, so a deploy must leave them neutral/off -- without
        latching, so it does not need an operator clear afterwards.
        """
        self._begin_stop()
        failed = self._relays_off("shutdown")
        return await self._run_to_completion(self._finish_park(failed))

    async def _finish_park(self, failed: list[str]) -> list[str]:
        failed = await self._finish_stop("park", None, failed)
        # The process is about to exit and the chip keeps its last pulse: give a
        # slow (not hung) bus a bounded time to take the queued neutral.
        deadline = asyncio.get_running_loop().time() + self.park_drain_s
        while self._unconfirmed and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.02)
        return [name for name in failed if name in self._unconfirmed]
