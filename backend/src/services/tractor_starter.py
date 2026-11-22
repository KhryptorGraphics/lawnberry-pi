"""Press-and-hold starter of the zero-turn actuation service.

Moved out of ``tractor_service.py`` unchanged (file-size limit).
``TractorControlService`` mixes this in; every attribute used here is set up in
its ``__init__``.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from datetime import UTC, datetime
from typing import Any

from ..models.tractor_control import EngineState

# The service's logger, so log records keep their name across the move.
logger = logging.getLogger(__package__ + ".tractor_service")


class TractorStarterMixin:
    """The starter relay: hold, keepalive deadman, maximum crank, rest."""

    def _crank_blocker(self) -> tuple[str, str] | None:
        """(end reason, message) for the first interlock that forbids cranking."""
        blocker = self._blocker("starter")
        if blocker is None:
            return None
        item, refusal = blocker
        return ("emergency_stop" if item.id == "estop_clear" else "interlock"), refusal

    def _crank_reply(self) -> dict[str, Any]:
        st = self.state
        return {
            "cranking": st.cranking,
            "crank_id": st.crank_id,
            "crank_elapsed_s": st.crank_elapsed_s,
            "crank_end_reason": st.crank_end_reason,
            "engine": st.engine.value,
            "engine_state": st.engine_state.value,
            "engine_run_sensor": False,
            "min_crank_s": self.crank_min_s,
            "max_crank_s": self.crank_max_s,
            "keepalive_timeout_s": self.crank_keepalive_timeout_s,
            "rest_s": self.crank_rest_s,
            "rest_remaining_s": st.rest_remaining_s,
        }

    async def start_crank(self, source: str = "operator") -> dict[str, Any]:
        """Energize the starter relay. The ONLY call that can turn it on.

        While already cranking this is a keepalive: it never restarts the
        maximum-crank clock, so holding the button cannot crank past the limit.
        """
        if self._crank_started_at is not None:
            return self.keepalive_crank(self.state.crank_id)
        blocker = self._crank_blocker()
        if blocker is not None:
            return self._reject(blocker[1])
        now = self._clock()

        self._crank_engine_before = self.state.engine
        self._crank_started_at = now
        self._crank_keepalive_at = now
        self._state.crank_id += 1
        self._state.cranking = True
        self._state.crank_end_reason = None
        self._state.engine = EngineState.STARTING
        self.starter.set(True)
        # Backstop that does not need the event loop: if the loop stalls, the
        # relay still drops shortly after the maximum crank time.
        self._crank_backstop = threading.Timer(
            self.crank_max_s + self.crank_keepalive_timeout_s, self.starter.set, [False]
        )
        self._crank_backstop.daemon = True
        self._crank_backstop.start()
        try:
            self._crank_task = asyncio.get_running_loop().create_task(self._crank_watch())
        except RuntimeError:  # no loop (sync caller): crank_tick() must be driven by hand
            self._crank_task = None
        self._notify("starter", source, cranking=True)
        return self._ok(**self._crank_reply())

    def keepalive_crank(self, crank_id: int | None = None) -> dict[str, Any]:
        """Re-assert the hold. Extends the deadman only; never energizes the relay."""
        self.crank_tick()
        if self._crank_started_at is None or (
            crank_id is not None and crank_id != self.state.crank_id
        ):
            return {"status": "rejected", "reason": "not cranking", **self._crank_reply()}
        self._crank_keepalive_at = self._clock()
        return {"status": "ok", **self._crank_reply()}

    def stop_crank(self, reason: str = "released") -> dict[str, Any]:
        """Release the starter. Safe direction: always accepted.

        A release before ``min_crank_s`` is recorded as ``too_short``.
        """
        self._end_crank(reason)
        self.starter.set(False)
        self._confirmed("starter")
        return {"status": "ok", **self._crank_reply()}

    def crank_tick(self) -> None:
        """Enforce the crank limits now. Cheap; called by the watch task and on keepalive."""
        if self._crank_started_at is None:
            return
        now = self._clock()
        blocker = self._crank_blocker()
        if blocker is not None:
            self._end_crank(blocker[0])
        elif now - self._crank_started_at >= self.crank_max_s:
            self._end_crank("max_time")
        elif now - self._crank_keepalive_at >= self.crank_keepalive_timeout_s:
            self._end_crank("keepalive_timeout")

    async def _crank_watch(self) -> None:
        while self._crank_started_at is not None:
            self.crank_tick()
            await asyncio.sleep(0.02)

    def _end_crank(self, reason: str) -> None:
        """Drop the starter relay and record why. Idempotent; the first reason wins."""
        if self._crank_started_at is None:
            return
        self.starter.set(False)  # first: nothing below may delay the relay
        elapsed = self._clock() - self._crank_started_at
        if reason == "released" and elapsed < self.crank_min_s:
            reason = "too_short"  # a tap cannot have started the engine
        self._crank_started_at = None
        self._crank_ended_at = self._clock()
        if self._crank_backstop is not None:
            self._crank_backstop.cancel()
            self._crank_backstop = None
        self._state.cranking = False
        self._state.crank_end_reason = reason
        self._state.last_crank_s = round(elapsed, 3)
        # No engine-run sensor: an operator at the mower releases the button when
        # the engine catches, so a release after a real crank is ASSUMED to be a
        # start (TractorState.engine_state says "assumed_running"). Every other
        # ending leaves the engine state as it was before the crank.
        self._state.engine = (
            EngineState.RUNNING if reason == "released" else self._crank_engine_before
        )
        self._state.last_updated = datetime.now(UTC)
        self._notify("starter", "starter", cranking=False, reason=reason, crank_s=elapsed)
        logger.info("Starter released after %.2f s (%s)", elapsed, reason)
