"""Actuation self-check of the zero-turn actuation service (finish F08; audit N-04).

The watchdog's ``actuation`` heartbeat must be evidence about the actuation path, not about a
loop that turns. ``supervise_once`` runs every ``actuation_supervision.interval_ms``
(``config/tractor.yaml``) and fires the heartbeat only when:

- no actuator fault is outstanding (servo bus present, no failed PCA9685 write, every relay pin
  reads back as last written);
- an armed command hold has a running deadman that is not overdue;
- every output a stop wrote was confirmed safe, and a latched E-stop really is at the safe
  state (levers neutral, throttle idle, blade off);
- the PCA9685 reads back as running (MODE1, PRESCALE) with every channel holding the pulse last
  written to it. The read-back runs on the driver's writer thread, so a writer stuck in a bus
  write leaves it unanswered and the cycle fails at ``safing_write_timeout_s``.

A failed cycle withholds the heartbeat (the watchdog then latches the E-stop and repeats it while
the fault lasts), is logged, and is reported by the ``actuation_verified`` gate, which refuses
motion, blade-on and authorise. Once ``start_supervision`` ran, the self-check is
required: if it is not running (stopped, or the safety wiring failed to start) the same gate
refuses them until the backend restarts. ``TractorControlService`` mixes this in; every attribute
used here is set up in its ``__init__``.

A brown-out of the servo board (ruling R11) is the one read-back fault this cycle repairs itself.
There was no brown-out detector: a chip that lost power was one more failed read-back, the
watchdog latched the E-stop and only a backend restart ran the chip's set-up again. The brown-out
is now derived from the registers the read-back already reads (``PCA9685ResetError``: MODE1 back
at its power-on value, asleep with auto-increment cleared, or PRESCALE back at its power-on
0x1E). On it the cycle latches the E-stop first (no command can land on the chip once it is set
up again; the latch revokes the authorisation), runs the chip's set-up again on the driver's
writer thread and writes the safe outputs onto it (levers neutral, throttle idle, blade off).
That cycle withholds the heartbeat; the next one verifies the chip. The latch stays until an
operator clears it and authorises again, so a power dip never resumes motion by itself, and no
backend restart is needed.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable

from ..drivers.actuators.pca9685_driver import PCA9685ResetError
from ..safety.estop_handler import estop_active

logger = logging.getLogger(__package__ + ".tractor_service")

NOT_RUNNING = "the actuation self-check is not running (safety wiring stopped or failed to start)"
#: The E-stop's latch reason (and the stops' capture label) for a servo-board brown-out (R11).
BROWNOUT_SOURCE = "pca9685_brownout"


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


class TractorSupervisionMixin:
    """attach_heartbeat, start/stop_supervision, supervise_once and the fault it reports."""

    @property
    def supervising(self) -> bool:
        task = self._supervise_task
        return task is not None and not task.done()

    @property
    def actuation_fault(self) -> str | None:
        """Why the actuation path is not verified now (the ``actuation_verified`` gate)."""
        if self._supervision_fault is not None:
            return self._supervision_fault
        if self.supervision_required and not self.supervising:
            return NOT_RUNNING
        # A lost guard stops the mower from the beat (core/service_manager.py), not from here.
        return self._guard_refusal() if self._guard_refusal is not None else None

    def attach_heartbeat(self, beat: Callable[[], None] | None) -> None:
        """Set the callback a clean ``supervise_once`` fires (``None`` detaches)."""
        self._heartbeat = beat

    async def start_supervision(self) -> None:
        """Start the periodic self-check (idempotent). From here on it is required."""
        self.supervision_required = True
        if not self.supervising:
            self._supervise_task = asyncio.get_running_loop().create_task(self._supervise_loop())

    async def stop_supervision(self) -> None:
        task, self._supervise_task = self._supervise_task, None
        if task is None or task.done() or task is asyncio.current_task():
            return
        # Re-cancel instead of waiting for one cancel to land: a cancellation that arrives
        # while the loop is inside a nested await can be absorbed (py3.11 ``wait_for``), and
        # ``await task`` would then wait for a loop that never ends.
        for _ in range(20):
            task.cancel()
            done, _pending = await asyncio.wait({task}, timeout=0.25)
            if done:
                break
        else:
            logger.error("Actuation supervision task did not stop after 20 cancellations")
            return
        if not task.cancelled():
            task.exception()  # retrieved, so a late failure is not reported as never-awaited

    async def _supervise_loop(self) -> None:
        while True:
            # supervise_once swallows everything but cancellation: a failed cycle is a cycle
            # without a heartbeat, and the loop goes on so the next one can recover.
            await self.supervise_once()
            await asyncio.sleep(self.supervise_interval_s)

    async def supervise_once(self) -> str | None:
        """One self-check; fires the heartbeat only if it passed. ``None`` when it beat."""
        try:
            reason = await self._verify_actuation()
            if reason is None and self._heartbeat is not None:
                self._heartbeat()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # a self-check (or a heartbeat sink) that crashes has not passed
            reason = f"actuation self-check crashed: {_err(exc)}"
        previous, self._supervision_fault = self._supervision_fault, reason
        if reason != previous:
            self._touch()
            if reason is None:
                logger.warning("Actuation self-check recovered: heartbeat resumed")
            else:
                logger.error("Actuation self-check FAILED (no heartbeat): %s", reason)
        return reason

    async def _verify_actuation(self) -> str | None:
        return (
            self._hardware_fault()
            or self._deadman_fault()
            or self._safe_state_fault()
            or await self._read_back_outputs()
        )

    def _hardware_fault(self) -> str | None:
        relays = self.check_relays()
        if relays:
            return relays
        if self.i2c_fault:
            return f"servo bus fault: {self.i2c_fault}"
        faults = self._pca9685.write_faults
        if faults:
            detail = "; ".join(f"channel {ch}: {err}" for ch, err in sorted(faults.items()))
            return f"PCA9685 write failed ({detail})"
        return None

    def _deadman_fault(self) -> str | None:
        """A command hold that nothing is going to expire (the machine would keep driving)."""
        holds = (self._lever_deadline, self._throttle_deadline, self._blade_deadline)
        armed = [d for d in holds if d is not None]
        if not armed:
            return None
        task = self._deadman_task
        if task is None or task.done():
            return "a command hold is armed but the deadman task is not running"
        # An expiry waits for its neutral writes, which may take up to the safing timeout.
        grace = self.safing_write_timeout_s + self.supervise_interval_s
        late = time.monotonic() - min(armed)
        if late > grace:
            return f"command deadman is {late:.2f}s overdue (grace {grace:.2f}s)"
        return None

    def _safe_state_fault(self) -> str | None:
        """A stop whose outputs are not confirmed, or a latched E-stop not at the safe state."""
        if self._unconfirmed:
            return "stop not confirmed for: " + ", ".join(sorted(self._unconfirmed))
        if not estop_active():
            return None
        s = self._state
        unsafe = [
            name for name in ("left_lever", "right_lever", "throttle") if getattr(s, name) != 0.0
        ]
        if s.blade_engaged:
            unsafe.append("blade")
        if unsafe:
            return f"E-stop is latched but {', '.join(unsafe)} not at the safe state"
        return None

    async def _read_back_outputs(self) -> str | None:
        """The PCA9685 read-back, bounded; ``None`` when the chip holds what was written."""
        try:
            async with asyncio.timeout(self.safing_write_timeout_s):
                await self._pca9685.verify_outputs()
        except TimeoutError:
            return (
                f"PCA9685 read-back did not answer within {self.safing_write_timeout_s:g}s "
                "(the servo writer is stuck or the bus hangs)"
            )
        except PCA9685ResetError as reset:
            return await self._recover_from_brownout(reset)
        except Exception as exc:
            return f"PCA9685 read-back failed: {_err(exc)}"
        return None

    async def _recover_from_brownout(self, reset: PCA9685ResetError) -> str:
        """The servo board lost power (ruling R11): latch, set it up again, write it safe.

        The order is the point. The E-stop latches before the first ``await`` (and revokes the
        authorisation), so no motion command can land on the chip once it runs again; then the
        chip's set-up runs on the driver's writer thread (bounded like the read-back); then the
        safe outputs are written onto the set-up chip (blade off, levers neutral, throttle idle:
        a pulse written while the chip was still in its power-on state may not have landed).
        Returns the fault of this cycle: no heartbeat now, the next cycle verifies the chip. The
        latch stays until an operator clears it and authorises again.
        """
        why = f"servo board brown-out ({_err(reset)})"
        logger.critical("Actuation: %s; latching the E-stop and setting the board up again", why)
        await self.emergency_stop(BROWNOUT_SOURCE)
        try:
            async with asyncio.timeout(self.safing_write_timeout_s):
                await self._pca9685.reinitialize()
        except TimeoutError:
            return f"{why}; the set-up did not answer within {self.safing_write_timeout_s:g}s"
        except Exception as exc:
            return f"{why}; the set-up failed: {_err(exc)}"
        failed = await self.safe_stop(BROWNOUT_SOURCE)
        if failed:
            return f"{why}; set up again, but neutral is not confirmed for {', '.join(failed)}"
        logger.warning(
            "Actuation: the servo board is set up again at the safe outputs; the E-stop stays "
            "latched until an operator clears it and authorises again"
        )
        return f"{why}; set up again at the safe outputs, the E-stop stays latched"
