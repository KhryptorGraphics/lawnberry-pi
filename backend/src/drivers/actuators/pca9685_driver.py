"""PCA9685 16-channel I2C PWM driver for the ride-on tractor's actuators.

Raw ``smbus2`` register access (already a project dependency), matching this
codebase's established precedent (``drivers/sensors/ina3221_driver.py``) of
talking to well-documented I2C parts directly rather than pulling in a vendor
library for a few dozen register writes.

Two distinct failure modes, handled deliberately differently:

- **Hardware absent at ``initialize()`` time** (SIM_MODE, or no PCA9685 wired
  up yet) is tolerated: ``_hw_ok`` stays ``False`` and ``set_pwm_us`` becomes a
  no-op, exactly like ``INA3221Driver`` degrades when its bus isn't present.
- **Hardware was present and a write fails afterward** (a mid-mission I2C bus
  fault) is *not* swallowed: ``set_pwm_us`` lets the exception propagate. The
  PCA9685 holds its last commanded pulse on I2C/host loss rather than failing
  safe on its own, so ``tractor_service.py``'s emergency-stop and
  command-failure paths depend on a real transport fault actually reaching
  them. Swallowing it here (as the previous RoboHAT-serial ``_send_pwm`` did)
  would make that escalation path unreachable dead code.

A write-only path cannot see a chip that reset after a brown-out (every
output FULL OFF, the oscillator asleep), a lost MODE1 or PRESCALE, or a read
path that died: ``verify_outputs`` reads them back on the same writer thread
(so it is ordered with the writes and a stuck writer shows as a read-back that
never returns), and ``initialize`` ends with the datasheet RESTART write. A
chip whose registers read back their power-on values is reported as a
brown-out (``PCA9685ResetError``) and ``reinitialize`` runs its set-up again.
The tractor's actuation self-check turns a failed read-back into an actuation
fault and decides when to set the chip up again (ruling R11); this driver only
makes the state observable and the set-up repeatable.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

from ...core.simulation import is_simulation_mode
from ..base import HardwareDriver

logger = logging.getLogger(__name__)


class PCA9685Error(RuntimeError):
    """Base of the read-back failures (a write failure keeps its transport error)."""


class PCA9685UnavailableError(PCA9685Error):
    """Off SIM the chip never answered ``initialize()``: there is nothing to read back."""


class PCA9685ReadbackError(PCA9685Error):
    """The chip does not hold what was written, or is not emitting pulses (``verify_outputs``)."""


class PCA9685ResetError(PCA9685ReadbackError):
    """The chip reads back in its power-on state: it lost power (a brown-out).

    Derived from the registers ``verify_outputs`` already reads, as nothing else on the bus says
    the board lost power: MODE1 at its power-on value (SLEEP set with auto-increment cleared, a
    pair this driver never writes) or PRESCALE at its power-on 0x1E while another rate is
    configured. Every output is FULL OFF and the oscillator asleep until the set-up runs again
    (``reinitialize``).
    """


class _SetUp(Future):
    """A writer-thread job that runs the chip set-up again (``reinitialize``)."""


@dataclass(slots=True)
class _Pca9685Config:
    address: int = 0x40  # datasheet default; override in config (0x40 collides with INA3221)
    bus: int = 1
    frequency_hz: float = 50.0  # standard RC servo/ESC PWM rate


class PCA9685Driver(HardwareDriver):
    """16-channel PCA9685 PWM driver addressed over I2C via smbus2."""

    _MODE1 = 0x00
    _MODE2 = 0x01
    _PRESCALE = 0xFE
    _LED0_ON_L = 0x06  # LED0_ON_L/ON_H/OFF_L/OFF_H, then +4 registers per channel

    _MODE1_RESTART = 0x80  # reads 1 while the channels are halted by a sleep; write 1 to restart
    _MODE1_EXTCLK = 0x40
    _MODE1_AUTOINCREMENT = 0x20
    _MODE1_SLEEP = 0x10
    _MODE2_OUTDRV = 0x04  # totem-pole output (vs. open-drain)

    _OSC_CLOCK_HZ = 25_000_000
    _TICKS_PER_PERIOD = 4096
    _POWER_ON_PRESCALE = 0x1E  # datasheet reset value of PRE_SCALE (200 Hz)

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config=config)
        cfg = config or {}
        base_cfg = _Pca9685Config()
        address = cfg.get("address", base_cfg.address)
        bus = cfg.get("bus", base_cfg.bus)
        frequency_hz = cfg.get("frequency_hz", base_cfg.frequency_hz)
        self._cfg = _Pca9685Config(
            address=int(address) if address is not None else base_cfg.address,
            bus=int(bus) if bus is not None else base_cfg.bus,
            frequency_hz=float(frequency_hz) if frequency_hz else base_cfg.frequency_hz,
        )
        # Tolerated-no-op until a real initialize() confirms the chip answers.
        self._hw_ok: bool = False
        # Why the chip is not usable after a real initialize(): None in SIM_MODE and once the
        # set-up succeeded. The tractor's servo_bus interlock reports it.
        self.unavailable_reason: str | None = None
        # ONE writer thread, so pulses reach the chip in order, and per channel
        # only the LATEST commanded pulse is written: the chip holds its last
        # pulse, so an older queued pulse must never land after a newer one.
        # A queued write cannot be cancelled by its caller (a stop that timed
        # out still lands when the bus recovers). The thread is a daemon: a
        # hung bus write must not keep the process from exiting.
        self._lock = threading.Lock()
        self._target: dict[int, int] = {}  # channel -> latest commanded pulse (us)
        self._queued: dict[int, Future] = {}  # channel -> its one pending write
        self._hold: dict[int, int] = {}  # channel -> safe pulse while a stop holds it
        # A job is a channel to write, a read-back Future (verify_outputs) or a set-up
        # (_SetUp, reinitialize).
        self._jobs: queue.SimpleQueue[int | Future] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._written: dict[int, int] = {}  # channel -> last pulse that reached the chip
        self._write_errors: dict[int, str] = {}  # channel -> why its last write failed
        self._readback: Future | None = None  # the one read-back queued or running
        self._setup: _SetUp | None = None  # the one set-up queued or running

    @property
    def write_faults(self) -> dict[int, str]:
        """``{channel: error}`` for each channel whose last write failed (until one succeeds)."""
        with self._lock:
            return dict(self._write_errors)

    def hold(self, channel: int, us: int) -> None:
        """Pin ``channel`` to the safe pulse ``us`` until ``release``. Synchronous.

        Supersedes a pulse that is still queued, and every later ``set_pwm_us``
        on the channel writes ``us`` whatever it asked for.
        """
        with self._lock:
            self._hold[channel] = us
            if channel in self._queued:
                self._target[channel] = us

    def release(self) -> None:
        """Drop every hold (the stop that set them was confirmed)."""
        with self._lock:
            self._hold.clear()

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if isinstance(job, Future):  # a read-back or a set-up, in order with the writes
                error: BaseException | None = None
                try:
                    if isinstance(job, _SetUp):
                        self._configure()
                    else:
                        self._read_back()
                except BaseException as exc:  # noqa: B036 - handed to the waiting callers
                    error = exc
                with self._lock:  # before the result: a later caller must queue a fresh one
                    if self._readback is job:
                        self._readback = None
                    if self._setup is job:
                        self._setup = None
                if not job.set_running_or_notify_cancel():
                    continue
                if error is not None:
                    job.set_exception(error)
                else:
                    job.set_result(None)
                continue
            channel = job
            with self._lock:
                fut = self._queued.pop(channel)
                us = self._target[channel]
            try:
                self._write(channel, us)
            except BaseException as exc:  # noqa: B036 - handed to the waiting callers
                with self._lock:
                    self._write_errors[channel] = f"{type(exc).__name__}: {exc}"
                fut.set_exception(exc)
            else:
                with self._lock:
                    self._written[channel] = us
                    self._write_errors.pop(channel, None)
                fut.set_result(us)

    def _ensure_writer(self) -> None:
        """Start the writer thread (call with ``_lock`` held)."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="pca9685-writer", daemon=True)
            self._thread.start()

    def _write(self, channel: int, us: int) -> None:
        from smbus2 import SMBus  # type: ignore

        on, off = self._ticks_for_us(us)
        with SMBus(self._cfg.bus) as bus:
            bus.write_i2c_block_data(
                self._cfg.address,
                self._LED0_ON_L + 4 * channel,
                [on & 0xFF, (on >> 8) & 0xFF, off & 0xFF, (off >> 8) & 0xFF],
            )

    def _prescale(self) -> int:
        """PRESCALE register value for the configured PWM frequency (pure)."""
        prescale = round(self._OSC_CLOCK_HZ / (self._TICKS_PER_PERIOD * self._cfg.frequency_hz)) - 1
        return max(3, min(255, int(prescale)))

    def _ticks_for_us(self, us: int) -> tuple[int, int]:
        """Map a pulse width in microseconds to (on_tick, off_tick) (pure).

        Every channel starts its pulse at tick 0 (``on``); ``off`` is the
        fraction of the PWM period the pulse stays high, clamped to the
        12-bit tick range.
        """
        period_us = 1_000_000.0 / self._cfg.frequency_hz
        off = int(round((max(0, us) / period_us) * self._TICKS_PER_PERIOD))
        off = max(0, min(self._TICKS_PER_PERIOD - 1, off))
        return 0, off

    def _configure(self) -> None:
        """The datasheet set-up of the chip: PWM rate, totem-pole outputs, auto-increment, RESTART.

        Blocking bus I/O, writing no pulse: ``initialize`` runs it in a worker thread and
        ``reinitialize`` on the writer thread.
        """
        from smbus2 import SMBus  # type: ignore

        prescale = self._prescale()
        with SMBus(self._cfg.bus) as bus:
            # Sleep + enable register auto-increment so the 4-byte
            # ON/OFF block writes in set_pwm_us land in one transaction.
            sleep_and_ai = self._MODE1_SLEEP | self._MODE1_AUTOINCREMENT
            bus.write_byte_data(self._cfg.address, self._MODE1, sleep_and_ai)
            bus.write_byte_data(self._cfg.address, self._PRESCALE, prescale)
            bus.write_byte_data(self._cfg.address, self._MODE2, self._MODE2_OUTDRV)
            bus.write_byte_data(self._cfg.address, self._MODE1, self._MODE1_AUTOINCREMENT)
            time.sleep(0.0005)  # datasheet: >=500us after waking before further writes
            # Datasheet restart sequence (7.3.1.1), last step: write 1 to RESTART. On a
            # chip that kept running through a backend restart, the sleep above latched
            # RESTART and halted every channel until this write; on a fresh chip it is
            # harmless. The bit clears itself, so MODE1 then reads AUTOINCREMENT only.
            bus.write_byte_data(
                self._cfg.address,
                self._MODE1,
                self._MODE1_AUTOINCREMENT | self._MODE1_RESTART,
            )

    async def initialize(self) -> None:  # noqa: D401
        self.initialized = True
        self._hw_ok = False
        self.unavailable_reason = None
        if is_simulation_mode():
            return
        try:
            await asyncio.to_thread(self._configure)
            self._hw_ok = True
        except Exception as exc:
            # Absent board, no I2C bus on this host, SIM off-device, etc.:
            # tolerated — degrade to no-op, matching INA3221Driver's pattern.
            logger.warning(
                "PCA9685 not available at %#x (bus %d): %s; actuation calls will no-op",
                self._cfg.address,
                self._cfg.bus,
                exc,
            )
            self._hw_ok = False
            self.unavailable_reason = (
                f"the PCA9685 at {self._cfg.address:#04x} on I2C bus {self._cfg.bus} did not "
                f"answer its set-up ({type(exc).__name__}: {exc})"
            )

    async def start(self) -> None:  # noqa: D401
        self.running = True

    async def stop(self) -> None:  # noqa: D401
        self.running = False

    async def health_check(self) -> dict[str, Any]:  # noqa: D401
        return {
            "driver": "pca9685",
            "initialized": self.initialized,
            "running": self.running,
            "hardware_ok": self._hw_ok,
            "address": hex(self._cfg.address),
            "bus": self._cfg.bus,
            "frequency_hz": self._cfg.frequency_hz,
            "simulation": is_simulation_mode(),
        }

    async def set_pwm_us(self, channel: int, us: int) -> int:
        """Command one channel's pulse width in microseconds; returns the pulse written.

        That is ``us``, unless a newer command for the channel arrived before
        this one reached the bus, or the channel is held (``hold``).

        No-ops if the chip was never confirmed present (SIM_MODE or absent at
        ``initialize()``). Once hardware has been confirmed present, a write
        failure is deliberately left to propagate — see module docstring.
        Cancelling the caller does not cancel the write.
        """
        if not 0 <= channel <= 15:
            raise ValueError(f"PCA9685 channel out of range 0-15: {channel}")
        with self._lock:
            us = self._hold.get(channel, us)
            if not self._hw_ok:
                return us
            self._target[channel] = us
            fut = self._queued.get(channel)
            if fut is None:
                fut = self._queued[channel] = Future()
                self._jobs.put(channel)
            self._ensure_writer()
        write = asyncio.wrap_future(fut)
        write.add_done_callback(lambda f: f.cancelled() or f.exception())  # never "unretrieved"
        # Deliberately unguarded: a fault here must reach the caller.
        return await asyncio.shield(write)

    async def verify_outputs(self) -> None:
        """Read the chip back: it runs, and every channel holds the last pulse written to it.

        Checks MODE1 (no SLEEP, no pending RESTART, no EXTCLK, auto-increment kept), PRESCALE
        (the configured PWM rate) and the LEDn registers of every channel this driver has
        written (a FULL ON / FULL OFF flag is never a pulse). It reads only, on the writer
        thread, so it is ordered with the writes and never races one; a writer stuck in a bus
        write leaves it waiting (the caller bounds it). Callers that time out share the one
        queued read-back instead of queuing more.

        SIM_MODE has no chip: a simulated success. Off SIM it raises
        :class:`PCA9685UnavailableError` (the chip never answered ``initialize``), the transport
        error (the bus failed), :class:`PCA9685ResetError` (the registers read back their
        power-on values: a brown-out) or :class:`PCA9685ReadbackError`. The OE pin is not
        observable over I2C. Register decoding follows the datasheet and is exercised only
        against a fake ``smbus2``; bench-confirm on the real breakout.
        """
        with self._lock:
            if not self._hw_ok:
                if is_simulation_mode():
                    return
                raise PCA9685UnavailableError(
                    f"PCA9685 at {self._cfg.address:#x} (bus {self._cfg.bus}) is not initialised: "
                    "nothing to read back"
                )
            fut = self._readback
            if fut is None:
                fut = self._readback = Future()
                self._jobs.put(fut)
            self._ensure_writer()
        check = asyncio.wrap_future(fut)
        check.add_done_callback(lambda f: f.cancelled() or f.exception())  # never "unretrieved"
        await asyncio.shield(check)

    async def reinitialize(self) -> None:
        """Run the set-up again on a chip that lost it (:class:`PCA9685ResetError`).

        Queued on the writer thread like a read-back, so it is ordered with the pulse writes: a
        write queued after it reaches a configured chip. Only the configuration comes back (PWM
        rate, totem-pole outputs, auto-increment, RESTART) and no pulse is written: a reset left
        every channel FULL OFF, and ``verify_outputs`` keeps failing until the caller has
        written each channel's pulse again. Callers that time out share the one queued set-up.
        SIM_MODE has no chip: nothing to do.
        """
        with self._lock:
            if not self._hw_ok:
                if is_simulation_mode():
                    return
                raise PCA9685UnavailableError(
                    f"PCA9685 at {self._cfg.address:#x} (bus {self._cfg.bus}) is not initialised: "
                    "nothing to set up again"
                )
            fut = self._setup
            if fut is None:
                fut = self._setup = _SetUp()
                self._jobs.put(fut)
            self._ensure_writer()
        job = asyncio.wrap_future(fut)
        job.add_done_callback(lambda f: f.cancelled() or f.exception())  # never "unretrieved"
        await asyncio.shield(job)

    def _read_back(self) -> None:
        """The register read-back (writer thread only; ``_written`` cannot change meanwhile)."""
        from smbus2 import SMBus  # type: ignore

        addr = self._cfg.address
        with SMBus(self._cfg.bus) as bus:
            mode1 = int(bus.read_i2c_block_data(addr, self._MODE1, 1)[0]) & 0xFF
            prescale = int(bus.read_i2c_block_data(addr, self._PRESCALE, 1)[0]) & 0xFF
            leds = {
                ch: list(bus.read_i2c_block_data(addr, self._LED0_ON_L + 4 * ch, 4))
                for ch in sorted(self._written)
            }
        # The power-on state first (a brown-out), so it is not reported as one more MODE1 or
        # PRESCALE fault: MODE1 asleep with auto-increment cleared (power-on 0x11; this driver
        # never writes that pair), or PRESCALE back at its power-on 0x1E (another rate is set).
        power_on_bits = self._MODE1_SLEEP | self._MODE1_AUTOINCREMENT
        if mode1 & power_on_bits == self._MODE1_SLEEP or (
            prescale == self._POWER_ON_PRESCALE != self._prescale()
        ):
            raise PCA9685ResetError(
                f"PCA9685 reads back its power-on state (MODE1 {mode1:#04x}, PRESCALE "
                f"{prescale:#04x}): it lost power (a brown-out), every output is FULL OFF "
                "and the oscillator asleep until it is set up again"
            )
        # MODE1 bits 7:4 = RESTART, EXTCLK, AI, SLEEP: only auto-increment may be set (bits
        # 3:0 are SUB1-3 / ALLCALL, which do not stop an output).
        if mode1 & 0xF0 != self._MODE1_AUTOINCREMENT:
            raise PCA9685ReadbackError(self._mode1_fault(mode1))
        if prescale != self._prescale():
            raise PCA9685ReadbackError(
                f"PCA9685 PRESCALE is {prescale:#04x} but {self._prescale():#04x} "
                f"({self._cfg.frequency_hz:g} Hz) was configured: the PWM rate changed"
            )
        for channel, raw in leds.items():
            us = self._written[channel]
            on, off = self._ticks_for_us(us)
            # Bit 4 of a high byte is FULL ON / FULL OFF, bits 3:0 count[11:8]; bits 7:5 are
            # reserved. A set FULL flag therefore never equals the expected high byte.
            expected = (on & 0xFF, (on >> 8) & 0x1F, off & 0xFF, (off >> 8) & 0x1F)
            if len(raw) != 4:
                raise PCA9685ReadbackError(
                    f"PCA9685 channel {channel}: read {len(raw)} bytes, expected 4"
                )
            got = (raw[0] & 0xFF, raw[1] & 0x1F, raw[2] & 0xFF, raw[3] & 0x1F)
            if got != expected:
                raise PCA9685ReadbackError(
                    f"PCA9685 channel {channel} holds {got} but {us} us ({expected}) was "
                    "written: the chip reset or the register was overwritten"
                )

    def _mode1_fault(self, mode1: int) -> str:
        """Why a MODE1 value that is not exactly 'running, auto-increment' stops the outputs."""
        problems = []
        if mode1 & self._MODE1_SLEEP:
            problems.append("SLEEP set: the oscillator is off, no pulse is emitted")
        if mode1 & self._MODE1_RESTART:
            problems.append("RESTART pending: the channels are halted until RESTART is written")
        if mode1 & self._MODE1_EXTCLK:
            problems.append("EXTCLK set: the chip waits for an external clock")
        if not mode1 & self._MODE1_AUTOINCREMENT:
            problems.append("auto-increment lost: the 4-byte pulse writes no longer land")
        return f"PCA9685 MODE1 is {mode1:#04x}: " + "; ".join(problems)


__all__ = [
    "PCA9685Driver",
    "PCA9685Error",
    "PCA9685ReadbackError",
    "PCA9685ResetError",
    "PCA9685UnavailableError",
]
