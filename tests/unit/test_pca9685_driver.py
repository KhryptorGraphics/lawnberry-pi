"""Unit tests for the PCA9685 I2C PWM driver (ride-on tractor actuation).

Covers the pure microsecond<->tick math and, critically, the two distinct
failure-mode behaviors the driver must get right: hardware absent at
``initialize()`` is a tolerated no-op, but a write failure on hardware that
was already confirmed present must propagate (see the driver's module
docstring for why: swallowing it would make the tractor's emergency-stop
escalation path unreachable dead code). Then the read-back the tractor's
actuation self-check relies on (``verify_outputs``): it sees a chip that
reset, a register overwritten behind our back and a dead read path, runs on
the writer thread so a stuck writer cannot be mistaken for a healthy chip,
and never changes an output.
"""

from __future__ import annotations

import sys
import types

import pytest

from backend.src.drivers.actuators.pca9685_driver import (
    PCA9685Driver,
    PCA9685ReadbackError,
    PCA9685UnavailableError,
)


def _install_fake_smbus2(monkeypatch, *, fail_write: bool = False):
    """Inject a fake smbus2 module (mirrors tests/unit/test_sensor_presence.py).

    The ``initialize()`` setup sequence (MODE1/PRESCALE/MODE2 byte writes)
    always succeeds; the 4-byte block write ``set_pwm_us`` issues fails iff
    ``fail_write`` is True, simulating a mid-mission bus fault.
    """

    class _FakeSMBus:
        last_write: tuple | None = None

        def __init__(self, bus):
            self.bus = bus

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def write_byte_data(self, addr, reg, val):
            pass

        def write_i2c_block_data(self, addr, reg, data):
            if fail_write:
                raise OSError(121, "Remote I/O error")
            _FakeSMBus.last_write = (addr, reg, data)

    mod = types.ModuleType("smbus2")
    mod.SMBus = _FakeSMBus
    monkeypatch.setitem(sys.modules, "smbus2", mod)
    return _FakeSMBus


def _force_real(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "0")
    monkeypatch.setattr(
        "backend.src.drivers.actuators.pca9685_driver.is_simulation_mode", lambda: False
    )


# ------------------------------ pure µs/tick math ------------------------------


def test_ticks_for_us_maps_pulse_width_at_50hz():
    d = PCA9685Driver({"frequency_hz": 50})
    assert d._ticks_for_us(1000) == (0, 205)
    assert d._ticks_for_us(1500) == (0, 307)
    assert d._ticks_for_us(2000) == (0, 410)


def test_ticks_for_us_clamps_to_12bit_range():
    d = PCA9685Driver({"frequency_hz": 50})
    assert d._ticks_for_us(-500) == (0, 0)
    assert d._ticks_for_us(1_000_000) == (0, 4095)


def test_prescale_matches_datasheet_formula_at_50hz():
    d = PCA9685Driver({"frequency_hz": 50})
    assert d._prescale() == 121


# ------------------------------ channel validation ------------------------------


@pytest.mark.asyncio
async def test_set_pwm_us_rejects_out_of_range_channel():
    d = PCA9685Driver({})
    await d.initialize()  # SIM_MODE=1 under the test runner -> tolerated no-op
    with pytest.raises(ValueError):
        await d.set_pwm_us(16, 1500)
    with pytest.raises(ValueError):
        await d.set_pwm_us(-1, 1500)


# ------------------------- the two-failure-mode distinction -------------------------


@pytest.mark.asyncio
async def test_hardware_absent_at_init_is_a_tolerated_noop(monkeypatch):
    """SIM_MODE (or no board wired): initialize() succeeds, set_pwm_us() no-ops."""
    d = PCA9685Driver({})
    await d.initialize()
    assert d.initialized is True
    assert d._hw_ok is False

    class _ExplodingSMBus:
        def __init__(self, *a, **k):
            raise AssertionError("SMBus must not be touched while hardware is absent")

    mod = types.ModuleType("smbus2")
    mod.SMBus = _ExplodingSMBus
    monkeypatch.setitem(sys.modules, "smbus2", mod)

    await d.set_pwm_us(0, 1500)  # must not raise, must not touch smbus2


@pytest.mark.asyncio
async def test_initialize_without_smbus2_degrades_gracefully(monkeypatch):
    """No smbus2 / no I2C bus at all: initialize() tolerates, doesn't raise."""
    _force_real(monkeypatch)
    monkeypatch.setitem(sys.modules, "smbus2", None)  # import raises ImportError
    d = PCA9685Driver({})
    await d.initialize()  # must not raise
    assert d.initialized is True
    assert d._hw_ok is False


@pytest.mark.asyncio
async def test_hardware_present_then_write_fails_propagates(monkeypatch):
    """A mid-mission bus fault on hardware confirmed present must propagate,
    not be swallowed -- this is what lets tractor_service's emergency_stop
    (and the normal command path) see a real transport failure."""
    _force_real(monkeypatch)
    _install_fake_smbus2(monkeypatch, fail_write=True)
    d = PCA9685Driver({})
    await d.initialize()
    assert d._hw_ok is True  # hardware confirmed present during initialize()

    with pytest.raises(OSError):
        await d.set_pwm_us(0, 1500)


@pytest.mark.asyncio
async def test_hardware_present_write_succeeds(monkeypatch):
    """Happy path: confirm the expected channel register + byte count."""
    _force_real(monkeypatch)
    fake_cls = _install_fake_smbus2(monkeypatch, fail_write=False)
    d = PCA9685Driver({"address": 0x41})
    await d.initialize()
    await d.set_pwm_us(2, 1500)

    addr, reg, data = fake_cls.last_write
    assert addr == 0x41
    assert reg == 0x06 + 4 * 2  # LED0_ON_L + 4 * channel
    assert len(data) == 4


async def test_pulses_reach_the_chip_in_the_order_commanded_even_if_the_caller_is_cancelled(
    monkeypatch,
):
    """The chip holds its last pulse: a cancelled motion write must not land after the
    neutral that stopped it. A write that already runs in its thread cannot be stopped."""
    import asyncio
    import threading

    _force_real(monkeypatch)
    fake = _install_fake_smbus2(monkeypatch)
    order: list[list[int]] = []
    release = threading.Event()

    def slow_write(self, addr, reg, data):
        if not order:
            release.wait(2)  # the motion pulse is slow on the bus
        order.append(data)

    monkeypatch.setattr(fake, "write_i2c_block_data", slow_write)
    driver = PCA9685Driver({})
    await driver.initialize()

    motion = asyncio.create_task(driver.set_pwm_us(0, 1900))
    await asyncio.sleep(0.05)  # its thread is inside the bus write
    motion.cancel()  # the mission task was stopped ...
    neutral = asyncio.create_task(driver.set_pwm_us(0, 1500))  # ... and neutral is commanded
    await asyncio.sleep(0.05)
    release.set()
    await neutral
    assert [driver._ticks_for_us(us)[1] for us in (1900, 1500)] == [
        d[2] | d[3] << 8 for d in order
    ]  # neutral is the LAST pulse the chip received


# ------------------------- read-back (the watchdog's actuation evidence) -------------------------


def _install_register_file_smbus2(monkeypatch):
    """Fake smbus2 with a register file behind the block reads and writes."""
    regs = bytearray(256)
    faults = types.SimpleNamespace(read=False, write=False, reads=0)

    class _Bus:
        def __init__(self, bus):
            self.bus = bus

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def write_byte_data(self, addr, reg, val):
            if reg == 0x00:
                val &= 0x7F  # MODE1 bit 7 RESTART: writing 1 restarts and the bit clears itself
            regs[reg] = val

        def write_i2c_block_data(self, addr, reg, data):
            if faults.write:
                raise OSError(121, "Remote I/O error")
            for i, byte in enumerate(data):
                regs[reg + i] = byte

        def read_i2c_block_data(self, addr, reg, length):
            faults.reads += 1
            if faults.read:
                raise OSError(5, "Input/output error")
            return list(regs[reg : reg + length])

    mod = types.ModuleType("smbus2")
    mod.SMBus = _Bus
    monkeypatch.setitem(sys.modules, "smbus2", mod)
    return regs, faults


async def _ready_driver(monkeypatch):
    _force_real(monkeypatch)
    regs, faults = _install_register_file_smbus2(monkeypatch)
    d = PCA9685Driver({})
    await d.initialize()
    assert d._hw_ok
    return d, regs, faults


async def test_verify_outputs_accepts_exactly_what_was_written(monkeypatch):
    d, _regs, _faults = await _ready_driver(monkeypatch)
    for channel, us in ((0, 1000), (0, 1500), (2, 1950), (1, 2000), (15, 1234)):
        await d.set_pwm_us(channel, us)
        await d.verify_outputs()  # must not raise


async def test_verify_outputs_detects_a_register_overwritten_behind_our_back(monkeypatch):
    d, regs, _faults = await _ready_driver(monkeypatch)
    await d.set_pwm_us(0, 1500)
    on, off = d._ticks_for_us(1600)
    regs[d._LED0_ON_L + 2] = off & 0xFF  # another program wrote 1600 us
    with pytest.raises(PCA9685ReadbackError, match="channel 0 holds"):
        await d.verify_outputs()


async def test_verify_outputs_detects_a_chip_reset_and_a_stuck_on_output(monkeypatch):
    """After a brown-out the outputs are FULL OFF (LEDn_OFF_H bit 4); a write-only keepalive
    cannot see that, the read-back does. FULL ON is a fault too."""
    d, regs, _faults = await _ready_driver(monkeypatch)
    await d.set_pwm_us(0, 1500)
    base = d._LED0_ON_L

    regs[base : base + 4] = bytes([0x00, 0x00, 0x00, 0x10])  # power-on state: FULL OFF
    with pytest.raises(PCA9685ReadbackError):
        await d.verify_outputs()

    regs[base : base + 4] = bytes([0x00, 0x10, 0x00, 0x00])  # FULL ON
    with pytest.raises(PCA9685ReadbackError):
        await d.verify_outputs()


async def test_verify_outputs_masks_reserved_bits_only(monkeypatch):
    d, regs, _faults = await _ready_driver(monkeypatch)
    await d.set_pwm_us(3, 1500)
    regs[d._LED0_ON_L + 4 * 3 + 3] |= 0xE0  # reserved bits 7:5 read back as noise
    await d.verify_outputs()  # still matches


async def test_verify_outputs_propagates_a_read_failure_and_never_writes(monkeypatch):
    d, regs, faults = await _ready_driver(monkeypatch)
    await d.set_pwm_us(0, 1500)
    before = bytes(regs)
    faults.read = True
    with pytest.raises(OSError, match="Input/output error"):
        await d.verify_outputs()
    assert bytes(regs) == before, "verifying must not change an output"
    assert d.write_faults == {}, "a read failure is not a write fault"


async def test_verify_outputs_is_simulated_in_sim_mode_and_refuses_an_absent_chip(monkeypatch):
    d = PCA9685Driver({})
    await d.verify_outputs()  # SIM_MODE: no chip by design, simulated success
    _force_real(monkeypatch)
    with pytest.raises(PCA9685UnavailableError, match="not initialised"):
        await d.verify_outputs()


async def test_a_write_fault_is_recorded_per_channel_until_a_write_succeeds(monkeypatch):
    d, _regs, faults = await _ready_driver(monkeypatch)
    faults.write = True
    with pytest.raises(OSError):
        await d.set_pwm_us(1, 1500)
    assert set(d.write_faults) == {1} and "Remote I/O error" in d.write_faults[1]
    faults.write = False
    await d.set_pwm_us(1, 1500)
    assert d.write_faults == {}


async def test_the_read_back_waits_behind_a_stuck_write_and_callers_share_one(monkeypatch):
    """The read-back runs on the writer thread: a writer stuck in a bus write leaves it
    unanswered (the caller's timeout is the alarm), and callers that gave up do not pile up
    read-backs behind the stuck write."""
    import asyncio
    import threading

    d, _regs, faults = await _ready_driver(monkeypatch)
    await d.set_pwm_us(0, 1500)
    release = threading.Event()
    real = sys.modules["smbus2"].SMBus.write_i2c_block_data

    def stuck(self, addr, reg, data):
        release.wait(5)
        real(self, addr, reg, data)

    monkeypatch.setattr(sys.modules["smbus2"].SMBus, "write_i2c_block_data", stuck)
    write = asyncio.ensure_future(d.set_pwm_us(0, 1600))
    await asyncio.sleep(0.05)  # the writer thread is inside the stuck write
    reads = faults.reads
    for _ in range(3):
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(d.verify_outputs(), timeout=0.05)
    assert faults.reads == reads, "nothing was read while the writer was stuck"

    release.set()
    await write
    await d.verify_outputs()
    # One read-back is three reads (MODE1, PRESCALE, channel 0); three queued ones plus the
    # last call would be twelve.
    assert faults.reads - reads <= 6, "the callers that timed out shared one read-back"
