"""PCA9685 read-back covers the registers that decide whether ANY pulse is emitted.

Ported from the finish line (F08: BL-07, S-1, P01/P02/P06/P07). ``verify_outputs`` must fail with
MODE1 SLEEP set, PRESCALE changed or a restart pending, not only with a wrong LEDn pulse; a backend
restart against a chip that kept running latched RESTART and halted every channel until the
initialise wrote RESTART; the FULL ON / FULL OFF flag bits are tested with intact counts.

The chip model follows the PCA9685 datasheet MODE1 semantics (SLEEP set while a channel is active
latches RESTART, reading shows it, writing 1 to it restarts the channels and clears it). That is
datasheet knowledge, NOT a bench measurement: confirm on the breakout (audit M-28).
"""

from __future__ import annotations

import pytest
from pca9685_chip import Chip, install

from backend.src.drivers.actuators.pca9685_driver import (
    PCA9685Driver,
    PCA9685ReadbackError,
    PCA9685ResetError,
)


@pytest.fixture
def chip(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "0")
    monkeypatch.setattr(
        "backend.src.drivers.actuators.pca9685_driver.is_simulation_mode", lambda: False
    )
    c = Chip()
    install(monkeypatch, c)
    return c


async def ready(chip: Chip) -> PCA9685Driver:
    driver = PCA9685Driver({"address": 0x41})
    await driver.initialize()
    assert driver._hw_ok
    await driver.set_pwm_us(0, 1500)
    await driver.verify_outputs()  # the baseline passes
    return driver


# ----------------------------------------------------------------------------- BL-07


async def test_the_readback_catches_a_chip_that_went_to_sleep_behind_our_back(chip):
    driver = await ready(chip)
    chip.regs[0] |= 0x10  # SLEEP: the LED registers still hold 1500 us, no pulse is emitted
    with pytest.raises(PCA9685ReadbackError, match="SLEEP set"):
        await driver.verify_outputs()


async def test_the_readback_catches_a_changed_pwm_rate(chip):
    driver = await ready(chip)
    chip.regs[0xFE] = 0x1E  # 200 Hz instead of the configured 50 Hz
    with pytest.raises(PCA9685ReadbackError, match="PRESCALE"):
        await driver.verify_outputs()


async def test_the_readback_catches_a_pending_restart_a_lost_autoincrement_and_extclk(chip):
    driver = await ready(chip)
    saved = chip.regs[0]
    for bits, needle in ((saved | 0x80, "RESTART pending"), (saved | 0x40, "EXTCLK")):
        chip.regs[0] = bits
        with pytest.raises(PCA9685ReadbackError, match=needle):
            await driver.verify_outputs()
    chip.regs[0] = saved & ~0x20
    with pytest.raises(PCA9685ReadbackError, match="auto-increment lost"):
        await driver.verify_outputs()
    chip.regs[0] = saved
    await driver.verify_outputs()


# ------------------------------------------------------------------ SUSPECTED S-1 (restart)


async def test_a_backend_restart_against_a_running_chip_restarts_its_channels(chip):
    first = await ready(chip)
    assert chip.running() and first is not None

    chip.mode1_writes.clear()
    second = PCA9685Driver({"address": 0x41})
    await second.initialize()  # the chip kept running: this is a second process bring-up
    await second.set_pwm_us(0, 1500)

    assert chip.running(), "the sleep latched RESTART; without the final RESTART write no pulses"
    assert chip.mode1_writes[-1] & 0x80, "the datasheet restart sequence ends with RESTART = 1"
    await second.verify_outputs()


async def test_a_pending_restart_is_what_the_readback_reports_when_the_restart_never_came(chip):
    driver = await ready(chip)
    chip.write_mode1(0x30)  # a stray sleep of a running chip latches RESTART
    chip.write_mode1(0x20)  # and waking it does not restart the channels
    assert not chip.running()
    with pytest.raises(PCA9685ReadbackError, match="RESTART pending"):
        await driver.verify_outputs()


# ------------------------------------------------- P01 / P02 / P07: the FULL ON / FULL OFF flags


@pytest.mark.parametrize(
    ("on_h", "off_h"),
    [(0x10, 0x00), (0x00, 0x10), (0x10, 0x10)],
    ids=["full_on", "full_off", "both"],
)
async def test_a_full_flag_with_intact_counts_is_not_the_commanded_pulse(chip, on_h, off_h):
    driver = await ready(chip)
    base = 0x06  # channel 0: ON_L, ON_H, OFF_L, OFF_H
    counts_on_h, counts_off_h = chip.regs[base + 1], chip.regs[base + 3]
    chip.regs[base + 1] = counts_on_h | on_h
    chip.regs[base + 3] = counts_off_h | off_h

    with pytest.raises(PCA9685ReadbackError, match="channel 0 holds"):
        await driver.verify_outputs()

    chip.regs[base + 1], chip.regs[base + 3] = counts_on_h, counts_off_h
    await driver.verify_outputs()


# ------------------------------------------------------------------------ P06: MODE2 output drive


@pytest.mark.parametrize("left", [0x00, 0x10, 0x14], ids=["open-drain", "inverted", "both"])
async def test_initialize_puts_the_outputs_back_to_totem_pole_whatever_the_chip_was_left_in(
    chip, left
):
    """P06: the MODE2 write was never asserted. A chip that kept its registers across a backend
    restart (or came from another program) may be open-drain or inverted: every servo pulse would
    then be wrong although MODE1, PRESCALE and the LED registers all read back as expected."""
    chip.regs[0x01] = left  # MODE2: OUTDRV (0x04) clear = open-drain, INVRT (0x10) = inverted

    driver = PCA9685Driver({"address": 0x41})
    await driver.initialize()

    assert driver._hw_ok
    assert chip.regs[0x01] == 0x04, "totem-pole, not inverted"


# ------------------------------------------------------------------- R11: a brown-out


async def test_a_brown_out_reads_back_as_a_reset_and_reinitialize_sets_the_chip_up_again(chip):
    """R11: the power-on registers are the brown-out; the set-up runs again without a restart.
    Nothing comes back by itself: the pulses are written again by the caller."""
    driver = await ready(chip)
    chip.power_on()  # the board lost power: every register at its power-on value
    with pytest.raises(PCA9685ResetError, match="power-on state"):
        await driver.verify_outputs()
    assert not chip.running()

    await driver.reinitialize()
    assert chip.running() and chip.regs[0xFE] == 0x79 and chip.regs[0x01] == 0x04
    with pytest.raises(PCA9685ReadbackError, match="channel 0 holds") as still:
        await driver.verify_outputs()  # set up again, but no pulse has been written yet
    assert not isinstance(still.value, PCA9685ResetError)
    assert chip.pulse_ticks(0) is None, "FULL OFF until a pulse is written"

    await driver.set_pwm_us(0, 1500)
    await driver.verify_outputs()
    assert chip.pulse_ticks(0) == 307


@pytest.mark.parametrize(
    ("mode1", "prescale", "reset"),
    [
        (0x11, 0x1E, True),  # everything at its power-on value
        (0x10, 0x79, True),  # MODE1 asleep with auto-increment cleared
        (0x20, 0x1E, True),  # PRESCALE back at its power-on 0x1E
        (0x30, 0x79, False),  # a sleep this driver could have written: not a power-on
        (0xA0, 0x79, False),  # a pending restart
        (0x20, 0x50, False),  # another rate, not the power-on one
    ],
)
async def test_only_the_power_on_registers_are_reported_as_a_brown_out(
    chip, mode1, prescale, reset
):
    driver = await ready(chip)
    chip.regs[0x00], chip.regs[0xFE] = mode1, prescale
    with pytest.raises(PCA9685ReadbackError) as caught:
        await driver.verify_outputs()
    assert isinstance(caught.value, PCA9685ResetError) is reset
