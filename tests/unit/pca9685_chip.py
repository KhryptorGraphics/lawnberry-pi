"""A PCA9685 register file behind a fake ``smbus2``, for the REAL ``PCA9685Driver`` (not a test).

The model follows the PCA9685 datasheet, not a bench measurement (confirm on the breakout, audit
M-28): the power-on values (MODE1 0x11 asleep, MODE2 0x04, PRE_SCALE 0x1E, every LEDn_OFF_H
0x10 FULL OFF), the MODE1 RESTART latch (SLEEP set while a channel runs latches it, writing 1
restarts the channels and clears it) and the auto-increment bit (with MODE1 AI clear, the bytes
of a block write all land in the register it started at).
"""

from __future__ import annotations

import sys
import types


class Chip:
    """A PCA9685 register file with datasheet MODE1 behaviour (power-on: asleep, FULL OFF)."""

    def __init__(self) -> None:
        self.regs = bytearray(256)
        self.mode1_writes: list[int] = []
        self.power_on()

    def power_on(self) -> None:
        """Every register at its power-on value: what a brown-out leaves behind."""
        self.regs[:] = bytes(256)
        self.regs[0x00] = 0x11  # MODE1: SLEEP, ALLCALL
        self.regs[0x01] = 0x04  # MODE2: OUTDRV
        self.regs[0xFE] = 0x1E  # PRE_SCALE: 200 Hz
        for ch in range(16):
            self.regs[0x06 + 4 * ch + 3] = 0x10  # LEDn_OFF_H: FULL OFF

    def channel_active(self) -> bool:
        return any(
            (self.regs[0x06 + 4 * c + 2] or (self.regs[0x06 + 4 * c + 3] & 0x0F))
            and not (self.regs[0x06 + 4 * c + 3] & 0x10)
            for c in range(16)
        )

    def write_mode1(self, value: int) -> None:
        self.mode1_writes.append(value)
        old = self.regs[0]
        latched = bool(old & 0x80)
        if value & 0x80:
            latched = False  # writing 1 to RESTART restarts the channels and clears the bit
        elif (value & 0x10) and not (old & 0x10) and self.channel_active():
            latched = True  # SLEEP set while a channel runs: halted until RESTART is written
        self.regs[0] = (value & 0x7F) | (0x80 if latched else 0)

    def running(self) -> bool:
        """Would pulses come out? (oscillator on and no restart pending; OE is not modelled)"""
        return not (self.regs[0] & 0x10) and not (self.regs[0] & 0x80)

    def pulse_ticks(self, channel: int) -> int | None:
        """The OFF tick count a channel emits, None while it is FULL OFF (no pulse)."""
        base = 0x06 + 4 * channel
        if self.regs[base + 3] & 0x10:
            return None
        return self.regs[base + 2] | ((self.regs[base + 3] & 0x0F) << 8)


def install(monkeypatch, chip: Chip) -> None:
    """Make ``smbus2.SMBus`` talk to ``chip``."""

    class Bus:
        def __init__(self, bus):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def write_byte_data(self, addr, reg, value):
            if reg == 0x00:
                chip.write_mode1(value)
            else:
                chip.regs[reg] = value

        def write_i2c_block_data(self, addr, reg, data):
            step = 1 if chip.regs[0] & 0x20 else 0  # MODE1 AI: the register pointer advances
            for i, byte in enumerate(data):
                chip.regs[reg + i * step] = byte

        def read_i2c_block_data(self, addr, reg, length):
            return list(chip.regs[reg : reg + length])

    module = types.ModuleType("smbus2")
    module.SMBus = Bus
    monkeypatch.setitem(sys.modules, "smbus2", module)
