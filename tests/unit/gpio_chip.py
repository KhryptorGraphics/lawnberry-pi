"""A GPIO chip behind a fake ``lgpio``, for the REAL ``RelayActuator`` (not a test).

Like the library it raises on every failure. Each step can be made to fail on cue: ``busy`` pins
cannot be claimed, ``dead`` pins cannot be written, ``stuck`` pins keep their level.
"""

from __future__ import annotations

import sys
import types


class GpioError(Exception):
    """Stands for ``lgpio.error``."""


class GpioChip:
    def __init__(self, label: str = "pinctrl-rp1") -> None:
        self.label = label
        self.levels: dict[int, int] = {}  # claimed pins only
        self.writes: list[tuple[int, int]] = []
        self.busy: set[int] = set()
        self.dead: set[int] = set()
        self.stuck: set[int] = set()

    def install(self, monkeypatch) -> GpioChip:
        module = types.ModuleType("lgpio")
        for name in (
            "gpiochip_open",
            "gpiochip_close",
            "gpio_get_chip_info",
            "gpio_claim_output",
            "gpio_write",
            "gpio_read",
        ):
            setattr(module, name, getattr(self, name))
        monkeypatch.setitem(sys.modules, "lgpio", module)
        return self

    def gpiochip_open(self, number: int) -> int:
        return number

    def gpiochip_close(self, handle: int) -> int:
        return 0

    def gpio_get_chip_info(self, handle: int) -> list:
        return [0, 54, f"gpiochip{handle}", self.label]

    def gpio_claim_output(self, handle: int, gpio: int, level: int = 0, flags: int = 0) -> int:
        if gpio in self.busy:
            raise GpioError("'GPIO busy'")
        self.levels[gpio] = level
        return 0

    def gpio_write(self, handle: int, gpio: int, level: int) -> int:
        if gpio in self.dead:
            raise GpioError("'GPIO write failed'")
        self.writes.append((gpio, level))
        if gpio not in self.stuck:
            self.levels[gpio] = level
        return 0

    def gpio_read(self, handle: int, gpio: int) -> int:
        return self.levels[gpio]
