"""Wiring the tractor service must be honest about: unassigned relay pins, a disabled I2C bus.

- The relay GPIO numbers are an open owner decision (docs/tractor-platform.md, "Open
  decisions"): the earlier placeholders collided with the HaLow card (GPIO 5 is its RESET
  line). An unassigned pin gets ``UnassignedRelay``, which never opens a GPIO: off is
  accepted (so every stop still confirms), on is refused. In simulation no GPIO exists, so
  there it only tracks state, exactly as ``RelayActuator`` does off-device.
- The servo board and the power monitor are configured on an I2C bus that may not exist on
  the computer: the deployed Pi has ``dtparam=i2c_arm=off``, so their bus is the software
  bus 3 (owner ruling R22), which exists only once the ``i2c-gpio`` overlay line is in
  /boot/firmware/config.txt (docs/deployment-guide.md, "Software I2C bus");
  ``i2c_bus_fault`` says so in plain words, naming the configured bus, instead of a generic
  driver failure.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from ..core.simulation import is_simulation_mode
from ..drivers.actuators import RelayActuator

OPEN_DECISIONS = "see docs/tractor-platform.md open decisions"
RELAY_LABELS = {"blade_pto": "blade PTO", "engine_kill": "engine kill"}

__all__ = [
    "OPEN_DECISIONS",
    "UnassignedRelay",
    "i2c_bus_fault",
    "make_relay",
    "relay_pin",
    "unassigned_message",
]


def unassigned_message(name: str) -> str:
    """The one sentence shown wherever a relay without a pin is refused."""
    return f"{RELAY_LABELS.get(name, name)} relay pin not assigned — {OPEN_DECISIONS}"


def relay_pin(raw: Any) -> int | None:
    """A configured GPIO number, or None when the pin is not assigned (null, missing, junk)."""
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        pin = int(raw)
    except (TypeError, ValueError):
        return None
    return pin if pin >= 0 else None


class UnassignedRelay:
    """Stands in for a relay whose GPIO pin is not assigned. Never touches a GPIO."""

    gpio = None

    def __init__(self, name: str, simulated: bool):
        self.name = name
        self.fault = unassigned_message(name)
        self.simulated = simulated
        self._on = False

    def set(self, on: bool) -> None:
        """Off is always accepted (nothing is wired, so nothing can be on).

        On is refused on a real machine; in simulation it is tracked as state only.
        """
        if on and not self.simulated:
            raise RuntimeError(self.fault)
        self._on = bool(on)

    @property
    def state(self) -> bool:
        return self._on


def make_relay(name: str, cfg: dict[str, Any]) -> RelayActuator | UnassignedRelay:
    """The relay for ``cfg`` (``gpio``, ``active_high``); there is no default pin."""
    pin = relay_pin(cfg.get("gpio"))
    if pin is None:
        return UnassignedRelay(name, simulated=is_simulation_mode())
    return RelayActuator(name, pin, bool(cfg.get("active_high", True)))


def i2c_bus_fault(bus: int, exists: Callable[[str], bool] = os.path.exists) -> str | None:
    """Why I2C bus ``bus`` cannot be used on this computer, or None.

    Simulation has no bus by design, so it reports nothing there.
    """
    if is_simulation_mode() or exists(f"/dev/i2c-{bus}"):
        return None
    return f"I2C bus {bus} is not enabled on this computer"
