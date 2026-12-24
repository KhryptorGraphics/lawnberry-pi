"""PCA9685 positional-servo and GPIO-relay drivers for the zero-turn mower.

Positional actuators (left/right drive lever, throttle) are PCA9685 I2C PWM
channels: a normalized command maps to a pulse width in microseconds that the
PCA9685 emits on the corresponding channel. The microsecond mapping is a pure
function (unit-testable); the actual I2C write is performed by
``TractorControlService`` via ``PCA9685Driver``.

The blade PTO and the engine kill are GPIO relays. ``RelayActuator`` touches GPIO only outside
SIM_MODE (lazy import); a pin that does not answer there is a fault, not a simulation.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

from ...core.simulation import is_simulation_mode
from ..base import GPIOCHIP_ENV, open_gpiochip

logger = logging.getLogger(__name__)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass
class ServoCalibration:
    """Pulse-width calibration for one RC-PWM actuator channel."""

    channel: int
    us_min: int = 1000
    us_center: int = 1500
    us_max: int = 2000
    # True: command is -1..1 mapped around center (e.g. steering).
    # False: command is 0..1 mapped us_min..us_max (e.g. throttle, pedal, clutch).
    bidirectional: bool = True


class ServoActuator:
    """A single RC-PWM positional actuator (servo / linear actuator)."""

    def __init__(self, name: str, calibration: ServoCalibration):
        self.name = name
        self.cal = calibration
        self._value: float = 0.0
        self._us: int = calibration.us_center if calibration.bidirectional else calibration.us_min

    def microseconds(self, value: float) -> int:
        """Map a normalized command to a pulse width in microseconds (pure).

        NaN/inf is refused (``ValueError``): clamping NaN gives full travel.
        """
        if not math.isfinite(value):
            raise ValueError(f"{self.name}: non-finite command {value!r} refused")
        cal = self.cal
        if cal.bidirectional:
            v = _clamp(value, -1.0, 1.0)
            if v >= 0:
                us = cal.us_center + v * (cal.us_max - cal.us_center)
            else:
                us = cal.us_center + v * (cal.us_center - cal.us_min)
        else:
            v = _clamp(value, 0.0, 1.0)
            us = cal.us_min + v * (cal.us_max - cal.us_min)
        return int(round(us))

    def command(self, value: float) -> int:
        """Record a new command and return its pulse width (µs)."""
        self._us = self.microseconds(value)
        self._value = _clamp(value, -1.0 if self.cal.bidirectional else 0.0, 1.0)
        return self._us

    @property
    def value(self) -> float:
        return self._value

    @property
    def us(self) -> int:
        return self._us


class RelayError(RuntimeError):
    """A relay output could not be opened, written or read back; the message names the pin."""


#: Labels of the chip that carries the 40-pin header: the Pi 5's RP1, or the SoC of older Pis.
#: Its number changes with the kernel, and another chip accepts the same line numbers.
_HEADER_CHIPS = ("pinctrl-rp1", "pinctrl-bcm")


class RelayActuator:
    """A GPIO relay (on/off). The supervisor and the stop paths live in ``TractorControlService``.

    In SIM_MODE it only tracks state. Otherwise it drives the pin through ``lgpio`` and reads the
    level back after every write. A pin that cannot be opened, written or read back raises
    ``RelayError`` and stays named in ``fault`` until a write or ``verify`` succeeds; it never
    turns into a simulated relay. The pin is opened on first use, at the off level.
    """

    def __init__(self, name: str, gpio: int, active_high: bool = True):
        self.name = name
        self.gpio = gpio
        self.active_high = active_high
        self.simulated = is_simulation_mode()
        #: Why the pin does not do what it was told; None while it does.
        self.fault: str | None = None
        #: False while the platform is switched off: nothing is driven then, so an off that could
        #: not be written is kept in ``fault`` but is not a failed stop.
        self.required = True
        self._want = False  # last command
        self._on = False  # False only once an off was read back (or nothing was ever switched on)
        self._lgpio: Any = None
        self._handle: int | None = None  # gpiochip handle, once the pin is claimed

    def _level(self, on: bool) -> int:
        return int(on == self.active_high)

    def _open(self) -> None:
        if self._handle is not None:
            return
        import lgpio  # type: ignore  # lazy: hardware only

        handle = open_gpiochip(lgpio)
        try:
            label = str(lgpio.gpio_get_chip_info(handle)[3])
            if not label.startswith(_HEADER_CHIPS):
                raise RelayError(
                    f"the opened GPIO chip is {label!r}, not the 40-pin header (set {GPIOCHIP_ENV})"
                )
            lgpio.gpio_claim_output(handle, self.gpio, self._level(False))
        except Exception:
            lgpio.gpiochip_close(handle)
            raise
        self._lgpio, self._handle = lgpio, handle

    def _read_back(self) -> None:
        level, want = self._lgpio.gpio_read(self._handle, self.gpio), self._level(self._want)
        if level != want:
            raise RelayError(f"reads {level} where {want} was written")

    def _failed(self, what: str, exc: Exception) -> RelayError:
        fault = f"{self.name} relay on GPIO{self.gpio} cannot be {what}: {exc}"
        if fault != self.fault:
            logger.error("%s", fault)
        self.fault = fault
        return RelayError(fault)

    def _drive(self, *, write: bool) -> None:
        step = "opened"
        try:
            self._open()
            if write:
                step = "written"
                self._on = self._on or self._want
                self._lgpio.gpio_write(self._handle, self.gpio, self._level(self._want))
            step = "read back"
            self._read_back()
        except Exception as exc:
            raise self._failed(step, exc) from exc
        self._on = self._want
        self.fault = None

    def set(self, on: bool) -> None:
        """Switch the relay; raises ``RelayError`` unless the pin reads back as written."""
        self._want = bool(on)
        if self.simulated:
            self._on = self._want
            return
        try:
            self._drive(write=True)
        except RelayError:
            if on or self.required:
                raise

    def verify(self) -> str | None:
        """Read the pin back (opening it first if need be); the fault, or None when it holds.

        An off that failed is written again, because only a write shows that the pin obeys. An
        on is never repeated here."""
        if not self.simulated:
            try:
                self._drive(write=self.fault is not None and not self._want)
            except RelayError:
                pass
        return self.fault

    @property
    def state(self) -> bool:
        """True while the relay is, or may still be, energised."""
        return self._on
