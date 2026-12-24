"""Battery and temperature raised from live readings, not from a route nobody calls.

The trigger manager already knows how to latch ``LOW_BATTERY`` and ``HIGH_TEMPERATURE``; what was
missing is anything that fed it. This samples the sensor manager's cached readings on the same
cycle the obstacle guard uses (no hardware access: the readings are already there) and applies the
owner's thresholds from ``config/limits.yaml``:

- below ``battery_critical_voltage`` for ``battery_sustain_s``: latch, so a crank's sag or a hard
  turn is not a flat battery. Lifting the latch needs the voltage back above the limit.
- below ``battery_low_voltage``: a warning, not a latch — at 12.0 V a latching stop would strand
  the mower with a battery that still starts it.
- at or above ``high_temperature_celsius`` for ``HOT_SUSTAIN_S``: latch. Lifting it needs
  ``COOLER_BY_C`` less. The reading is the BME280's: the air around that sensor, not the
  controller's processor, which reaches 80 °C in a closed box in the sun without any danger.

No reading means no decision: an unfitted sensor never latches anything, and never clears one
either (the trigger's own state is left alone).

The same voltage is the evidence that the engine runs (R4/R19). The tractor is given every new
reading once, and None when there has been none for ``ENGINE_EVIDENCE_MAX_AGE_S``: it does not
know then, and what is not known is not "running".
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

# How long the last charging voltage still says that the engine runs. The monitor is read at
# least five times a second (R1), and the loop that reads it waits 1 s after an error: a few
# missed readings are no reason to stop a mission, a silent monitor is.
ENGINE_EVIDENCE_MAX_AGE_S = 2.0

# An active interlock ends whatever drives, so one odd reading must not make one, and a
# temperature that hovers at the limit must not switch it on and off. Both ASSUMED; the time is
# the battery's (R13).
HOT_SUSTAIN_S = 10.0
COOLER_BY_C = 5.0


class LiveSafetyTriggers:
    """Feeds the battery and temperature triggers from the sensor manager's readings."""

    def __init__(
        self,
        triggers: Any,
        *,
        low_voltage_v: float,
        critical_voltage_v: float,
        sustain_s: float,
        high_temperature_c: float,
        clock=time.monotonic,
        tractor: Any = None,
    ) -> None:
        self._triggers = triggers
        self.low_voltage_v = float(low_voltage_v)
        self.critical_voltage_v = float(critical_voltage_v)
        self.sustain_s = max(0.0, float(sustain_s))
        self.high_temperature_c = float(high_temperature_c)
        self._clock = clock
        # The tractor consumes the same voltage as the engine-running signal (R4/R19).
        self._tractor = tractor
        self._voltage_stamp: Any = None  # timestamp of the newest reading with a voltage
        self._voltage_at: float | None = None  # when it arrived, on this clock
        self._below_since: float | None = None
        self._latched = False
        self._warned_low = False
        self._hot = False
        self._hot_since: float | None = None
        self._temperature_stamp: Any = None  # of the newest temperature reading
        self.last_voltage: float | None = None
        self.last_temperature_c: float | None = None

    # ---- one cycle

    def update(self, power: Any, environmental: Any) -> None:
        """Take the sensor interfaces or their readings; a missing one is no measurement."""
        power_reading = getattr(power, "last_reading", power)
        environmental_reading = getattr(environmental, "last_reading", environmental)
        self._battery(
            getattr(power_reading, "battery_voltage", None),
            bool(getattr(power_reading, "stale", False)),
        )
        self._temperature(
            getattr(environmental_reading, "temperature", None),
            getattr(environmental_reading, "timestamp", None),
        )
        if self._tractor is not None:
            self._engine(power_reading)

    def _engine(self, reading: Any) -> None:
        """Give the tractor each new charging voltage once, and None when they stop coming.

        A reading is new when its own timestamp has changed: the sensor manager hands out the
        last one again when the monitor is silent. The first one seen proves nothing, it can be
        left over from before the monitor died.
        """
        now = self._clock()
        voltage, stamp = (
            getattr(reading, "battery_voltage", None),
            getattr(reading, "timestamp", None),
        )
        measured = voltage is not None and not getattr(reading, "stale", False)
        if measured and stamp is not None and stamp != self._voltage_stamp:
            first, self._voltage_stamp = self._voltage_stamp is None, stamp
            if not first:
                self._voltage_at = now
                self._tractor.note_charging_voltage(voltage)
                return
        if self._voltage_at is None or now - self._voltage_at > ENGINE_EVIDENCE_MAX_AGE_S:
            self._tractor.note_charging_voltage(None)

    def _battery(self, voltage: float | None, stale: bool) -> None:
        if voltage is None or stale:
            return  # no measurement: prove nothing, change nothing
        self.last_voltage = float(voltage)
        if voltage <= self.critical_voltage_v:
            now = self._clock()
            if self._below_since is None:
                self._below_since = now
            if not self._latched and now - self._below_since >= self.sustain_s:
                self._latched = True
                logger.warning(
                    "Battery %.2f V at or below %.2f V for %.1f s: latching the low-battery "
                    "interlock",
                    voltage,
                    self.critical_voltage_v,
                    now - self._below_since,
                )
                self._triggers.trigger_low_battery(voltage, self.critical_voltage_v)
            return
        self._below_since = None
        if self._latched and voltage > self.critical_voltage_v:
            self._latched = False
            logger.info("Battery back at %.2f V: clearing the low-battery interlock", voltage)
            self._triggers.clear_low_battery()
        if voltage <= self.low_voltage_v:
            if not self._warned_low:
                self._warned_low = True
                logger.warning(
                    "Battery %.2f V at or below the %.2f V warning level",
                    voltage,
                    self.low_voltage_v,
                )
        else:
            self._warned_low = False

    def _temperature(self, temperature: float | None, stamp: Any) -> None:
        if temperature is None:
            return
        if stamp is not None and stamp == self._temperature_stamp:
            return  # the last reading again: a silent sensor proves nothing
        self._temperature_stamp = stamp
        self.last_temperature_c = float(temperature)
        if temperature >= self.high_temperature_c:
            now = self._clock()
            if self._hot_since is None:
                self._hot_since = now
            if not self._hot and now - self._hot_since >= HOT_SUSTAIN_S:
                self._hot = True
                logger.warning(
                    "Environment %.1f C at or above %.1f C: latching the high-temperature "
                    "interlock",
                    temperature,
                    self.high_temperature_c,
                )
                self._triggers.trigger_high_temp(temperature, self.high_temperature_c)
            return
        self._hot_since = None
        if self._hot and temperature <= self.high_temperature_c - COOLER_BY_C:
            self._hot = False
            logger.info(
                "Environment back at %.1f C: clearing the high-temperature interlock", temperature
            )
            self._triggers.clear_high_temp()

    # ---- what the operator sees

    def status(self) -> dict[str, Any]:
        return {
            "voltage_v": self.last_voltage,
            "temperature_c": self.last_temperature_c,
            "low_battery_latched": self._latched,
            "high_temperature_latched": self._hot,
            "below_critical_since_s": (
                None if self._below_since is None else round(self._clock() - self._below_since, 1)
            ),
            "limits": {
                "low_voltage_v": self.low_voltage_v,
                "critical_voltage_v": self.critical_voltage_v,
                "sustain_s": self.sustain_s,
                "high_temperature_c": self.high_temperature_c,
            },
        }
