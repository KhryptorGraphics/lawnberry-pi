"""Battery and temperature raised from the readings already being sampled.

The trigger manager could latch ``LOW_BATTERY`` and ``HIGH_TEMPERATURE`` and nothing called it:
these are the tests that keep a live caller behind it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.src.safety.live_triggers import LiveSafetyTriggers
from backend.src.safety.safety_triggers import SafetyTriggerManager


class Clock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def watch(**limits) -> tuple[LiveSafetyTriggers, SafetyTriggerManager, Clock]:
    clock = Clock()
    triggers = SafetyTriggerManager()
    settings = {
        "low_voltage_v": 12.0,
        "critical_voltage_v": 11.5,
        "sustain_s": 10.0,
        "high_temperature_c": 80.0,
    }
    settings.update(limits)
    return LiveSafetyTriggers(triggers, clock=clock, **settings), triggers, clock


def power(voltage: float | None, stale: bool = False):
    return SimpleNamespace(last_reading=SimpleNamespace(battery_voltage=voltage, stale=stale))


def environment(temperature: float | None):
    return SimpleNamespace(last_reading=SimpleNamespace(temperature=temperature))


def active(triggers: SafetyTriggerManager) -> set[str]:
    """The interlocks still ACTIVE (a clear leaves a cleared-pending-ack entry behind)."""
    return {il.interlock_type.value for il in triggers.list_active() if il.state.value == "active"}


def test_a_sag_below_critical_is_not_a_flat_battery():
    watcher, triggers, clock = watch()
    watcher.update(power(11.2), environment(20.0))  # a crank: one bad reading
    clock.t += 1.0
    watcher.update(power(12.6), environment(20.0))
    assert "low_battery" not in active(triggers)
    assert watcher.status()["low_battery_latched"] is False


def test_critical_for_the_sustain_time_latches():
    watcher, triggers, clock = watch()
    watcher.update(power(11.4), environment(20.0))
    clock.t += 5.0
    watcher.update(power(11.4), environment(20.0))
    assert "low_battery" not in active(triggers), "not yet: 5 s of a 10 s sustain"
    clock.t += 5.5
    watcher.update(power(11.4), environment(20.0))
    assert "low_battery" in active(triggers)
    assert watcher.status()["low_battery_latched"] is True


def test_a_recovered_voltage_clears_the_latch():
    watcher, triggers, clock = watch(sustain_s=0.0)
    watcher.update(power(11.0), environment(20.0))
    assert "low_battery" in active(triggers)
    watcher.update(power(12.8), environment(20.0))
    assert "low_battery" not in active(triggers)


def test_the_warning_level_does_not_latch():
    watcher, triggers, clock = watch()
    for _ in range(30):
        watcher.update(power(11.8), environment(20.0))  # above critical, below low
        clock.t += 1.0
    assert "low_battery" not in active(triggers)
    assert watcher.status()["voltage_v"] == 11.8


def test_high_temperature_latches_and_clears():
    watcher, triggers, clock = watch()
    watcher.update(power(12.6), environment(81.0))
    assert "high_temperature" in active(triggers)
    watcher.update(power(12.6), environment(60.0))
    assert "high_temperature" not in active(triggers)


def test_a_stale_power_reading_is_no_measurement():
    watcher, triggers, clock = watch(sustain_s=0.0)
    watcher.update(power(9.0, stale=True), environment(20.0))
    assert "low_battery" not in active(triggers)
    assert watcher.status()["voltage_v"] is None


def test_no_reading_never_latches_and_never_clears():
    watcher, triggers, clock = watch(sustain_s=0.0)
    triggers.trigger_low_battery(9.0, 11.5)  # something else latched it
    watcher.update(power(None), environment(None))
    assert "low_battery" in active(triggers), "the absence of a reading proves nothing"
    assert watcher.status()["voltage_v"] is None


def test_a_reading_object_works_as_well_as_the_interface():
    watcher, triggers, clock = watch(sustain_s=0.0)
    reading = SimpleNamespace(battery_voltage=11.0, stale=False)
    watcher.update(reading, SimpleNamespace(temperature=20.0))
    assert "low_battery" in active(triggers)


def test_the_status_reports_the_limits_in_force():
    watcher, triggers, clock = watch()
    limits = watcher.status()["limits"]
    assert limits == {
        "low_voltage_v": 12.0,
        "critical_voltage_v": 11.5,
        "sustain_s": 10.0,
        "high_temperature_c": 80.0,
    }


@pytest.mark.parametrize("voltage", [11.5, 11.49, 10.0])
def test_at_or_below_critical_counts(voltage):
    watcher, triggers, clock = watch(sustain_s=0.0)
    watcher.update(power(voltage), environment(20.0))
    assert "low_battery" in active(triggers)
