"""Battery and temperature raised from the readings already being sampled.

The trigger manager could latch ``LOW_BATTERY`` and ``HIGH_TEMPERATURE`` and nothing called it:
these are the tests that keep a live caller behind it.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from _tractor_fakes import alta_heard

from backend.src.safety.live_triggers import LiveSafetyTriggers
from backend.src.safety.safety_triggers import SafetyTriggerManager
from backend.src.services.tractor_service import TractorControlService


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


def test_a_high_temperature_latches_when_it_lasts_and_clears_only_when_it_is_cooler():
    """The interlock ends a running mission, so one odd reading or a value that hovers at the
    limit must not switch it."""
    watcher, triggers, clock = watch()

    def read(celsius: float, seconds: float = 0.0) -> bool:
        clock.t += seconds
        watcher.update(power(12.6), environment(celsius))
        return "high_temperature" in active(triggers)

    assert not read(95.0)
    assert not read(60.0, 1.0)
    assert not read(81.0, 20.0), "hot for no time yet"
    assert not read(81.0, 9.0)
    assert read(82.0, 1.5)
    (interlock,) = triggers.list_active()
    assert interlock.trigger_value == 82.0
    assert read(79.0, 1.0) and read(76.0, 60.0), "under the limit, but not by enough"
    assert not read(75.0, 1.0)


def test_one_hot_reading_of_a_sensor_that_then_falls_silent_is_no_high_temperature():
    watcher, triggers, clock = watch()
    once = SimpleNamespace(temperature=95.0, timestamp=datetime(2026, 11, 23, tzinfo=UTC))
    for _ in range(40):
        watcher.update(power(12.6), once)
        clock.t += 1.0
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


# ------------------------------------------------------------------ the engine mark (R4/R19)


def engine_watch(sustain_s: float = 1.0):
    """The judge behind a real tractor service; ``see`` samples for a while at 20 Hz."""
    tractor = alta_heard(TractorControlService(config={"enabled": True}))
    clock = Clock()
    tractor._clock = clock
    tractor.engine_running_voltage, tractor.engine_running_sustain_s = 13.5, sustain_s
    watcher = LiveSafetyTriggers(
        SafetyTriggerManager(),
        low_voltage_v=12.0,
        critical_voltage_v=11.5,
        sustain_s=10.0,
        high_temperature_c=80.0,
        clock=clock,
        tractor=tractor,
    )
    seen: set[bool] = set()

    def see(seconds: float, voltage: float | None, *, new: bool = True, stale: bool = False):
        """``new``: the monitor is read five times a second; else one old reading stays there."""
        if new or see.taken is None:
            see.taken = datetime(2026, 11, 23, tzinfo=UTC) + timedelta(seconds=clock.t)
        for step in range(round(seconds / 0.05)):
            if new and step and step % 4 == 0:
                see.taken += timedelta(seconds=0.2)
            reading = SimpleNamespace(battery_voltage=voltage, stale=stale, timestamp=see.taken)
            watcher.update(reading, None)
            seen.add(tractor.state.engine_running)
            clock.t += 0.05
        return tractor.state

    see.seen, see.taken = seen, None
    return see


@pytest.mark.parametrize("sustain_s", [0.0, 1.0])
@pytest.mark.parametrize("stale", [True, False])
def test_an_old_reading_never_switches_the_engine_on(sustain_s, stale):
    """The audit's case: a monitor that died at 14.2 V marked the engine running."""
    see = engine_watch(sustain_s)
    see(10.0, 14.2, new=False, stale=stale)
    assert see.seen == {False}


def test_one_reading_held_for_the_sustain_time_does_not_switch_it_on_either():
    see = engine_watch(sustain_s=1.0)
    see(0.4, 14.2)  # two readings, then silence at 14.2 V
    see(5.0, 14.2, new=False, stale=True)
    assert see.seen == {False}


@pytest.mark.parametrize("last", [{"new": False}, {"new": False, "stale": True}])
def test_a_monitor_that_dies_makes_a_running_engine_unknown(last):
    see = engine_watch()
    assert see(3.0, 14.2).engine_running
    assert see(1.8, 14.2, **last).engine_running, "a few missed readings are nothing yet"
    state = see(0.6, 14.2, **last)
    assert not state.engine_running and state.engine_voltage_v is None
    assert "unknown" in state.engine_detail
    assert not see(0.8, 14.2).engine_running, "back again it must hold for the sustain time"
    assert see(1.0, 14.2).engine_running


def test_a_reading_without_a_voltage_is_neither_zero_volts_nor_a_running_engine():
    see = engine_watch()
    assert see(3.0, 14.2).engine_running
    assert not see(2.4, None).engine_running
    watcher, triggers, clock = watch(sustain_s=0.0)
    watcher.update(power(None), environment(20.0))
    assert "low_battery" not in active(triggers) and watcher.status()["voltage_v"] is None
