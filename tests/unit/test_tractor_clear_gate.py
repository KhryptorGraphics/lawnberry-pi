"""A clear never reopens the blade path on a machine the tilt monitor cannot vouch for (SEC-06).

On this line a tilt over the limit is a stop-class interlock: the E-stop latches and the clear
is refused while it is active (``clear_blockers``). What was left open: a clear made while the
monitor had NO fresh valid reading (the sensor went away after the machine read level once, or
it never produced one, or it produced NaN) released everything, so the blade path came back on
the strength of a reading that had stopped arriving. While the monitor is attached and cannot
vouch, the clear now frees the drive (recovery may need to move) but keeps blade-on refused
(``blade_hold``, the ``tilt_verified`` gate) until a clear made on a fresh level reading.
"""

from __future__ import annotations

import asyncio

from _tractor_fakes import mowing_tractor

from backend.src.safety.estop_handler import EstopHandler, latch_estop
from backend.src.safety.motor_authorization import MotorAuthorization
from backend.src.safety.safety_triggers import SafetyTriggerManager
from backend.src.safety.tractor_safety_monitor import TractorSafetyMonitor
from backend.src.safety.watchdog import SAFETY_MONITOR_SOURCE, Watchdog


class Imu:
    """Mutable IMU: tilt it, or take the sensor away (returns None)."""

    def __init__(self) -> None:
        self.tilted = False
        self.available = True
        self.value: tuple[float, float] | None = None

    async def __call__(self):
        if self.value is not None:
            return self.value
        if not self.available:
            return None
        return (45.0, 0.0) if self.tilted else (2.0, 1.0)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _monitor(svc, imu: Imu, clock: Clock | None = None) -> TractorSafetyMonitor:
    wd = Watchdog(
        EstopHandler(MotorAuthorization()),
        timeout_ms=60_000,
        required_sources=(SAFETY_MONITOR_SOURCE,),
    )
    monitor = TractorSafetyMonitor(
        svc,
        wd,
        tilt_threshold_degrees=30.0,
        trigger_manager=SafetyTriggerManager(),
        imu_reader=imu,
        poll_interval_s=0.01,
    )
    if clock is not None:
        monitor._clock = clock
    return monitor


async def test_a_clear_with_the_tilt_sensor_gone_keeps_the_blade_off():
    svc, _pca = mowing_tractor()
    imu, clock = Imu(), Clock()
    monitor = _monitor(svc, imu, clock)
    await monitor.start()
    await asyncio.sleep(0.05)  # level readings arrive
    imu.available = False  # ... then the sensor goes away
    clock.t += 5.0  # and the last reading ages out
    await asyncio.sleep(0.03)
    latch_estop("operator")

    clear = await svc.clear_emergency()
    authorized = svc.authorize()
    blade = await svc.engage_blade(True, source="operator")

    assert clear["status"] == "ok" and clear["cleared"] == ["emergency_stop"]
    assert "tilt reading unavailable" in clear["blade_hold"]
    assert svc.state.emergency_stop_active is False, "the clear itself is never blocked"
    # An IMU that stops is not a rollover: no E-stop (above), but no command either until it
    # reads again (owner ruling R29): authorise, motion and the blade are all refused.
    assert authorized["status"] == "rejected" and "imu" in authorized["reason"].lower()
    assert blade["status"] == "rejected"  # refused: the authorise it needs was refused
    assert (await svc.set_levers(0.3, 0.3, source="operator"))["status"] == "rejected"
    gates = {i.id: i for i in svc.get_state().interlocks}
    assert gates["imu_reading"].state == "unmet"
    assert gates["imu_reading"].blocks == ["blade_on", "levers", "throttle", "authorize"]
    assert gates["tilt_verified"].state == "unmet" and gates["tilt_verified"].blocks == ["blade_on"]

    imu.available = True  # the sensor returns, level: a second clear releases the blade
    await asyncio.sleep(0.05)
    released = await svc.clear_emergency()
    assert released["status"] == "ok" and released["blade_hold"] is None
    svc.authorize()
    assert (await svc.engage_blade(True, source="operator"))["status"] == "ok"
    await monitor.stop()


async def test_a_clear_before_any_valid_reading_keeps_the_blade_off():
    svc, _pca = mowing_tractor()
    monitor = _monitor(svc, Imu())  # attached, never ticked
    latch_estop("operator")

    clear = await svc.clear_emergency()

    assert clear["status"] == "ok" and clear["blade_hold"] is not None
    svc.authorize()
    assert (await svc.engage_blade(True, source="operator"))["status"] == "rejected"
    assert monitor is not None


async def test_a_nan_reading_is_no_reading_and_proves_nothing():
    svc, _pca = mowing_tractor()
    imu = Imu()
    imu.value = (float("nan"), 0.0)
    monitor = _monitor(svc, imu)
    await monitor.start()
    await asyncio.sleep(0.05)

    assert svc.tilt_status().tilt_protection_active is False, "NaN is not a fresh reading"
    clear = await svc.clear_emergency()
    assert clear["blade_hold"] is not None and "unavailable" in clear["blade_hold"]
    await monitor.stop()


async def test_a_clear_on_a_level_machine_with_a_fresh_reading_releases_everything():
    svc, _pca = mowing_tractor()
    monitor = _monitor(svc, Imu())
    await monitor.start()
    await asyncio.sleep(0.05)
    latch_estop("operator")

    clear = await svc.clear_emergency()

    assert clear == {"status": "ok", "cleared": ["emergency_stop"], "blade_hold": None}
    svc.authorize()
    assert (await svc.engage_blade(True, source="operator"))["status"] == "ok"
    await monitor.stop()


async def test_a_stopped_monitor_no_longer_vetoes_a_clear():
    svc, _pca = mowing_tractor()
    imu = Imu()
    imu.available = False
    monitor = _monitor(svc, imu)
    await monitor.start()
    await asyncio.sleep(0.05)
    await monitor.stop()  # orderly shutdown detaches the tilt provider

    assert svc.tilt_provider is None
    assert (await svc.clear_emergency())["blade_hold"] is None


async def test_a_tilt_over_the_limit_still_refuses_the_clear_outright():
    """The stricter rule this line already had stays: the tilt interlock holds the clear."""
    from backend.src.safety import estop_handler

    svc, _pca = mowing_tractor()
    imu = Imu()
    imu.tilted = True
    triggers = SafetyTriggerManager()
    wd = Watchdog(
        EstopHandler(MotorAuthorization()),
        timeout_ms=60_000,
        required_sources=(SAFETY_MONITOR_SOURCE,),
    )
    monitor = TractorSafetyMonitor(svc, wd, 30.0, triggers, imu, poll_interval_s=0.01)
    await monitor.start()
    await asyncio.sleep(0.05)
    try:
        assert svc.tilt_status().tilt_protection_active is True
        assert svc._tilt_clear_veto() is not None and "over the limit" in svc._tilt_clear_veto()
        assert "tilt_detected" in triggers.active_stop_interlocks()
    finally:
        await monitor.stop()
        estop_handler.unlatch_estop()
