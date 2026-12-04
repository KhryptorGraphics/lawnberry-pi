"""SIM ToF readings are clear unless an obstacle is injected.

The SIM VL53L0X used to emit a spontaneous 120-180 mm "obstacle" every 20 reads. With the obstacle
monitor wired into the lifespan, that held every SIM autonomous run and, at the 0.2 m stop line,
raised the obstacle interlock, which latches the E-stop. An obstacle in SIM now comes only from
the existing debug injection (``POST /debug/sensors/inject-tof``, ``_debug_overrides``).
"""

from __future__ import annotations

import pytest

from backend.src.core.globals import _debug_overrides
from backend.src.drivers.sensors.vl53l0x_driver import VL53L0XDriver
from backend.src.models.safety_interlock import InterlockState, InterlockType
from backend.src.models.safety_limits import ObstacleStopLimits
from backend.src.models.sensor_data import SensorStatus
from backend.src.safety import safety_triggers
from backend.src.safety.obstacle_stop import ObstacleGuard, ObstacleStopMonitor
from backend.src.safety.safety_triggers import SafetyTriggerManager
from backend.src.services.sensor_manager import SensorCoordinator, ToFSensorInterface


@pytest.fixture(autouse=True)
def _sim(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "1")
    for side in ("left", "right"):
        _debug_overrides.pop(f"tof_{side}_distance_m", None)
    yield
    for side in ("left", "right"):
        _debug_overrides.pop(f"tof_{side}_distance_m", None)


@pytest.fixture
def no_latch(monkeypatch):
    """Record the interlock without latching the process-wide E-stop."""
    monkeypatch.setattr(safety_triggers, "STOP_CLASS_INTERLOCKS", frozenset())


async def sim_rig(guard: ObstacleGuard, triggers: SafetyTriggerManager):
    iface = ToFSensorInterface(SensorCoordinator())
    await iface._left.initialize()
    await iface._right.initialize()
    iface.status = SensorStatus.ONLINE

    class Manager:
        tof = iface

    held: list = []

    async def hold(a):
        held.append(a)

    monitor = ObstacleStopMonitor(
        guard,
        lambda: Manager,
        hold_handlers=[hold],
        triggers=triggers,
        autonomy_active=lambda: True,  # an autonomous run is going on throughout
    )
    return iface, monitor, held


def active(triggers: SafetyTriggerManager) -> set:
    return {i.interlock_type for i in triggers.list_active() if i.state is InterlockState.ACTIVE}


def guard() -> ObstacleGuard:
    g = ObstacleGuard(ObstacleStopLimits(clear_dwell_s=0.0))
    g.register_source("tof_left", "tof")
    g.register_source("tof_right", "tof")
    return g


async def test_the_sim_sensor_never_reports_an_obstacle_by_itself():
    driver = VL53L0XDriver("left", {})
    await driver.initialize()
    readings = [await driver.read_distance_mm() for _ in range(400)]
    assert min(readings) >= 1000, "a spontaneous SIM obstacle"
    assert len(set(readings)) > 1, "a live-looking sensor, not one frozen value"


async def test_a_sim_autonomous_run_with_no_injection_never_holds_or_latches(no_latch):
    g, triggers = guard(), SafetyTriggerManager()
    iface, monitor, held = await sim_rig(g, triggers)
    for _ in range(200):  # 200 monitor cycles over fresh SIM readings (10 s at 20 Hz)
        await iface.read_tof_sensors()
        a = await monitor.step()
        assert not a.hold, a.reasons
    assert held == [] and not active(triggers)


@pytest.mark.parametrize("side", ["left", "right"])
async def test_an_injected_obstacle_at_the_stop_line_holds_and_raises_the_interlock(no_latch, side):
    g, triggers = guard(), SafetyTriggerManager()
    iface, monitor, held = await sim_rig(g, triggers)
    await iface.read_tof_sensors()
    assert not (await monitor.step()).hold

    _debug_overrides[f"tof_{side}_distance_m"] = 0.15  # the debug route's override
    await iface.read_tof_sensors()
    a = await monitor.step()
    assert a.hold and a.obstacle_sources == (f"tof_{side}",) and held
    assert active(triggers) == {InterlockType.OBSTACLE_DETECTED}

    _debug_overrides.pop(f"tof_{side}_distance_m")
    await iface.read_tof_sensors()
    assert not (await monitor.step()).hold
    assert not active(triggers)


async def test_an_injected_far_reading_stays_alive_and_never_looks_frozen():
    g, triggers = guard(), SafetyTriggerManager()
    iface, monitor, _held = await sim_rig(g, triggers)
    _debug_overrides["tof_left_distance_m"] = 2.0
    for _ in range(200):
        await iface.read_tof_sensors()
        assert not (await monitor.step()).hold
    assert iface.left_reading.distance == pytest.approx(2000, abs=1)
