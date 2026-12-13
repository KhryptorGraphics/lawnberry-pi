"""The real lifespan on the default platform (``config/tractor.yaml`` ``enabled: false``).

With the tractor disabled, ``main.py`` still starts a ``TractorSafetyMonitor``: no watchdog, no
actuation self-check, the tilt check every 50 ms through the monitor's own IMU reader (the
websocket hub's sensor manager). It is the tractor's tilt provider, and a reading at or over
``tilt_threshold_degrees`` (``config/limits.yaml``) latches the shared E-stop. These tests run
``main.lifespan`` itself with the parts that are not the tractor's safety wiring stubbed out, and
feed the IMU through the sensor manager the monitor reads.

The monitor on its own, with an injected reader, is in
``tests/unit/test_tilt_default_platform_monitor.py``. Simulation only: the cutoff has not been
measured on the machine and nothing here claims it has.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import pytest_asyncio

from backend.src import main
from backend.src.safety import estop_handler, obstacle_stop, safety_triggers
from backend.src.safety.estop_handler import estop_active, latch_reason
from backend.src.safety.safety_triggers import get_safety_trigger_manager
from backend.src.safety.tractor_safety_monitor import (
    TILT_NOT_READING,
    TractorSafety,
    TractorSafetyMonitor,
)
from backend.src.services import tractor_service as tractor_module
from backend.src.services.tractor_service import TractorControlService

TILT_REASON = "interlock:tilt_detected"


class _Stub:
    """Stands in for a service the lifespan starts and stops but this test does not need."""

    def __init__(self, *_a, **_k) -> None:
        pass

    async def _noop(self, *_a, **_k):
        return None

    start = stop = initialize = start_streaming = shutdown = startup = _noop

    def set_provider(self, *_a, **_k):
        pass


async def _noop(*_a, **_k):
    return None


class _Imu:
    """What ``sensor_manager.imu.read_imu()`` hands the monitor's reader; None is no reading."""

    def __init__(self) -> None:
        self.value: tuple[float, float] | None = None
        self.calls = 0

    async def read_imu(self):
        self.calls += 1
        if self.value is None:
            return None
        roll, pitch = self.value
        return SimpleNamespace(roll=roll, pitch=pitch)


async def settle() -> None:
    """Let the stop the interlock scheduled finish: the actuator safing and the durable latch."""
    await asyncio.gather(*list(safety_triggers._safing_tasks))


async def until(predicate: Callable[[], bool], timeout_s: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "condition not reached in time"
        await asyncio.sleep(0.01)


@pytest_asyncio.fixture(autouse=True)
async def _leave_no_tilt_state_behind():
    """The latch, the interlocks and any stop still being scheduled are process-global."""
    yield
    await asyncio.gather(*list(safety_triggers._safing_tasks), return_exceptions=True)
    estop_handler.unlatch_estop()
    triggers = get_safety_trigger_manager()
    triggers._active.clear()
    triggers._sync_robot_state()


@pytest.fixture
def default_platform(monkeypatch):
    """A disabled tractor, a scriptable IMU behind the sensor manager, and nothing else running.

    The tractor, its safety wiring (``TractorSafetyMonitor`` and the monitor's own default IMU
    reader), the trigger manager and the E-stop latch are the real ones; the camera, HaLow,
    Thor, controller-link, schedule and similar services are stubbed.
    """
    tractor = TractorControlService(config={})  # as shipped: config/tractor.yaml enabled: false
    assert tractor.enabled is False
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    imu = _Imu()
    sensors = SimpleNamespace(imu=imu)

    async def ensure_sensor_manager():
        return sensors

    monkeypatch.setattr(main.websocket_hub, "_ensure_sensor_manager", ensure_sensor_manager)
    for name in ("GPSDegradationMonitor", "HaLowLinkService"):
        monkeypatch.setattr(main, name, _Stub)
    for name in (
        "get_controller_link_service",
        "get_peer_detector_service",
        "get_schedule_runner",
        "get_history_recorder",
        "get_teach_service",
    ):
        monkeypatch.setattr(main, name, _Stub)
    monkeypatch.setattr(main, "camera_service", _Stub())
    monkeypatch.setattr(main, "start_thor_link_for_app", _noop)
    monkeypatch.setattr(main, "stop_thor_link_for_app", _noop)
    monkeypatch.setattr(main.websocket_hub, "start_telemetry_loop", _noop)
    monkeypatch.setattr(main.websocket_hub, "stop_telemetry_loop", _noop)
    monkeypatch.setattr(obstacle_stop, "ObstacleStopMonitor", _Stub)

    state = main.app.state._state  # the lifespan writes its services here; put it back after
    before = dict(state)
    yield SimpleNamespace(tractor=tractor, imu=imu)
    state.clear()
    state.update(before)


async def test_the_lifespan_runs_the_tilt_monitor_without_a_watchdog_and_stops_it(
    default_platform, caplog
):
    tractor, imu = default_platform.tractor, default_platform.imu
    caplog.set_level(logging.WARNING)

    async with main.lifespan(main.app):
        safety = main.app.state.tractor_safety
        monitor = safety.monitor
        assert isinstance(safety, TractorSafety)
        assert type(monitor) is TractorSafetyMonitor and monitor.running
        assert safety.watchdog is None
        assert main.app.state.tractor_watchdog is None
        assert main.app.state.tractor_safety_monitor is monitor
        task = monitor._task

        # It is the tractor's tilt provider, at the configured limit.
        limit = main.app.state.safety_limits.tilt_threshold_degrees
        assert tractor.tilt_provider == monitor.tilt_status
        assert tractor.tilt_limit_deg == limit
        assert monitor.tilt_status().limit_deg == limit
        # The worst wait for the next poll keeps a 4x margin under the 200 ms cutoff budget.
        assert monitor._poll_interval_s * 4 <= 0.2
        # None of the enabled platform's wiring runs.
        assert tractor.enabled is False
        assert tractor.supervising is False and tractor.supervision_required is False

        # The IMU is silent: protection is inactive, and the tractor state says so.
        await until(lambda: imu.calls >= 2)
        state = tractor.get_state()
        assert state.tilt_protection_active is False
        assert state.tilt.detail == TILT_NOT_READING
        assert not estop_active()

        # The IMU starts reading level: protection is active, at the configured limit.
        imu.value = (1.5, -2.5)
        await until(lambda: tractor.get_state().tilt_protection_active)
        tilt = tractor.get_state().tilt
        assert (tilt.roll_deg, tilt.pitch_deg, tilt.limit_deg) == (1.5, -2.5, limit)
        assert not estop_active()

    assert not monitor.running
    assert task.done() and not task.cancelled() and task.exception() is None
    assert tractor.tilt_provider is None, "a stopped monitor vouches for nothing"
    messages = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("tilt protection is INACTIVE" in m for m in messages), "it said so while silent"
    for failure in (
        "Tractor service initialization failed",
        "Stopping the tractor safety wiring failed",
        "did not stop within",
        "tilt-cutoff check failed",
    ):
        assert not any(failure in m for m in messages), failure


async def test_a_tilt_read_through_the_lifespan_latches_the_estop_at_the_configured_limit(
    default_platform,
):
    tractor, imu = default_platform.tractor, default_platform.imu

    async with main.lifespan(main.app):
        monitor = main.app.state.tractor_safety.monitor
        limit = main.app.state.safety_limits.tilt_threshold_degrees
        assert not estop_active(), "nothing but the tilt may latch in this test"

        async def polls(count: int) -> None:
            target = imu.calls + count
            await until(lambda: imu.calls >= target)

        # Just under the configured limit, polled repeatedly: it is a reading, and no latch.
        imu.value = (limit - 0.1, 0.0)
        await until(lambda: monitor.tilt_status().roll_deg == limit - 0.1)
        await polls(4)
        assert not estop_active()
        assert get_safety_trigger_manager().list_active() == []

        # At the limit (here on the pitch axis, nose down): the E-stop latches.
        imu.value = (0.0, -limit)
        await until(estop_active)
        assert latch_reason() == TILT_REASON
        await settle()
        assert get_safety_trigger_manager().active_stop_interlocks() == ["tilt_detected"]
        assert estop_handler._store().load_estop_latch() == {"active": True, "reason": TILT_REASON}
        state = tractor.get_state()
        assert state.emergency_stop_active is True
        assert {i.id: i.state for i in state.interlocks}["tilt"] == "unmet"

    # A latched shutdown is clean, and it neither clears the latch nor the stored row.
    assert not monitor.running
    assert tractor.tilt_provider is None
    assert estop_active() and latch_reason() == TILT_REASON
    assert estop_handler._store().load_estop_latch() == {"active": True, "reason": TILT_REASON}
