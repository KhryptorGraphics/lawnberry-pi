"""Interlock events still reach ``SafetyMonitor`` on the default platform.

``main.lifespan`` registers a handler that passes every safety interlock event (an interlock
activating or clearing in ``SafetyTriggerManager``) to ``SafetyMonitor.handle_interlock_event``,
which records it in observability and broadcasts it on ``system.safety``. With the tractor
disabled (``config/tractor.yaml`` ``enabled: false``, as shipped) the same function then starts a
``TractorSafetyMonitor`` for tilt protection. Both were held in one local, ``monitor``, which the
handler closed over, so on that platform every event went to an object with no
``handle_interlock_event``: the call raised inside the handler, the trigger manager swallowed it,
and nothing was recorded or broadcast. The E-stop latch is set synchronously before the handler is
called and still held; what was lost is the event.

These tests run ``main.lifespan`` itself, with the services that are not part of the safety wiring
stubbed out, fire interlocks through the process's ``SafetyTriggerManager``, and check what the
real ``SafetyMonitor`` received, recorded and broadcast. Simulation only.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import pytest_asyncio

from backend.src import main
from backend.src.core.observability import observability
from backend.src.models.safety_interlock import InterlockType
from backend.src.safety import estop_handler, obstacle_stop, safety_monitor, safety_triggers
from backend.src.safety.estop_handler import estop_active, latch_reason
from backend.src.safety.safety_monitor import SafetyMonitor
from backend.src.safety.safety_triggers import get_safety_trigger_manager
from backend.src.safety.tractor_safety_monitor import TractorSafetyMonitor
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
    """What ``sensor_manager.imu.read_imu()`` hands the tilt monitor's reader; None is silence."""

    def __init__(self) -> None:
        self.value: tuple[float, float] | None = None

    async def read_imu(self):
        if self.value is None:
            return None
        roll, pitch = self.value
        return SimpleNamespace(roll=roll, pitch=pitch)


async def until(predicate: Callable[[], bool], what: str, timeout_s: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, f"not reached in {timeout_s} s: {what}"
        await asyncio.sleep(0.01)


async def settle() -> None:
    """Let the stop an interlock scheduled finish: the actuator safing and the durable latch."""
    await asyncio.gather(*list(safety_triggers._safing_tasks))


@pytest_asyncio.fixture(autouse=True)
async def _leave_no_interlock_state_behind():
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
    yield SimpleNamespace(imu=imu)
    state.clear()
    state.update(before)


@pytest.fixture
def safety_events(monkeypatch):
    """A fresh process-wide ``SafetyMonitor`` (the one the lifespan wires), and what reaches it.

    ``delivered`` lists each ``handle_interlock_event`` call as ``(action, interlock_type)``; the
    call still runs on the real monitor. ``broadcasts`` lists what that monitor sent on the
    websocket hub as ``(topic, payload)``.
    """
    monitor = SafetyMonitor()
    monkeypatch.setattr(safety_monitor, "_monitor", monitor)
    delivered: list[tuple[str, InterlockType]] = []
    broadcasts: list[tuple[str, dict]] = []
    handle = monitor.handle_interlock_event

    async def watched(action, interlock):
        delivered.append((action, interlock.interlock_type))
        await handle(action, interlock)

    async def broadcast(topic, data):
        broadcasts.append((topic, data))

    monkeypatch.setattr(monitor, "handle_interlock_event", watched)
    monkeypatch.setattr(safety_monitor.websocket_hub, "broadcast_to_topic", broadcast)
    return SimpleNamespace(monitor=monitor, delivered=delivered, broadcasts=broadcasts)


@pytest_asyncio.fixture
async def started(default_platform, safety_events):
    """The real lifespan, running. A fixture so that its shutdown also runs when a test fails."""
    async with main.lifespan(main.app):
        yield SimpleNamespace(imu=default_platform.imu, events=safety_events)


async def test_a_tilt_read_on_the_default_platform_reaches_the_safety_monitor(started):
    imu, events = started.imu, started.events
    limit = main.app.state.safety_limits.tilt_threshold_degrees
    # The platform this guards: the tilt monitor runs, with no watchdog, in the same function
    # that wired the safety monitor.
    assert type(main.app.state.tractor_safety.monitor) is TractorSafetyMonitor

    imu.value = (limit + 5.0, 0.0)
    await until(estop_active, "the tilt latching the E-stop")
    assert latch_reason() == TILT_REASON
    await until(
        lambda: events.delivered, "the tilt event reaching SafetyMonitor.handle_interlock_event"
    )
    assert events.delivered == [("activate", InterlockType.TILT_DETECTED)]
    await settle()

    # What the safety monitor does with it: keeps it for the diagnostics list ...
    recent = (await events.monitor.snapshot())["recent_events"]
    assert [(e["action"], e["interlock"]["interlock_type"]) for e in recent] == [
        ("activate", "tilt_detected")
    ]
    assert recent[0]["interlock"]["trigger_value"] == limit + 5.0
    # ... records it in observability ...
    interlock_id = recent[0]["interlock"]["interlock_id"]
    records = [
        r
        for r in observability.get_recent_events(event_type="safety")
        if r["metadata"].get("interlock", {}).get("interlock_id") == interlock_id
    ]
    assert [(r["origin"], r["metadata"]["action"]) for r in records] == [
        ("safety.monitor", "activate")
    ]
    # ... and broadcasts it once on the system.safety topic.
    assert [
        (topic, data["action"], data["interlock"]["interlock_type"])
        for topic, data in events.broadcasts
    ] == [("system.safety", "activate", "tilt_detected")]


@pytest.mark.parametrize(
    ("interlock", "fire", "clear", "stops"),
    [
        pytest.param(
            InterlockType.TILT_DETECTED,
            lambda t: t.trigger_tilt(45.0, 0.0, 30.0),
            lambda t: t.clear_tilt(),
            True,
            id="tilt",
        ),
        pytest.param(
            InterlockType.OBSTACLE_DETECTED,
            lambda t: t.trigger_obstacle(0.1, 0.5),
            lambda t: t.clear_obstacle(),
            True,
            id="obstacle",
        ),
        pytest.param(
            InterlockType.LOW_BATTERY,
            lambda t: t.trigger_low_battery(10.0, 11.0),
            lambda t: t.clear_low_battery(),
            False,
            id="low_battery",
        ),
        pytest.param(
            InterlockType.HIGH_TEMPERATURE,
            lambda t: t.trigger_high_temp(90.0, 80.0),
            lambda t: t.clear_high_temp(),
            False,
            id="high_temperature",
        ),
    ],
)
async def test_each_interlock_activating_and_clearing_reaches_the_safety_monitor(
    started, interlock, fire, clear, stops
):
    events = started.events
    triggers = get_safety_trigger_manager()

    assert fire(triggers) is True
    await until(lambda: events.delivered, f"the {interlock} activation reaching SafetyMonitor")
    assert events.delivered == [("activate", interlock)]
    # A stop-class interlock latches the E-stop as well; an advisory one only reports.
    assert estop_active() is stops
    await settle()

    clear(triggers)
    await until(lambda: len(events.delivered) >= 2, f"the {interlock} clear reaching SafetyMonitor")
    assert events.delivered == [("activate", interlock), ("clear", interlock)]
    assert [(topic, data["action"]) for topic, data in events.broadcasts] == [
        ("system.safety", "activate"),
        ("system.safety", "clear"),
    ]
