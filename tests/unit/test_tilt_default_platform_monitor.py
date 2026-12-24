"""Tilt protection on the default platform: the monitor with the tractor disabled and no watchdog.

``config/tractor.yaml`` ships ``enabled: false``. In that case the lifespan (``main.py``, the
``else`` branch of the tractor block) starts a ``TractorSafetyMonitor(tractor, None, ...)``: no
watchdog and no actuation self-check, but the tilt check runs every 50 ms and a reading at or
over ``tilt_threshold_degrees`` goes through the shared trigger manager, which latches the one
E-stop (reason ``interlock:tilt_detected``). These tests drive that monitor with an injected IMU
reader and real objects behind it: the global trigger manager and E-stop latch (what the lifespan
uses), and a real, disabled ``TractorControlService``.

The lifespan wiring itself is in ``tests/integration/test_tilt_default_platform_lifespan.py``.
Simulation only: nothing here measures the cutoff on the machine, and the 200 ms budget is not
asserted by any of it.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Callable

import pytest
import pytest_asyncio

from backend.src.models.safety_interlock import InterlockState, InterlockType
from backend.src.models.tractor_control import TiltSource
from backend.src.safety import estop_handler, safety_triggers
from backend.src.safety.estop_handler import (
    EstopClearRefused,
    clear_emergency_stop,
    estop_active,
    latch_reason,
)
from backend.src.safety.safety_triggers import get_safety_trigger_manager
from backend.src.safety.tractor_safety_monitor import (
    TILT_CUTOFF_SOURCE,
    TILT_NOT_READING,
    TractorSafetyMonitor,
)
from backend.src.services import tractor_service as tractor_module
from backend.src.services.tractor_service import TractorControlService

THRESHOLD = 30.0  # config/limits.yaml tilt_threshold_degrees, as shipped
TILT_REASON = "interlock:tilt_detected"
MONITOR_LOGGER = "backend.src.safety.tractor_safety_monitor"


class Imu:
    """The reader the monitor polls: returns whatever ``value`` holds now (None: no reading)."""

    def __init__(self, value: tuple[float, float] | None = (0.0, 0.0)) -> None:
        self.value = value
        self.calls = 0

    async def __call__(self) -> tuple[float, float] | None:
        self.calls += 1
        return self.value


class Spy:
    """Wraps an async method: records every call and still runs the real one."""

    def __init__(self, real) -> None:
        self.real = real
        self.calls: list[tuple[tuple, dict]] = []
        self.results: list = []

    async def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        result = await self.real(*args, **kwargs)
        self.results.append(result)
        return result


async def settle() -> None:
    """Let the stop the interlock scheduled finish: the actuator safing and the durable latch."""
    await asyncio.gather(*list(safety_triggers._safing_tasks))


async def until(predicate: Callable[[], bool], timeout_s: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "condition not reached in time"
        await asyncio.sleep(0.005)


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
def tractor(monkeypatch) -> TractorControlService:
    """The default platform: disabled, and the service the stop and clear paths reach."""
    svc = TractorControlService(config={"enabled": False})
    assert svc.enabled is False
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)
    return svc


def default_platform_monitor(
    tractor: TractorControlService, imu: Imu, poll_interval_s: float | None = None
) -> TractorSafetyMonitor:
    """Built as ``main.py`` builds it: no watchdog, the global trigger manager."""
    kwargs = {} if poll_interval_s is None else {"poll_interval_s": poll_interval_s}
    return TractorSafetyMonitor(
        tractor, None, tilt_threshold_degrees=THRESHOLD, imu_reader=imu, **kwargs
    )


def gates(tractor: TractorControlService) -> dict:
    return {item.id: item for item in tractor.get_state().interlocks}


# ------------------------------- a reading at the limit -------------------------------


@pytest.mark.parametrize(
    ("roll", "pitch"),
    [
        (30.0, 0.0),
        (-30.0, 0.0),
        (0.0, 30.0),
        (0.0, -30.0),
        (45.0, 5.0),
        (-3.0, -61.5),
    ],
)
async def test_a_reading_at_or_over_the_threshold_latches_the_estop(tractor, roll, pitch):
    stops = Spy(tractor.emergency_stop)
    tractor.emergency_stop = stops
    monitor = default_platform_monitor(tractor, Imu((roll, pitch)))
    assert not estop_active()

    await monitor._check_tilt()

    # Latched inside the check: nothing is awaited between the reading and the latch.
    assert estop_active()
    assert latch_reason() == TILT_REASON
    triggers = get_safety_trigger_manager()
    assert triggers.active_stop_interlocks() == ["tilt_detected"]
    (interlock,) = triggers.list_active()
    assert interlock.interlock_type is InterlockType.TILT_DETECTED
    assert interlock.state is InterlockState.ACTIVE
    assert interlock.trigger_value == max(abs(roll), abs(pitch))

    await settle()
    # The platform's stop ran once and every output was confirmed safe, and the latch is on
    # disk for a restart.
    assert len(stops.calls) == 1
    assert [r["status"] for r in stops.results] == ["emergency_stop"]
    assert estop_handler._store().load_estop_latch() == {"active": True, "reason": TILT_REASON}
    # The operator sees it: the E-stop and the tilt gate both refuse, with no watchdog involved.
    seen = gates(tractor)
    assert seen["estop_clear"].state == "unmet"
    assert seen["tilt"].state == "unmet" and seen["tilt"].blocks == ["clear_emergency", "authorize"]


@pytest.mark.parametrize(
    ("roll", "pitch"),
    [
        (29.9, 0.0),
        (-29.9, 0.0),
        (0.0, 29.9),
        (0.0, -29.9),
        (29.9, -29.9),
        (0.0, 0.0),
    ],
)
async def test_a_reading_under_the_threshold_latches_nothing(tractor, roll, pitch):
    monitor = default_platform_monitor(tractor, Imu((roll, pitch)))

    for _ in range(3):
        await monitor._check_tilt()
    await settle()

    assert not estop_active()
    assert get_safety_trigger_manager().list_active() == []
    status = monitor.tilt_status()
    assert status.tilt_protection_active is True
    assert (status.roll_deg, status.pitch_deg, status.limit_deg) == (roll, pitch, THRESHOLD)
    assert status.detail is None


# --------------------------------- no reading at all ----------------------------------


NO_READING = [
    pytest.param(None, id="none"),
    pytest.param((math.nan, 0.0), id="nan-roll"),
    pytest.param((0.0, math.nan), id="nan-pitch"),
    pytest.param((math.inf, 0.0), id="inf-roll"),
    pytest.param((0.0, -math.inf), id="inf-pitch"),
]


@pytest.mark.parametrize("reading", NO_READING)
async def test_no_reading_latches_nothing_and_says_protection_is_inactive(tractor, reading, caplog):
    caplog.set_level(logging.WARNING, logger=MONITOR_LOGGER)
    monitor = default_platform_monitor(tractor, Imu(reading))

    await monitor._check_tilt()
    await settle()

    # An infinite roll would be "over the limit"; it is no reading, so it must not latch.
    assert not estop_active()
    assert get_safety_trigger_manager().list_active() == []
    status = monitor.tilt_status()
    assert status.tilt_protection_active is False
    assert status.source is TiltSource.UNAVAILABLE
    assert status.roll_deg is None and status.pitch_deg is None
    assert status.detail == TILT_NOT_READING
    # ... and the operator-facing views say so rather than showing a level machine.
    state = tractor.get_state()
    assert state.tilt_protection_active is False and state.tilt.detail == TILT_NOT_READING
    seen = gates(tractor)
    assert seen["tilt"].state == "inactive" and seen["tilt"].detail == TILT_NOT_READING
    assert seen["imu_reading"].state == "unmet"
    assert any("tilt protection is INACTIVE" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("lost", [None, (math.nan, math.nan)], ids=["none", "nan"])
async def test_losing_the_imu_ends_protection_at_once_and_leaves_the_platform_alone(tractor, lost):
    """A reading that stops arriving is not a rollover (no latch) and, with the platform
    disabled, there is nothing to revoke or stop; protection is reported inactive immediately
    (not after the freshness grace, which is for a monitor that stopped calling)."""
    revoke = Spy(tractor.revoke_and_stop)
    tractor.revoke_and_stop = revoke
    imu = Imu((2.0, 1.0))
    monitor = default_platform_monitor(tractor, imu)
    await monitor._check_tilt()
    assert monitor.tilt_status().tilt_protection_active is True

    imu.value = lost
    await monitor._check_tilt()
    await settle()

    assert monitor.tilt_status().tilt_protection_active is False
    assert monitor.tilt_status().detail == TILT_NOT_READING
    assert revoke.calls == []
    assert not estop_active()
    assert get_safety_trigger_manager().list_active() == []


# ----------------------------------- the blade-off ------------------------------------


async def test_the_blade_off_is_not_commanded_when_the_blade_is_not_engaged(tractor):
    """On the default platform nothing engages the blade, so a trip latches and sends no
    blade command (blade-off stays reserved for an engaged blade)."""
    blade = Spy(tractor.engage_blade)
    tractor.engage_blade = blade
    monitor = default_platform_monitor(tractor, Imu((40.0, 0.0)))
    assert tractor.state.blade_engaged is False

    await monitor._check_tilt()
    await settle()

    assert estop_active() and latch_reason() == TILT_REASON
    assert blade.calls == []


async def test_the_blade_off_is_commanded_once_when_the_blade_is_engaged(tractor):
    """The control for the test above: the spy sees the command when there is a blade to drop."""
    blade = Spy(tractor.engage_blade)
    tractor.engage_blade = blade
    tractor.state.blade_engaged = True
    imu = Imu((40.0, 0.0))
    monitor = default_platform_monitor(tractor, imu)

    await monitor._check_tilt()
    await monitor._check_tilt()  # still tilted: the cutoff is an edge, not a repeat
    await settle()

    assert blade.calls == [((False,), {"source": TILT_CUTOFF_SOURCE})]
    assert tractor.state.blade_engaged is False


# --------------------------- back under the limit, then clear --------------------------


async def test_back_under_the_threshold_clears_the_interlock_but_not_the_latch(tractor):
    imu = Imu((35.0, 0.0))
    monitor = default_platform_monitor(tractor, imu)
    triggers = get_safety_trigger_manager()
    await monitor._check_tilt()
    await settle()
    assert estop_active()

    # While it is still over the limit an operator clear is refused, and changes nothing.
    with pytest.raises(EstopClearRefused, match="tilt_detected"):
        await clear_emergency_stop(cleared_by="test")
    assert estop_active() and latch_reason() == TILT_REASON

    imu.value = (5.0, -4.0)
    await monitor._check_tilt()
    await settle()

    (interlock,) = triggers.list_active()
    assert interlock.state is InterlockState.CLEARED_PENDING_ACK
    assert interlock.cleared_at_us is not None
    assert triggers.active_stop_interlocks() == []
    # Level again does not release the E-stop: it waits for an operator.
    assert estop_active() and latch_reason() == TILT_REASON
    assert estop_handler._store().load_estop_latch() == {"active": True, "reason": TILT_REASON}

    result = await clear_emergency_stop(cleared_by="test")

    assert result["status"] == "ok"
    assert result["blade_hold"] is None  # cleared on a fresh level reading
    assert not estop_active()
    assert tractor.state.authorized is False  # a clear never restores the authorisation


async def test_tilting_again_after_the_operator_clear_latches_again(tractor):
    imu = Imu((35.0, 0.0))
    monitor = default_platform_monitor(tractor, imu)
    await monitor._check_tilt()
    imu.value = (0.0, 0.0)
    await monitor._check_tilt()
    await settle()
    await clear_emergency_stop(cleared_by="test")
    assert not estop_active()

    imu.value = (0.0, -41.0)
    await monitor._check_tilt()
    await settle()

    assert estop_active() and latch_reason() == TILT_REASON
    assert get_safety_trigger_manager().active_stop_interlocks() == ["tilt_detected"]


# ------------------------------- the running task itself -------------------------------


async def test_the_running_monitor_needs_no_watchdog_and_stops_cleanly(tractor):
    imu = Imu((1.0, 1.0))
    monitor = default_platform_monitor(tractor, imu, poll_interval_s=0.01)
    assert tractor.tilt_provider == monitor.tilt_status
    assert tractor.tilt_limit_deg == THRESHOLD

    await monitor.start()
    try:
        assert monitor.running
        await until(lambda: monitor.tilt_status().tilt_protection_active)
        assert not estop_active()

        imu.value = (0.0, 33.0)
        await until(estop_active)
        assert latch_reason() == TILT_REASON
    finally:
        await monitor.stop()
    await settle()

    assert not monitor.running
    assert tractor.tilt_provider is None, "a stopped monitor vouches for nothing"
    polls = imu.calls
    await asyncio.sleep(0.05)
    assert imu.calls == polls, "the task is gone: nothing polls after stop()"
