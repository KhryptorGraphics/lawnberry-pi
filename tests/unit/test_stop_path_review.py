"""Stop-path defects found in review of f4353df / cbc5eed. SIM only.

The SIM PCA9685 write returns without yielding, which hid these. Every test
here drives a fake ``set_pwm_us`` that really suspends, as the hardware write
(``asyncio.to_thread``) does.

1. an E-stop raised from inside the mission / AI task must still neutralise
3. shutdown neutralises directly; the persisted latch fails safe
4. the latch is persisted off the event loop, and is durable when the stop returns
6. one failed actuator never skips the others; the result says which failed
"""

import asyncio
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from _tractor_fakes import alta_heard

from backend.src import main as main_module
from backend.src.core.persistence import PersistenceLayer
from backend.src.main import app
from backend.src.models import NavigationMode
from backend.src.models.mission import MissionStatus
from backend.src.safety import estop_handler
from backend.src.safety.estop_handler import (
    EstopHandler,
    estop_active,
    latch_estop,
    restore_latch,
    trigger_emergency_stop,
)
from backend.src.safety.motor_authorization import MotorAuthorization
from backend.src.safety.safety_triggers import _safing_tasks, get_safety_trigger_manager
from backend.src.safety.watchdog import Watchdog
from backend.src.services import mission_service as mission_module
from backend.src.services import tractor_service as tractor_module
from backend.src.services.mission_service import MissionService
from backend.src.services.navigation_service import NavigationService
from backend.src.services.tractor_service import TractorControlService


@pytest.fixture
def tractor(monkeypatch):
    svc = alta_heard(TractorControlService(config={"enabled": True}))
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)
    return svc


class _Bus:
    """A PCA9685 stand-in whose write suspends. ``fail`` maps channel -> failures left."""

    def __init__(self, svc: TractorControlService, fail: dict[int, int] | None = None):
        self.writes: list[tuple[int, int]] = []
        self.fail = dict(fail or {})
        self.hang: set[int] = set()
        svc._pca9685.set_pwm_us = self.set_pwm_us

    async def set_pwm_us(self, channel: int, us: int) -> None:
        await asyncio.sleep(0)
        if channel in self.hang:
            await asyncio.sleep(30)
        if self.fail.get(channel, 0) > 0:
            self.fail[channel] -= 1
            raise OSError(f"i2c fault on channel {channel}")
        self.writes.append((channel, us))


def _neutral(svc: TractorControlService) -> set[tuple[int, int]]:
    return {
        (svc.left_lever.cal.channel, svc.left_lever.cal.us_center),
        (svc.right_lever.cal.channel, svc.right_lever.cal.us_center),
        (svc.throttle.cal.channel, svc.throttle.cal.us_min),
    }


async def _drive(svc: TractorControlService) -> None:
    # The monitor's first cycle records the level reading the imu_reading gate needs; without it
    # (a few tens of ms) authorise and every motion are refused, which is its own case.
    await asyncio.sleep(0.06)
    svc.authorize()
    svc.state.engine = tractor_module.EngineState.RUNNING
    assert (await svc.set_levers(0.5, 0.5))["status"] == "ok"
    assert (await svc.set_throttle(0.8))["status"] == "ok"


# ------------------------- 1: self-cancelled safing -------------------------


async def test_estop_raised_inside_the_mission_task_still_neutralises(tractor, monkeypatch):
    bus = _Bus(tractor)
    await _drive(tractor)
    bus.writes.clear()
    nav = NavigationService()
    monkeypatch.setattr(NavigationService, "_instance", nav)
    missions = MissionService(nav)
    monkeypatch.setattr(mission_module, "_mission_service_instance", missions)
    missions.mission_statuses["m1"] = MissionStatus(mission_id="m1", status="running")

    async def mission_task():
        # navigation_service.go_to_waypoint: a failed tractor.apply() calls this
        await tractor.emergency_stop()

    task = asyncio.create_task(mission_task())
    missions.mission_tasks["m1"] = task
    with pytest.raises(asyncio.CancelledError):
        await task  # the cancellation still reaches the caller ...

    assert set(bus.writes) == _neutral(tractor)  # ... but only after the safing finished
    assert tractor.state.left_lever == 0.0 and tractor.state.right_lever == 0.0
    assert tractor.state.throttle == 0.0
    assert missions.mission_statuses["m1"].status == "paused"
    assert estop_active()


async def test_estop_raised_inside_the_ai_task_still_neutralises(tractor, monkeypatch):
    bus = _Bus(tractor)
    await _drive(tractor)
    bus.writes.clear()
    nav = NavigationService()
    monkeypatch.setattr(NavigationService, "_instance", nav)
    nav.navigation_state.navigation_mode = NavigationMode.AI
    prediction = SimpleNamespace(confidence=0.9, safety_override=True)

    async def ai_loop():
        await nav.apply_ai_prediction(prediction)  # navigation_service: safety_override

    nav._ai_task = asyncio.create_task(ai_loop())
    with pytest.raises(asyncio.CancelledError):
        await nav._ai_task

    assert set(bus.writes) == _neutral(tractor)
    assert tractor.state.left_lever == 0.0 and tractor.state.throttle == 0.0


# ----------------------------- 6: partial failure -----------------------------


async def test_a_failed_write_is_retried_once(tractor):
    bus = _Bus(tractor)
    await _drive(tractor)
    bus.writes.clear()
    bus.fail = {tractor.left_lever.cal.channel: 1}

    result = await tractor.emergency_stop()

    assert result["status"] == "emergency_stop" and result["failed"] == []
    assert set(bus.writes) == _neutral(tractor)


async def test_one_dead_channel_does_not_skip_the_others(tractor, caplog):
    bus = _Bus(tractor)
    await _drive(tractor)
    bus.writes.clear()
    bus.fail = {tractor.left_lever.cal.channel: 99}

    with caplog.at_level("ERROR"):
        result = await tractor.emergency_stop()

    assert result["status"] == "partial" and result["failed"] == ["left_lever"]
    assert set(bus.writes) == _neutral(tractor) - {(tractor.left_lever.cal.channel, 1500)}
    assert tractor.state.left_lever == 0.5  # not reported safe: the write never landed
    assert tractor.state.right_lever == 0.0 and tractor.state.throttle == 0.0
    assert any("left_lever" in r.getMessage() for r in caplog.records if r.levelname == "ERROR")


async def test_a_hung_write_does_not_block_the_rest(tractor):
    bus = _Bus(tractor)
    await _drive(tractor)
    bus.writes.clear()
    bus.hang = {tractor.left_lever.cal.channel}
    tractor.safing_write_timeout_s = 0.05

    result = await asyncio.wait_for(tractor.emergency_stop(), timeout=2.0)

    assert result["status"] == "partial" and result["failed"] == ["left_lever"]
    assert (tractor.throttle.cal.channel, tractor.throttle.cal.us_min) in bus.writes


async def test_a_failed_relay_does_not_skip_the_servos(tractor):
    bus = _Bus(tractor)
    await _drive(tractor)
    bus.writes.clear()
    tractor.engine_kill.set(True)

    def dead_relay(on):
        raise OSError("gpio busy")

    tractor.blade_pto.set = dead_relay

    result = await tractor.emergency_stop()

    assert result["status"] == "partial" and result["failed"] == ["blade_pto"]
    assert tractor.engine_kill.state is False
    assert set(bus.writes) == _neutral(tractor)


async def test_partial_stop_is_not_a_2xx(tractor):
    bus = _Bus(tractor)
    await _drive(tractor)
    bus.fail = {tractor.right_lever.cal.channel: 99}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for path in (
            "/api/v2/tractor/emergency-stop",
            "/api/v2/control/emergency",
            "/api/v2/control/emergency-stop",
        ):
            resp = await client.post(path, json={})
            assert resp.status_code == 500, path
            detail = resp.json()["detail"]
            assert isinstance(detail, str) and "right_lever" in detail  # the dashboard shows it
        # The navigation-mode stop is the same stop: never a 2xx when partial.
        resp = await client.post("/api/v2/nav/mode", json={"mode": "EMERGENCY_STOP"})
        assert resp.status_code == 500 and "right_lever" in resp.json()["detail"]
    assert estop_active()  # the latch holds whatever the actuators did


# --------------------------- 4: persistence ordering ---------------------------


class _SlowStore:
    """A latch store whose commit is slow, as a contended SQLite commit is."""

    def __init__(self, delay_s: float = 0.2):
        self.delay_s = delay_s
        self.row: dict | None = None
        self.save_threads: list[int] = []

    def save_estop_latch(self, active, reason=None):
        self.save_threads.append(threading.get_ident())
        time.sleep(self.delay_s)
        self.row = {"active": bool(active), "reason": reason}

    def load_estop_latch(self):
        return self.row


async def test_latch_is_persisted_off_the_loop_and_durable_on_return(tractor, monkeypatch):
    store = _SlowStore()
    monkeypatch.setattr(estop_handler, "_latch_store", store)
    bus = _Bus(tractor)
    await _drive(tractor)
    bus.writes.clear()
    stalls: list[float] = []

    async def heartbeat():  # what the command deadman needs: a loop that keeps turning
        while True:
            t0 = time.perf_counter()
            await asyncio.sleep(0.005)
            stalls.append(time.perf_counter() - t0)

    hb = asyncio.create_task(heartbeat())
    await asyncio.sleep(0.02)
    await trigger_emergency_stop("test")
    hb.cancel()

    assert set(bus.writes) == _neutral(tractor)
    assert store.row == {"active": True, "reason": "test"}  # durable before the stop returns
    assert store.save_threads and threading.get_ident() not in store.save_threads
    assert max(stalls) < store.delay_s  # the commit never held the event loop


async def test_every_stop_entry_point_leaves_a_durable_latch(tractor, monkeypatch):
    def fresh():
        estop_handler.unlatch_estop()
        store = _SlowStore(0.02)
        monkeypatch.setattr(estop_handler, "_latch_store", store)
        return store

    store = fresh()
    await tractor.emergency_stop("direct")
    assert store.row == {"active": True, "reason": "direct"}

    store = fresh()
    await trigger_emergency_stop("api")
    assert store.row == {"active": True, "reason": "api"}

    store = fresh()  # a watchdog with no platform callback still has to persist
    dog = Watchdog(EstopHandler(MotorAuthorization()), timeout_ms=1)
    await dog.start()
    await asyncio.sleep(0.1)
    await dog.stop()
    assert store.row == {"active": True, "reason": "watchdog_timeout"}

    store = fresh()
    get_safety_trigger_manager().trigger_tilt(40.0, 0.0, 30.0)
    await asyncio.gather(*list(_safing_tasks))
    assert store.row is not None and store.row["active"] is True

    store = fresh()  # safing blows up: the latch is durable all the same
    monkeypatch.setattr(tractor_module, "get_tractor_service", lambda: 1 / 0)
    await trigger_emergency_stop("broken")
    assert store.row == {"active": True, "reason": "broken"}


# ------------------------------ 3b: latch loader ------------------------------


class _Row:
    def __init__(self, row=None, error: Exception | None = None):
        self.row, self.error, self.saved = row, error, []

    def load_estop_latch(self):
        if self.error:
            raise self.error
        return self.row

    def save_estop_latch(self, active, reason=None):
        self.saved.append((active, reason))
        self.row = {"active": active, "reason": reason}


@pytest.mark.parametrize(
    "store",
    [
        _Row(error=OSError("database is locked")),
        _Row(row="not a dict"),
        _Row(row=[1, 2]),
        _Row(row={"reason": "no active key"}),
        _Row(row={"active": "yes", "reason": "not a bool"}),
    ],
)
def test_unreadable_latch_row_comes_up_latched(store, monkeypatch):
    monkeypatch.setattr(estop_handler, "_latch_store", store)
    assert restore_latch() is True
    assert estop_active()
    assert "persisted latch unreadable" in estop_handler.latch_reason()


def test_missing_or_clear_row_comes_up_clear(monkeypatch):
    for row in (None, {"active": False, "reason": None}):
        monkeypatch.setattr(estop_handler, "_latch_store", _Row(row=row))
        assert restore_latch() is False
        assert not estop_active()


def test_restore_does_not_rewrap_the_stored_reason(tmp_path, monkeypatch):
    db = str(tmp_path / "latch.db")
    monkeypatch.setattr(estop_handler, "_latch_store", PersistenceLayer(db))
    latch_estop("operator")
    for _ in range(3):  # three restarts
        estop_handler._safety_state["emergency_stop_active"] = False
        monkeypatch.setattr(estop_handler, "_latch_store", PersistenceLayer(db))
        assert restore_latch() is True
    assert PersistenceLayer(db).load_estop_latch() == {"active": True, "reason": "operator"}
    assert estop_handler.latch_reason() == "operator"


# ------------------------------- 3a: shutdown -------------------------------


def _quiet_monitor(monkeypatch):
    """A level IMU reading, not the SIM generator (which spikes past the tilt limit every 50 reads).

    These tests are about the stop path. A monitor that never reads would also hold the
    ``imu_reading`` gate (no reading, no authorisation), which is its own test.
    """
    from backend.src.safety import tractor_safety_monitor

    real = tractor_safety_monitor.TractorSafetyMonitor

    async def level_imu():
        return 0.0, 0.0

    # start_tractor_safety (called from the lifespan) builds the monitor from its own module.
    monkeypatch.setattr(
        tractor_safety_monitor,
        "TractorSafetyMonitor",
        lambda *a, **k: real(*a, imu_reader=level_imu, **k),
    )


async def test_graceful_shutdown_neutralises_without_latching(tractor, monkeypatch, tmp_path):
    db = str(tmp_path / "latch.db")
    monkeypatch.setattr(estop_handler, "_latch_store", PersistenceLayer(db))
    _quiet_monitor(monkeypatch)
    bus = _Bus(tractor)

    async with main_module.lifespan(app):
        await _drive(tractor)
        tractor.engine_kill.set(True)
        tractor.blade_pto.set(True)
        bus.writes.clear()

    assert set(bus.writes) == _neutral(tractor)
    assert tractor.engine_kill.state is False and tractor.blade_pto.state is False
    assert tractor.state.left_lever == 0.0 and tractor.state.blade_engaged is False
    assert not estop_active()  # a deploy must not need an operator clear
    assert PersistenceLayer(db).load_estop_latch() is None


async def test_shutdown_while_latched_still_parks_and_keeps_the_row(tractor, monkeypatch, tmp_path):
    db = str(tmp_path / "latch.db")
    PersistenceLayer(db).save_estop_latch(True, "operator")
    monkeypatch.setattr(estop_handler, "_latch_store", PersistenceLayer(db))
    _quiet_monitor(monkeypatch)
    bus = _Bus(tractor)

    async with main_module.lifespan(app):
        assert estop_active()
        tractor.left_lever.command(0.5)  # as if a pulse was left on the board
        bus.writes.clear()

    assert set(bus.writes) == _neutral(tractor)
    assert PersistenceLayer(db).load_estop_latch() == {"active": True, "reason": "operator"}


async def test_shutdown_cannot_hang_on_a_dead_bus(tractor, monkeypatch):
    _quiet_monitor(monkeypatch)
    bus = _Bus(tractor)
    monkeypatch.setattr(main_module, "SHUTDOWN_PARK_TIMEOUT_S", 0.2)
    started = time.perf_counter()
    async with main_module.lifespan(app):
        bus.hang = {0, 1, 2}
    assert time.perf_counter() - started < 10.0
    assert tractor.engine_kill.state is False and tractor.blade_pto.state is False


async def test_initialize_parks_the_kill_relay(tractor):
    tractor.engine_kill.set(True)  # a relay left energised by a crashed process
    await tractor.initialize()
    assert tractor.engine_kill.state is False
