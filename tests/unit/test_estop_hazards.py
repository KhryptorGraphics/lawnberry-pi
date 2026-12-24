"""Stop-path hazards closed after the single-latch phase. SIM only.

- an E-stop parks a running mission; nothing moves the levers again until an
  explicit resume
- stop-class interlocks latch the same E-stop and block the clear while active
- the latch survives a backend restart
- the watchdog fires again after a clear
- revoke and stop-engine are accepted on a disabled tractor
"""

import asyncio
import json

import httpx
import pytest
from _tractor_fakes import alta_heard

from backend.src.core.persistence import PersistenceLayer
from backend.src.main import app
from backend.src.models import NavigationMode, Position
from backend.src.models.mission import MissionWaypoint
from backend.src.safety import estop_handler
from backend.src.safety.estop_handler import (
    EstopClearRefused,
    EstopHandler,
    clear_emergency_stop,
    estop_active,
    latch_estop,
    restore_latch,
    trigger_emergency_stop,
    unlatch_estop,
)
from backend.src.safety.motor_authorization import MotorAuthorization
from backend.src.safety.safety_triggers import get_safety_trigger_manager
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


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


class _LeverLog:
    """Counts lever commands that actually reach the (SIM) servos."""

    def __init__(self, svc: TractorControlService):
        self.moves: list[tuple[float, float]] = []
        original = svc.set_levers

        async def spy(left, right, source="operator", **kwargs):
            result = await original(left, right, source=source, **kwargs)
            if result["status"] == "ok" and (left or right):
                self.moves.append((left, right))
            return result

        svc.set_levers = spy


async def _wait_for(predicate, timeout=3.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "timed out"
        await asyncio.sleep(0.02)


@pytest.fixture
async def running_mission(tractor, monkeypatch, tmp_path):
    """A SIM mission that is really driving the tractor levers toward a far waypoint."""
    # A saved boundary around the whole run: a resume is refused without one.
    ring = [[-75.01, 39.99], [-74.99, 39.99], [-74.99, 40.02], [-75.01, 40.02]]
    zone = {"zone_id": "yard", "zone_type": "boundary", "geometry": {"coordinates": [ring]}}
    (tmp_path / "map_configuration_v2.json").write_text(json.dumps({"zones": [zone]}))
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    nav = NavigationService()
    nav.navigation_state.current_position = Position(latitude=40.0, longitude=-75.0)
    nav.navigation_state.heading = 0.0
    monkeypatch.setattr(NavigationService, "_instance", nav)
    missions = MissionService(nav)
    monkeypatch.setattr(mission_module, "_mission_service_instance", missions)
    monkeypatch.setattr(mission_module, "get_mission_service", lambda *a, **k: missions)

    tractor.authorize()
    tractor.state.engine = "running"  # an operator cranked it; missions never crank
    log = _LeverLog(tractor)
    mission = await missions.create_mission("far", [MissionWaypoint(lat=40.01, lon=-75.0)])
    await missions.start_mission(mission.id)
    await _wait_for(lambda: len(log.moves) >= 2)
    yield missions, mission, log, tractor
    for task in list(missions.mission_tasks.values()):
        task.cancel()
    await asyncio.sleep(0)


# ------------------------------- A1: mission -------------------------------


async def test_estop_parks_the_mission_and_clear_does_not_resume_it(running_mission):
    missions, mission, log, tractor = running_mission

    await trigger_emergency_stop("test")
    await asyncio.sleep(0.05)
    assert missions.mission_statuses[mission.id].status == "paused"
    assert mission.id not in missions.mission_tasks  # the loop is gone, not idling
    assert tractor.left_lever.value == 0.0 and tractor.right_lever.value == 0.0

    with pytest.raises(ValueError, match="Emergency stop active"):
        await missions.resume_mission(mission.id)
    with pytest.raises(ValueError, match="Emergency stop active"):
        await missions.start_mission(mission.id)

    await clear_emergency_stop()
    moves_at_clear = len(log.moves)
    await asyncio.sleep(0.6)  # three control periods
    assert len(log.moves) == moves_at_clear, "levers moved after the clear without a resume"
    assert tractor.left_lever.value == 0.0 and tractor.right_lever.value == 0.0
    assert missions.mission_statuses[mission.id].status == "paused"

    tractor.authorize()
    await missions.resume_mission(mission.id)  # the explicit operator action
    await _wait_for(lambda: len(log.moves) > moves_at_clear)


async def test_estop_cancels_the_ai_drive_loop(tractor):
    nav = NavigationService()
    nav.navigation_state.navigation_mode = NavigationMode.AI

    async def loop():
        while True:
            await asyncio.sleep(0.01)

    nav._ai_task = asyncio.create_task(loop())
    NavigationService._instance = nav
    try:
        await trigger_emergency_stop("test")
        await asyncio.sleep(0.05)
        assert nav._ai_task.cancelled()
        assert nav.navigation_state.navigation_mode == NavigationMode.MANUAL
        assert await nav.start_ai_navigation() is False  # refused while latched
    finally:
        NavigationService._instance = None


# ------------------------------ A2: interlocks ------------------------------


@pytest.mark.parametrize(
    "fire,clear,name",
    [
        (lambda m: m.trigger_tilt(40.0, 0.0, 30.0), lambda m: m.clear_tilt(), "tilt_detected"),
        (
            lambda m: m.trigger_obstacle(0.1, 0.3),
            lambda m: m.clear_obstacle(),
            "obstacle_detected",
        ),
    ],
)
async def test_stop_class_interlock_latches_and_blocks_the_clear(tractor, fire, clear, name):
    tractor.authorize()
    tractor.state.engine = "running"
    await tractor.engage_blade(True)
    await tractor.set_levers(0.5, 0.5)
    mgr = get_safety_trigger_manager()

    assert fire(mgr) is True
    assert estop_active()  # latched before the trigger call returned
    await asyncio.sleep(0.05)  # the scheduled safing
    assert tractor.left_lever.value == 0.0 and tractor.blade_pto.state is False
    assert tractor.get_state().authorized is False

    with pytest.raises(EstopClearRefused, match=name):
        await clear_emergency_stop()
    assert estop_active()

    clear(mgr)
    await clear_emergency_stop()
    assert not estop_active()


async def test_advisory_interlocks_do_not_latch():
    mgr = get_safety_trigger_manager()
    assert mgr.trigger_low_battery(10.0, 11.0) is True
    assert mgr.trigger_high_temp(90.0, 80.0) is True
    assert not estop_active()


async def test_clear_routes_answer_409_while_an_interlock_is_active(tractor, client):
    assert (await client.post("/api/v2/debug/sensors/inject-tilt", json={"roll_deg": 60.0})).json()[
        "over_threshold"
    ] is True
    assert (await client.get("/api/v2/tractor/state")).json()["emergency_stop_active"] is True
    assert (await client.post("/api/v2/tractor/clear-emergency")).status_code == 409
    resp = await client.post("/api/v2/control/emergency_clear", json={"confirmation": True})
    assert resp.status_code == 409
    assert estop_active()


# ------------------------------ A4: persistence ------------------------------


def test_latch_survives_a_restart_and_a_clear_does_too(tmp_path, monkeypatch):
    db = str(tmp_path / "latch.db")
    monkeypatch.setattr(estop_handler, "_latch_store", PersistenceLayer(db))

    latch_estop("operator")
    estop_handler._safety_state["emergency_stop_active"] = False  # the process dies
    monkeypatch.setattr(estop_handler, "_latch_store", PersistenceLayer(db))  # and restarts
    assert restore_latch() is True
    assert estop_active()

    unlatch_estop()
    monkeypatch.setattr(estop_handler, "_latch_store", PersistenceLayer(db))
    assert restore_latch() is False
    assert not estop_active()


def test_fresh_database_comes_up_clear(tmp_path, monkeypatch):
    monkeypatch.setattr(estop_handler, "_latch_store", PersistenceLayer(str(tmp_path / "new.db")))
    assert restore_latch() is False
    assert not estop_active()


def test_a_database_error_never_blocks_the_latch(monkeypatch):
    class Broken:
        def save_estop_latch(self, *a, **k):
            raise OSError("disk full")

    monkeypatch.setattr(estop_handler, "_latch_store", Broken())
    latch_estop("operator")
    assert estop_active()


# -------------------------------- A4: watchdog --------------------------------


async def test_watchdog_fires_again_after_a_clear():
    fired = []

    async def on_timeout():
        fired.append(1)

    wd = Watchdog(EstopHandler(MotorAuthorization()), timeout_ms=30, on_timeout=on_timeout)
    await wd.start()
    try:
        await _wait_for(lambda: len(fired) == 1)
        assert estop_active()
        await asyncio.sleep(0.1)
        assert len(fired) == 1  # latched and still stale: no repeat

        unlatch_estop()  # operator clears, heartbeat still missing
        await _wait_for(lambda: len(fired) == 2)
        assert estop_active()

        unlatch_estop()  # heartbeat back: stays quiet
        for _ in range(10):
            wd.heartbeat()
            await asyncio.sleep(0.01)
        assert len(fired) == 2 and not estop_active()

        await _wait_for(lambda: len(fired) == 3)  # heartbeat lost again: fires again
    finally:
        await wd.stop()


# ------------------------- A5: safe-direction commands -------------------------


async def test_revoke_and_stop_engine_are_accepted_on_a_disabled_tractor(monkeypatch, client):
    svc = alta_heard(TractorControlService(config={"enabled": False}))
    assert svc.authorize()["status"] == "ok"
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)

    assert (await client.post("/api/v2/tractor/revoke")).json() == {"status": "revoked"}
    assert svc.get_state().authorized is False
    stop = await client.post("/api/v2/tractor/stop-engine")
    assert stop.status_code == 200 and stop.json()["engine"] == "off"
    assert (await client.post("/api/v2/tractor/emergency-stop")).status_code == 200
    assert (await client.post("/api/v2/tractor/clear-emergency")).status_code == 503  # gated


async def test_autonomy_start_and_resume_report_the_refusal(monkeypatch):
    from backend.src.services.autonomy_service import AutonomyService

    monkeypatch.setattr(
        "backend.src.services.autonomy_service.mission_plan",
        lambda zones: ([MissionWaypoint(lat=40.0, lon=-75.0)], None),
    )
    latch_estop("test")
    svc = AutonomyService()
    started = await svc.start()
    assert started["status"] == "rejected" and "Emergency stop active" in started["detail"]

    svc._mission_id = "does-not-exist"
    resumed = await svc.resume()
    assert resumed["status"] == "rejected"


@pytest.mark.parametrize(
    "path,over,back",
    [
        ("/api/v2/debug/sensors/inject-tilt", {"roll_deg": 60.0}, {"roll_deg": 0.0}),
        (
            "/api/v2/debug/sensors/inject-tof",
            {"position": "left", "distance_m": 0.01},
            {"position": "left", "distance_m": 3.0},
        ),
    ],
)
async def test_injected_interlock_can_be_ended_and_then_cleared_over_http(
    tractor, client, path, over, back
):
    """No deadlock: an interlock raised through the API can be ended through the API."""
    from backend.src.core.globals import _debug_overrides

    _debug_overrides.clear()
    try:
        assert (await client.post(path, json=over)).status_code == 200
        assert estop_active()
        assert (await client.post("/api/v2/tractor/clear-emergency")).status_code == 409

        assert (await client.post(path, json=back)).status_code == 200
        assert estop_active()  # ending the interlock never clears the latch by itself
        assert (await client.post("/api/v2/tractor/clear-emergency")).status_code == 200
        assert not estop_active()
    finally:
        _debug_overrides.clear()


async def test_aborting_a_mission_while_latched_does_not_raise(running_mission):
    missions, mission, log, tractor = running_mission
    await trigger_emergency_stop("test")
    await missions.abort_mission(mission.id)  # before any clear
    assert missions.mission_statuses[mission.id].status == "aborted"
    assert tractor.left_lever.value == 0.0 and tractor.right_lever.value == 0.0


def test_config_written_for_the_old_platform_still_loads(tmp_path):
    """A deployed Pi still has the removed keys on disk; startup must not break on them."""
    from backend.src.core.config_loader import ConfigLoader
    from backend.src.models.settings import HardwareSettings

    (tmp_path / "hardware.yaml").write_text(
        "power_monitor: true\nmotor_controller: robohat-rp2040\nblade_controller: ibt-4\n"
    )
    (tmp_path / "limits.yaml").write_text(
        "ultrasonic_obstacle_distance_cm: 30.0\nultrasonic_enabled: false\n"
    )
    hardware, limits = ConfigLoader(config_dir=str(tmp_path)).get()
    assert hardware.power_monitor is True
    assert not hasattr(limits, "ultrasonic_enabled")
    assert HardwareSettings(sim_mode=False, robohat_port="/dev/ttyACM0").sim_mode is False
