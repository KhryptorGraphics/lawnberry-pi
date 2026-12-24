"""Missions say why they were refused, paused or failed, and can finish. SIM only.

- a start is refused before the route answers: engine not marked running, no
  checkable boundary, a path outside it, or an unknown position
- the status carries ``pause_reason`` / ``failure_reason`` and a detail
- routes answer 404 only for an unknown mission and 409 for a refusal
- a mission passes its final waypoint and completes
"""

import asyncio
import json

import httpx
import pytest
from _tractor_fakes import alta_heard

from backend.src.main import app
from backend.src.models import NavigationMode, Position, SensorData
from backend.src.models.action_prediction import ActionPrediction
from backend.src.models.mission import MissionReason, MissionWaypoint
from backend.src.models.navigation_state import NavigationState, Waypoint
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.safety.estop_handler import latch_estop, unlatch_estop
from backend.src.services import mission_service as mission_module
from backend.src.services import tractor_service as tractor_module
from backend.src.services.mission_service import (
    MissionNotFound,
    MissionRefused,
    MissionService,
    get_mission_service,
)
from backend.src.services.navigation_service import NavigationService
from backend.src.services.tractor_service import TractorControlService

# A boundary from (lat 40.000, lon -75.001) to (lat 40.002, lon -74.999).
RING = [[-75.001, 40.0], [-74.999, 40.0], [-74.999, 40.002], [-75.001, 40.002]]
INSIDE = [(40.0005, -75.0), (40.001, -75.0), (40.0015, -75.0)]


def _save_map(tmp_path, monkeypatch, config) -> None:
    (tmp_path / "map_configuration_v2.json").write_text(json.dumps(config))
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))


def _boundary(ring=RING) -> dict:
    return {
        "zones": [{"zone_id": "yard", "zone_type": "boundary", "geometry": {"coordinates": [ring]}}]
    }


async def _feed(nav, lat: float, lon: float, heading: float = 0.0) -> None:
    """One sensor tick through the real feed: an RTK fix and a north-referenced IMU yaw."""
    await nav.update_navigation_state(
        SensorData(
            gps=GpsReading(
                latitude=lat,
                longitude=lon,
                accuracy=0.02,
                rtk_status="RTK_FIXED",
                correction_age_s=1.0,
            ),
            imu=ImuReading(yaw=heading),
        )
    )


@pytest.fixture
async def rig(monkeypatch, tmp_path):
    """Real mission + navigation + (SIM) tractor services, engine marked running."""
    _save_map(tmp_path, monkeypatch, _boundary())
    tractor = alta_heard(TractorControlService(config={"enabled": True}))
    tractor.authorize()
    tractor.state.engine = "running"
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    nav = NavigationService()
    nav.sim_now = 100.0  # the fake clock: a fix only goes stale when a test moves it
    nav._clock = lambda: nav.sim_now
    await _feed(nav, 40.0002, -75.0)
    monkeypatch.setattr(NavigationService, "_instance", nav)
    missions = MissionService(nav)
    monkeypatch.setattr(mission_module, "_mission_service_instance", missions)
    monkeypatch.setattr(mission_module, "get_mission_service", lambda *a, **k: missions)
    return missions, nav, tractor


@pytest.fixture
async def started(rig):
    missions, nav, tractor = rig
    mission = await missions.create_mission("m", _wps(INSIDE))
    await missions.start_mission(mission.id)
    yield missions, mission, nav, tractor
    for task in list(missions.mission_tasks.values()):
        task.cancel()
    await asyncio.sleep(0)


def _wps(points) -> list[MissionWaypoint]:
    return [MissionWaypoint(lat=lat, lon=lon) for lat, lon in points]


async def _loop_exit(missions, mission) -> None:
    """A paused loop exits up to one control period later."""
    for _ in range(100):
        if mission.id not in missions.mission_tasks:
            return
        await asyncio.sleep(0.02)
    raise AssertionError("the paused mission loop did not exit")


async def _refusal(missions, mission_id) -> MissionRefused:
    with pytest.raises(MissionRefused) as info:
        await missions.start_mission(mission_id)
    status = missions.mission_statuses[mission_id]
    assert status.status == "idle" and mission_id not in missions.mission_tasks
    return info.value


# ------------------------------ refused starts ------------------------------


async def test_start_is_refused_synchronously_when_the_engine_is_not_marked_running(rig):
    missions, _, tractor = rig
    tractor.state.engine = "off"
    mission = await missions.create_mission("m", _wps(INSIDE))
    refusal = await _refusal(missions, mission.id)
    assert refusal.reason == "engine_not_running"
    assert "engine is not running" in str(refusal)


async def test_start_is_refused_without_a_saved_boundary(rig, monkeypatch, tmp_path):
    missions, _, _ = rig
    _save_map(tmp_path, monkeypatch, {"zones": []})
    mission = await missions.create_mission("m", _wps(INSIDE))
    refusal = await _refusal(missions, mission.id)
    assert refusal.reason == "geofence" and "no mowing boundary is saved" in str(refusal)


async def test_start_is_refused_when_the_map_uses_the_legacy_sections(rig, monkeypatch, tmp_path):
    missions, _, _ = rig
    _save_map(tmp_path, monkeypatch, {"boundaries": [{"points": [[40.0, -75.0]]}], "zones": []})
    mission = await missions.create_mission("m", _wps(INSIDE))
    refusal = await _refusal(missions, mission.id)
    assert refusal.reason == "geofence" and "'boundaries'" in str(refusal)


async def test_start_is_refused_when_a_waypoint_is_outside_the_boundary(rig):
    missions, _, _ = rig
    mission = await missions.create_mission("m", _wps([INSIDE[0], (40.01, -75.0)]))
    refusal = await _refusal(missions, mission.id)
    assert refusal.reason == "geofence" and "leaves the mowing boundary" in str(refusal)
    assert "waypoint 1 to 2" in str(refusal)


async def test_start_is_refused_when_a_leg_crosses_an_exclusion_zone(rig, monkeypatch, tmp_path):
    missions, _, _ = rig
    hole = [[-75.0005, 40.0008], [-74.9995, 40.0008], [-74.9995, 40.0012], [-75.0005, 40.0012]]
    config = _boundary()
    config["zones"].append(
        {"zone_id": "pond", "zone_type": "exclusion", "geometry": {"coordinates": [hole]}}
    )
    _save_map(tmp_path, monkeypatch, config)
    mission = await missions.create_mission("m", _wps([INSIDE[0], INSIDE[2]]))
    refusal = await _refusal(missions, mission.id)
    assert refusal.reason == "geofence" and "exclusion zone" in str(refusal)


async def test_start_is_refused_while_the_position_is_unknown(rig):
    missions, nav, _ = rig
    nav.sim_now += 60.0  # the feed has been silent for a minute: the fix is stale
    mission = await missions.create_mission("m", _wps(INSIDE))
    refusal = await _refusal(missions, mission.id)
    assert refusal.reason == "position_unavailable" and "position is unknown" in str(refusal)


async def test_a_running_mission_cannot_be_started_twice(started):
    missions, mission, _, _ = started
    with pytest.raises(MissionRefused) as info:
        await missions.start_mission(mission.id)
    assert info.value.reason == "invalid_state"
    assert len(missions.mission_tasks) == 1


async def test_a_different_mission_cannot_be_started_while_one_runs(started):
    missions, mission, _, _ = started
    other = await missions.create_mission("other", _wps(INSIDE))  # its own id
    with pytest.raises(MissionRefused) as info:
        await missions.start_mission(other.id)
    assert info.value.reason == "another_mission_active" and mission.id in str(info.value)
    assert missions.mission_statuses[other.id].status == "idle"
    assert list(missions.mission_tasks) == [mission.id]


async def test_unknown_missions_are_not_found(rig):
    missions, _, _ = rig
    for call in (
        missions.start_mission,
        missions.pause_mission,
        missions.resume_mission,
        missions.abort_mission,
        missions.get_mission_status,
    ):
        with pytest.raises(MissionNotFound):
            await call("nope")


# ------------------------------ pause reasons ------------------------------


async def test_an_operator_pause_says_so(started):
    missions, mission, _, _ = started
    await missions.pause_mission(mission.id)
    status = await missions.get_mission_status(mission.id)
    assert status.status == "paused" and status.pause_reason == "operator"
    assert status.failure_reason is None


async def test_an_estop_pause_says_so(started):
    missions, mission, _, _ = started
    latch_estop("tractor_api")
    status = await missions.get_mission_status(mission.id)
    assert status.status == "paused" and status.pause_reason == "estop"
    assert "tractor_api" in status.reason_detail


async def test_a_geofence_breach_pause_says_so(started):
    missions, mission, _, _ = started
    latch_estop("geofence_breach")
    status = await missions.get_mission_status(mission.id)
    assert status.status == "paused" and status.pause_reason == "geofence"


async def test_a_refused_resume_is_recorded_and_a_good_one_clears_it(started):
    missions, mission, nav, _ = started
    await missions.pause_mission(mission.id)
    await _loop_exit(missions, mission)
    latch_estop("test")
    with pytest.raises(MissionRefused) as info:
        await missions.resume_mission(mission.id)
    assert info.value.reason == "estop"
    status = await missions.get_mission_status(mission.id)
    assert status.status == "paused" and status.pause_reason == "resume_refused"
    assert "Emergency stop active" in status.reason_detail

    unlatch_estop()
    await missions.resume_mission(mission.id)
    status = await missions.get_mission_status(mission.id)
    assert status.status == "running" and status.pause_reason is None
    assert status.reason_detail is None


async def test_a_resume_with_the_engine_off_is_refused_before_anything_runs(started):
    missions, mission, _, tractor = started
    await missions.pause_mission(mission.id)
    await _loop_exit(missions, mission)
    tractor.state.engine = "off"
    with pytest.raises(MissionRefused) as info:
        await missions.resume_mission(mission.id)
    assert info.value.reason == "engine_not_running"
    assert missions.mission_statuses[mission.id].status == "paused"


async def test_a_mission_that_raises_is_failed_with_the_reason(rig, monkeypatch):
    missions, nav, _ = rig

    async def boom(*args, **kwargs):
        raise RuntimeError("servo bus fell over")

    monkeypatch.setattr(nav, "execute_mission", boom)
    mission = await missions.create_mission("m", _wps(INSIDE))
    await missions.start_mission(mission.id)
    await asyncio.sleep(0.05)
    status = await missions.get_mission_status(mission.id)
    assert status.status == "failed" and status.failure_reason == "error"
    assert "servo bus fell over" in status.reason_detail


# -------------------------------- completion --------------------------------


def test_advance_waypoint_passes_the_final_waypoint():
    state = NavigationState()
    state.planned_path = [
        Waypoint(position=Position(latitude=40.0, longitude=-75.0)) for _ in range(2)
    ]
    assert state.advance_waypoint() is True and state.current_waypoint_index == 1
    assert state.advance_waypoint() is False  # no next waypoint...
    assert state.current_waypoint_index == 2  # ...and the path is finished
    assert state.get_current_waypoint() is None
    assert state.advance_waypoint() is False and state.current_waypoint_index == 2


async def test_a_mission_visits_every_waypoint_once_and_completes(rig):
    missions, nav, tractor = rig
    nav.waypoint_tolerance = 0.5
    targets: list[int] = []
    original = tractor.apply

    async def teleporting_apply(cmd, source="operator"):
        """Arrive at the waypoint being driven to, then run the telemetry hub's tick."""
        index = nav.navigation_state.current_waypoint_index
        targets.append(index)
        wp = nav.navigation_state.planned_path[index].position
        await _feed(nav, wp.latitude, wp.longitude)  # the hub's sensor read
        return await original(cmd, source=source)

    tractor.apply = teleporting_apply
    mission = await missions.create_mission("m", _wps(INSIDE))
    await missions.start_mission(mission.id)
    await asyncio.wait_for(missions.mission_tasks[mission.id], timeout=5.0)
    await asyncio.sleep(0)

    status = await missions.get_mission_status(mission.id)
    assert status.status == "completed" and status.completion_percentage == 100
    assert targets == [0, 1, 2], "every waypoint driven to, in order, none skipped"
    assert nav.navigation_state.navigation_mode == NavigationMode.IDLE
    assert tractor.state.left_lever == 0.0 and tractor.state.right_lever == 0.0


async def test_a_stop_after_the_last_waypoint_can_still_be_resumed(started):
    missions, mission, nav, _ = started
    nav.navigation_state.current_waypoint_index = len(mission.waypoints)  # path finished
    last = mission.waypoints[-1]
    await _feed(nav, last.lat, last.lon)
    latch_estop("test")
    status = await missions.get_mission_status(mission.id)
    assert status.status == "paused"
    assert status.current_waypoint_index == len(mission.waypoints) - 1
    unlatch_estop()
    await _loop_exit(missions, mission)
    await missions.resume_mission(mission.id)  # not refused as "outside the mission"
    await asyncio.wait_for(missions.mission_tasks[mission.id], timeout=5.0)
    await asyncio.sleep(0)
    assert (await missions.get_mission_status(mission.id)).status == "completed"


# ---------------------------------- routes ----------------------------------


@pytest.fixture
async def client(rig):
    missions, _, _ = rig
    app.dependency_overrides[get_mission_service] = lambda: missions
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.pop(get_mission_service, None)
    for task in list(missions.mission_tasks.values()):
        task.cancel()


@pytest.mark.parametrize("action", ["start", "pause", "resume", "abort"])
async def test_routes_answer_404_only_for_an_unknown_mission(client, action):
    response = await client.post(f"/api/v2/missions/nope/{action}")
    assert response.status_code == 404 and response.json()["detail"] == "Mission not found."
    assert (await client.get("/api/v2/missions/nope/status")).status_code == 404


async def test_routes_answer_409_with_the_reason_for_a_refusal(client, rig):
    missions, _, tractor = rig
    mission = await missions.create_mission("m", _wps(INSIDE))

    pause = await client.post(f"/api/v2/missions/{mission.id}/pause")
    assert pause.status_code == 409 and pause.json()["reason"] == "invalid_state"
    resume = await client.post(f"/api/v2/missions/{mission.id}/resume")
    assert resume.status_code == 409 and resume.json()["reason"] == "invalid_state"

    tractor.state.engine = "off"
    start = await client.post(f"/api/v2/missions/{mission.id}/start")
    assert start.status_code == 409
    assert start.json()["reason"] == "engine_not_running"
    assert "engine is not running" in start.json()["detail"]
    status = (await client.get(f"/api/v2/missions/{mission.id}/status")).json()
    assert status["status"] == "idle"
    assert status["pause_reason"] is None and status["failure_reason"] is None

    tractor.state.engine = "running"
    assert (await client.post(f"/api/v2/missions/{mission.id}/start")).status_code == 200
    assert (await client.post(f"/api/v2/missions/{mission.id}/pause")).status_code == 200
    status = (await client.get(f"/api/v2/missions/{mission.id}/status")).json()
    assert status["status"] == "paused" and status["pause_reason"] == "operator"


# ---------------------- authorisation gates autonomy ----------------------


async def test_mission_start_is_refused_when_not_authorised(rig, client):
    missions, _nav, tractor = rig
    tractor.revoke()
    mission = await missions.create_mission("m", _wps(INSIDE))

    with pytest.raises(MissionRefused) as info:
        await missions.start_mission(mission.id)
    assert info.value.reason == MissionReason.NOT_AUTHORIZED
    assert missions.mission_statuses[mission.id].status == "idle"
    assert tractor.state.authorized is False  # never auto-authorises

    resp = await client.post(f"/api/v2/missions/{mission.id}/start")
    assert resp.status_code == 409 and "not authorised" in resp.text


async def test_revoke_mid_mission_pauses_it_with_a_reason(started):
    missions, mission, _nav, tractor = started
    await asyncio.sleep(0.05)
    assert tractor.state.left_lever != 0.0  # it is driving

    await tractor.revoke_and_stop()
    await _loop_exit(missions, mission)

    status = missions.mission_statuses[mission.id]
    assert status.status == "paused"
    assert status.pause_reason == MissionReason.NOT_AUTHORIZED and status.reason_detail
    assert (tractor.state.left_lever, tractor.state.right_lever) == (0.0, 0.0)

    with pytest.raises(MissionRefused) as info:
        await missions.resume_mission(mission.id)
    assert info.value.reason == MissionReason.NOT_AUTHORIZED
    assert missions.mission_statuses[mission.id].status == "paused"

    tractor.authorize()
    await missions.resume_mission(mission.id)
    assert missions.mission_statuses[mission.id].status == "running"


async def test_operator_pause_stops_the_levers_without_authorisation(started):
    """The soft stop is a neutral command: it must not need authorisation."""
    missions, mission, nav, tractor = started
    await asyncio.sleep(0.05)
    tractor.revoke()  # flag only: the levers are still where the mission put them
    await nav._stop_platform()
    assert (tractor.state.left_lever, tractor.state.right_lever) == (0.0, 0.0)


# ------------------------------- AI drive -------------------------------


async def test_ai_drive_needs_authorisation(rig):
    _missions, nav, tractor = rig
    tractor.revoke()
    assert await nav.start_ai_navigation() is False
    assert nav.navigation_state.navigation_mode != NavigationMode.AI

    # Revoked while the loop is live: nothing is applied and AI mode ends, so
    # authorising again cannot restart the motion by itself.
    nav.navigation_state.navigation_mode = NavigationMode.AI
    nav.navigation_state.target_velocity = 1.0
    prediction = ActionPrediction(steering=0.0, throttle=0.5, blade=False, confidence=0.1)
    assert await nav.apply_ai_prediction(prediction) is False
    assert nav.navigation_state.navigation_mode == NavigationMode.MANUAL
    assert (tractor.state.left_lever, tractor.state.right_lever) == (0.0, 0.0)


# --------------------- a start the battery or the weather forbids ---------------------


def _clear_battery(monkeypatch):
    from backend.src.safety.safety_triggers import SafetyTriggerManager

    manager = SafetyTriggerManager()
    monkeypatch.setattr(
        "backend.src.safety.safety_triggers.get_safety_trigger_manager", lambda: manager
    )
    return manager


async def test_a_start_is_refused_while_the_battery_interlock_is_in_force(rig, monkeypatch):
    """R13: a flat battery refuses a start, with the voltage the trigger recorded."""
    missions, _, _ = rig
    manager = _clear_battery(monkeypatch)
    assert getattr(manager, "_active", {}) == {}
    manager.trigger_low_battery(11.2, 11.5)
    mission = await missions.create_mission("m", _wps(INSIDE))
    refusal = await _refusal(missions, mission.id)
    assert refusal.reason == MissionReason.LOW_BATTERY
    assert "battery is low (11.2 V)" in str(refusal)


async def test_a_start_is_allowed_once_the_battery_interlock_clears(rig, monkeypatch):
    missions, _, _ = rig
    manager = _clear_battery(monkeypatch)
    manager.trigger_low_battery(11.2, 11.5)
    manager.clear_low_battery()
    mission = await missions.create_mission("m", _wps(INSIDE))
    await missions.start_mission(mission.id)  # no refusal
    for task in list(missions.mission_tasks.values()):
        task.cancel()
    await asyncio.sleep(0)


async def test_a_start_is_refused_when_the_planning_advice_says_no_mow(rig, monkeypatch):
    """Rain or wind past the advice refuses a start; insufficient data does not."""
    missions, _, _ = rig
    _clear_battery(monkeypatch)
    from backend.src.services import weather_service as weather_module

    monkeypatch.setattr(
        weather_module.weather_service,
        "get_planning_advice",
        lambda current: {"advice": "no-mow", "reasons": ["rain 2.5 mm"]},
    )
    mission = await missions.create_mission("m", _wps(INSIDE))
    refusal = await _refusal(missions, mission.id)
    assert refusal.reason == MissionReason.WEATHER
    assert "rain 2.5 mm" in str(refusal)


async def test_insufficient_weather_data_does_not_refuse_a_start(rig, monkeypatch):
    missions, _, _ = rig
    _clear_battery(monkeypatch)
    from backend.src.services import weather_service as weather_module

    monkeypatch.setattr(
        weather_module.weather_service,
        "get_planning_advice",
        lambda current: {"advice": "insufficient-data", "reasons": ["no-sensor-data"]},
    )
    mission = await missions.create_mission("m", _wps(INSIDE))
    await missions.start_mission(mission.id)
    for task in list(missions.mission_tasks.values()):
        task.cancel()
    await asyncio.sleep(0)
