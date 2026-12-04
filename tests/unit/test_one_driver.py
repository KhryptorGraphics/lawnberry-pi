"""Only one thing may drive at a time. SIM only, on a yielding bus.

- a start or resume is refused while ANY mission task is live or the AI loop runs
- the autonomy service refuses a second start and stops whatever is driving
- a mission is found by its own id, never by its waypoint ids
- a mission needs waypoints, a position and a heading before it starts
"""

import asyncio

import httpx
import pytest

from backend.src.main import app
from backend.src.models import NavigationMode
from backend.src.models.mission import MissionWaypoint
from backend.src.services.autonomy_service import AutonomyService
from backend.src.services.mission_service import MissionRefused

FAR = MissionWaypoint(lat=40.01, lon=-75.0, blade_on=True)
OTHER = MissionWaypoint(lat=40.012, lon=-75.0, blade_on=True)


async def _refused(call) -> MissionRefused:
    with pytest.raises(MissionRefused) as info:
        await call
    return info.value


def _live_tasks(rig) -> int:
    return sum(not t.done() for t in rig.missions.mission_tasks.values())


async def test_a_second_mission_is_refused_while_one_is_running(drive_rig):
    missions = drive_rig.missions
    first = await missions.create_mission("first", [FAR])
    second = await missions.create_mission("second", [OTHER])
    await missions.start_mission(first.id)
    await drive_rig.driving()

    refusal = await _refused(missions.start_mission(second.id))
    assert refusal.reason == "another_mission_active" and first.id in str(refusal)
    assert missions.mission_statuses[second.id].status == "idle"
    assert _live_tasks(drive_rig) == 1 and missions.driver() == first.id

    same = await _refused(missions.start_mission(first.id))  # the same id is refused too
    assert same.reason == "invalid_state"


async def test_a_paused_mission_cannot_be_resumed_while_another_drives(drive_rig):
    missions = drive_rig.missions
    first = await missions.create_mission("first", [FAR])
    second = await missions.create_mission("second", [OTHER])
    await missions.start_mission(first.id)
    await drive_rig.driving()
    await missions.pause_mission(first.id)
    await missions.start_mission(second.id)
    await drive_rig.driving()

    refusal = await _refused(missions.resume_mission(first.id))
    assert refusal.reason == "another_mission_active" and second.id in str(refusal)
    assert _live_tasks(drive_rig) == 1


async def test_missions_and_the_ai_loop_exclude_each_other(drive_rig):
    missions, nav = drive_rig.missions, drive_rig.nav
    mission = await missions.create_mission("m", [FAR])

    async def idle():
        await asyncio.sleep(30)

    nav._ai_task = asyncio.create_task(idle())
    refusal = await _refused(missions.start_mission(mission.id))
    assert refusal.reason == "another_mission_active" and "AI" in str(refusal)
    nav._ai_task.cancel()
    await asyncio.sleep(0)

    await missions.start_mission(mission.id)
    await drive_rig.driving()
    assert await nav.start_ai_navigation() is False
    assert nav.navigation_state.navigation_mode != NavigationMode.AI


async def test_autonomy_refuses_a_second_start_and_stop_stops_what_drives(drive_rig, monkeypatch):
    monkeypatch.setattr(
        "backend.src.services.autonomy_service.waypoints_from_map_config", lambda zones=None: [FAR]
    )
    autonomy = AutonomyService()
    started = await autonomy.start()
    assert started["status"] == "started"
    await drive_rig.driving()

    again = await autonomy.start()  # double click / second tab
    assert again["status"] == "rejected" and again["reason"] == "another_mission_active"
    assert again["mission_id"] == started["mission_id"]
    assert _live_tasks(drive_rig) == 1

    await autonomy.pause()
    again = await autonomy.start()  # still its own mission while paused
    assert again["status"] == "rejected" and again["reason"] == "another_mission_active"

    assert (await autonomy.stop())["status"] == "stopped"
    await drive_rig.bus.assert_safe()
    assert drive_rig.missions.driver() is None


async def test_autonomy_stop_and_pause_act_on_a_mission_it_did_not_start(drive_rig):
    mission = await drive_rig.missions.create_mission("planner", [FAR])
    await drive_rig.missions.start_mission(mission.id)
    await drive_rig.driving()
    autonomy = AutonomyService()

    paused = await autonomy.pause()
    assert paused["status"] == "paused" and paused["mission_id"] == mission.id
    await drive_rig.bus.assert_safe(0.2)
    assert (await autonomy.resume())["status"] == "running"
    await asyncio.sleep(0.3)
    assert drive_rig.tractor.state.moving

    assert (await autonomy.stop())["mission_id"] == mission.id
    await drive_rig.bus.assert_safe()
    assert drive_rig.missions.mission_statuses[mission.id].status == "aborted"


async def test_missions_that_share_waypoint_ids_are_told_apart(drive_rig):
    """The planner re-sent the same waypoint list (same ids) on every create."""
    missions = drive_rig.missions
    waypoints = [MissionWaypoint(id="2026-11-22T10:00:00.000Z", lat=40.01, lon=-75.0)]
    await missions.create_mission("front", waypoints)  # stays idle
    second = await missions.create_mission("front 2", waypoints)
    await missions.start_mission(second.id)
    await asyncio.sleep(0.5)
    assert drive_rig.tractor.state.moving  # it used to look at the idle one and never move

    drive_rig.tractor.revoke()
    assert missions.mission_statuses[second.id].status == "paused"


# --------------------------- before it may start ---------------------------


@pytest.mark.parametrize(
    "field,reason",
    [("heading", "heading_unavailable"), ("current_position", "position_unavailable")],
)
async def test_start_and_resume_need_a_heading_and_a_position(drive_rig, field, reason):
    missions, state = drive_rig.missions, drive_rig.nav.navigation_state
    mission = await missions.create_mission("m", [FAR])
    saved = getattr(state, field)
    setattr(state, field, None)
    refusal = await _refused(missions.start_mission(mission.id))
    assert refusal.reason == reason
    assert missions.mission_statuses[mission.id].status == "idle" and _live_tasks(drive_rig) == 0

    setattr(state, field, saved)
    await missions.start_mission(mission.id)
    await drive_rig.driving()
    await missions.pause_mission(mission.id)
    setattr(state, field, None)
    refusal = await _refused(missions.resume_mission(mission.id))
    assert refusal.reason == reason
    assert missions.mission_statuses[mission.id].status == "paused"
    await drive_rig.bus.assert_safe(0.2)


async def test_a_mission_without_waypoints_is_refused(drive_rig):
    with pytest.raises(ValueError, match="waypoint"):
        await drive_rig.missions.create_mission("empty", [])
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/api/v2/missions/create", json={"name": "x", "waypoints": []})
    assert resp.status_code == 422


async def test_routes_answer_409_naming_the_active_mission(drive_rig):
    missions = drive_rig.missions
    first = await missions.create_mission("first", [FAR])
    second = await missions.create_mission("second", [OTHER])
    await missions.start_mission(first.id)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(f"/api/v2/missions/{second.id}/start")
    assert resp.status_code == 409
    assert resp.json()["reason"] == "another_mission_active" and first.id in resp.json()["detail"]
