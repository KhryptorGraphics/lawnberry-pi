"""Every stop-like path ends with levers neutral, PTO off and throttle idle. SIM only.

One test per row of the stop-path table. Each asserts the LAST pulse written
to every channel of a yielding bus and the PTO relay level, and that nothing
non-safe is written for several control periods afterwards.
"""

import asyncio
import logging

import pytest
from yielding_bus import SensorFeed

from backend.src.models import NavigationMode, Position
from backend.src.models.mission import MissionWaypoint
from backend.src.safety.estop_handler import trigger_emergency_stop
from backend.src.services import ai_inference_service, perimeter_recorder
from backend.src.services.autonomy_service import AutonomyService

FAR = MissionWaypoint(lat=40.01, lon=-75.0, blade_on=True)


async def _mission(rig, waypoint=FAR):
    mission = await rig.missions.create_mission("m", [waypoint])
    await rig.missions.start_mission(mission.id)
    await rig.driving()
    return mission


async def _drive_by_hand(rig) -> None:
    assert (await rig.tractor.set_throttle(0.8))["status"] == "ok"
    assert (await rig.tractor.set_levers(0.6, 0.6))["status"] == "ok"
    assert (await rig.tractor.engage_blade(True))["status"] == "ok"


def _status(rig, mission):
    return rig.missions.mission_statuses[mission.id]


# ------------------------------- operator -------------------------------


async def test_operator_revoke(drive_rig):
    await _drive_by_hand(drive_rig)
    assert await drive_rig.tractor.revoke_and_stop() == []
    await drive_rig.bus.assert_safe()
    assert drive_rig.tractor.state.authorized is False


async def test_stop_engine(drive_rig):
    await _drive_by_hand(drive_rig)
    assert (await drive_rig.tractor.stop_engine())["status"] == "ok"
    await drive_rig.bus.assert_safe()
    assert drive_rig.tractor.state.engine == "off"


# ------------------------------- missions -------------------------------


async def test_revoke_mid_mission(drive_rig):
    mission = await _mission(drive_rig)
    assert await drive_rig.tractor.revoke_and_stop() == []
    assert _status(drive_rig, mission).status == "paused"
    assert _status(drive_rig, mission).pause_reason == "not_authorized"
    await drive_rig.bus.assert_safe()
    assert drive_rig.tractor.state.authorized is False


async def test_revoke_pauses_the_mission_synchronously_so_a_reauthorise_cannot_keep_it(drive_rig):
    """Item 7: revoke then authorise inside one control period."""
    mission = await _mission(drive_rig)
    drive_rig.tractor.revoke()
    assert _status(drive_rig, mission).status == "paused"  # before any await
    drive_rig.tractor.authorize()
    await asyncio.sleep(0.3)
    await drive_rig.bus.assert_safe()
    assert _status(drive_rig, mission).status == "paused"
    assert _status(drive_rig, mission).pause_reason == "not_authorized"


async def test_operator_pause(drive_rig):
    mission = await _mission(drive_rig)
    await drive_rig.missions.pause_mission(mission.id)
    await drive_rig.bus.assert_safe()
    assert drive_rig.tractor.state.authorized is True  # a pause is not a revoke


async def test_resume_keeps_the_blade_off_until_the_waypoint_rule_engages_it(drive_rig):
    waypoints = [MissionWaypoint(lat=40.005, lon=-75.0, blade_on=True) for _ in range(2)]
    waypoints[1].lat = 40.01
    mission = await drive_rig.missions.create_mission("m", waypoints)
    await drive_rig.missions.start_mission(mission.id)
    await drive_rig.driving()
    await drive_rig.missions.pause_mission(mission.id)
    await drive_rig.missions.resume_mission(mission.id)
    await asyncio.sleep(0.5)
    assert drive_rig.tractor.state.moving  # the transit leg back to the waypoint ...
    assert drive_rig.tractor.blade_pto.state is False  # ... is driven with the blade off
    drive_rig.nav.navigation_state.current_position = Position(latitude=40.005, longitude=-75.0)
    await drive_rig.driving()  # the next waypoint's own rule engages it again


@pytest.fixture
async def feed(drive_rig):
    """The sensor feed the telemetry loop provides; a loss is the samples stopping."""
    nav = drive_rig.nav
    nav.heading_max_age_s = nav.position_max_age_s = 0.15
    nav.fix_holdoff_s = 0.3
    sensor_feed = await SensorFeed(nav).start()
    yield sensor_feed
    sensor_feed.stop()


async def test_forced_pause_when_the_heading_is_lost(drive_rig, feed):
    drive_rig.nav.sensor_loss_grace_s = 0.5
    mission = await _mission(drive_rig)
    feed.imu = False  # the heading samples stop arriving
    await asyncio.sleep(0.45)  # inside the grace: already not driving on the stale heading
    assert not drive_rig.tractor.state.moving
    assert _status(drive_rig, mission).status == "running"
    await asyncio.sleep(0.8)
    assert _status(drive_rig, mission).status == "paused"
    assert _status(drive_rig, mission).pause_reason == "heading_unavailable"
    feed.imu = True  # it comes back: nothing may move by itself
    await drive_rig.bus.assert_safe()
    assert _status(drive_rig, mission).status == "paused"


async def test_forced_pause_when_the_position_is_lost(drive_rig, feed):
    drive_rig.nav.sensor_loss_grace_s = 0.3
    mission = await _mission(drive_rig)
    feed.gps = False  # the fixes stop arriving
    await asyncio.sleep(1.2)
    assert _status(drive_rig, mission).pause_reason == "position_unavailable"
    feed.gps = True
    await drive_rig.bus.assert_safe()


async def test_a_short_heading_dropout_does_not_pause(drive_rig, feed):
    drive_rig.nav.sensor_loss_grace_s = 1.0
    mission = await _mission(drive_rig)
    feed.imu = False
    await asyncio.sleep(0.3)
    feed.imu = True
    await drive_rig.driving()  # after the hold-off
    assert _status(drive_rig, mission).status == "running"


async def test_abort(drive_rig):
    mission = await _mission(drive_rig)
    await drive_rig.missions.abort_mission(mission.id)
    await drive_rig.bus.assert_safe()
    assert _status(drive_rig, mission).status == "aborted"
    assert drive_rig.missions.driver() is None


async def test_completion(drive_rig):
    mission = await _mission(drive_rig)
    drive_rig.nav.navigation_state.current_position = Position(latitude=40.01, longitude=-75.0)
    for _ in range(100):
        if _status(drive_rig, mission).status == "completed":
            break
        await asyncio.sleep(0.02)
    assert _status(drive_rig, mission).status == "completed"
    await drive_rig.bus.assert_safe()


async def test_a_mission_task_that_dies_is_stopped_failed_and_logged(drive_rig, caplog):
    mission = await _mission(drive_rig)

    def boom(*_a, **_k):
        raise ZeroDivisionError("planner bug")

    drive_rig.nav.path_planner.calculate_bearing = boom
    with caplog.at_level(logging.ERROR):
        for _ in range(100):
            if _status(drive_rig, mission).status == "failed":
                break
            await asyncio.sleep(0.02)
    status = _status(drive_rig, mission)
    assert status.status == "failed" and status.failure_reason == "error"
    assert "planner bug" in status.reason_detail
    assert any(r.levelno >= logging.ERROR and mission.id in r.getMessage() for r in caplog.records)
    await drive_rig.bus.assert_safe()


async def test_autonomy_stop(drive_rig, monkeypatch):
    monkeypatch.setattr(
        "backend.src.services.autonomy_service.waypoints_from_map_config", lambda zones=None: [FAR]
    )
    autonomy = AutonomyService()
    assert (await autonomy.start())["status"] == "started"
    await drive_rig.driving()
    assert (await autonomy.stop())["status"] == "stopped"
    await drive_rig.bus.assert_safe()
    assert drive_rig.missions.driver() is None


# -------------------------------- AI loop --------------------------------


@pytest.fixture
async def ai_loop(drive_rig, monkeypatch):
    """The real AI drive loop, idling on a recorder that returns no frame."""

    class _Recorder:
        async def capture_frame(self):
            return None

    class _Inference:
        async def disable(self):
            return True

    monkeypatch.setattr(perimeter_recorder, "get_perimeter_recorder", _Recorder)
    monkeypatch.setattr(ai_inference_service, "get_ai_inference_service", _Inference)
    nav = drive_rig.nav
    nav.navigation_state.navigation_mode = NavigationMode.AI
    nav._ai_task = asyncio.create_task(nav._ai_inference_loop())
    await _drive_by_hand(drive_rig)  # what the last prediction left on the outputs
    await asyncio.sleep(0.05)
    return drive_rig


async def test_ai_loop_stop(ai_loop):
    assert await ai_loop.nav.stop_ai_navigation() is True
    await ai_loop.bus.assert_safe()


async def test_ai_loop_halt(ai_loop):
    ai_loop.nav.halt_for_estop()
    await asyncio.sleep(0.1)
    await ai_loop.bus.assert_safe()


async def test_ai_loop_halts_on_revoke(ai_loop):
    ai_loop.tractor.revoke()
    assert ai_loop.nav.navigation_state.navigation_mode == NavigationMode.MANUAL  # synchronous
    await asyncio.sleep(0.1)
    await ai_loop.bus.assert_safe()


# ------------------------ rows that already held ------------------------


async def test_estop_mid_mission(drive_rig):
    mission = await _mission(drive_rig)
    assert (await trigger_emergency_stop("test"))["status"] == "emergency_stop"
    await drive_rig.bus.assert_safe()
    assert _status(drive_rig, mission).status == "paused"
    assert drive_rig.tractor.state.authorized is False


async def test_shutdown_park_mid_mission(drive_rig):
    mission = await _mission(drive_rig)
    assert await drive_rig.tractor.park() == []
    await drive_rig.bus.assert_safe()
    assert _status(drive_rig, mission).status == "paused"
    assert drive_rig.tractor.state.authorized is False
