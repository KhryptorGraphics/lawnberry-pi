"""Review 5, the gate items: a no-fix GGA, the AI loop without a fresh prediction, a
parked IMU's uncertainty, the PTO on a fix blip, return-to-base during a mission.

Ported from ``temp/review5`` (r1f, r1d, r4b/r4c, r1b/r1c, r1e) onto ``nav_rig5``: the real
loops, driven through the sensor feed on a fake clock, with lever lag. SIM only.
"""

import pytest
from ai_frames import model_ready_frame
from fastapi import HTTPException
from nav_rig5 import ll, rect, until

from backend.src.models import NavigationMode, Position
from backend.src.models.action_prediction import ActionPrediction
from backend.src.models.mission import MissionWaypoint
from backend.src.models.tractor_control import EngineState
from backend.src.nav.heading_estimator import angle_diff
from backend.src.safety.estop_handler import latch_estop
from backend.src.services.autonomy_service import AutonomyService
from backend.src.services.mission_service import MissionRefused

BIG = [rect(-200, -200, 200, 200)]
TICK = 0.25  # one 5 Hz drive tick, with rounding room


async def _mission(sim, east: float, north: float, blade: bool = True, speed: int = 60):
    lat, lon = ll(east, north)
    mission = await sim.missions.create_mission(
        "m", [MissionWaypoint(lat=lat, lon=lon, blade_on=blade, speed=speed)]
    )
    await sim.missions.start_mission(mission.id)
    return mission, sim.missions.mission_statuses[mission.id]


def _blade_offs(log) -> int:
    return sum(1 for a, b in zip(log, log[1:], strict=False) if a[5] and not b[5])


# ------------------------------------------------------------------ 3: GGA quality 0


async def test_a_no_fix_gga_stops_the_mission_within_one_tick(rig5):
    """r1f (a): the receiver says NO_FIX (no lat/lon); it drove 1.9 s on the old RTK_FIXED."""
    sim = rig5(BIG, tau=0.5)
    plant = sim.plant
    plant.gps_mode = "nmea_fixed"
    await plant.idle(1.0)
    _, status = await _mission(sim, 0.0, 80.0)
    state = sim.tractor.state
    assert await until(lambda: state.moving, plant, 5.0)
    await until(lambda: False, plant, 5.0)
    plant.gps_mode = "nmea_nofix"
    dropped = plant.t
    assert await until(lambda: not state.moving, plant, 3.0)
    assert plant.t - dropped <= TICK
    assert sim.nav.fix_blocker()[0] == "position_unavailable"
    assert await until(lambda: status.status == "paused", plant, 5.0)
    assert status.pause_reason == "position_unavailable"


async def test_a_start_one_second_after_no_fix_is_refused(rig5):
    """r1f (b): parked, the receiver drops to quality 0, a start 1 s later was accepted."""
    sim = rig5(BIG)
    plant = sim.plant
    plant.gps_mode = "nmea_fixed"
    await plant.idle(1.0)
    assert sim.nav.fix_blocker() is None
    plant.gps_mode = "nmea_nofix"
    await plant.advance_by(0.2)  # ONE sample is enough
    reason, detail = sim.nav.fix_blocker()
    assert reason == "position_unavailable" and "NO_FIX" in detail
    await plant.idle(0.8)
    with pytest.raises(MissionRefused) as refused:
        await _mission(sim, 0.0, 80.0)
    assert refused.value.reason == "position_unavailable"
    assert not sim.tractor.state.moving


# ------------------------------------------------------------------ 2: the AI loop


class _Model:
    initialized = True
    mode = "forward"

    async def infer(self, frame, coverage_grid=None, datum=None):
        if _Model.mode == "raise":
            raise RuntimeError("cuda oom")
        confidence = 0.2 if _Model.mode == "low" else 0.9
        return ActionPrediction(steering=0.0, throttle=1.0, blade=True, confidence=confidence)

    async def enable(self):
        return True

    async def disable(self):
        pass


class _Frames:
    async def capture_frame(self):
        return None if _Model.mode == "no_frame" else model_ready_frame()


@pytest.mark.parametrize("mode", ["low", "raise", "no_frame"])
async def test_the_ai_loop_never_keeps_the_last_lever_command(rig5, monkeypatch, mode):
    """r1d: low confidence, a raising model or no frame kept the levers at the last
    command: 7.3 m in 15 s with the blade on."""
    monkeypatch.setattr(
        "backend.src.services.ai_inference_service.get_ai_inference_service", _Model
    )
    monkeypatch.setattr("backend.src.services.perimeter_recorder.get_perimeter_recorder", _Frames)
    _Model.mode = "forward"
    sim = rig5(BIG, tau=0.5)
    plant, state = sim.plant, sim.tractor.state
    await plant.idle(1.0)
    assert await sim.nav.start_ai_navigation()
    assert await until(lambda: state.moving and state.blade_engaged, plant, 6.0)
    await until(lambda: False, plant, 3.0)
    _Model.mode = mode
    switched, north = plant.t, plant.n
    try:
        assert await until(lambda: not state.moving, plant, 3.0)
        assert plant.t - switched <= 2 * TICK  # the tick in flight, then the neutral one
        assert await until(lambda: not sim.nav.ai_driving(), plant, 5.0)
        assert 1.5 <= plant.t - switched <= 3.0  # the default 2 s run of such ticks
        await until(lambda: False, plant, 10.0)
        assert plant.n - north < 0.6  # the lagging wheels coast; nothing drives on
        assert not state.moving and not state.blade_engaged
        assert sim.nav.navigation_state.navigation_mode == NavigationMode.MANUAL
        assert "prediction" in (await sim.nav.get_navigation_status())["ai_stop_reason"]
    finally:
        _Model.mode = "forward"


# ------------------------------------------------------------------ 5: a parked IMU


async def _learned(rig5, drift_deg_per_min: float):
    sim = rig5(BIG, heading=300.0, imu="relative")
    sim.plant.drift_dps = drift_deg_per_min / 60.0
    await sim.plant.learn_heading()
    assert sim.nav.navigation_state.heading_source == "imu_fused"
    return sim


async def test_a_parked_imu_never_reports_less_uncertainty_than_its_drift(rig5):
    """r4b: 6 deg/min of drift (the documented worst case) against an assumed 1."""
    sim = await _learned(rig5, 6.0)
    plant, state = sim.plant, sim.nav.navigation_state
    for _ in range(40):
        await plant.idle(5.0)
        if state.heading is None:
            break
        error = angle_diff(state.heading, plant.heading_deg)
        assert error <= state.heading_uncertainty_deg + 0.5, f"parked {plant.t - 1000:.0f} s"
        assert error < 8.0
    assert state.heading is None, "a heading 200 s old was still offered"


async def test_parked_four_minutes_on_a_drifting_imu_a_mission_does_not_start(rig5):
    """r4c: 24 degrees off, 4.1 reported: the 8 degree gate never tripped and it drove."""
    sim = await _learned(rig5, 6.0)
    plant = sim.plant
    await plant.idle(240.0)
    with pytest.raises(MissionRefused) as refused:
        await _mission(sim, plant.e, plant.n + 40.0)
    assert refused.value.reason == "heading_unavailable"
    assert not sim.tractor.state.moving


async def test_standing_counts_against_the_same_expiry_as_driving(rig5):
    sim = await _learned(rig5, 0.0)
    await sim.plant.idle(50.0)
    assert sim.nav.fix_blocker() is None  # under a minute: still usable
    await sim.plant.idle(15.0)
    assert sim.nav.fix_blocker()[0] == "heading_unavailable"


# ------------------------------------------------------------------ 7: the PTO on a blip


async def test_a_fix_blip_does_not_cycle_the_pto(rig5):
    """r1b/r1c: a 0.2 s float blip holds neutral for the 3 s hold-off; the blade dropped
    at +3.1 s and came back the tick the levers moved."""
    sim = rig5(BIG, tau=0.5)
    plant, state = sim.plant, sim.tractor.state
    await plant.idle(1.0)
    _, status = await _mission(sim, 0.0, 150.0)
    assert await until(lambda: state.moving and state.blade_engaged, plant, 6.0)
    await until(lambda: False, plant, 4.0)
    start = len(plant.log)
    plant.gps_mode = "float"
    await plant.advance_by(0.2)
    plant.gps_mode = "fixed"
    assert await until(lambda: not state.moving, plant, 1.0)
    assert await until(lambda: state.moving, plant, 6.0)  # the hold-off, then on
    await until(lambda: False, plant, 3.0)
    assert _blade_offs(plant.log[start:]) == 0
    assert state.blade_engaged and status.status == "running"


async def test_after_a_long_hold_the_blade_waits_for_a_second_of_motion(rig5):
    from backend.src.nav.gps_degradation import save_gps_policy

    sim = rig5(BIG, tau=0.5)  # first: it points the data directory at tmp_path
    save_gps_policy({"max_fix_age_s": 30.0})  # a long hold before the pause
    plant, state = sim.plant, sim.tractor.state
    await plant.idle(1.0)
    _, status = await _mission(sim, 0.0, 150.0)
    assert await until(lambda: state.moving and state.blade_engaged, plant, 6.0)
    plant.gps_mode = "none"
    assert await until(lambda: not state.moving, plant, 4.0)
    held = plant.t
    assert await until(lambda: not state.blade_engaged, plant, 10.0)
    assert 5.5 <= plant.t - held <= 7.0  # hold_blade_off_s, longer than the shortest hold
    plant.gps_mode = "fixed"
    assert await until(lambda: state.moving, plant, 8.0)
    moving = plant.t
    assert not state.blade_engaged  # never the tick the levers move
    assert await until(lambda: state.blade_engaged, plant, 3.0)
    assert 0.9 <= plant.t - moving <= 1.5
    assert status.status == "running"


# ------------------------------------------------------------------ 8: return to base


async def test_return_to_base_is_refused_while_a_mission_drives(rig5):
    """r1e: it reset the path, said "returning", and the mission ended "completed" at 19.6 m."""
    sim = rig5(BIG)
    plant = sim.plant
    await plant.idle(1.0)
    waypoints = [
        MissionWaypoint(lat=ll(0, 20 * k)[0], lon=ll(0, 20 * k)[1], blade_on=True, speed=60)
        for k in (1, 2, 3)
    ]
    mission = await sim.missions.create_mission("m", waypoints)
    await sim.missions.start_mission(mission.id)
    status, state = sim.missions.mission_statuses[mission.id], sim.nav.navigation_state
    assert await until(lambda: state.current_waypoint_index >= 1, plant, 120.0)
    sim.nav.set_home_position(Position(latitude=ll(0, 0)[0], longitude=ll(0, 0)[1]))
    with pytest.raises(HTTPException) as refused:
        await AutonomyService().return_to_base()
    assert refused.value.status_code == 409 and "mission" in refused.value.detail
    assert state.current_waypoint_index == 1 and len(state.planned_path) == 3
    assert state.navigation_mode == NavigationMode.AUTO and status.status == "running"
    assert await until(lambda: status.status != "running", plant, 200.0)
    assert status.status == "completed" and plant.n > 59.0  # the whole path, not a third


@pytest.mark.parametrize("gps_mode", ["single", "float", "nofix"])
async def test_return_to_base_is_refused_without_the_fix_a_mission_needs(rig5, gps_mode):
    """Review 4, found not fixed: ``return_home`` planned a path from any position at all,
    a single-point fix included, past the gate every mission start has."""
    sim = rig5(BIG)
    plant, state = sim.plant, sim.nav.navigation_state
    plant.gps_mode = gps_mode
    await plant.idle(1.0)
    sim.nav.navigation_state.current_position = Position(
        latitude=ll(3, 3)[0], longitude=ll(3, 3)[1]
    )  # a position is there; it is not RTK fixed
    sim.nav.set_home_position(Position(latitude=ll(0, 0)[0], longitude=ll(0, 0)[1]))
    result = await AutonomyService().return_to_base()
    assert result["status"] == "rejected" and result["reason"] == "position_unavailable"
    assert "RTK" in result["detail"] or "unknown" in result["detail"]
    assert state.navigation_mode != NavigationMode.RETURN_HOME and not state.planned_path
    assert not sim.tractor.state.moving


async def test_return_to_base_is_accepted_with_rtk_fixed_and_a_heading(rig5):
    sim = rig5(BIG)
    await sim.plant.idle(1.0)
    sim.nav.set_home_position(Position(latitude=ll(0, 5)[0], longitude=ll(0, 5)[1]))
    result = await AutonomyService().return_to_base()
    assert result["status"] == "returning"
    assert sim.nav.navigation_state.navigation_mode == NavigationMode.RETURN_HOME


# ------------------------------------------- R7: return to base drives through every gate


async def test_return_to_base_drives_home_through_the_leg_loop_with_the_blade_off(rig5):
    """R7: return_home used to plan a path and set RETURN_HOME with nothing to drive it."""
    sim = rig5(BIG)
    plant, state = sim.plant, sim.nav.navigation_state
    await plant.idle(1.0)
    sim.nav.set_home_position(Position(latitude=ll(0, 20)[0], longitude=ll(0, 20)[1]))
    assert (await AutonomyService().return_to_base())["status"] == "returning"
    assert await until(lambda: not sim.nav.returning_home(), plant, 120.0)
    assert state.path_status == "completed" and state.navigation_mode == NavigationMode.IDLE
    assert abs(plant.e) < 0.5 and abs(plant.n - 20.0) < 0.5, (plant.e, plant.n)
    assert not any(row[5] for row in plant.log), "a return is a transit: the blade stays off"
    assert sim.nav.return_home_stop_reason is None and not sim.tractor.state.moving


@pytest.mark.parametrize("gate", ["not_authorized", "engine_not_running", "estop", "geofence"])
async def test_return_to_base_is_refused_with_the_gate_that_refuses_it(rig5, gate):
    """R7: before, every one of these was accepted as "returning" (nothing checked them)."""
    sim = rig5(BIG)
    plant, state = sim.plant, sim.nav.navigation_state
    await plant.idle(1.0)
    home = (0, 300) if gate == "geofence" else (0, 20)  # 300 m north: outside the boundary
    sim.nav.set_home_position(Position(latitude=ll(*home)[0], longitude=ll(*home)[1]))
    if gate == "not_authorized":
        sim.tractor.revoke()
    elif gate == "engine_not_running":
        sim.tractor.state.engine = EngineState.OFF
    elif gate == "estop":
        latch_estop("test")
    result = await AutonomyService().return_to_base()
    assert result["status"] == "rejected" and result["reason"] == gate, result
    assert result["detail"].startswith("Cannot return to base: ")
    assert state.navigation_mode != NavigationMode.RETURN_HOME and not state.planned_path
    await plant.idle(2.0)
    assert not sim.nav.returning_home() and not sim.tractor.state.moving


async def test_a_revoke_ends_the_return_with_its_reason_and_it_never_resumes(rig5):
    sim = rig5(BIG)
    plant, tractor = sim.plant, sim.tractor
    await plant.idle(1.0)
    sim.nav.set_home_position(Position(latitude=ll(0, 60)[0], longitude=ll(0, 60)[1]))
    assert (await AutonomyService().return_to_base())["status"] == "returning"
    assert await until(lambda: tractor.state.moving, plant, 10.0)
    with pytest.raises(MissionRefused) as refused:  # one driver at a time
        mission = await sim.missions.create_mission(
            "m", [MissionWaypoint(lat=ll(0, 5)[0], lon=ll(0, 5)[1])]
        )
        await sim.missions.start_mission(mission.id)
    assert "the return to base" in str(refused.value)

    tractor.revoke()
    assert await until(lambda: not sim.nav.returning_home(), plant, 2.0)
    assert "authorisation" in sim.nav.return_home_stop_reason
    assert sim.nav.navigation_state.navigation_mode == NavigationMode.IDLE
    tractor.authorize()
    await plant.idle(3.0)
    assert not tractor.state.moving and plant.n < 55.0, "it does not resume by itself"
