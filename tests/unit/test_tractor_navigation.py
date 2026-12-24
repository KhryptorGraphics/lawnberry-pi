"""Tests for zero-turn mower (twin-lever hydrostatic drive) autonomous waypoint
navigation in NavigationService.

Modeled on tests/unit/test_ai_navigation_loop.py's style: direct NavigationService
instantiation with monkeypatch on the lazily-imported get_tractor_service()/
get_mission_service() factories (no FastAPI app, no real hardware).
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from backend.src.models import NavigationMode, Position, SensorData
from backend.src.models.action_prediction import ActionPrediction
from backend.src.models.mission import MissionWaypoint
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.services.navigation_service import NavigationService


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


async def _nav_at(lat: float, lon: float, heading: float = 0.0) -> NavigationService:
    """A NavigationService whose position and heading came through the sensor feed."""
    nav = NavigationService()
    nav._clock = lambda: 100.0  # frozen: the fix never goes stale during the test
    await _feed(nav, lat, lon, heading)
    return nav


class _FakeTractorState:
    def __init__(self, engine_running: bool):
        self.engine_running = engine_running
        self.authorized = True  # these tests are about the drive math, not the gate
        # What the blade rule and the fence margin read: levers accepted and moving.
        self.moving, self.blade_engaged = True, False
        self.left_lever = self.right_lever = 0.0


class _FakeTractor:
    """Minimal stand-in for TractorControlService, fully controlled by tests.

    Deliberately has no authorize()/revoke()/clear_emergency()/set_left_lever()/
    set_right_lever() -- if production code ever calls one of those, the test
    fails loudly with AttributeError instead of silently passing. Production
    code only needs apply() (per-tick drive) and set_levers() (soft stop).
    """

    def __init__(self, enabled: bool, engine_running: bool = True):
        self.enabled = enabled
        self.state = _FakeTractorState(engine_running)
        self.applied: list = []
        self.levers_calls: list[tuple[float, float]] = []
        self.blade_calls: list[bool] = []
        self.emergency_stop_calls = 0

    async def apply(self, cmd, source: str = "operator"):
        self.applied.append(cmd)
        return {"status": "applied"}

    def engine_evidence_age_s(self):
        return None  # never judged: the real one is in test_mission_guards.py

    async def set_levers(self, left: float, right: float, source: str = "operator"):
        self.levers_calls.append((left, right))
        return {"status": "ok", "left_lever": left, "right_lever": right}

    async def engage_blade(self, on: bool):
        self.blade_calls.append(bool(on))
        return {"status": "ok", "blade_engaged": bool(on)}

    async def emergency_stop(self):
        self.emergency_stop_calls += 1
        return {"status": "emergency_stop"}


def _patch_tractor(monkeypatch, tractor: _FakeTractor) -> None:
    monkeypatch.setattr("backend.src.services.tractor_service.get_tractor_service", lambda: tractor)


def _patch_empty_mission_service(monkeypatch) -> None:
    monkeypatch.setattr(
        "backend.src.services.mission_service.get_mission_service",
        lambda: SimpleNamespace(missions={}, mission_statuses={}),
    )


# --------------------- set_speed ---------------------


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
async def test_set_speed_refuses_a_demand_that_is_not_a_number(monkeypatch, bad):
    tractor = _FakeTractor(enabled=True)
    _patch_tractor(monkeypatch, tractor)
    nav = NavigationService()

    await nav.set_speed(0.4, 0.2)  # a normal demand drives, as fractions of max_speed
    for demand in ((bad, 0.2), (0.2, bad)):
        with pytest.raises(ValueError):
            await nav.set_speed(*demand)

    assert tractor.levers_calls == [(0.5, 0.25), (0.0, 0.0), (0.0, 0.0)]  # never full speed
    assert nav.navigation_state.target_velocity == 0.0


# --------------------- go_to_waypoint: tractor command math ---------------------


async def test_go_to_waypoint_tractor_command_sign_and_values(monkeypatch):
    """A known +20deg heading error must produce lever values matching the
    differential path's exact formula (left_speed/right_speed normalized onto
    -1..1 by max_speed), with the correct sign: the target is CLOCKWISE of the
    heading, so the mower turns right, which means the LEFT lever pulls ahead
    (as ActionPrediction.to_motor_commands slows the right side for a right turn).
    The opposite sign, which this test used to pin, steers away from the target."""
    waypoint = MissionWaypoint(lat=40.0005, lon=-83.0005, blade_on=True, speed=50)
    target_pos = Position(latitude=waypoint.lat, longitude=waypoint.lon)
    bearing = NavigationService().path_planner.calculate_bearing(
        Position(latitude=40.0, longitude=-83.0), target_pos
    )
    # Current heading trails the target bearing by 20deg -> heading_error = +20
    # (a right turn is needed), safely away from the 30deg sharp-turn threshold.
    heading = (bearing - 20.0) % 360
    nav = await _nav_at(40.0, -83.0, heading)
    nav.blade_reengage_delay_s = 0.0  # the blade's wait for motion is tested elsewhere

    _patch_empty_mission_service(monkeypatch)
    tractor = _FakeTractor(enabled=True)

    async def _apply_then_arrive(cmd, source="operator"):
        tractor.applied.append(cmd)
        await _feed(nav, waypoint.lat, waypoint.lon, heading)  # arrive next tick
        return {"status": "applied"}

    tractor.apply = _apply_then_arrive
    _patch_tractor(monkeypatch, tractor)

    await nav.go_to_waypoint(waypoint)

    assert len(tractor.applied) == 1
    cmd = tractor.applied[0]

    # base_speed = 0.5 * 0.8 = 0.4 (waypoint speed=50, max_speed=0.8); turn_effort
    # = 20/45. Same left_speed/right_speed formula as the differential branch,
    # then normalized onto the -1..1 lever range by max_speed.
    turn_effort = 20.0 / 45.0
    expected_left = (0.4 * (1 + turn_effort)) / nav.max_speed
    expected_right = (0.4 * (1 - turn_effort)) / nav.max_speed
    assert cmd.left_lever == pytest.approx(expected_left, abs=1e-6)
    assert cmd.right_lever == pytest.approx(expected_right, abs=1e-6)
    assert cmd.left_lever > cmd.right_lever  # right turn: left lever pulled ahead
    assert cmd.blade_engaged is True
    assert cmd.throttle == pytest.approx(nav.tractor_engine_throttle)

    # Arrival is a soft stop: both levers to neutral, no authorization revoked.
    assert tractor.levers_calls == [(0.0, 0.0)]
    assert tractor.emergency_stop_calls == 0


# ------------------------- soft-stop vs. hard-stop -------------------------


async def test_go_to_waypoint_interrupted_uses_soft_stop(monkeypatch):
    """Mission interruption (pause/abort) must zero both drive levers without
    revoking tractor authorization -- never emergency_stop()."""
    nav = await _nav_at(40.0, -83.0)

    waypoint = MissionWaypoint(lat=40.01, lon=-83.01)
    monkeypatch.setattr(
        "backend.src.services.mission_service.get_mission_service",
        lambda: SimpleNamespace(
            missions={"m1": SimpleNamespace(waypoints=[waypoint])},
            mission_statuses={"m1": SimpleNamespace(status="paused")},
        ),
    )
    tractor = _FakeTractor(enabled=True)
    _patch_tractor(monkeypatch, tractor)

    await nav.go_to_waypoint(waypoint, mission_id="m1")  # found by its id, not by waypoint id

    assert tractor.levers_calls == [(0.0, 0.0)]
    assert tractor.emergency_stop_calls == 0
    assert tractor.applied == []


async def test_go_to_waypoint_apply_failure_triggers_hard_stop(monkeypatch):
    """An actual tractor.apply() fault is the one case that escalates to the
    full emergency_stop() (authorization revoked), not the soft stop."""
    nav = await _nav_at(40.0, -83.0)

    waypoint = MissionWaypoint(lat=40.001, lon=-83.001)
    _patch_empty_mission_service(monkeypatch)
    tractor = _FakeTractor(enabled=True)

    async def _boom(cmd, source="operator"):
        raise RuntimeError("i2c bus fault")

    tractor.apply = _boom
    _patch_tractor(monkeypatch, tractor)

    await nav.go_to_waypoint(waypoint)

    assert tractor.emergency_stop_calls == 1
    assert tractor.levers_calls == []


# --------------------------- engine auto-start gating ---------------------------


async def test_execute_mission_refuses_when_engine_not_running(monkeypatch):
    """The starter is press-and-hold with a person at the mower: a mission never cranks."""
    nav = NavigationService()
    _patch_empty_mission_service(monkeypatch)
    tractor = _FakeTractor(enabled=True, engine_running=False)
    _patch_tractor(monkeypatch, tractor)
    mission = SimpleNamespace(id="m1", name="Mission 1", waypoints=[])

    with pytest.raises(RuntimeError, match="engine is not running"):
        await nav.execute_mission(mission)

    # Failed before any state mutation; the fake has no starter method at all,
    # so any attempt to crank would raise AttributeError instead.
    assert nav.navigation_state.navigation_mode == NavigationMode.IDLE
    assert tractor.applied == [] and tractor.levers_calls == []


async def test_execute_mission_runs_when_engine_already_running(monkeypatch):
    nav = NavigationService()
    _patch_empty_mission_service(monkeypatch)
    tractor = _FakeTractor(enabled=True, engine_running=True)
    _patch_tractor(monkeypatch, tractor)
    mission = SimpleNamespace(id="m2", name="Mission 2", waypoints=[])

    await nav.execute_mission(mission)

    assert nav.navigation_state.navigation_mode == NavigationMode.IDLE


# ------------------------------ emergency_stop() ------------------------------


async def test_emergency_stop_calls_tractor_when_enabled(monkeypatch):
    nav = NavigationService()
    tractor = _FakeTractor(enabled=True)
    _patch_tractor(monkeypatch, tractor)

    assert await nav.emergency_stop() is True
    assert tractor.emergency_stop_calls == 1


async def test_emergency_stop_safes_tractor_even_when_disabled(monkeypatch):
    """E-stop goes through the one shared latch, which safes the tractor
    regardless of ``enabled`` (off/neutral is the safe direction)."""
    nav = NavigationService()
    tractor = _FakeTractor(enabled=False)
    _patch_tractor(monkeypatch, tractor)

    assert await nav.emergency_stop() is True
    assert tractor.emergency_stop_calls == 1


# ------------------------- blade-command path audit -------------------------


async def test_go_to_waypoint_drives_the_blade_through_the_tractor_command(monkeypatch):
    """The blade/PTO has exactly one path: tractor.apply()'s blade_engaged field."""
    monkeypatch.setenv("SIM_MODE", "0")
    nav = await _nav_at(40.0, -83.0)
    nav.blade_reengage_delay_s = 0.0  # the blade's wait for motion is tested elsewhere

    waypoint = MissionWaypoint(lat=40.001, lon=-83.001, blade_on=True)
    _patch_empty_mission_service(monkeypatch)
    tractor = _FakeTractor(enabled=True)

    async def _apply_then_arrive(cmd, source="operator"):
        tractor.applied.append(cmd)
        await _feed(nav, 40.001, -83.001)
        return {"status": "applied"}

    tractor.apply = _apply_then_arrive
    _patch_tractor(monkeypatch, tractor)

    await nav.go_to_waypoint(waypoint)

    assert len(tractor.applied) == 1
    assert tractor.applied[0].blade_engaged is True


# ----------------------- action_prediction -> tractor command -----------------------


def test_action_prediction_to_tractor_command_reuses_motor_math():
    """to_tractor_command() must reuse to_motor_commands()'s exact arcade-mix
    values, just renamed onto the lever fields, with gear/clutch forcing gone."""
    p = ActionPrediction(steering=-0.4, throttle=0.6, blade=True, confidence=0.9)
    motors = p.to_motor_commands()
    cmd = p.to_tractor_command()

    assert cmd.left_lever == pytest.approx(motors["left_speed"])
    assert cmd.right_lever == pytest.approx(motors["right_speed"])
    assert cmd.left_lever == pytest.approx(0.36)
    assert cmd.right_lever == pytest.approx(0.6)
    assert cmd.throttle == pytest.approx(0.75)  # steady mowing RPM, not driven by the model
    assert cmd.blade_engaged is True


# --------------------- regression guard: differential path ---------------------


async def test_go_to_waypoint_differential_path_unchanged_when_tractor_disabled(monkeypatch):
    """The differential-drive branch gets the same left/right values as the tractor
    branch: for a target clockwise of the heading (a right turn) the LEFT side is
    the faster one. This used to pin the opposite sign, which turned away. A large
    heading change is an arc at half speed with ``coverage_turn: arc`` and a
    counter-rotation on the spot (no ground speed) with the default ``pivot``."""
    pivot = 0.3 * 40.0 / 90.0 * 0.8  # pivot_lever x error / 90 x max_speed
    scenarios = (
        # (coverage_turn, heading_offset_deg, expected_left, expected_right)
        ("pivot", 20.0, 0.4 * (1 + 20.0 / 45.0), 0.4 * (1 - 20.0 / 45.0)),
        ("arc", 40.0, 0.2 * (1 + 40.0 / 45.0), 0.2 * (1 - 40.0 / 45.0)),  # >30 -> halved
        ("pivot", 40.0, pivot, -pivot),
    )
    for turn, heading_offset, expected_left, expected_right in scenarios:
        waypoint = MissionWaypoint(lat=40.0005, lon=-83.0005, speed=50)
        target_pos = Position(latitude=waypoint.lat, longitude=waypoint.lon)
        bearing = NavigationService().path_planner.calculate_bearing(
            Position(latitude=40.0, longitude=-83.0), target_pos
        )
        heading = (bearing - heading_offset) % 360
        nav = await _nav_at(40.0, -83.0, heading)
        nav.fence = replace(nav.fence, turn=turn)

        _patch_empty_mission_service(monkeypatch)
        tractor = _FakeTractor(enabled=False)
        _patch_tractor(monkeypatch, tractor)

        speed_calls: list[tuple[float, float]] = []

        async def _capture(left, right, _calls=speed_calls, _nav=nav, _hdg=heading):
            _calls.append((left, right))
            await _feed(_nav, 40.0005, -83.0005, _hdg)  # arrive next tick

        monkeypatch.setattr(nav, "set_speed", _capture)

        await nav.go_to_waypoint(waypoint)

        assert len(speed_calls) == 2, heading_offset
        left, right = speed_calls[0]
        assert left == pytest.approx(expected_left, abs=1e-6), heading_offset
        assert right == pytest.approx(expected_right, abs=1e-6), heading_offset
        assert speed_calls[1] == (0.0, 0.0)  # soft stop at arrival
        assert tractor.applied == []
