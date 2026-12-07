"""Who the obstacle limiter at the tractor's lever chokepoint caps (WP3 follow-ups).

The obstacle limiter the lifespan attaches to the tractor (``attach_motion_limiter``) caps every
autonomous command source. A mission leg and the AI loop used to send their commands unlabelled,
i.e. as ``operator``, so only the navigation's own per-tick guard capped them: one layer, not two.
Here the per-tick guard is left unattached (bypassed) and the real tractor service carries a real
guard that sees an obstacle inside the cap distance; the levers that land must respect the cap.

A person's commands (``MANUAL_SOURCES``, e.g. the UI routes) are capped only when the limiter
says so: ``apply_to_manual`` in config/limits.yaml, shipped false. With it false an operator is
uncapped and the blade is not refused, and a limiter fault never holds an operator (a human at the
machine, or a bench test with the sensors disconnected, must still move the levers). With it true
the operator is capped and held like an autonomous source, a limiter fault included.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from _tractor_fakes import mowing_tractor

from backend.src.api.routers import tractor as tractor_routes
from backend.src.models import NavigationMode, SensorData
from backend.src.models.action_prediction import ActionPrediction
from backend.src.models.mission import MissionWaypoint
from backend.src.models.safety_limits import ObstacleStopLimits
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.models.tractor_control import TractorCommand
from backend.src.safety.obstacle_stop import ObstacleGuard, ObstacleStatus
from backend.src.services.navigation_service import NavigationService


class _Clock:
    t = 1000.0

    def __call__(self) -> float:
        return self.t


def _guard(*, apply_to_manual: bool = False) -> ObstacleGuard:
    """A real guard with its ToF sources registered and no reading yet: no data is a hold."""
    guard = ObstacleGuard(ObstacleStopLimits(apply_to_manual=apply_to_manual), clock=_Clock())
    guard.register_source("tof_left", "tof")
    guard.register_source("tof_right", "tof")
    assert guard.assess().status is ObstacleStatus.STOP
    return guard


def _slow_guard(*, apply_to_manual: bool = False) -> ObstacleGuard:
    """A real guard that has seen something 0.9 m ahead for longer than the dwell: SLOW."""
    guard = _guard(apply_to_manual=apply_to_manual)
    clock = guard._clock
    for _ in range(25):
        clock.t += 0.1
        guard.observe_range("tof_left", 0.9, clock.t)
        guard.observe_range("tof_right", 0.9, clock.t)
        guard.assess()
    a = guard.assess()
    assert a.status is ObstacleStatus.SLOW and 0.0 < a.lever_cap < 1.0
    return guard


async def _feed(nav: NavigationService, lat: float, lon: float) -> None:
    await nav.update_navigation_state(
        SensorData(
            gps=GpsReading(
                latitude=lat,
                longitude=lon,
                accuracy=0.02,
                rtk_status="RTK_FIXED",
                correction_age_s=1.0,
            ),
            imu=ImuReading(yaw=0.0),
        )
    )


async def _rig(monkeypatch, missions=None):
    """A real tractor with the guard at its chokepoint; a nav WITHOUT its per-tick guard."""
    tractor, _chip = mowing_tractor()
    guard = _slow_guard()
    tractor.attach_motion_limiter(guard)
    monkeypatch.setattr("backend.src.services.tractor_service.get_tractor_service", lambda: tractor)
    monkeypatch.setattr(
        "backend.src.services.mission_service.get_mission_service",
        lambda: SimpleNamespace(missions={}, mission_statuses=missions or {}),
    )
    nav = NavigationService()
    nav._clock = lambda: 100.0  # frozen: the fix never goes stale
    nav.blade_reengage_delay_s = 0.0
    await _feed(nav, 40.0, -83.0)
    assert nav.obstacle_guard is None  # the per-tick guard is bypassed
    return nav, tractor, guard.assess().lever_cap


async def test_a_mission_leg_is_capped_at_the_chokepoint_without_the_per_tick_guard(monkeypatch):
    statuses = {"m1": SimpleNamespace(status="running")}
    nav, tractor, cap = await _rig(monkeypatch, statuses)
    waypoint = MissionWaypoint(lat=40.0009, lon=-83.0, blade_on=True, speed=100)
    replies: list[dict] = []
    landed: list[tuple[float, float]] = []
    real_apply = tractor.apply

    async def apply_then_arrive(cmd, source="operator"):
        assert max(cmd.left_lever, cmd.right_lever) > cap  # the leg asked for more
        reply = await real_apply(cmd, source=source)
        replies.append(reply)
        landed.append((tractor.state.left_lever, tractor.state.right_lever))
        await _feed(nav, waypoint.lat, waypoint.lon)  # arrive on the next tick
        return reply

    tractor.apply = apply_then_arrive

    await nav.go_to_waypoint(waypoint, mission_id="m1")

    assert landed, "the leg never commanded the levers"
    for left, right in landed:
        assert max(left, right) == pytest.approx(cap)
    assert all(r["results"]["levers"]["limited"] is True for r in replies)


async def test_an_ai_prediction_is_capped_at_the_chokepoint_without_the_per_tick_guard(
    monkeypatch,
):
    nav, tractor, cap = await _rig(monkeypatch)
    nav.navigation_state.navigation_mode = NavigationMode.AI
    nav.navigation_state.target_velocity = 1.0
    go = ActionPrediction(steering=0.0, throttle=1.0, blade=False, confidence=0.95)

    assert await nav.apply_ai_prediction(go) is True

    assert max(tractor.state.left_lever, tractor.state.right_lever) == pytest.approx(cap)


async def test_the_navigation_drive_helper_is_capped_at_the_chokepoint(monkeypatch):
    nav, tractor, cap = await _rig(monkeypatch)

    await nav.set_speed(nav.max_speed, nav.max_speed)

    assert tractor.state.left_lever == pytest.approx(cap)
    assert tractor.state.right_lever == pytest.approx(cap)


# ------------------------------------------------------------- the operator (UI routes)


def _ui(monkeypatch, limiter):
    tractor, _chip = mowing_tractor()
    tractor.attach_motion_limiter(limiter)
    monkeypatch.setattr(tractor_routes, "get_tractor_service", lambda: tractor)
    return tractor


async def _ui_drive(tractor, left: float = 0.6) -> dict:
    reply = await tractor_routes.tractor_command(
        TractorCommand(left_lever=left, right_lever=left, throttle=0.0, blade_engaged=False)
    )
    return reply["results"]["levers"]


async def _ui_blade_on() -> dict:
    return await tractor_routes.tractor_blade(tractor_routes.BladeBody(engaged=True))


def _broken(guard: ObstacleGuard, where: str) -> ObstacleGuard:
    def fail(*_a, **_k):
        raise RuntimeError("guard bug")

    setattr(guard, where, fail)
    return guard


@pytest.mark.parametrize("guard", [_guard, _slow_guard], ids=["holding", "slow"])
async def test_with_the_shipped_default_an_operator_is_uncapped_and_the_blade_not_refused(
    monkeypatch, guard
):
    tractor = _ui(monkeypatch, guard())

    levers = await _ui_drive(tractor)
    assert levers["status"] == "ok" and "limited" not in levers
    assert tractor.state.left_lever == pytest.approx(0.6)
    assert tractor.state.right_lever == pytest.approx(0.6)
    one = await tractor_routes.tractor_left_lever(tractor_routes.ValueBody(value=0.4))
    assert one["status"] == "ok" and "limited" not in one
    assert tractor.state.left_lever == pytest.approx(0.4)
    assert (await _ui_blade_on())["status"] == "ok" and tractor.state.blade_engaged is True


async def test_with_apply_to_manual_an_operator_command_is_capped(monkeypatch):
    guard = _slow_guard(apply_to_manual=True)
    cap = guard.assess().lever_cap
    tractor = _ui(monkeypatch, guard)

    levers = await _ui_drive(tractor, 1.0)

    assert levers["status"] == "ok" and levers["limited"] is True
    assert tractor.state.left_lever == pytest.approx(cap)
    assert tractor.state.right_lever == pytest.approx(cap)
    assert (await _ui_blade_on())["status"] == "ok"  # a slow-down is not a hold


async def test_with_apply_to_manual_a_hold_holds_the_operator_and_refuses_the_blade(monkeypatch):
    guard = _guard(apply_to_manual=True)
    tractor = _ui(monkeypatch, None)
    assert (await tractor.engage_blade(True, source="operator"))["status"] == "ok"  # no guard yet
    tractor.attach_motion_limiter(guard)

    levers = await _ui_drive(tractor)

    assert levers["status"] == "ok" and levers["limited"] is True
    assert (tractor.state.left_lever, tractor.state.right_lever) == (0.0, 0.0)
    assert tractor.state.blade_engaged is False and tractor.blade_pto.state is False
    refused = await _ui_blade_on()
    assert refused["status"] == "rejected" and "motion held" in refused["reason"]
    assert tractor.state.blade_engaged is False


@pytest.mark.parametrize("where", ["assess", "applies_to"])
async def test_with_the_shipped_default_a_limiter_fault_never_holds_an_operator(monkeypatch, where):
    tractor = _ui(monkeypatch, _broken(_slow_guard(), where))

    levers = await _ui_drive(tractor)
    assert levers["status"] == "ok" and "limited" not in levers
    assert tractor.state.left_lever == pytest.approx(0.6)
    assert (await _ui_blade_on())["status"] == "ok" and tractor.state.blade_engaged is True

    # The same fault holds an autonomous source: a fault is never its free pass.
    held = await tractor.set_levers(0.6, 0.6, source="mission")
    assert held["limited"] is True and tractor.state.left_lever == 0.0


async def test_with_apply_to_manual_a_limiter_fault_holds_the_operator(monkeypatch):
    tractor = _ui(monkeypatch, _broken(_slow_guard(apply_to_manual=True), "assess"))

    levers = await _ui_drive(tractor)

    assert levers["limited"] is True and "motion limiter failed" in levers["limit_reason"]
    assert (tractor.state.left_lever, tractor.state.right_lever) == (0.0, 0.0)
    assert (await _ui_blade_on())["status"] == "rejected"
