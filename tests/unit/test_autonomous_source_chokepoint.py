"""Autonomous drive commands are capped at the tractor's lever chokepoint (WP3 follow-up).

The obstacle limiter the lifespan attaches to the tractor (``attach_motion_limiter``) caps every
non-manual command source; ``MANUAL_SOURCES`` (a person at the controls) are never capped. A
mission leg and the AI loop used to send their commands unlabelled, i.e. as ``operator``, so only
the navigation's own per-tick guard capped them: one layer, not two. Here the per-tick guard is
left unattached (bypassed) and the real tractor service carries a real guard that sees an
obstacle inside the cap distance; the levers that land must respect the cap. An operator's lever
command from the UI routes keeps today's behaviour: manual, uncapped, the limiter not asked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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


def _slow_guard() -> ObstacleGuard:
    """A real guard that has seen something 0.9 m ahead for longer than the dwell: SLOW."""
    clock = _Clock()
    guard = ObstacleGuard(ObstacleStopLimits(), clock=clock)
    guard.register_source("tof_left", "tof")
    guard.register_source("tof_right", "tof")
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
            gps=GpsReading(latitude=lat, longitude=lon, accuracy=0.02, rtk_status="RTK_FIXED"),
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


@dataclass
class _HoldEverything:
    """A limiter that would hold any source it were asked about."""

    calls: list[str | None] = field(default_factory=list)

    def applies_to(self, source):
        self.calls.append(source)
        return True

    def assess(self):
        return SimpleNamespace(lever_cap=0.0, speed_cap_mps=0.0, reasons=("test hold",))


async def test_an_operator_lever_command_from_the_ui_stays_manual_and_uncapped(monkeypatch):
    tractor, _chip = mowing_tractor()
    limiter = _HoldEverything()
    tractor.attach_motion_limiter(limiter)
    monkeypatch.setattr(tractor_routes, "get_tractor_service", lambda: tractor)

    reply = await tractor_routes.tractor_command(
        TractorCommand(left_lever=0.6, right_lever=0.6, throttle=0.0, blade_engaged=True)
    )
    assert reply["results"]["levers"]["status"] == "ok"
    assert "limited" not in reply["results"]["levers"]
    assert tractor.state.left_lever == pytest.approx(0.6)
    assert tractor.state.right_lever == pytest.approx(0.6)
    assert tractor.state.blade_engaged is True

    one = await tractor_routes.tractor_left_lever(tractor_routes.ValueBody(value=0.4))
    assert one["status"] == "ok" and "limited" not in one
    assert tractor.state.left_lever == pytest.approx(0.4)
    assert limiter.calls == []  # a person driving never asks the limiter
