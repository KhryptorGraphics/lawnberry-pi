"""The navigation hooks at the tractor's chokepoints, wired to WP2's real objects (F18 + F26).

* Blade permit: while an autonomous run's obstacle gate holds, ``NavigationService.blade_permit``
  returns why, and the tractor's ``blade_permit`` gate refuses blade-on from every source (and
  drops a PTO that is turning), from ``engage_blade`` and from ``apply`` alike. The gate is in the
  interlock list the dashboard shows.
* Speed cap: a non-manual source's lever command is scaled to the obstacle guard's lever cap; a
  hold is levers neutral (reverse too) and the blade off. Manual sources (``MANUAL_SOURCES``) are
  never capped and never ask the guard.

The guard is ``safety.obstacle_stop``'s real ``ObstacleGuard``; the navigation side is its real
``ObstacleGateMixin.blade_permit`` on a minimal host. The lifespan attaches both (main.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from _tractor_fakes import mowing_tractor

from backend.src.models.safety_limits import SafetyLimits
from backend.src.models.tractor_control import TractorCommand
from backend.src.safety.obstacle_stop import MANUAL_SOURCES, build_obstacle_guard
from backend.src.services.navigation_obstacle import ObstacleGateMixin


class Nav(ObstacleGateMixin):
    """The navigation side of the permit: an autonomous run that is (or is not) driving."""

    def __init__(self, guard, driving: bool = True) -> None:
        self._mission_driving = driving
        self.attach_obstacle_guard(guard)

    def ai_driving(self) -> bool:
        return False


def _holding_guard():
    """A real guard with its ToF sources registered and no reading yet: no data is a hold."""
    guard = build_obstacle_guard(SafetyLimits())
    assert guard.assess().hold
    return guard


def _gate(svc, gid: str):
    return next(item for item in svc.get_state().interlocks if item.id == gid)


@dataclass
class Limit:
    lever_cap: float
    speed_cap_mps: float | None = None
    reasons: tuple[str, ...] = ()


@dataclass
class Limiter:
    """A limiter that claims every source, manual ones included."""

    cap: float
    calls: list[str | None] = field(default_factory=list)

    def applies_to(self, source: str | None) -> bool:
        self.calls.append(source)
        return True

    def assess(self) -> Limit:
        return Limit(self.cap, 0.4 * self.cap, ("test obstacle at 1.2 m",))


# --------------------------------------------------------------------------- blade permit


async def test_the_navigation_permit_is_a_gate_that_refuses_blade_on_and_drops_the_pto():
    tractor, _chip = mowing_tractor()
    nav = Nav(_holding_guard())
    assert (await tractor.engage_blade(True, source="operator"))["status"] == "ok"
    tractor.attach_blade_permit("navigation", nav.blade_permit)

    gate = _gate(tractor, "blade_permit")
    assert gate.state == "unmet" and gate.blocks == ["blade_on"]
    assert "obstacle stop holds" in gate.detail

    refused = await tractor.engage_blade(True, source="operator")
    assert refused["status"] == "rejected" and "obstacle stop holds" in refused["reason"]
    assert tractor.blade_pto.state is False and tractor.state.blade_engaged is False

    nav._mission_driving = False  # the run ended: manual mowing is the operator's own call
    assert _gate(tractor, "blade_permit").met
    assert (await tractor.engage_blade(True, source="operator"))["status"] == "ok"


async def test_apply_is_refused_by_the_permit_too_and_drops_the_pto():
    tractor, _chip = mowing_tractor()
    assert (await tractor.engage_blade(True, source="mission"))["status"] == "ok"
    tractor.attach_blade_permit("navigation", Nav(_holding_guard()).blade_permit)

    result = await tractor.apply(
        TractorCommand(left_lever=0.0, right_lever=0.0, throttle=0.0, blade_engaged=True),
        source="mission",
    )

    assert result["results"]["blade"]["status"] == "rejected"
    assert tractor.state.blade_engaged is False and tractor.blade_pto.state is False


async def test_the_permit_gate_is_inactive_while_nothing_is_attached():
    tractor, _chip = mowing_tractor()
    assert _gate(tractor, "blade_permit").state == "inactive"


# --------------------------------------------------------------------------- speed cap


async def test_a_hold_from_the_real_guard_is_neutral_and_blade_off_for_an_autonomous_source():
    tractor, _chip = mowing_tractor()
    assert (await tractor.engage_blade(True, source="operator"))["status"] == "ok"
    tractor.attach_motion_limiter(_holding_guard())

    held = await tractor.set_levers(0.6, 0.6, source="mission")

    assert held["status"] == "ok" and held["limited"] is True
    assert tractor.state.left_lever == 0.0 and tractor.state.right_lever == 0.0
    assert tractor.state.blade_engaged is False and tractor.blade_pto.state is False


async def test_a_hold_is_neutral_for_reverse_too():
    tractor, _chip = mowing_tractor()
    tractor.attach_motion_limiter(_holding_guard())

    held = await tractor.set_levers(-0.5, -0.5, source="mission")

    assert held["status"] == "ok" and held["limited"] is True
    assert tractor.state.left_lever == 0.0 and tractor.state.right_lever == 0.0


async def test_apply_from_an_autonomous_source_is_held_by_the_guard():
    tractor, _chip = mowing_tractor()
    assert (await tractor.engage_blade(True, source="operator"))["status"] == "ok"
    tractor.attach_motion_limiter(_holding_guard())

    result = await tractor.apply(
        TractorCommand(left_lever=0.7, right_lever=0.7, throttle=0.0, blade_engaged=True),
        source="ai",
    )

    assert result["results"]["levers"]["limited"] is True
    assert tractor.state.left_lever == 0.0 and tractor.state.blade_engaged is False


@pytest.mark.parametrize("source", sorted(MANUAL_SOURCES))
async def test_manual_sources_are_never_capped_and_never_ask_the_limiter(source):
    tractor, _chip = mowing_tractor()
    limiter = Limiter(cap=0.0)  # it would hold every source it is asked about
    tractor.attach_motion_limiter(limiter)

    reply = await tractor.set_levers(0.6, 0.6, source=source)

    assert reply["status"] == "ok" and reply["left_lever"] == pytest.approx(0.6)
    assert "limited" not in reply and limiter.calls == []
    assert (await tractor.engage_blade(True, source=source))["status"] == "ok"
