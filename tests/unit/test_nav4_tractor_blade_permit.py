"""The tractor half of the navigation PTO permit and the speed-cap hook (NAV-05, F18).

The tractor exposes two hooks the navigation and obstacle layers attach to (the nav half is
ported separately):

* ``attach_blade_permit(name, permit)``: a standing reason the PTO must stay off, read before
  every blade ON from EVERY source, a person's included. On the finish line an operator who
  repeated ON against an autonomous run's hold re-engaged the PTO each time and the run dropped
  it again on its next tick: the relay followed whoever wrote last. A refused ON also drops a
  PTO that is already turning, and a permit that raises forbids the blade.
* ``attach_motion_limiter(limiter)``: the speed cap at the actuation chokepoint. A limited
  source's forward lever demand is scaled to the limiter's cap (the curve kept; reverse is not
  scaled), a cap of 0 is a hold (levers neutral, reverse included, blade off), a held source
  cannot turn the blade on, and manual sources are never capped. A limiter that raises is a
  hold, never a free pass.

The navigation loop and the mission rig are not in this file (the nav half); the permits and
limiters here are the test's.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from _tractor_fakes import mowing_tractor


@dataclass
class Limit:
    lever_cap: float
    speed_cap_mps: float | None = None
    reasons: tuple[str, ...] = ()


@dataclass
class StubLimiter:
    cap: float = 1.0
    reasons: tuple[str, ...] = ("test obstacle at 1.2 m",)
    manual_exempt: bool = True
    calls: list[str | None] = field(default_factory=list)
    boom: bool = False

    def applies_to(self, source: str | None) -> bool:
        self.calls.append(source)
        return not (self.manual_exempt and source in ("operator", "teleop"))

    def assess(self) -> Limit:
        if self.boom:
            raise RuntimeError("limiter exploded")
        return Limit(self.cap, 0.4 * self.cap, self.reasons if self.cap < 1.0 else ())


# --------------------------------------------------------------------------- blade permit


async def test_an_operator_on_is_refused_while_a_permit_holds_and_says_why():
    tractor, _chip = mowing_tractor()
    reason = {"value": "autonomous run holds: test obstacle"}
    tractor.attach_blade_permit("navigation", lambda: reason["value"])

    refused = await tractor.engage_blade(True, source="operator")

    assert refused["status"] == "rejected"
    assert (
        "blade not permitted: navigation: autonomous run holds: test obstacle" == refused["reason"]
    )
    assert tractor.blade_pto.state is False and tractor.state.blade_engaged is False

    reason["value"] = None  # a hold is not a latch: the path is clear again
    again = await tractor.engage_blade(True, source="operator")
    assert again["status"] == "ok" and tractor.blade_pto.state is True


async def test_a_refused_on_also_drops_a_pto_that_is_already_turning():
    tractor, _chip = mowing_tractor()
    assert (await tractor.engage_blade(True, source="operator"))["status"] == "ok"
    tractor.attach_blade_permit("navigation", lambda: "the gate holds")

    refused = await tractor.engage_blade(True, source="operator")

    assert refused["status"] == "rejected"
    assert tractor.blade_pto.state is False and tractor.state.blade_engaged is False


async def test_a_permit_that_cannot_be_evaluated_forbids_the_pto():
    tractor, _chip = mowing_tractor()

    def broken() -> str | None:
        raise RuntimeError("permit exploded")

    tractor.attach_blade_permit("broken", broken)

    result = await tractor.engage_blade(True, source="operator")

    assert result["status"] == "rejected" and "permit broken failed" in result["reason"]
    assert tractor.state.blade_engaged is False


async def test_a_permit_attached_twice_under_one_name_is_one_permit_and_can_be_detached():
    tractor, _chip = mowing_tractor()
    calls: list[str] = []
    tractor.attach_blade_permit("gate", lambda: calls.append("old") or "old reason")
    tractor.attach_blade_permit("gate", lambda: calls.append("new") or None)

    result = await tractor.engage_blade(True, source="operator")
    assert result["status"] == "ok" and calls == ["new"], "the second attach replaced the first"

    tractor.attach_blade_permit("gate", lambda: "never again")
    tractor.detach_blade_permit("gate")
    assert (await tractor.engage_blade(True, source="operator"))["status"] == "ok"


async def test_blade_off_is_never_gated_by_a_permit():
    tractor, _chip = mowing_tractor()
    assert (await tractor.engage_blade(True, source="operator"))["status"] == "ok"
    tractor.attach_blade_permit("gate", lambda: "holds")

    assert (await tractor.engage_blade(False, source="operator"))["status"] == "ok"
    assert tractor.blade_pto.state is False


# --------------------------------------------------------------------------- speed cap


async def test_a_limited_source_has_its_forward_demand_scaled_and_the_curve_kept():
    tractor, chip = mowing_tractor()
    tractor.attach_motion_limiter(StubLimiter(cap=0.4))

    reply = await tractor.set_levers(0.8, 0.4, source="mission")

    assert reply["status"] == "ok" and reply["limited"] is True
    assert reply["left_lever"] == pytest.approx(0.4) and reply["right_lever"] == pytest.approx(0.2)
    assert reply["speed_cap_mps"] == pytest.approx(0.16)
    assert "test obstacle" in reply["limit_reason"]


async def test_reverse_and_neutral_are_not_scaled_by_a_cap():
    tractor, _chip = mowing_tractor()
    tractor.attach_motion_limiter(StubLimiter(cap=0.4))

    reverse = await tractor.set_levers(-0.5, -0.5, source="mission")
    neutral = await tractor.set_levers(0.0, 0.0, source="mission")

    assert reverse["status"] == "ok" and reverse["left_lever"] == pytest.approx(-0.5)
    assert reverse["limited"] is False
    assert neutral["status"] == "ok"


async def test_a_cap_of_zero_is_neutral_and_holds_the_blade_for_that_source():
    tractor, _chip = mowing_tractor()
    tractor.attach_motion_limiter(StubLimiter(cap=0.0))

    held = await tractor.set_levers(0.6, 0.6, source="mission")
    blade = await tractor.engage_blade(True, source="mission")

    assert held["status"] == "ok" and held["limited"] is True
    assert tractor.state.left_lever == 0.0 and tractor.state.right_lever == 0.0
    assert tractor.deadman_armed is False, "a capped-to-neutral command arms nothing"
    assert blade["status"] == "rejected" and "motion held" in blade["reason"]


async def test_a_limiter_that_does_not_claim_manual_sources_leaves_the_operator_uncapped():
    """The limiter decides for every source (``applies_to``); one that does not claim the person
    driving (``apply_to_manual: false``, the shipped value) leaves them uncapped."""
    tractor, _chip = mowing_tractor()
    limiter = StubLimiter(cap=0.0)  # holds every source it claims; manual ones are exempt
    tractor.attach_motion_limiter(limiter)

    manual = await tractor.set_levers(0.6, 0.6, source="operator")
    mission = await tractor.set_levers(0.6, 0.6, source="mission")

    assert manual["status"] == "ok" and manual["left_lever"] == pytest.approx(0.6)
    assert "limited" not in manual
    assert mission["limited"] is True and tractor.state.left_lever == 0.0
    assert limiter.calls == ["operator", "mission"], "every source is put to the limiter"


async def test_a_limiter_that_raises_is_a_hold_never_a_free_pass():
    tractor, _chip = mowing_tractor()
    tractor.attach_motion_limiter(StubLimiter(boom=True))

    reply = await tractor.set_levers(0.6, 0.6, source="mission")

    assert reply["limited"] is True and tractor.state.left_lever == 0.0
    assert "motion limiter failed" in reply["limit_reason"]


async def test_a_detached_limiter_no_longer_limits():
    tractor, _chip = mowing_tractor()
    limiter = StubLimiter(cap=0.0)
    tractor.attach_motion_limiter(limiter)
    tractor.detach_motion_limiter(limiter)

    reply = await tractor.set_levers(0.6, 0.6, source="mission")

    assert reply["left_lever"] == pytest.approx(0.6) and "limited" not in reply
