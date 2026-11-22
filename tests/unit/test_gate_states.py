"""What each gate state accepts and refuses, on a yielding bus. SIM only.

- authorise is refused while latched or under a stop interlock; a clear never authorises
- the safe direction is accepted in every gate state, also latched and platform-disabled
- commands inside the neutral band are written as exactly neutral / idle
- non-finite commands are refused without a write
- the served interlock list is the enforced one
"""

import logging
import math

import httpx
import pytest
from yielding_bus import LEFT, RIGHT, SAFE_US, YieldingBus

from backend.src.main import app
from backend.src.safety import estop_handler, safety_triggers
from backend.src.safety.estop_handler import (
    clear_emergency_stop,
    estop_active,
    latch_estop,
    unlatch_estop,
)
from backend.src.safety.safety_triggers import get_safety_trigger_manager
from backend.src.services import tractor_service as tractor_module
from backend.src.services.thor_link_service import ThorLinkService
from backend.src.services.tractor_service import TractorControlService


@pytest.fixture
def svc(monkeypatch):
    service = TractorControlService(config={"enabled": True})
    service.state.engine = tractor_module.EngineState.RUNNING
    monkeypatch.setattr(tractor_module, "_tractor_service", service)
    return service


@pytest.fixture
def bus(svc):
    return YieldingBus(svc)


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# ------------------------- item 3: authorise vs latch -------------------------


async def test_authorise_is_refused_while_latched_and_a_clear_does_not_authorise(svc, client):
    latch_estop("test")
    assert svc.authorize() == {"status": "rejected", "reason": "emergency stop active"}
    resp = await client.post("/api/v2/tractor/authorize")
    assert resp.status_code == 409 and "emergency stop active" in resp.json()["detail"]
    assert svc.state.authorized is False

    assert (await client.post("/api/v2/tractor/clear-emergency")).status_code == 200
    assert svc.state.authorized is False
    refused = await client.post("/api/v2/tractor/left-lever", json={"value": 0.5})
    assert refused.json() == {"status": "rejected", "reason": "motors not authorized"}
    assert (await client.post("/api/v2/tractor/authorize")).status_code == 200  # the fresh one


async def test_a_clear_drops_an_authorisation_that_survived_the_latch(svc):
    assert svc.authorize()["status"] == "ok"
    latch_estop("test")  # the latch alone (a sync caller); the tractor was not safed
    await clear_emergency_stop()
    assert not estop_active() and svc.state.authorized is False


async def test_authorise_is_refused_under_a_stop_interlock(svc, client):
    get_safety_trigger_manager().trigger_tilt(40.0, 0.0, 30.0)
    unlatch_estop()  # the interlock alone must hold the authorise too
    assert svc.authorize() == {"status": "rejected", "reason": "tilt_detected"}
    assert (await client.post("/api/v2/tractor/authorize")).status_code == 409


# ---------------------- item 4: the safe direction ----------------------


async def test_neutral_can_be_sent_again_after_a_partial_stop(svc, bus):
    svc.authorize()
    await svc.set_throttle(0.75)
    await svc.set_levers(0.8, 0.8)
    await svc.engage_blade(True)
    bus.fail = {RIGHT}
    assert (await svc.emergency_stop())["status"] == "partial"
    assert bus.last()[RIGHT] != SAFE_US[RIGHT]  # the right lever is still forward
    bus.fail = set()

    assert estop_active()
    assert (await svc.set_levers(0.0, 0.0))["status"] == "ok"
    assert (await svc.set_throttle(0.0))["status"] == "ok"
    assert (await svc.engage_blade(False))["status"] == "ok"
    assert svc.stop_crank()["status"] == "ok"
    await bus.assert_safe(0.05)
    assert (await svc.set_levers(0.5, 0.5))["reason"] == "emergency stop active"  # motion is not


async def test_one_lever_can_be_neutralised_when_the_stop_failed_on_both(svc, bus):
    svc.authorize()
    await svc.set_levers(0.8, 0.8)
    bus.fail = {LEFT, RIGHT}
    assert (await svc.emergency_stop())["status"] == "partial"
    bus.fail = set()
    assert (await svc.set_left_lever(0.0))["status"] == "ok"  # the right one is still forward
    assert bus.last()[LEFT] == SAFE_US[LEFT] and svc.state.right_lever == 0.8
    assert (await svc.set_right_lever(0.03))["status"] == "ok"
    await bus.assert_safe(0.05)
    assert (await svc.set_left_lever(0.5))["reason"] == "emergency stop active"


async def test_the_neutral_band_is_written_as_exactly_neutral(svc, bus):
    assert (await svc.set_levers(0.05, -0.05))["status"] == "ok"  # not authorised: safe direction
    assert (await svc.set_throttle(-5.0))["status"] == "ok"
    assert (await svc.set_throttle(0.005))["status"] == "ok"
    assert set(bus.writes) == set(SAFE_US.items())
    svc.authorize()
    await svc.set_levers(0.04, 0.5)
    assert bus.last()[LEFT] == SAFE_US[LEFT] and svc.state.left_lever == 0.0
    assert svc.state.right_lever == 0.5


async def test_safe_commands_pass_on_a_disabled_but_initialised_platform(monkeypatch, client):
    off = TractorControlService(config={"enabled": False})
    monkeypatch.setattr(tractor_module, "_tractor_service", off)
    neutral = ("/api/v2/tractor/left-lever", {"value": 0.0})
    assert (await client.post(neutral[0], json=neutral[1])).status_code == 503  # not initialised

    await off.initialize()
    bus = YieldingBus(off)
    for path, body in [
        neutral,
        ("/api/v2/tractor/right-lever", {"value": 0.03}),
        ("/api/v2/tractor/throttle", {"value": 0.0}),
        ("/api/v2/tractor/blade", {"engaged": False}),
        ("/api/v2/tractor/command", {}),
        ("/api/v2/tractor/starter/stop", None),
    ]:
        resp = await client.post(path, json=body)
        assert resp.status_code == 200, (path, resp.text)
    await bus.assert_safe(0.05)
    for path, body in [
        ("/api/v2/tractor/left-lever", {"value": 0.5}),
        ("/api/v2/tractor/throttle", {"value": 0.5}),
        ("/api/v2/tractor/blade", {"engaged": True}),
        ("/api/v2/tractor/command", {"left_lever": 0.5}),
    ]:
        assert (await client.post(path, json=body)).status_code == 503, path
    assert bus.last() == SAFE_US


async def test_a_failed_neutral_from_navigation_is_logged_and_escalated(svc, bus, caplog):
    from backend.src.services.navigation_service import NavigationService

    svc.authorize()
    await svc.set_levers(0.6, 0.6)
    bus.fail = {LEFT}
    with caplog.at_level(logging.ERROR):
        await NavigationService().set_speed(0.0, 0.0)
    assert estop_active() and estop_handler.latch_reason().startswith("neutral_not_confirmed")
    assert any("NOT CONFIRMED" in r.getMessage() for r in caplog.records)


async def test_a_failed_neutral_from_the_thor_link_is_escalated_once(svc, bus, caplog):
    link = ThorLinkService(svc, ("127.0.0.1", 9), timeout_s=0.5)
    svc.authorize()
    await svc.set_levers(0.6, 0.6)
    bus.fail = {LEFT}
    with caplog.at_level(logging.ERROR):
        await link.tick()  # no plan: enters safe hold
    assert link.safe_hold and estop_active()
    stops = [r for r in caplog.records if "EMERGENCY STOP NOT CONFIRMED" in r.getMessage()]
    await link.tick()  # still dead: neutral is retried, the stop is not raised again
    again = [r for r in caplog.records if "EMERGENCY STOP NOT CONFIRMED" in r.getMessage()]
    assert len(stops) == len(again) == 1
    bus.fail = set()
    await link.tick()  # the bus is back: the retry lands
    assert bus.last()[LEFT] == SAFE_US[LEFT] and not svc.state.moving


# ------------------------ item 6: non-finite inputs ------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
async def test_non_finite_commands_are_refused_without_a_write(svc, bus, bad):
    svc.authorize()
    for call in (svc.set_levers(bad, 0.2), svc.set_levers(0.2, bad), svc.set_throttle(bad)):
        result = await call
        assert result == {"status": "rejected", "reason": "command is not a finite number"}
    assert bus.writes == []
    assert (svc.state.left_lever, svc.state.right_lever, svc.state.throttle) == (0.0, 0.0, 0.0)


# --------------------- item 8: the served interlock list ---------------------


def _gates(svc) -> dict:
    return {i.id: i for i in svc.get_state().interlocks}


async def test_the_served_list_names_every_stop_interlock_that_is_enforced(svc, monkeypatch):
    gates = _gates(svc)
    assert gates["obstacle"].met and gates["interlock_state"].met
    assert "authorize" in gates["estop_clear"].blocks
    for gid in ("tilt", "obstacle", "interlock_state"):
        assert gates[gid].blocks in ([], ["clear_emergency", "authorize"])

    get_safety_trigger_manager().trigger_obstacle(0.1, 0.3)
    obstacle = _gates(svc)["obstacle"]
    assert obstacle.state == "unmet" and obstacle.blocks == ["clear_emergency", "authorize"]
    get_safety_trigger_manager().clear_obstacle()
    unlatch_estop()

    def unreadable():
        raise RuntimeError("interlock registry down")

    monkeypatch.setattr(safety_triggers, "get_safety_trigger_manager", unreadable)
    assert _gates(svc)["interlock_state"].state == "unmet"
    assert svc.authorize()["reason"] == "interlock_state_unavailable"


async def test_the_authorised_item_says_what_it_really_gates(svc):
    item = _gates(svc)["authorized"]
    assert item.met is False
    assert "motion beyond neutral / throttle above idle" in item.detail
    assert "always accepted" in item.detail
    svc.authorize()
    assert "motion beyond neutral" in _gates(svc)["authorized"].detail
