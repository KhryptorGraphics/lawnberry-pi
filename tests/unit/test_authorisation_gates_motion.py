"""Authorisation gates motion, for the operator and for autonomy. SIM only.

- a lever off neutral and a throttle above idle are refused when not authorised
- the safe direction is never refused for lack of authorisation
- revoking brings the levers to neutral
- missions and the AI drive loop: see test_mission_reasons.py
- the GPS / geofence debug routes exist only in SIM_MODE
"""

import httpx
import pytest
from _tractor_fakes import alta_heard
from yielding_bus import YieldingBus

from backend.src.api import navigation as navigation_api
from backend.src.main import app
from backend.src.models.tractor_control import TractorCommand
from backend.src.safety.estop_handler import unlatch_estop
from backend.src.services import tractor_service as tractor_module
from backend.src.services.tractor_service import TractorControlService

REFUSAL = "motors not authorized"


@pytest.fixture
def svc():
    unlatch_estop()
    yield alta_heard(TractorControlService(config={"enabled": True}))
    unlatch_estop()


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# ------------------------------- the gate -------------------------------


async def test_motion_is_refused_until_authorised(svc):
    for call in (
        svc.set_left_lever(0.5),
        svc.set_right_lever(-0.5),
        svc.set_levers(0.3, 0.3),
        svc.set_throttle(0.4),
    ):
        assert await call == {"status": "rejected", "reason": REFUSAL}
    assert (svc.state.left_lever, svc.state.right_lever, svc.state.throttle) == (0.0, 0.0, 0.0)

    svc.authorize()
    assert (await svc.set_left_lever(0.5))["status"] == "ok"
    assert (await svc.set_throttle(0.4))["status"] == "ok"


async def test_safe_direction_never_needs_authorisation(svc):
    assert (await svc.set_levers(0.0, 0.0))["status"] == "ok"
    assert (await svc.set_left_lever(0.0))["status"] == "ok"
    assert (await svc.set_throttle(0.0))["status"] == "ok"
    assert (await svc.engage_blade(False))["status"] == "ok"
    svc.revoke()
    assert (await svc.emergency_stop())["status"] == "emergency_stop"


async def test_a_full_command_keeps_its_safe_parts(svc):
    svc.authorize()
    await svc.set_throttle(0.8)
    svc.revoke()
    result = await svc.apply(TractorCommand(left_lever=0.5, right_lever=0.5, throttle=0.0))
    assert result["results"]["throttle"]["status"] == "ok" and svc.state.throttle == 0.0
    assert result["results"]["levers"] == {"status": "rejected", "reason": REFUSAL}


async def test_the_interlock_list_says_what_is_gated(svc):
    item = {i.id: i for i in svc.get_state().interlocks}["authorized"]
    assert item.blocks == ["levers", "throttle", "blade_on"]  # R4/R19: no starter
    assert item.met is False and "motion beyond neutral, throttle above idle" in item.detail
    svc.authorize()
    item = {i.id: i for i in svc.get_state().interlocks}["authorized"]
    assert item.met is True and "not gated" not in item.detail


async def test_revoke_brings_the_levers_to_neutral(svc):
    svc.authorize()
    await svc.set_levers(0.5, 0.5)
    assert await svc.revoke_and_stop() == []
    assert svc.state.authorized is False
    assert (svc.state.left_lever, svc.state.right_lever) == (0.0, 0.0)
    assert (await svc.set_left_lever(0.0))["status"] == "ok"


@pytest.mark.parametrize("reauthorise", [False, True])
async def test_a_revoke_during_the_write_wins(svc, reauthorise):
    """On a bus whose write really suspends. With ``reauthorise`` the operator
    authorises again before the write returns: the revoke still counts."""
    bus = YieldingBus(svc)
    svc.authorize()

    armed = [True]

    def interfere(channel, us):
        if armed[0]:  # once per command, while its first pulse is in flight
            armed[0] = False
            svc.revoke()
            if reauthorise:
                svc.authorize()

    bus.on_write = interfere
    assert await svc.set_levers(0.5, 0.5) == {"status": "rejected", "reason": REFUSAL}
    assert (svc.state.left_lever, svc.state.right_lever) == (0.0, 0.0)
    assert (bus.last()[0], bus.last()[2]) == (1500, 1500)  # the last pulse on each lever
    svc.authorize()
    armed[0] = True
    assert await svc.set_throttle(0.5) == {"status": "rejected", "reason": REFUSAL}
    assert svc.state.throttle == 0.0 and bus.last()[1] == 1000


async def test_estop_then_clear_does_not_leave_the_levers_open(svc, client, monkeypatch):
    """The reported hole: one unauthenticated POST moved a lever after a cleared E-stop."""
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)
    svc.authorize()
    await svc.emergency_stop()
    await svc.clear_emergency()

    resp = await client.post("/api/v2/tractor/left-lever", json={"value": 0.5})
    assert resp.json() == {"status": "rejected", "reason": REFUSAL}
    assert svc.state.left_lever == 0.0

    assert (await client.post("/api/v2/tractor/authorize")).status_code == 200
    resp = await client.post("/api/v2/tractor/left-lever", json={"value": 0.5})
    assert resp.json()["status"] == "ok"

    assert (await client.post("/api/v2/tractor/revoke")).json()["status"] == "revoked"
    assert svc.state.left_lever == 0.0 and svc.state.authorized is False


# ----------------------------- debug routes -----------------------------


@pytest.mark.parametrize(
    "path,body",
    [
        ("/api/v2/debug/gps/inject", {"latitude": 40.0, "longitude": -75.0}),
        (
            "/api/v2/debug/geofence",
            {"boundary": [{"latitude": 40.0, "longitude": -75.0}] * 3},
        ),
    ],
)
async def test_navigation_debug_routes_are_sim_only(client, monkeypatch, path, body):
    monkeypatch.setattr(navigation_api, "_debug_position", None)
    monkeypatch.setattr(navigation_api, "_active_geofence", None)
    monkeypatch.setenv("SIM_MODE", "0")
    assert (await client.post(path, json=body)).status_code == 404
    assert navigation_api._debug_position is None and navigation_api._active_geofence is None
