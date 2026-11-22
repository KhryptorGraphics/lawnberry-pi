"""One shared E-stop latch: every entry point stops the tractor, blocks commands
until an explicit clear, and every view of the state agrees. SIM only."""

import asyncio

import httpx
import pytest

from backend.src.core.globals import _safety_state
from backend.src.core.robot_state_manager import get_robot_state_manager
from backend.src.main import app
from backend.src.models.tractor_control import EngineState
from backend.src.safety.estop_handler import estop_active
from backend.src.services import tractor_service as tractor_module
from backend.src.services.navigation_service import NavigationService
from backend.src.services.tractor_service import TractorControlService

DISABLED_MSG = "disabled in config/tractor.yaml"


@pytest.fixture
def tractor(monkeypatch):
    """Patch the module singleton so the router AND the shared trigger see it."""
    svc = TractorControlService(config={"enabled": True})
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)
    return svc


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def _get_moving(svc: TractorControlService) -> None:
    """Engine running, blade on, levers forward, throttle up, starter relay energized."""
    svc.authorize()
    assert (await svc.start_engine())["status"] == "ok"
    assert (await svc.engage_blade(True))["status"] == "ok"
    assert (await svc.set_throttle(0.8))["status"] == "ok"
    assert (await svc.set_levers(0.6, 0.6))["status"] == "ok"
    svc.starter.set(True)


def _assert_stopped(svc: TractorControlService) -> None:
    assert svc.left_lever.value == 0.0 and svc.right_lever.value == 0.0
    assert svc.throttle.value == 0.0
    assert svc.blade_pto.state is False and svc.starter.state is False
    st = svc.get_state()
    assert st.blade_engaged is False and st.authorized is False
    assert st.engine == EngineState.RUNNING  # engine deliberately left running


async def _assert_views(client, latched: bool) -> None:
    assert estop_active() is latched
    assert _safety_state["emergency_stop_active"] is latched
    assert (await client.get("/api/v2/tractor/state")).json()["emergency_stop_active"] is latched
    status = (await client.get("/api/v2/status")).json()
    assert status["safety_status"]["emergency_stop_active"] is latched
    assert (status["navigation_state"] == "EMERGENCY_STOP") is latched
    mode = get_robot_state_manager().get_state().navigation_mode
    assert (str(mode) == "EMERGENCY_STOP") is latched
    robohat = (await client.get("/api/v2/hardware/robohat")).json()
    assert robohat["safety_state"] == ("emergency_stop" if latched else "nominal")


async def _assert_commands_refused(client, svc: TractorControlService) -> None:
    for path, body in [
        ("/api/v2/tractor/left-lever", {"value": 0.5}),
        ("/api/v2/tractor/right-lever", {"value": 0.5}),
        ("/api/v2/tractor/throttle", {"value": 0.5}),
        ("/api/v2/tractor/blade", {"engaged": True}),
        ("/api/v2/tractor/starter", None),
    ]:
        if path.endswith("starter"):
            await client.post("/api/v2/tractor/authorize")
        resp = await client.post(path, json=body)
        assert resp.json() == {"status": "rejected", "reason": "emergency stop active"}, path
    cmd = {"left_lever": 0.5, "right_lever": 0.5, "throttle": 0.5, "blade_engaged": True}
    results = (await client.post("/api/v2/tractor/command", json=cmd)).json()["results"]
    assert {r["status"] for r in results.values()} == {"rejected"}
    assert svc.left_lever.value == 0.0 and svc.right_lever.value == 0.0
    assert svc.throttle.value == 0.0 and svc.blade_pto.state is False


async def _via_post(client, path, body=None):
    resp = await client.post(path, json=body)
    assert resp.status_code in (200, 202), resp.text


ENTRY_POINTS = {
    "control_emergency_contract": lambda c, s: _via_post(c, "/api/v2/control/emergency", {}),
    "control_emergency_legacy": lambda c, s: _via_post(
        c, "/api/v2/control/emergency", {"command": "emergency_stop"}
    ),
    "control_emergency_stop_alias": lambda c, s: _via_post(c, "/api/v2/control/emergency-stop"),
    "tractor_emergency_stop": lambda c, s: _via_post(c, "/api/v2/tractor/emergency-stop"),
    "nav_mode": lambda c, s: _via_post(c, "/api/v2/nav/mode", {"mode": "EMERGENCY_STOP"}),
    "tractor_service_direct": lambda c, s: s.emergency_stop(),  # watchdog / navigation path
    "navigation_service": lambda c, s: NavigationService().emergency_stop(),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", list(ENTRY_POINTS))
async def test_every_entry_point_stops_and_blocks_until_cleared(entry, tractor, client):
    await _get_moving(tractor)
    await _assert_views(client, latched=False)

    await ENTRY_POINTS[entry](client, tractor)

    _assert_stopped(tractor)
    await _assert_views(client, latched=True)
    await _assert_commands_refused(client, tractor)
    # (d) legacy drive is refused for as long as the latch is set, in both dialects
    for body in ({"throttle": 0.5, "turn": 0.0}, {"session_id": "x", "vector": {}}):
        assert (await client.post("/api/v2/control/drive", json=body)).status_code == 403
    assert (await client.post("/api/v2/control/blade", json={"active": True})).status_code == 403
    assert (
        await client.post("/api/v2/control/blade", json={"action": "enable"})
    ).status_code == 423
    # leaving the EMERGENCY_STOP label requires clearing the latch
    assert (await client.post("/api/v2/nav/mode", json={"mode": "MANUAL"})).status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "clear_path,body",
    [
        ("/api/v2/control/emergency_clear", {"confirmation": True}),
        ("/api/v2/tractor/clear-emergency", None),
    ],
)
async def test_clear_restores_operation_and_all_views_agree(clear_path, body, tractor, client):
    await _get_moving(tractor)
    await _via_post(client, "/api/v2/control/emergency", {})
    await _assert_views(client, latched=True)

    assert (await client.post(clear_path, json=body)).status_code == 200

    await _assert_views(client, latched=False)
    assert tractor.get_state().authorized is False  # clearing never re-authorizes
    assert (await client.post("/api/v2/tractor/left-lever", json={"value": 0.4})).json()[
        "status"
    ] == "ok"
    assert (await client.post("/api/v2/tractor/throttle", json={"value": 0.4})).json()[
        "status"
    ] == "ok"
    await client.post("/api/v2/tractor/authorize")
    assert (await client.post("/api/v2/tractor/blade", json={"engaged": True})).json()[
        "status"
    ] == "ok"
    # /control/emergency also arms a legacy 0.2-0.3 s debounce that a clear does not lift
    await asyncio.sleep(0.35)
    drive = await client.post("/api/v2/control/drive", json={"throttle": 0.5, "turn": 0.0})
    assert drive.status_code == 200


@pytest.mark.asyncio
async def test_legacy_drive_stays_refused_after_the_old_ttl(tractor, client):
    await _via_post(client, "/api/v2/control/emergency-stop")
    await asyncio.sleep(0.4)  # the old block expired after 0.2-0.3 s
    drive = await client.post("/api/v2/control/drive", json={"throttle": 0.5, "turn": 0.0})
    assert drive.status_code == 403


@pytest.mark.asyncio
async def test_estop_landing_mid_lever_write_wins(tractor):
    """PWM writes yield on hardware; a stop that lands between them must end neutral."""
    real_send = tractor._send_pwm
    fired = False

    async def send_then_estop(channel, us):
        nonlocal fired
        await real_send(channel, us)
        if not fired:
            fired = True
            await tractor.emergency_stop()

    tractor._send_pwm = send_then_estop
    result = await tractor.set_levers(0.7, 0.7)
    assert result["status"] == "rejected"
    assert tractor.left_lever.value == 0.0 and tractor.right_lever.value == 0.0


@pytest.mark.asyncio
async def test_estop_during_crank_does_not_report_running(tractor):
    tractor.authorize()

    async def pulse_then_estop(ms):
        await tractor.emergency_stop()

    tractor.starter.pulse = pulse_then_estop
    assert (await tractor.start_engine())["status"] == "rejected"
    assert tractor.get_state().engine == EngineState.OFF


@pytest.mark.asyncio
async def test_disabled_tractor_refuses_commands_but_accepts_estop_and_status(monkeypatch, client):
    svc = TractorControlService(config={"enabled": False})
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)

    state = await client.get("/api/v2/tractor/state")
    assert state.status_code == 200 and state.json()["enabled"] is False

    for path, body in [
        ("/api/v2/tractor/left-lever", {"value": 0.5}),
        ("/api/v2/tractor/right-lever", {"value": 0.5}),
        ("/api/v2/tractor/throttle", {"value": 0.5}),
        ("/api/v2/tractor/blade", {"engaged": True}),
        ("/api/v2/tractor/starter", None),
        ("/api/v2/tractor/stop-engine", None),
        (
            "/api/v2/tractor/command",
            {"left_lever": 0.5, "right_lever": 0.5, "throttle": 0.5, "blade_engaged": False},
        ),
        ("/api/v2/tractor/authorize", None),
        ("/api/v2/tractor/revoke", None),
        ("/api/v2/tractor/clear-emergency", None),
    ]:
        resp = await client.post(path, json=body)
        assert resp.status_code == 503, path
        assert DISABLED_MSG in resp.json()["detail"], path
    assert svc.left_lever.value == 0.0 and svc.throttle.value == 0.0
    assert svc.get_state().authorized is False

    stop = await client.post("/api/v2/tractor/emergency-stop")
    assert stop.status_code == 200 and stop.json()["status"] == "emergency_stop"
    state = (await client.get("/api/v2/tractor/state")).json()
    assert state["emergency_stop_active"] is True and state["enabled"] is False
    # the shared clear route still works while the platform is disabled
    clear = await client.post("/api/v2/control/emergency_clear", json={"confirmation": True})
    assert clear.status_code == 200
    assert estop_active() is False
