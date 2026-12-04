"""Press-and-hold starter (owner decision D6). SIM only.

The relay is on only while the operator holds: release, a missing keepalive,
the maximum crank time, an E-stop or a failing interlock each drop it, and a
rest time is enforced between cranks. Most tests drive a fake clock and call
``crank_tick()`` by hand; two use short real timeouts to cover the watch task
and the thread backstop.
"""

import asyncio

import httpx
import pytest

from backend.src.main import app
from backend.src.models.tractor_control import EngineState
from backend.src.services import tractor_service as tractor_module
from backend.src.services.tractor_service import TractorControlService


class FakeClock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def _svc(**starter) -> tuple[TractorControlService, FakeClock]:
    cfg = {"enabled": True, "relays": {"starter": {"gpio": 5, **starter}}}
    svc = TractorControlService(config=cfg)
    clock = FakeClock()
    svc._clock = clock
    svc.authorize()
    return svc, clock


def test_defaults_come_from_config():
    svc = TractorControlService(config={})
    assert (svc.crank_max_s, svc.crank_keepalive_timeout_s, svc.crank_rest_s) == (5.0, 0.6, 10.0)
    svc, _ = _svc(max_crank_s=3, keepalive_timeout_s=0.4, rest_s=7)
    assert (svc.crank_max_s, svc.crank_keepalive_timeout_s, svc.crank_rest_s) == (3.0, 0.4, 7.0)


async def test_hold_and_release():
    svc, clock = _svc()
    r = await svc.start_crank()
    assert r["status"] == "ok" and r["cranking"] is True and r["crank_id"] == 1
    assert svc.starter.state is True
    assert svc.get_state().engine == EngineState.STARTING

    clock.advance(0.25)
    k = svc.keepalive_crank(1)
    assert k["status"] == "ok" and k["crank_elapsed_s"] == 0.25
    assert svc.get_state().crank_elapsed_s == 0.25  # telemetry shows the live time

    clock.advance(0.25)
    out = svc.stop_crank()
    assert svc.starter.state is False
    assert out["cranking"] is False and out["crank_end_reason"] == "released"
    st = svc.get_state()
    assert st.engine == EngineState.RUNNING  # released = the operator saw it start
    assert st.last_crank_s == 0.5 and st.crank_elapsed_s == 0.0


async def test_deadman_drops_the_relay_when_keepalives_stop():
    svc, clock = _svc()
    await svc.start_crank()
    clock.advance(0.5)
    svc.crank_tick()
    assert svc.starter.state is True  # inside the 0.6 s window
    clock.advance(0.11)
    svc.crank_tick()
    assert svc.starter.state is False
    st = svc.get_state()
    assert st.cranking is False and st.crank_end_reason == "keepalive_timeout"
    assert st.engine == EngineState.OFF  # not claimed as a start


async def test_max_crank_time_drops_the_relay_even_while_held():
    svc, clock = _svc()
    await svc.start_crank()
    for _ in range(19):  # 4.75 s of faithful keepalives
        clock.advance(0.25)
        assert svc.keepalive_crank(1)["status"] == "ok"
    assert svc.starter.state is True
    clock.advance(0.25)
    late = svc.keepalive_crank(1)  # the keepalive itself enforces the limit
    assert late["status"] == "rejected" and late["crank_end_reason"] == "max_time"
    assert svc.starter.state is False


async def test_a_keepalive_or_repeated_start_never_restarts_or_extends_the_crank():
    svc, clock = _svc()
    await svc.start_crank()
    clock.advance(4.9)
    svc._crank_keepalive_at = clock.t
    again = await svc.start_crank()  # held button re-sending "start"
    assert again["crank_id"] == 1  # same crank, max-time clock untouched
    clock.advance(0.2)
    svc.crank_tick()
    assert svc.get_state().crank_end_reason == "max_time"

    # After it ended, a keepalive must not re-energize the relay.
    assert svc.keepalive_crank(1)["status"] == "rejected"
    assert svc.keepalive_crank()["status"] == "rejected"
    assert svc.starter.state is False


async def test_stale_crank_id_is_rejected():
    svc, clock = _svc(rest_s=0)
    await svc.start_crank()
    svc.stop_crank()
    await svc.start_crank()  # crank 2
    assert svc.keepalive_crank(1)["status"] == "rejected"
    assert svc.keepalive_crank(2)["status"] == "ok"


async def test_rest_time_between_cranks():
    svc, clock = _svc()
    await svc.start_crank()
    svc.stop_crank()
    clock.advance(9.0)
    r = await svc.start_crank()
    assert r["status"] == "rejected" and "resting" in r["reason"]
    assert svc.starter.state is False
    clock.advance(1.1)
    assert (await svc.start_crank())["status"] == "ok"


@pytest.mark.parametrize(
    "arrange,reason",
    [
        (lambda s: s.revoke(), "motors not authorized"),
        (lambda s: setattr(s.state, "blade_engaged", True), "blade/PTO must be disengaged"),
        (lambda s: setattr(s.state, "left_lever", 0.3), "drive levers must be neutral"),
    ],
)
async def test_interlocks_refuse_the_crank(arrange, reason):
    svc, _ = _svc()
    arrange(svc)
    r = await svc.start_crank()
    assert r["status"] == "rejected" and reason in r["reason"]
    assert svc.starter.state is False and svc.get_state().cranking is False


async def test_latched_estop_refuses_the_crank():
    svc, _ = _svc()
    await svc.emergency_stop()
    svc.authorize()
    r = await svc.start_crank()
    assert r == {"status": "rejected", "reason": "emergency stop active"}
    assert svc.starter.state is False


async def test_estop_during_a_crank_drops_the_relay():
    svc, _ = _svc()
    await svc.start_crank()
    await svc.emergency_stop()
    assert svc.starter.state is False
    st = svc.get_state()
    assert st.crank_end_reason == "emergency_stop" and st.engine == EngineState.OFF
    assert svc.keepalive_crank(1)["status"] == "rejected"


async def test_interlock_lost_during_a_crank_drops_the_relay():
    svc, clock = _svc()
    await svc.start_crank()
    await svc.set_levers(0.4, 0.0)  # a lever leaves neutral mid-crank
    svc.crank_tick()
    assert svc.starter.state is False
    assert svc.get_state().crank_end_reason == "interlock"

    svc2, _ = _svc()
    await svc2.start_crank()
    svc2.revoke()  # immediate, no tick needed
    assert svc2.starter.state is False and svc2.get_state().crank_end_reason == "revoked"


async def test_stop_engine_during_a_crank_drops_the_relay():
    svc, _ = _svc()
    await svc.start_crank()
    await svc.stop_engine()
    assert svc.starter.state is False
    st = svc.get_state()
    assert st.crank_end_reason == "stop_engine" and st.engine == EngineState.OFF


async def test_first_end_reason_wins():
    svc, clock = _svc()
    await svc.start_crank()
    clock.advance(1.0)
    svc.stop_crank()
    await svc.emergency_stop()
    assert svc.get_state().crank_end_reason == "released"


async def test_watch_task_enforces_the_deadman_in_real_time():
    """No keepalive and no manual tick: the background task alone drops the relay."""
    svc = TractorControlService(
        config={"enabled": True, "relays": {"starter": {"keepalive_timeout_s": 0.1}}}
    )
    svc.authorize()
    await svc.start_crank()
    assert svc.starter.state is True
    await asyncio.sleep(0.3)
    assert svc.starter.state is False
    assert svc.get_state().crank_end_reason == "keepalive_timeout"


async def test_thread_backstop_drops_the_relay_without_the_event_loop():
    svc = TractorControlService(
        config={
            "enabled": True,
            "relays": {"starter": {"max_crank_s": 0.1, "keepalive_timeout_s": 0.05}},
        }
    )
    svc.authorize()
    await svc.start_crank()
    svc._crank_task.cancel()  # the watch task is gone...
    import time

    time.sleep(0.3)  # ...and the loop is blocked: no coroutine can run
    assert svc.starter.state is False


# ------------------------------- HTTP surface -------------------------------


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def test_starter_routes(monkeypatch, client):
    svc, clock = _svc()
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)

    start = (await client.post("/api/v2/tractor/starter/start")).json()
    assert start["status"] == "ok" and start["cranking"] is True
    assert start["max_crank_s"] == 5.0 and start["keepalive_timeout_s"] == 0.6
    clock.advance(0.25)
    keep = await client.post(
        "/api/v2/tractor/starter/keepalive", json={"crank_id": start["crank_id"]}
    )
    assert keep.json()["status"] == "ok"
    state = (await client.get("/api/v2/tractor/state")).json()
    assert state["cranking"] is True and state["crank_elapsed_s"] == 0.25
    assert state["engine"] == "starting"

    clock.advance(0.5)  # 0.75 s in all: past min_crank_s, so the release counts
    stop = (await client.post("/api/v2/tractor/starter/stop")).json()
    assert stop["cranking"] is False and stop["crank_end_reason"] == "released"
    state = (await client.get("/api/v2/tractor/state")).json()
    assert state["cranking"] is False and state["engine_running"] is True
    assert state["last_crank_s"] == 0.75

    assert (await client.post("/api/v2/tractor/starter")).status_code in (404, 405)  # pulse gone


async def test_starter_stop_is_accepted_on_a_disabled_tractor(monkeypatch, client):
    svc = TractorControlService(config={"enabled": False})
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)
    assert (await client.post("/api/v2/tractor/starter/start")).status_code == 503
    assert (await client.post("/api/v2/tractor/starter/keepalive")).status_code == 503
    assert (await client.post("/api/v2/tractor/starter/stop")).status_code == 200


def test_keepalive_rate_limit_allows_a_250ms_cadence():
    from backend.src.middleware.rate_limiting import GlobalRateLimiter

    limiter = next(m for m in app.user_middleware if m.cls is GlobalRateLimiter)
    overrides = {o[0]: (o[1], o[2]) for o in limiter.kwargs["strict_prefix_overrides"]}
    rate, _burst = overrides["/api/v2/tractor/starter"]
    assert rate >= 8.0  # two clients' worth of 4 Hz keepalives
