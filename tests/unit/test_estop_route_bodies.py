"""The E-stop POSTs latch for EVERY request body shape (audit SEC20-05, mutation survivor A15).

FastAPI validated ``body: Optional[dict]`` before the handler ran, so a form, text, JSON list /
string or invalid JSON answered 422 and never latched ``/control/emergency``. The stop must not
depend on the body: it latches first, then the body is parsed best-effort.

The routes are mounted on a bare app: what the middleware stack in front of them does with an odd
body (the input-validation and body-limit exemptions for the E-stop paths) is pinned by the tests
of those middlewares.
"""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi import FastAPI

from backend.src.api import rest as rest_module
from backend.src.api.routers import tractor as tractor_router
from backend.src.safety.estop_handler import estop_active

JSON = {"Content-Type": "application/json"}
BIG_OBJECT = json.dumps({"reason": "x" * 2_000_000}).encode()

SHAPES = {
    "form": dict(
        content=b"reason=stop", headers={"Content-Type": "application/x-www-form-urlencoded"}
    ),
    "text_plain": dict(content=b"STOP", headers={"Content-Type": "text/plain"}),
    "json_list": dict(content=b'["a", 1]', headers=JSON),
    "json_string": dict(content=b'"stop"', headers=JSON),
    "json_number": dict(content=b"42", headers=JSON),
    "invalid_json_ct_json": dict(content=b"{not json", headers=JSON),
    "invalid_json_no_ct": dict(content=b"{not json", headers={}),
    "empty_body": dict(content=b"", headers={}),
    "empty_object": dict(content=b"{}", headers=JSON),
    "json_null": dict(content=b"null", headers=JSON),
    "big_object_2mb": dict(content=BIG_OBJECT, headers=JSON),
    "gzip_claim_garbage": dict(
        content=b"\x00\x01garbage",
        headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
    ),
    "binary_garbage": dict(
        content=bytes(range(256)) * 8, headers={"Content-Type": "application/octet-stream"}
    ),
    "wrong_ct_valid_json": dict(content=b'{"reason": "x"}', headers={"Content-Type": "text/plain"}),
}

ROUTES = {
    "/api/v2/control/emergency": 202,
    "/api/v2/control/emergency-stop": 200,
}

STOPPED = {"status": "emergency_stop", "failed": [], "engine": "off"}


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(rest_module.router, prefix="/api/v2")
    app.include_router(tractor_router.router, prefix="/api/v2")
    return app


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=_app()), base_url="http://test")


@pytest.fixture(autouse=True)
def _quiet_audit(monkeypatch):
    monkeypatch.setattr(rest_module.persistence, "add_audit_log", lambda *a, **k: None)


@pytest.fixture
def stop_calls(monkeypatch) -> list[str]:
    calls: list[str] = []

    async def fake_stop(reason: str = "operator"):
        assert estop_active() is True, "the latch must already be set when the stop runs"
        calls.append(reason)
        return dict(STOPPED)

    monkeypatch.setattr(rest_module, "trigger_emergency_stop", fake_stop)
    return calls


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("route", list(ROUTES))
async def test_every_body_shape_latches_the_stop_once(route, shape, stop_calls):
    async with _client() as client:
        resp = await client.post(route, **SHAPES[shape])

    assert resp.status_code == ROUTES[route], (shape, resp.status_code, resp.text[:200])
    assert estop_active() is True
    assert len(stop_calls) == 1


@pytest.mark.parametrize("shape", list(SHAPES))
async def test_tractor_estop_route_accepts_every_body_shape(shape, monkeypatch):
    ran: list[str] = []

    async def fake_stop(reason: str = "operator"):
        ran.append(reason)
        return dict(STOPPED)

    monkeypatch.setattr(tractor_router, "trigger_emergency_stop", fake_stop)
    monkeypatch.setattr(tractor_router.persistence, "add_audit_log", lambda *a, **k: None)
    async with _client() as client:
        resp = await client.post("/api/v2/tractor/emergency-stop", **SHAPES[shape])
    assert resp.status_code == 200, resp.text[:200]
    assert ran == ["tractor_api"]


async def test_legacy_command_payload_still_picks_the_legacy_reply(stop_calls):
    async with _client() as client:
        resp = await client.post("/api/v2/control/emergency", json={"command": "emergency_stop"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "EMERGENCY_STOP_ACTIVE"
    assert resp.json()["emergency_stop_active"] is True
    assert len(stop_calls) == 1


async def test_a_valid_json_object_returns_the_v2_response(stop_calls):
    async with _client() as client:
        resp = await client.post("/api/v2/control/emergency", json={"reason": "operator"})
    assert resp.status_code == 202
    assert resp.json()["accepted"] is True


async def test_a_missing_manual_session_does_not_turn_a_stop_into_an_error(monkeypatch, stop_calls):
    """With operator auth on, the session lookup raises 401 for an unknown session: the stop has
    happened by then, and the reply must say so (it used to answer 401 after stopping)."""
    monkeypatch.setenv("OPERATOR_AUTH_REQUIRED", "1")
    async with _client() as client:
        resp = await client.post("/api/v2/control/emergency", json={"session_id": "nope"})
    assert resp.status_code == 202, resp.text
    assert estop_active() is True and len(stop_calls) == 1


async def test_the_stop_still_answers_when_the_audit_store_raises(monkeypatch, stop_calls):
    def boom(*_a, **_k):
        raise RuntimeError("audit store down")

    monkeypatch.setattr(rest_module.persistence, "add_audit_log", boom)
    async with _client() as client:
        first = await client.post("/api/v2/control/emergency", content=b"junk")
        second = await client.post("/api/v2/control/emergency-stop")
    assert (first.status_code, second.status_code) == (202, 200)
    assert estop_active() is True and len(stop_calls) == 2


async def test_an_unconfirmed_stop_still_answers_500_with_the_outputs(monkeypatch):
    async def partial(reason: str = "operator"):
        return {"status": "partial", "failed": ["left_lever"], "engine": "off"}

    monkeypatch.setattr(rest_module, "trigger_emergency_stop", partial)
    async with _client() as client:
        resp = await client.post("/api/v2/control/emergency", content=b"STOP")
    assert resp.status_code == 500 and "left_lever" in resp.json()["detail"]
    assert estop_active() is True


async def test_the_real_stop_runs_for_a_non_object_body():
    """No fakes: the real shared trigger answers a text/plain body."""
    async with _client() as client:
        resp = await client.post(
            "/api/v2/control/emergency", content=b"STOP", headers={"Content-Type": "text/plain"}
        )
    assert resp.status_code == 202, resp.text
    assert estop_active() is True
