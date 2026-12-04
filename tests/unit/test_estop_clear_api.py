"""The E-stop clears are audited and never undo a stop that is still running (SEC-11, SEC-12).

SEC-11: a clear left only the latch module's own ``estop.clear`` row: the operator's ``reason``
was discarded, a refused clear left nothing, and the row named no caller. SEC-12: a clear that
arrived while a stop was still driving the outputs (a neutral write not yet confirmed) released
the latch the stop had just set. SEC3-08: the row names the connection's peer address, never the
``X-Client-Id`` header the caller writes.

The finish-side RoboHAT/IBT-4 and ``still_latched`` orchestrator cases are not ported (D4: those
paths are deleted; this line has one latch).
"""

from __future__ import annotations

import asyncio

import httpx
import pytest
from _tractor_fakes import LEFT, NEUTRAL, mowing_tractor, start_mowing, wait_until
from fastapi import FastAPI

from backend.src.api import safety as safety_api
from backend.src.api.routers import tractor as tractor_router
from backend.src.safety import estop_handler
from backend.src.safety.estop_handler import estop_active
from backend.src.services import tractor_service as tractor_module

CLEAR = {"confirmation": True}
FORGED = {"X-Client-Id": "someone-else@10.9.9.9"}


@pytest.fixture
def audit_rows(monkeypatch) -> list[dict]:
    rows: list[dict] = []

    def record(action, client_id=None, resource=None, details=None):
        rows.append(
            {"action": action, "client_id": client_id, "resource": resource, "details": details}
        )

    monkeypatch.setattr(safety_api.persistence, "add_audit_log", record)
    return rows


@pytest.fixture
def tractor(monkeypatch):
    monkeypatch.setenv("OPERATOR_AUTH_REQUIRED", "0")
    svc, chip = mowing_tractor()
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)
    return svc, chip


def _client() -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(safety_api.router, prefix="/api/v2")
    app.include_router(tractor_router.router, prefix="/api/v2")
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def test_a_general_clear_is_audited_with_its_reason_and_the_peer(tractor, audit_rows):
    estop_handler.latch_estop("operator")
    async with _client() as http:
        reply = await http.post(
            "/api/v2/control/emergency_clear",
            json={**CLEAR, "reason": "bench test over"},
            headers=FORGED,
        )
    assert reply.status_code == 200 and estop_active() is False
    rows = [r for r in audit_rows if r["action"] == "control.emergency_clear"]
    assert rows and rows[-1]["details"]["reason"] == "bench test over"
    assert rows[-1]["details"]["outcome"] == "cleared"
    assert rows[-1]["client_id"] == "127.0.0.1"
    assert "someone-else" not in str(rows[-1])
    latch_rows = [
        r
        for r in estop_handler._store().load_audit_logs(limit=20)  # newest first
        if r["action"] == estop_handler.AUDIT_CLEAR
    ]
    assert latch_rows and latch_rows[0]["details"]["note"] == "bench test over"
    assert "127.0.0.1" in latch_rows[0]["details"]["cleared_by"]


async def test_a_tractor_clear_is_audited_with_the_peer(tractor, audit_rows):
    estop_handler.latch_estop("operator")
    async with _client() as http:
        reply = await http.post("/api/v2/tractor/clear-emergency", headers=FORGED)
    assert reply.status_code == 200 and reply.json()["blade_hold"] is None
    rows = [r for r in audit_rows if r["action"] == "tractor.clear_emergency"]
    assert rows and rows[-1]["client_id"] == "127.0.0.1"
    assert rows[-1]["details"]["outcome"] == "cleared"


async def test_a_clear_arriving_mid_stop_is_refused_and_does_not_undo_the_latch(
    tractor, audit_rows
):
    svc, chip = tractor
    await start_mowing(svc)
    release = chip.stall(LEFT, NEUTRAL[LEFT])  # the left neutral hangs on the bus
    stop = asyncio.ensure_future(svc.emergency_stop("api"))
    await wait_until(lambda: chip.stalled.is_set())
    assert svc.stop_pending

    async with _client() as http:
        general = await http.post(
            "/api/v2/control/emergency_clear", json={**CLEAR, "reason": "too soon"}
        )
        own = await http.post("/api/v2/tractor/clear-emergency")

    assert general.status_code == 409 and "still driving the outputs" in general.json()["detail"]
    assert own.status_code == 409
    assert estop_active() is True, "the clear undid the latch a running stop had just set"
    refused = [r for r in audit_rows if r["details"].get("outcome") == "refused"]
    assert len(refused) == 2 and refused[0]["details"]["reason"] == "too soon"

    release.set()
    result = await stop
    assert result["status"] in ("emergency_stop", "partial")
    await wait_until(lambda: not svc.stop_pending)
    async with _client() as http:
        assert (await http.post("/api/v2/control/emergency_clear", json=CLEAR)).status_code == 200
    assert estop_active() is False


async def test_the_tractor_refuses_a_clear_while_its_own_stop_is_running(tractor):
    svc, chip = tractor
    await start_mowing(svc)
    release = chip.stall(LEFT, NEUTRAL[LEFT])
    stop = asyncio.ensure_future(svc.emergency_stop("api"))
    await wait_until(lambda: chip.stalled.is_set())

    refused = await svc.clear_emergency()  # a direct caller, not through the route

    assert refused["status"] == "rejected" and estop_active() is True
    release.set()
    await stop


async def test_the_idempotent_branch_still_releases_a_held_blade(tractor, audit_rows):
    svc, _chip = tractor
    svc.blade_hold = "tilt reading unavailable (test)"
    assert estop_active() is False
    async with _client() as http:
        reply = await http.post("/api/v2/control/emergency_clear", json=CLEAR)
    assert reply.status_code == 200 and "idempotent" not in reply.json()
    assert svc.blade_hold is None, "no monitor attached: nothing vetoes, the hold is released"
