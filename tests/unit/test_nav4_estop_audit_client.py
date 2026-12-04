"""The open E-stop routes write the caller's address to their audit row (SEC3-08/13, F04).

``/control/emergency``, ``/control/emergency-stop`` and ``/tractor/emergency-stop`` need no
credential, so the address the connection came from is the only identity their audit rows can
carry. The REST rows were written with ``client_id`` None and the tractor route wrote no row at
all. The address is the connection's peer, never a client-written header: the requests below
claim another identity in ``X-Client-Id`` and the rows must still say who connected.

The finish-side coalescer cases (``AuditCoalescer`` peer lists) are not ported: the trunk's
persistence layer has no coalescer.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI

from backend.src.api import rest as rest_module
from backend.src.api.routers import tractor as tractor_router

FORGED = {"X-Client-Id": "someone-else@10.9.9.9"}


@pytest.fixture
def audit_rows(monkeypatch) -> list[dict]:
    rows: list[dict] = []

    def record(action, client_id=None, resource=None, details=None):
        rows.append(
            {"action": action, "client_id": client_id, "resource": resource, "details": details}
        )

    monkeypatch.setattr(rest_module.persistence, "add_audit_log", record)
    return rows


def _client() -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(rest_module.router, prefix="/api/v2")
    app.include_router(tractor_router.router, prefix="/api/v2")
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def test_the_open_rest_stop_routes_audit_the_peer_address(audit_rows):
    async with _client() as http:
        alias = await http.post("/api/v2/control/emergency-stop", headers=FORGED)
        v2 = await http.post("/api/v2/control/emergency", json={}, headers=FORGED)
    assert (alias.status_code, v2.status_code) == (200, 202)

    stops = [r for r in audit_rows if r["action"].startswith("control.emergency")]
    assert {r["action"] for r in stops} == {"control.emergency_stop", "control.emergency.triggered"}
    for row in stops:
        assert row["client_id"] == "127.0.0.1", row  # the ASGI test client's TCP peer
        assert "someone-else" not in str(row)


async def test_the_tractor_stop_route_writes_an_audit_row_with_the_peer_address(audit_rows):
    async with _client() as http:
        reply = await http.post("/api/v2/tractor/emergency-stop", headers=FORGED)
    assert reply.status_code == 200

    found = [r for r in audit_rows if r["action"] == "tractor.emergency_stop"]
    assert found, "the open tractor E-stop left no audit row at all"
    assert found[0]["client_id"] == "127.0.0.1"
    assert found[0]["resource"] == "tractor_emergency_stop"
    assert "response" in found[0]["details"]
    assert "someone-else" not in str(found[0])
