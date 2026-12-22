"""Contract tests for manual control REST endpoints."""

import httpx
import pytest

from backend.src.main import app

BASE_URL = "http://test"


async def _establish_session(client: httpx.AsyncClient) -> str:
    """Authenticate a manual-control session and return its server-issued session_id.

    Manual control is gated behind an authenticated session (see
    ``backend/src/api/routers/auth.py``); commands must reference a session_id
    that was issued by ``/control/manual-unlock`` rather than a client-invented id.
    """
    response = await client.post(
        "/api/v2/control/manual-unlock",
        json={"method": "password", "password": "contract-test"},
    )
    assert response.status_code == 200, response.text
    session_id = response.json().get("session_id")
    assert session_id, "manual-unlock did not return a session_id"
    return session_id


@pytest.mark.asyncio
async def test_post_emergency_stop_acknowledges_and_audits():
    """Emergency stop must immediately respond with audit ID and echoed watchdog state."""

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as client:
        session_id = await _establish_session(client)
        response = await client.post(
            "/api/v2/control/emergency",
            json={"session_id": session_id},
        )

        assert response.status_code == 202, response.text
        payload = response.json()

        assert payload.get("result") == "accepted"
        assert payload.get("audit_id")
    snapshot = payload.get("telemetry_snapshot")
    assert snapshot and snapshot.get("status") == "fault"

    # The stop reaches the tractor's view of the one shared latch.
    async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as client:
        state = (await client.get("/api/v2/tractor/state")).json()
    assert state["emergency_stop_active"] is True and state["authorized"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/api/v2/hardware/robohat"),
        ("POST", "/api/v2/control/drive"),
        ("POST", "/api/v2/control/blade"),
        ("POST", "/api/v2/motors/drive"),
        ("POST", "/api/v2/tractor/starter/start"),  # R4/R19: no starter endpoint at all
    ],
)
async def test_push_mower_control_surface_is_gone(method, path):
    """Owner decision D4: the RoboHAT/joystick/IBT-4 routes are removed, not stubbed."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as client:
        response = await client.request(method, path, json={} if method == "POST" else None)
    assert response.status_code in (404, 405), response.text
