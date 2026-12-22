"""POST /api/v2/ai/enable starts AI navigation through its gates; /disable stops it (WP9.1)."""

import httpx
import pytest

from backend.src.main import app
from backend.src.models import NavigationMode
from backend.src.services.navigation_service import NavigationService


async def _post(path):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post(path)


@pytest.mark.asyncio
async def test_enable_answers_with_the_navigation_services_refusal():
    nav = NavigationService.get_instance()
    resp = await _post("/api/v2/ai/enable")

    body = resp.json()
    assert resp.status_code == 200
    assert body["success"] is False and body["enabled"] is False
    assert body["message"] and body["message"] == nav.ai_start_refusal
    assert nav.navigation_state.navigation_mode != NavigationMode.AI


@pytest.mark.asyncio
async def test_disable_stops_ai_navigation():
    resp = await _post("/api/v2/ai/disable")

    body = resp.json()
    assert resp.status_code == 200
    assert body["enabled"] is False and body["mode"] == "manual"
    assert NavigationService.get_instance().navigation_state.navigation_mode != NavigationMode.AI
