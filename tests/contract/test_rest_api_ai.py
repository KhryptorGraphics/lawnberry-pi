import httpx
import pytest

from backend.src.main import app


@pytest.mark.asyncio
async def test_get_ai_status_serializes_control_mode():
    """/ai/status must not 500 on the ControlMode field.

    AIControlStatus sets use_enum_values=True, so pydantic coerces `mode` to a
    plain str whenever the field is explicitly supplied -- which get_status()
    does. The router previously called `.mode.value` on that str, raising
    AttributeError and returning 500 on the deployed unit. No test covered this
    endpoint at all, so it shipped.
    """
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v2/ai/status")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert isinstance(body["mode"], str)
        assert body["mode"], "mode must be a non-empty string"
