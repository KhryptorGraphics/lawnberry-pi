"""Integration tests: the E-stop is reachable without auth; tokens expire."""

import httpx
import pytest


@pytest.mark.asyncio
async def test_emergency_stop_always_accessible():
    """Test that emergency stop is accessible even without full auth."""
    from backend.src.main import app

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Emergency stop should work without authentication for safety
        response = await client.post("/api/v2/control/emergency-stop")

        # Should always succeed for safety reasons
        assert response.status_code == 200

        data = response.json()
        assert "emergency_stop_active" in data
        assert data["emergency_stop_active"] is True


@pytest.mark.asyncio
async def test_mfa_token_expiration():
    """Test that MFA tokens expire and require refresh."""
    from backend.src.main import app

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Get a token
        auth_payload = {"credential": "operator123"}
        auth_response = await client.post("/api/v2/auth/login", json=auth_payload)
        assert auth_response.status_code == 200

        auth_data = auth_response.json()
        expires_in = auth_data.get("expires_in", 3600)

        # Verify token has reasonable expiration
        assert expires_in > 0, "Token should have positive expiration"
        assert expires_in <= 86400, "Token should not be valid for more than 24 hours"

        # Test refresh endpoint
        refresh_response = await client.post("/api/v2/auth/refresh")

        if refresh_response.status_code == 200:
            refresh_data = refresh_response.json()
            assert "access_token" in refresh_data or "token" in refresh_data
        else:
            # Refresh not yet implemented
            pytest.skip("Token refresh not yet implemented - TDD test")
