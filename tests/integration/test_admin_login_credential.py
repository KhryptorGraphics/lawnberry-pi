"""The admin username pairs with the operator credential, not with the literal "admin".

The deployed Pi rejected the literal pair admin/admin after the operator set a
real credential; this pins that rule on /api/v2/auth/login with verification on
(the simulation shortcut accepts any non-empty credential, so it is switched off
for these requests only).
"""

import httpx
import pytest

from backend.src.main import app
from backend.src.services.auth_service import primary_auth_service

CREDENTIAL = "s3cret-passphrase"  # never a committed secret: hashed in-process below


@pytest.fixture
def _real_credential(monkeypatch):
    """Verify the credential for real, against one known passphrase."""
    monkeypatch.setattr(primary_auth_service, "_simulation_mode", False)
    monkeypatch.setattr(
        primary_auth_service,
        "operator_credential_hash",
        primary_auth_service.password_manager.hash_password(CREDENTIAL),
    )
    for store in (
        primary_auth_service.rate_limiter._attempts,
        primary_auth_service.rate_limiter._failures,
        primary_auth_service.rate_limiter._lockout_until,
    ):
        store.clear()
    yield
    for store in (
        primary_auth_service.rate_limiter._attempts,
        primary_auth_service.rate_limiter._failures,
        primary_auth_service.rate_limiter._lockout_until,
    ):
        store.clear()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_real_credential")
async def test_admin_username_rejects_the_literal_admin_password():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        headers = {"X-Client-Id": "admin-literal-test"}
        response = await client.post(
            "/api/v2/auth/login",
            json={"username": "admin", "password": "admin"},
            headers=headers,
        )
        assert response.status_code == 401


@pytest.mark.asyncio
@pytest.mark.usefixtures("_real_credential")
async def test_admin_username_accepts_the_operator_credential():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v2/auth/login",
            json={"username": "admin", "password": CREDENTIAL},
            headers={"X-Client-Id": "admin-credential-test"},
        )
        assert response.status_code == 200
        assert response.json()["access_token"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_real_credential")
async def test_another_username_never_becomes_the_operator():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v2/auth/login",
            json={"username": "guest", "password": CREDENTIAL},
            headers={"X-Client-Id": "guest-username-test"},
        )
        assert response.status_code == 401
