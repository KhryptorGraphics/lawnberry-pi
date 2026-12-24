"""The dashboard reports the PTO as commanded, never as observed.

The blade PTO is a relay with no contact readback: the backend knows what it last
commanded, not whether the clutch engaged. ``blade_active`` (observed) must stay
unknown while ``blade_commanded`` carries the command.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import httpx
import pytest

os.environ.setdefault("SIM_MODE", "1")


@pytest.mark.asyncio
@pytest.mark.parametrize("commanded", [True, False])
async def test_a_commanded_pto_is_reported_as_commanded_not_observed(monkeypatch, commanded):
    from backend.src.main import app
    from backend.src.services import tractor_service

    fake = SimpleNamespace(
        state=SimpleNamespace(blade_engaged=commanded),
        enabled=False,
        tilt_status=lambda: SimpleNamespace(tilt_protection_active=False),
    )
    monkeypatch.setattr(tractor_service, "get_tractor_service", lambda: fake)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        body = (await client.get("/api/v2/dashboard/status")).json()

    assert body["blade_commanded"] is commanded
    assert body["blade_active"] is None
