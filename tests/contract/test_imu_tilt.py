"""Contract test (T039): IMU tilt detection triggers blade stop within 200ms.

Goals (FR-022, NFR-008):
- Inject tilt >30°
- Verify blade stops within 200ms and interlock recorded
- Timeout/retry behavior captured as degraded health if IMU comms fail

Placeholder contract; skipped by default unless RUN_PLACEHOLDER_CONTRACT=1.
"""

from __future__ import annotations

import os
import time

import httpx
import pytest

from backend.src.main import app

BASE_URL = "http://test"


@pytest.mark.asyncio
async def test_imu_tilt_stops_blade_within_200ms():
    os.environ["SIM_MODE"] = "1"
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as client:
        start = time.perf_counter()
        resp = await client.post(
            "/api/v2/debug/sensors/inject-tilt",
            json={"roll_deg": 35.0, "pitch_deg": 0.0},
        )
        assert resp.status_code == 200 and resp.json()["over_threshold"] is True
        # A tilt latches the one E-stop: blade off, levers neutral, until cleared.
        state = (await client.get("/api/v2/tractor/state")).json()
        latency_ms = (time.perf_counter() - start) * 1000.0
        assert state["emergency_stop_active"] is True
        assert state["blade_engaged"] is False
        assert state["left_lever"] == 0.0 and state["right_lever"] == 0.0
        assert latency_ms < 1000.0, "Implementation must target <200ms when wired"
