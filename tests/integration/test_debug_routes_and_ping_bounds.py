"""``POST /telemetry/ping`` is bounded.

It took an unbounded ``sample_count`` (a loop with a 1 ms sleep per sample: one request could pin
a worker coroutine and its memory for hours): 1 to 100 now, else 422. (The ``/debug/*`` half of
the original file is already covered on this line by the SIM-only debug routes.)
"""

from __future__ import annotations

import httpx
import pytest

from backend.src.main import app


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


# ---- /telemetry/ping -------------------------------------------------------------------------


@pytest.mark.parametrize("count", [101, 1000, 0, -1])
async def test_ping_refuses_an_out_of_range_sample_count(count):
    async with _client() as client:
        resp = await client.post(
            "/api/v2/telemetry/ping", json={"component_id": "power", "sample_count": count}
        )
    assert resp.status_code == 422, (count, resp.text)


@pytest.mark.parametrize("count", [1, 5, 100])
async def test_ping_accepts_the_documented_range(count):
    async with _client() as client:
        resp = await client.post(
            "/api/v2/telemetry/ping", json={"component_id": "power", "sample_count": count}
        )
    assert resp.status_code == 200, resp.text
    assert len(resp.json()["samples"]) == count


async def test_ping_default_is_unchanged():
    async with _client() as client:
        resp = await client.post("/api/v2/telemetry/ping", json={"component_id": "power"})
    assert resp.status_code == 200 and len(resp.json()["samples"]) == 10
