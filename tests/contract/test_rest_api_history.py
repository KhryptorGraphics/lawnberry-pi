"""Contract: /api/v2/history/jobs response shapes (router on a minimal app at /api/v2)."""

import json

import httpx
import pytest
from fastapi import FastAPI

from backend.src.api.routers import history


@pytest.fixture
async def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    record = {"id": "r1", "mission_id": "m1", "outcome": "completed", "distance_m": None}
    (tmp_path / "job_history_v2.json").write_text(json.dumps([record]))
    app = FastAPI()
    app.include_router(history.router, prefix="/api/v2", tags=["history"])
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def test_history_list_contract(client):
    resp = await client.get("/api/v2/history/jobs")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"items", "total", "limit", "offset", "recorder"}
    assert (body["total"], body["limit"], body["offset"]) == (1, 20, 0)
    assert set(body["recorder"]) == {"running", "method", "interval_s"}
    assert body["recorder"]["method"] == "polling"


async def test_history_item_and_errors_contract(client):
    assert (await client.get("/api/v2/history/jobs/r1")).json()["mission_id"] == "m1"
    assert (await client.get("/api/v2/history/jobs/none")).status_code == 404
    bad = await client.get("/api/v2/history/jobs?limit=500")
    assert bad.status_code == 422
    assert bad.json()["errors"][0]["field"] == "limit"
