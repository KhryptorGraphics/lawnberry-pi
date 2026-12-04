"""Contract: /api/v2/schedules response shapes.

The router is mounted on a minimal app at /api/v2 exactly as main.py mounts
the others; the real app's middleware is not exercised here.
"""

import httpx
import pytest
from fastapi import FastAPI

from backend.src.api.routers import schedules

NEW = {
    "name": "Contract mow",
    "days": ["sat", "sun"],
    "time": "09:15",
    "timezone": "America/New_York",
    "job": {"zones": ["front"], "pattern": "stripes"},
}
SCHEDULE_KEYS = {
    "id",
    "name",
    "enabled",
    "days",
    "time",
    "timezone",
    "job",
    "skip_if",
    "created_at",
    "updated_at",
    "next_run",
}


@pytest.fixture
async def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    app = FastAPI()
    app.include_router(schedules.router, prefix="/api/v2", tags=["schedules"])
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def test_schedule_collection_contract(client):
    created = await client.post("/api/v2/schedules", json=NEW)
    assert created.status_code == 201
    item = created.json()
    assert set(item) == SCHEDULE_KEYS
    assert set(item["job"]) == {"planning_job_id", "zones", "pattern"}
    assert set(item["skip_if"]) == {"raining", "wind_above_ms"}
    assert set(item["next_run"]) == {"utc", "local", "timezone"}

    listing = (await client.get("/api/v2/schedules")).json()
    assert set(listing) == {"schedules", "server_time_utc", "default_timezone", "statement"}
    assert listing["statement"] == "Schedules remind; they never start the mower."

    sid = item["id"]
    assert (await client.get(f"/api/v2/schedules/{sid}")).status_code == 200
    assert (await client.put(f"/api/v2/schedules/{sid}", json=NEW)).status_code == 200
    assert (await client.patch(f"/api/v2/schedules/{sid}", json={"enabled": False})).json()[
        "next_run"
    ] is None
    assert (await client.delete(f"/api/v2/schedules/{sid}")).status_code == 204
    assert (await client.get(f"/api/v2/schedules/{sid}")).status_code == 404


async def test_validation_error_contract(client):
    resp = await client.post("/api/v2/schedules", json={**NEW, "time": "9am"})
    assert resp.status_code == 422
    body = resp.json()
    assert set(body) == {"detail", "errors"}
    assert isinstance(body["detail"], str)
    assert body["errors"] == [{"field": "time", "message": "Use 24-hour HH:MM, for example 07:30."}]


async def test_options_settings_and_due_contract(client):
    options = (await client.get("/api/v2/schedules/options")).json()
    assert set(options) == {"days", "skip_if", "due_window_minutes", "default_timezone"}
    assert set(options["skip_if"]) == {"raining", "wind_above_ms"}
    for option in options["skip_if"].values():
        assert set(option) == {"available", "reason"}
    assert set(options["due_window_minutes"]) == {"value", "min", "max", "default"}

    settings = await client.put("/api/v2/schedules/settings", json={"due_window_minutes": 90})
    assert settings.json() == {"due_window_minutes": 90}

    due = (await client.get("/api/v2/schedules/due")).json()
    assert due == {"due": [], "history": [], "poll_interval_s": 15}
    for action in ("acknowledge", "skip"):
        assert (await client.post(f"/api/v2/schedules/due/x/{action}")).status_code == 404
    started = await client.post("/api/v2/schedules/due/x/started", json={"planning_job_id": "j"})
    assert started.status_code == 404
