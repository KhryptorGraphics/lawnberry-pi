"""Integration tests for autonomous navigation control + job lifecycle."""

import json

import httpx
import pytest

from backend.src.main import app
from backend.src.models import SensorData
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.services import mission_service as mission_module
from backend.src.services import tractor_service as tractor_module
from backend.src.services.autonomy_service import get_autonomy_service
from backend.src.services.navigation_service import NavigationService
from backend.src.services.tractor_service import TractorControlService

BASE_URL = "http://test"


def _write_boundary_config(tmp_path):
    (tmp_path / "map_configuration_v2.json").write_text(
        json.dumps(
            {
                "zones": [
                    {
                        "zone_id": "yard",
                        "zone_type": "boundary",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [
                                    [0.0, 0.0],
                                    [0.0003, 0.0],
                                    [0.0003, 0.0003],
                                    [0.0, 0.0003],
                                    [0.0, 0.0],
                                ]
                            ],
                        },
                    }
                ]
            }
        )
    )


@pytest.fixture(autouse=True)
async def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    _write_boundary_config(tmp_path)
    # A start is refused unless the path can be checked against the saved
    # boundary, which needs a position: the mower is inside the yard.
    nav = NavigationService()
    nav.sim_now = 100.0  # the fake clock: the fix only goes stale when a test moves it
    nav._clock = lambda: nav.sim_now
    # A start is refused without a heading too: both come through the sensor feed.
    await nav.update_navigation_state(
        SensorData(
            gps=GpsReading(
                latitude=0.00015,
                longitude=0.00015,
                accuracy=0.02,
                rtk_status="RTK_FIXED",
                correction_age_s=1.0,
            ),
            imu=ImuReading(yaw=0.0),
        )
    )
    monkeypatch.setattr(NavigationService, "_instance", nav)
    monkeypatch.setattr(mission_module, "_mission_service_instance", None)
    monkeypatch.setattr(get_autonomy_service(), "_mission_id", None)
    yield nav
    missions = mission_module._mission_service_instance
    for task in list(missions.mission_tasks.values()) if missions else []:
        task.cancel()


async def _client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL)


@pytest.mark.asyncio
async def test_navigation_start_status_stop():
    async with await _client() as client:
        start = await client.post("/api/v2/navigation/start", json={"zones": ["yard"]})
        assert start.status_code == 200, start.text
        body = start.json()
        assert body["status"] == "started"
        assert body["mode"] == "autonomous"
        assert body["mission_id"]
        assert body["waypoint_count"] > 0

        status = await client.get("/api/v2/navigation/status")
        assert status.status_code == 200
        assert "mode" in status.json() and "completion_percentage" in status.json()

        stop = await client.post("/api/v2/navigation/stop")
        assert stop.status_code == 200
        assert stop.json()["mode"] == "idle"

        idle = await client.get("/api/v2/navigation/status")
        assert idle.json()["active"] is False


@pytest.mark.asyncio
async def test_control_mode_switch():
    async with await _client() as client:
        on = await client.post("/api/v2/control/mode", json={"mode": "autonomous"})
        assert on.status_code == 200
        assert on.json()["mode"] == "autonomous"

        off = await client.post("/api/v2/control/mode", json={"mode": "idle"})
        assert off.status_code == 200
        assert off.json()["mode"] == "idle"


@pytest.mark.asyncio
async def test_planning_job_lifecycle():
    async with await _client() as client:
        created = await client.post(
            "/api/v2/planning/jobs",
            json={"name": "mow", "schedule": "08:00", "zones": ["yard"], "enabled": True},
        )
        assert created.status_code == 201
        job_id = created.json()["id"]

        started = await client.post(f"/api/v2/planning/jobs/{job_id}/start")
        assert started.status_code == 200, started.text
        assert started.json()["job"]["status"] == "running"

        cancelled = await client.post(f"/api/v2/planning/jobs/{job_id}/cancel")
        assert cancelled.status_code == 200
        assert cancelled.json()["job"]["status"] == "cancelled"

        bad_action = await client.post(f"/api/v2/planning/jobs/{job_id}/explode")
        assert bad_action.status_code == 422

        missing = await client.post("/api/v2/planning/jobs/nope/start")
        assert missing.status_code == 404


async def _new_job(client) -> str:
    created = await client.post(
        "/api/v2/planning/jobs", json={"name": "mow", "zones": ["yard"], "enabled": True}
    )
    return created.json()["id"]


@pytest.mark.asyncio
async def test_a_refused_job_start_is_not_recorded_as_running(_data_dir):
    _data_dir.sim_now += 60.0  # the fix is stale: the path cannot be checked
    async with await _client() as client:
        job_id = await _new_job(client)
        started = await client.post(f"/api/v2/planning/jobs/{job_id}/start")
        assert started.status_code == 200
        body = started.json()
        assert body["autonomy"]["status"] == "rejected"
        assert body["autonomy"]["reason"] == "position_unavailable"
        job = body["job"]
        assert job["status"] == "idle" and job["mission_id"] is None
        assert job["last_action"]["action"] == "start"
        assert job["last_action"]["accepted"] is False
        assert "position is unknown" in job["last_action"]["detail"]

        listed = (await client.get("/api/v2/planning/jobs")).json()
        assert [j["status"] for j in listed if j["id"] == job_id] == ["idle"]


@pytest.mark.asyncio
async def test_a_job_start_with_the_engine_off_is_refused(monkeypatch):
    tractor = TractorControlService(config={"enabled": True})  # engine mark: off
    tractor.attach_peer_link(lambda: None)  # the second controller is heard
    tractor.authorize()  # so the engine, not the authorisation, is the refusal
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    async with await _client() as client:
        job_id = await _new_job(client)
        body = (await client.post(f"/api/v2/planning/jobs/{job_id}/start")).json()
        assert body["autonomy"]["reason"] == "engine_not_running"
        assert body["job"]["status"] == "idle"


@pytest.mark.asyncio
async def test_a_refused_job_resume_and_pause_keep_the_recorded_status():
    async with await _client() as client:
        job_id = await _new_job(client)
        # Nothing is running: neither a pause nor a resume happened.
        paused = (await client.post(f"/api/v2/planning/jobs/{job_id}/pause")).json()
        assert paused["job"]["status"] == "idle"
        assert paused["job"]["last_action"]["accepted"] is False
        resumed = (await client.post(f"/api/v2/planning/jobs/{job_id}/resume")).json()
        assert resumed["job"]["status"] == "idle"

        assert (await client.post(f"/api/v2/planning/jobs/{job_id}/start")).json()["job"][
            "status"
        ] == "running"
        paused = (await client.post(f"/api/v2/planning/jobs/{job_id}/pause")).json()
        assert paused["job"]["status"] == "paused"
        assert paused["job"]["last_action"]["accepted"] is True
