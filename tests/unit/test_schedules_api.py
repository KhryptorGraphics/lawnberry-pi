"""Schedule CRUD, field-level validation errors, options/settings and persistence."""

import errno
import json
import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.api.routers import schedules as schedules_router
from backend.src.scheduler import schedule_runner
from backend.src.services.weather_service import weather_service


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    return tmp_path


def make_client() -> TestClient:
    app = FastAPI()
    app.include_router(schedules_router.router, prefix="/api/v2")
    return TestClient(app)


@pytest.fixture
def client():
    return make_client()


def body(**over):
    payload = {
        "name": "Front lawn",
        "enabled": True,
        "days": ["mon", "thu"],
        "time": "07:30",
        "timezone": "Europe/London",
        "job": {"zones": ["front"]},
    }
    payload.update(over)
    return payload


def seed_planning_job(data_dir, job_id="job-1", **extra):
    job = {"id": job_id, "name": "Back", "zones": ["back"], **extra}
    (data_dir / "planning_jobs_v2.json").write_text(json.dumps({job_id: job}))
    return job


def errors_of(resp):
    assert resp.status_code == 422, resp.text
    data = resp.json()
    assert isinstance(data["detail"], str) and data["detail"].endswith(".")
    return {e["field"]: e["message"] for e in data["errors"]}


# ------------------------------------------------------------------ CRUD


def test_create_get_list_replace_patch_delete(client):
    resp = client.post("/api/v2/schedules", json=body(name="  Front lawn  "))
    assert resp.status_code == 201, resp.text
    created = resp.json()
    sid = created["id"]
    assert created["name"] == "Front lawn"  # stripped
    assert created["days"] == ["mon", "thu"]
    assert created["skip_if"] == {"raining": False, "wind_above_ms": None}
    assert created["next_run"]["timezone"] == "Europe/London"
    assert created["next_run"]["utc"].endswith("+00:00")
    assert created["next_run"]["local"][11:16] == "07:30"

    listing = client.get("/api/v2/schedules").json()
    assert [s["id"] for s in listing["schedules"]] == [sid]
    assert listing["statement"] == "Schedules remind; they never start the mower."
    assert listing["server_time_utc"] and listing["default_timezone"]

    assert client.get(f"/api/v2/schedules/{sid}").json()["id"] == sid

    replaced = client.put(f"/api/v2/schedules/{sid}", json=body(time="18:05", days=["sat"]))
    assert replaced.status_code == 200, replaced.text
    data = replaced.json()
    assert (data["time"], data["days"], data["created_at"]) == (
        "18:05",
        ["sat"],
        created["created_at"],
    )
    assert data["updated_at"] >= created["updated_at"]

    patched = client.patch(f"/api/v2/schedules/{sid}", json={"enabled": False})
    assert patched.status_code == 200
    assert patched.json()["enabled"] is False
    assert patched.json()["next_run"] is None  # disabled -> no next run

    assert client.delete(f"/api/v2/schedules/{sid}").status_code == 204
    assert client.get(f"/api/v2/schedules/{sid}").status_code == 404


def test_unknown_ids_answer_404(client):
    assert client.get("/api/v2/schedules/nope").status_code == 404
    assert client.put("/api/v2/schedules/nope", json=body()).status_code == 404
    assert client.patch("/api/v2/schedules/nope", json={"enabled": True}).status_code == 404
    assert client.delete("/api/v2/schedules/nope").status_code == 404


def test_timezone_defaults_to_the_os_timezone(client):
    payload = body()
    del payload["timezone"]
    resp = client.post("/api/v2/schedules", json=payload)
    assert resp.status_code == 201
    assert resp.json()["timezone"] == schedules_router.default_timezone()


def test_default_timezone_never_uses_the_gps_lookup(monkeypatch):
    from backend.src.services import timezone_service

    def boom(*_a, **_k):
        raise AssertionError("the GPS lookup must not run in a request")

    monkeypatch.setattr(timezone_service, "_default_gps_lookup", boom)
    monkeypatch.setattr(timezone_service, "_timezone_cache", None)
    assert schedules_router.default_timezone()
    assert timezone_service._timezone_cache is None  # the shared cache is left alone


def test_planning_job_reference_must_exist(client, data_dir):
    errs = errors_of(client.post("/api/v2/schedules", json=body(job={"planning_job_id": "x"})))
    assert "job.planning_job_id" in errs
    seed_planning_job(data_dir)
    resp = client.post("/api/v2/schedules", json=body(job={"planning_job_id": "job-1"}))
    assert resp.status_code == 201
    assert resp.json()["job"] == {"planning_job_id": "job-1", "zones": [], "pattern": None}


@pytest.mark.parametrize(
    ("over", "field"),
    [
        ({"name": "   "}, "name"),
        ({"name": "x" * 81}, "name"),
        ({"name": 5}, "name"),
        ({"days": []}, "days"),
        ({"days": ["mon", "funday"]}, "days"),
        ({"days": ["mon", "mon"]}, "days"),
        ({"days": "mon"}, "days"),
        ({"time": "25:00"}, "time"),
        ({"time": "7:30"}, "time"),
        ({"timezone": "Mars/Olympus_Mons"}, "timezone"),
        ({"timezone": "America"}, "timezone"),
        ({"timezone": "../etc/passwd"}, "timezone"),
        ({"job": {"zones": []}}, "job"),
        ({"job": {"zones": ["  "], "planning_job_id": ""}}, "job"),
        ({"enabled": "maybe"}, "enabled"),
        ({"skip_if": {"wind_above_ms": -1}}, "skip_if.wind_above_ms"),
    ],
)
def test_validation_errors_name_the_field(client, over, field):
    errs = errors_of(client.post("/api/v2/schedules", json=body(**over)))
    assert field in errs, errs
    assert errs[field]


def test_missing_fields_are_each_named(client):
    resp = client.post("/api/v2/schedules", json={})
    errs = errors_of(resp)
    assert {"name", "days", "time", "job"} <= set(errs)
    assert resp.json()["detail"].startswith("4 fields need attention")


def test_body_must_be_a_json_object(client):
    errs = errors_of(client.post("/api/v2/schedules", json=["not", "an", "object"]))
    assert "body" in errs
    errs = errors_of(
        client.post(
            "/api/v2/schedules", content=b"{nope", headers={"Content-Type": "application/json"}
        )
    )
    assert "body" in errs


def test_patch_accepts_only_enabled(client):
    sid = client.post("/api/v2/schedules", json=body()).json()["id"]
    assert "name" in errors_of(client.patch(f"/api/v2/schedules/{sid}", json={"name": "x"}))
    assert "enabled" in errors_of(client.patch(f"/api/v2/schedules/{sid}", json={}))


# ------------------------------------------------------------------ skip_if capability


def test_skip_options_are_rejected_while_weather_lacks_rain_and_wind(client):
    options = client.get("/api/v2/schedules/options").json()
    for option in ("raining", "wind_above_ms"):
        assert options["skip_if"][option]["available"] is False
        assert options["skip_if"][option]["reason"].endswith(".")
    errs = errors_of(client.post("/api/v2/schedules", json=body(skip_if={"raining": True})))
    assert "does not report rain" in errs["skip_if.raining"]
    errs = errors_of(client.post("/api/v2/schedules", json=body(skip_if={"wind_above_ms": 8})))
    assert "does not report wind" in errs["skip_if.wind_above_ms"]
    # the defaults are not a use of the options
    resp = client.post("/api/v2/schedules", json=body(skip_if={"raining": False}))
    assert resp.status_code == 201


def test_skip_options_turn_on_when_weather_reports_them(client, monkeypatch):
    async def snapshot(*_a, **_k):
        return {"source": "fake", "temperature_c": 12.0, "raining": False, "wind_speed_ms": 3.0}

    monkeypatch.setattr(weather_service, "get_current_async", snapshot)
    options = client.get("/api/v2/schedules/options").json()
    assert options["skip_if"]["raining"] == {"available": True, "reason": None}
    assert options["skip_if"]["wind_above_ms"] == {"available": True, "reason": None}
    resp = client.post(
        "/api/v2/schedules", json=body(skip_if={"raining": True, "wind_above_ms": 9})
    )
    assert resp.status_code == 201, resp.text


# ------------------------------------------------------------------ options / settings / routing


def test_fixed_paths_are_not_captured_as_schedule_ids(client):
    options = client.get("/api/v2/schedules/options")
    assert options.status_code == 200
    assert options.json()["days"] == ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
    assert options.json()["due_window_minutes"] == {
        "value": 60,
        "min": 5,
        "max": 720,
        "default": 60,
    }
    assert client.get("/api/v2/schedules/due").status_code == 200
    settings = client.put("/api/v2/schedules/settings", json={"due_window_minutes": 30})
    assert settings.status_code == 200
    assert settings.json() == {"due_window_minutes": 30}
    assert client.get("/api/v2/schedules/options").json()["due_window_minutes"]["value"] == 30


@pytest.mark.parametrize("value", [4, 721, "soon", None])
def test_due_window_setting_is_bounded(client, value):
    errs = errors_of(client.put("/api/v2/schedules/settings", json={"due_window_minutes": value}))
    assert "due_window_minutes" in errs


def test_mutating_routes_require_operator_auth(client, monkeypatch):
    monkeypatch.setenv("OPERATOR_AUTH_REQUIRED", "1")
    assert client.post("/api/v2/schedules", json=body()).status_code == 401
    assert (
        client.put("/api/v2/schedules/settings", json={"due_window_minutes": 9}).status_code == 401
    )
    assert client.get("/api/v2/schedules").status_code == 200


# ------------------------------------------------------------------ persistence


def test_schedules_survive_a_new_app(data_dir):
    sid = make_client().post("/api/v2/schedules", json=body()).json()["id"]
    make_client().put("/api/v2/schedules/settings", json={"due_window_minutes": 45})
    fresh = make_client()
    assert [s["id"] for s in fresh.get("/api/v2/schedules").json()["schedules"]] == [sid]
    assert fresh.get("/api/v2/schedules/options").json()["due_window_minutes"]["value"] == 45
    on_disk = json.loads((data_dir / "schedules_v2.json").read_text())
    assert sid in on_disk


def test_a_failed_write_answers_500_with_a_sentence(client, data_dir, monkeypatch):
    def refuse(*_a, **_k):
        raise OSError(errno.EROFS, os.strerror(errno.EROFS))

    monkeypatch.setattr(schedule_runner.os, "replace", refuse)
    resp = client.post("/api/v2/schedules", json=body())
    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert "schedules_v2.json could not be saved" in detail and detail.endswith(".")
    assert not (data_dir / "schedules_v2.json").exists()
    assert list(data_dir.glob(".schedules_v2.json.*")) == []  # no temp file left behind


def test_an_unreadable_file_is_an_error_not_an_empty_list(client, data_dir):
    (data_dir / "schedules_v2.json").write_text("{broken")
    resp = client.get("/api/v2/schedules")
    assert resp.status_code == 500
    assert "not valid JSON" in resp.json()["detail"]
    assert client.post("/api/v2/schedules", json=body()).status_code == 500
    assert (data_dir / "schedules_v2.json").read_text() == "{broken"  # never overwritten
