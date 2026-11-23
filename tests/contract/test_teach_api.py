"""Contract tests for the teach-and-repeat routes (/api/v2/teach/...), through the app.

Positions are fed with ``TeachService.ingest`` (there is no route for that: the
service reads the GPS itself). SIM only; nothing here is a real drive.
"""

from __future__ import annotations

import inspect
import itertools
import json
import os
from unittest.mock import MagicMock

import httpx
import pytest

from backend.src.main import app
from backend.src.models.teach import PositionSample
from backend.src.services import teach_service as teach_module
from backend.src.services.teach_geometry import LocalFrame
from backend.src.services.teach_service import TeachService

FRAME = LocalFrame(52.0, 5.0)
T = "/api/v2/teach"
CLOCK = itertools.count(1_800_000_000, 30)  # one fix every 30 s: no jump looks like a spike
STATUS_KEYS = {
    "state", "recording_id", "kind", "name", "started_at", "updated_at", "points",
    "float_points", "distance_m", "skipped_close", "rejected", "last_rejection", "fix",
    "warning", "settings", "resumed_after_restart", "simulated", "track_from", "track",
}  # fmt: skip
REVIEW_KEYS = {
    "recording_id", "kind", "simplify_tolerance_m", "raw_points", "outliers_removed", "points",
    "float_points", "geometry", "closing_gap_m", "closing_segment", "area_m2", "perimeter_m",
    "length_m", "problems", "can_save",
}  # fmt: skip
ROW_KEYS = {
    "id", "kind", "name", "state", "points", "float_points", "distance_m", "started_at",
    "stopped_at", "saved",
}  # fmt: skip


def fix(x: float, y: float, **over) -> PositionSample:
    lat, lon = FRAME.to_latlon(x, y)
    fields = {"lat": lat, "lon": lon, "rtk_status": "RTK_FIXED", "accuracy_m": 0.02,
              "fix_state": "fresh", "age_s": 0.1, "t": next(CLOCK)}  # fmt: skip
    return PositionSample(**{**fields, **over})


def rect(w, h, x0=0.0, y0=0.0):
    return [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]


def lap(w, h, x0=0.0, y0=0.0):
    """A rectangle driven almost all the way round: it ends 1 m short of where it started."""
    return [*rect(w, h, x0, y0), (x0, y0 + 1.0)]


@pytest.fixture
def svc(tmp_path, monkeypatch) -> TeachService:
    """A fresh teach service and an empty data directory behind the app's routes."""
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    service = TeachService(data_dir=tmp_path / "teach")
    monkeypatch.setattr(teach_module, "_instance", service)
    return service


@pytest.fixture
async def client(svc):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http
    await svc.shutdown()


async def record(client, svc, kind, points, name="taught", **start) -> str:
    """Start, drive the points, stop; returns the recording id."""
    response = await client.post(f"{T}/start", json={"kind": kind, "name": name, **start})
    assert response.status_code == 200, response.text
    for x, y in points:
        assert await svc.ingest(fix(x, y)) == "stored"
    response = await client.post(f"{T}/stop")
    assert response.status_code == 200, response.text
    return response.json()["recording_id"]


async def save(client, rid, **body):
    return await client.post(f"{T}/recordings/{rid}/save", json={"simplify_tolerance_m": 0, **body})


async def teach_boundary(client, svc, w=20, h=10) -> str:
    rid = await record(client, svc, "boundary", lap(w, h), name="lawn")
    response = await save(client, rid)
    assert response.status_code == 200, response.text
    return response.json()["saved"]["id"]


# --- status, start and the transitions ----------------------------------------------


async def test_status_when_idle(client):
    response = await client.get(f"{T}/status")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == STATUS_KEYS
    assert body["state"] == "idle" and body["recording_id"] is None and body["kind"] is None
    assert body["points"] == 0 and body["track"] == [] and body["track_from"] == 0
    assert body["rejected"] == {
        "total": 0,
        "reasons": {"no_position": 0, "stale": 0, "no_fix": 0, "rtk_float": 0, "accuracy": 0,
                    "accuracy_unknown": 0},
    }  # fmt: skip
    assert set(body["fix"]) == {
        "rtk_status", "fix_state", "accuracy_m", "age_s", "stale", "quality", "detail"
    }  # fmt: skip
    assert body["fix"]["quality"] == "none" and body["fix"]["accuracy_m"] is None
    assert body["settings"] == {"allow_float": False, "min_spacing_m": 0.25,
                                "max_accuracy_m": 0.05, "float_max_accuracy_m": 0.2}  # fmt: skip
    assert body["simulated"] is True and body["resumed_after_restart"] is False


async def test_start_returns_the_status_and_a_second_start_is_409(client):
    response = await client.post(
        f"{T}/start",
        json={"kind": "exclusion", "name": "  pond ", "allow_float": True, "min_spacing_m": 0.5,
              "max_accuracy_m": 0.1},
    )  # fmt: skip
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == STATUS_KEYS
    assert body["state"] == "recording" and body["kind"] == "exclusion" and body["name"] == "pond"
    assert body["recording_id"] and body["started_at"] and body["updated_at"]
    assert body["settings"] == {"allow_float": True, "min_spacing_m": 0.5,
                                "max_accuracy_m": 0.1, "float_max_accuracy_m": 0.2}  # fmt: skip
    again = await client.post(f"{T}/start", json={"kind": "path", "name": "p"})
    assert again.status_code == 409 and isinstance(again.json()["detail"], str)
    assert "pond" in again.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"kind": "boundary"},
        {"kind": "fence", "name": "x"},
        {"kind": "boundary", "name": ""},
        {"kind": "boundary", "name": "   "},
        {"kind": "boundary", "name": "x" * 81},
        {"kind": "boundary", "name": "x", "min_spacing_m": 0.04},
        {"kind": "boundary", "name": "x", "min_spacing_m": 5.1},
        {"kind": "boundary", "name": "x", "max_accuracy_m": 0.009},
        {"kind": "boundary", "name": "x", "max_accuracy_m": 1.1},
        {"kind": "boundary", "name": "x", "allow_float": "maybe"},
    ],
)
async def test_start_with_bad_input_is_422(client, body):
    response = await client.post(f"{T}/start", json=body)
    assert response.status_code == 422, response.text
    assert (await client.get(f"{T}/status")).json()["state"] == "idle"


async def test_start_accepts_the_limits_of_each_range(client):
    for body in (
        {"kind": "path", "name": "x" * 80, "min_spacing_m": 0.05, "max_accuracy_m": 0.01},
        {"kind": "path", "name": "y", "min_spacing_m": 5, "max_accuracy_m": 1},
    ):
        assert (await client.post(f"{T}/start", json=body)).status_code == 200
        assert (await client.post(f"{T}/discard")).status_code == 200


async def test_pause_resume_stop_discard_and_their_409s(client, svc):
    for action in ("pause", "resume", "stop", "discard"):
        response = await client.post(f"{T}/{action}")
        assert response.status_code == 409, action
        assert response.json()["detail"] == f"Cannot {action}: there is no recording."

    await client.post(f"{T}/start", json={"kind": "path", "name": "p"})
    await svc.ingest(fix(0, 0))
    assert (await client.post(f"{T}/resume")).status_code == 409
    paused = await client.post(f"{T}/pause")
    assert paused.status_code == 200 and paused.json()["state"] == "paused"
    assert set(paused.json()) == STATUS_KEYS
    again = await client.post(f"{T}/pause")
    assert again.status_code == 409
    assert again.json()["detail"] == "Cannot pause: the recording is paused."
    assert await svc.ingest(fix(5, 0)) == "not_recording"
    resumed = await client.post(f"{T}/resume")
    assert resumed.status_code == 200 and resumed.json()["state"] == "recording"
    await svc.ingest(fix(1, 0))
    stopped = await client.post(f"{T}/stop")
    assert stopped.status_code == 200 and stopped.json()["state"] == "stopped"
    assert stopped.json()["points"] == 2
    for action in ("pause", "resume", "stop"):
        assert (await client.post(f"{T}/{action}")).status_code == 409
    # Stopped and not yet saved: a new recording is still refused.
    assert (await client.post(f"{T}/start", json={"kind": "path", "name": "q"})).status_code == 409
    discarded = await client.post(f"{T}/discard")
    assert discarded.status_code == 200 and discarded.json()["state"] == "idle"
    assert (await client.get(f"{T}/recordings")).json() == {"recordings": []}


async def test_status_reports_counters_rejections_and_the_track_since(client, svc):
    await client.post(f"{T}/start", json={"kind": "path", "name": "p", "allow_float": True})
    for x in range(4):
        await svc.ingest(fix(x, 0))
    await svc.ingest(fix(3.1, 0))
    await svc.ingest(fix(4, 0, rtk_status="RTK_FLOAT", accuracy_m=0.1))
    await svc.ingest(fix(9, 0, rtk_status="DGPS"))
    await svc.ingest(None)
    body = (await client.get(f"{T}/status", params={"since": 3})).json()
    assert body["points"] == 5 and body["float_points"] == 1 and body["skipped_close"] == 1
    assert body["distance_m"] == pytest.approx(4.0, abs=0.01)
    assert body["rejected"]["total"] == 2
    assert body["rejected"]["reasons"]["no_fix"] == 1
    assert body["rejected"]["reasons"]["no_position"] == 1
    assert set(body["last_rejection"]) == {"reason", "detail", "at"}
    assert body["last_rejection"]["reason"] == "no_position"
    assert body["track_from"] == 3 and len(body["track"]) == 2
    lat, lon, flag = body["track"][1]
    assert (lat, lon) == pytest.approx(FRAME.to_latlon(4, 0)) and flag == "float"
    assert body["track"][0][2] == "fixed"
    assert body["fix"]["quality"] == "none" and "not being recorded" in body["warning"]
    assert (await client.get(f"{T}/status", params={"since": -1})).status_code == 422
    assert (await client.get(f"{T}/status", params={"since": "x"})).status_code == 422


# --- recordings ---------------------------------------------------------------------


async def test_recordings_list_detail_and_404(client, svc):
    rid = await record(client, svc, "boundary", rect(10, 5), name="lawn")
    listing = (await client.get(f"{T}/recordings")).json()
    assert set(listing) == {"recordings"} and len(listing["recordings"]) == 1
    row = listing["recordings"][0]
    assert set(row) == ROW_KEYS
    assert row["id"] == rid and row["state"] == "stopped" and row["saved"] is None
    assert row["kind"] == "boundary" and row["name"] == "lawn" and row["points"] == 4
    assert row["distance_m"] == pytest.approx(25.0, abs=0.01) and row["stopped_at"]
    detail = (await client.get(f"{T}/recordings/{rid}")).json()
    assert set(detail) == ROW_KEYS | {"track"} and len(detail["track"]) == 4
    assert detail["track"][0][2] == "fixed"
    for method, path in (
        ("GET", f"{T}/recordings/nope"),
        ("DELETE", f"{T}/recordings/nope"),
        ("POST", f"{T}/recordings/nope/review"),
        ("POST", f"{T}/recordings/nope/save"),
    ):
        response = await client.request(method, path, json={} if method == "POST" else None)
        assert response.status_code == 404, path
        assert response.json()["detail"] == "Recording not found"


async def test_delete(client, svc):
    started = (await client.post(f"{T}/start", json={"kind": "path", "name": "p"})).json()
    rid = started["recording_id"]
    refused = await client.delete(f"{T}/recordings/{rid}")
    assert refused.status_code == 409 and "discard" in refused.json()["detail"]
    await client.post(f"{T}/pause")
    assert (await client.delete(f"{T}/recordings/{rid}")).status_code == 409
    await client.post(f"{T}/stop")
    deleted = await client.delete(f"{T}/recordings/{rid}")
    assert deleted.status_code == 200 and deleted.json() == {"deleted": rid}
    assert (await client.get(f"{T}/recordings/{rid}")).status_code == 404
    assert (await client.get(f"{T}/status")).json()["state"] == "idle"


# --- review -------------------------------------------------------------------------


async def test_review_of_a_boundary(client, svc):
    dense = [(i * 0.5, 0.0) for i in range(21)] + [(10, 5), (0, 5)]
    rid = await record(client, svc, "boundary", dense)
    response = await client.post(f"{T}/recordings/{rid}/review", json={})
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == REVIEW_KEYS
    assert body["recording_id"] == rid and body["kind"] == "boundary"
    assert body["simplify_tolerance_m"] == 0.10 and body["raw_points"] == 23
    assert body["points"] == 4 and body["outliers_removed"] == 0 and body["float_points"] == 0
    assert len(body["geometry"]) == 4 and body["geometry"][0] != body["geometry"][-1]
    assert body["closing_gap_m"] == pytest.approx(5.0, abs=0.01)
    assert body["closing_segment"] == [body["geometry"][-1], body["geometry"][0]]
    assert body["area_m2"] == pytest.approx(50.0, abs=0.05)
    assert body["perimeter_m"] == pytest.approx(30.0, abs=0.05) and body["length_m"] is None
    assert body["problems"] == [] and body["can_save"] is True
    raw = (await client.post(f"{T}/recordings/{rid}/review",
                             json={"simplify_tolerance_m": 0, "close": True})).json()  # fmt: skip
    assert raw["points"] == 23
    # A review changes nothing.
    assert (await client.get(f"{T}/recordings/{rid}")).json()["state"] == "stopped"
    for bad in ({"simplify_tolerance_m": -0.1}, {"simplify_tolerance_m": 2.1}, {"close": "x"}):
        assert (await client.post(f"{T}/recordings/{rid}/review", json=bad)).status_code == 422


async def test_review_while_recording_is_a_preview(client, svc):
    started = (await client.post(f"{T}/start", json={"kind": "boundary", "name": "b"})).json()
    for x, y in rect(10, 5):
        await svc.ingest(fix(x, y))
    rid = started["recording_id"]
    body = (await client.post(f"{T}/recordings/{rid}/review", json={})).json()
    assert [p["code"] for p in body["problems"]] == ["still_recording"]
    assert body["can_save"] is False and body["area_m2"] == pytest.approx(50.0, abs=0.05)
    assert set(body["problems"][0]) == {"code", "message", "where", "blocking"}
    refused = await save(client, rid)
    assert refused.status_code == 409 and "Stop it first" in refused.json()["detail"]
    await client.post(f"{T}/pause")
    assert (await save(client, rid)).status_code == 409


async def test_review_problems_carry_code_message_where_and_blocking(client, svc):
    rid = await record(client, svc, "boundary", [(0, 0), (4, 4), (4, 0), (0, 4)])
    body = (await client.post(f"{T}/recordings/{rid}/review",
                              json={"simplify_tolerance_m": 0})).json()  # fmt: skip
    crossing = next(p for p in body["problems"] if p["code"] == "self_intersection")
    assert crossing["blocking"] is True and crossing["message"]
    assert FRAME.to_xy(*crossing["where"]) == pytest.approx((2, 2), abs=0.01)
    assert body["can_save"] is False


# --- save: boundary and exclusion into the map --------------------------------------


async def test_save_boundary_round_trips_through_the_maps_api(client, svc):
    rid = await record(client, svc, "boundary", lap(20, 10), name="recorded name")
    response = await save(client, rid, name="Front lawn")
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"saved", "review"} and set(body["review"]) == REVIEW_KEYS
    assert body["saved"] == {"type": "zone", "id": f"teach-{rid}", "name": "Front lawn"}
    assert body["review"]["can_save"] is True

    config = (await client.get("/api/v2/map/configuration")).json()
    (zone,) = [z for z in config["zones"] if z["zone_id"] == f"teach-{rid}"]
    assert zone["zone_type"] == "boundary" and zone["name"] == "Front lawn"
    assert zone["geometry"]["type"] == "Polygon" and zone["last_modified"]
    ring = zone["geometry"]["coordinates"][0]
    assert len(ring) == 6 and ring[0] == ring[-1], "GeoJSON ring, closed"
    lat, lon = FRAME.to_latlon(20, 0)
    assert ring[1] == pytest.approx([lon, lat]), "[lng, lat] order"
    assert config["updated_by"] == "teach"

    # The mission gate and the coverage planner read it as the boundary.
    from backend.src.nav.zone_coverage import load_zone_rings, waypoints_from_map_config

    boundaries, exclusions = load_zone_rings()
    assert len(boundaries) == 1 and exclusions == []
    assert boundaries[0][2] == pytest.approx(FRAME.to_latlon(20, 10))
    assert len(waypoints_from_map_config([f"teach-{rid}"])) > 10

    status = (await client.get(f"{T}/status")).json()
    assert status["state"] == "idle" and status["recording_id"] is None
    (row,) = (await client.get(f"{T}/recordings")).json()["recordings"]
    assert row["state"] == "saved" and row["saved"] == body["saved"]
    again = await save(client, rid)
    assert again.status_code == 409 and again.json()["detail"] == "This recording is already saved."
    # A saved recording no longer blocks a new one, and deleting it keeps the zone.
    assert (await client.delete(f"{T}/recordings/{rid}")).status_code == 200
    config = (await client.get("/api/v2/map/configuration")).json()
    assert [z["zone_id"] for z in config["zones"]] == [f"teach-{rid}"]


async def test_save_keeps_what_is_already_in_the_map(client, svc, tmp_path):
    existing = {
        "zones": [{"zone_id": "home", "zone_type": "home",
                   "geometry": {"type": "Point", "coordinates": [5.0, 52.0]}}],
        "provider": "osm",
        "markers": [{"marker_id": "m1"}],
    }  # fmt: skip
    (tmp_path / "map_configuration_v2.json").write_text(json.dumps(existing))
    zone_id = await teach_boundary(client, svc)
    config = (await client.get("/api/v2/map/configuration")).json()
    assert [z["zone_id"] for z in config["zones"]] == ["home", zone_id]
    assert config["provider"] == "osm" and config["markers"] == [{"marker_id": "m1"}]


async def test_save_exclusion_is_added_inside_the_boundary(client, svc):
    boundary_id = await teach_boundary(client, svc)
    rid = await record(client, svc, "exclusion", rect(3, 3, 5, 4), name="pond")
    response = await save(client, rid)
    assert response.status_code == 200, response.text
    assert response.json()["saved"] == {"type": "zone", "id": f"teach-{rid}", "name": "pond"}
    zones = (await client.get("/api/v2/map/configuration")).json()["zones"]
    assert [(z["zone_id"], z["zone_type"]) for z in zones] == [
        (boundary_id, "boundary"),
        (f"teach-{rid}", "exclusion"),
    ]
    from backend.src.nav.zone_coverage import load_zone_rings

    boundaries, exclusions = load_zone_rings()
    assert len(boundaries) == 1 and len(exclusions) == 1
    assert exclusions[0][0] == pytest.approx(FRAME.to_latlon(5, 4))


async def test_save_with_a_blocking_problem_is_422_and_writes_nothing(client, svc, tmp_path):
    await teach_boundary(client, svc)
    before = (tmp_path / "map_configuration_v2.json").read_text()
    rid = await record(client, svc, "exclusion", rect(3, 3, 19, 4), name="outside")
    response = await save(client, rid)
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert set(detail) == {"message", "problems"} and isinstance(detail["message"], str)
    assert [p["code"] for p in detail["problems"]] == ["outside_boundary"]
    assert all(p["blocking"] for p in detail["problems"])
    assert (tmp_path / "map_configuration_v2.json").read_text() == before
    # Still stopped: the operator can discard it, or delete it.
    assert (await client.get(f"{T}/status")).json()["state"] == "stopped"
    assert (await client.post(f"{T}/discard")).status_code == 200


async def test_exclusion_or_path_without_a_boundary_cannot_be_saved(client, svc):
    for kind, points in (("exclusion", rect(3, 3)), ("path", [(0, 0), (5, 0)])):
        rid = await record(client, svc, kind, points)
        response = await save(client, rid)
        assert response.status_code == 422, kind
        assert [p["code"] for p in response.json()["detail"]["problems"]] == ["no_boundary"]
        await client.post(f"{T}/discard")


async def test_a_second_boundary_over_the_first_is_refused(client, svc):
    await teach_boundary(client, svc)
    rid = await record(client, svc, "boundary", lap(20, 10, 1, 1), name="again")
    response = await save(client, rid)
    assert response.status_code == 422
    assert [p["code"] for p in response.json()["detail"]["problems"]] == ["overlaps_zone"]


async def test_save_validates_its_body(client, svc):
    rid = await record(client, svc, "boundary", lap(20, 10))
    for bad in ({"simplify_tolerance_m": 3}, {"name": "x" * 81}, {"name": "  "}, {"close": 5}):
        response = await client.post(f"{T}/recordings/{rid}/save", json=bad)
        assert response.status_code == 422, bad
    assert (await client.post(f"{T}/recordings/{rid}/save", json={"name": None})).status_code == 200


# --- save: a path as a planning job -------------------------------------------------


async def test_save_path_round_trips_through_the_planning_api(client, svc):
    await teach_boundary(client, svc)
    rid = await record(client, svc, "path", [(2, 2), (10, 2), (10, 8)], name="to the shed")
    response = await save(client, rid)
    assert response.status_code == 200, response.text
    saved = response.json()["saved"]
    assert saved["type"] == "job" and saved["name"] == "to the shed"
    assert response.json()["review"]["length_m"] == pytest.approx(14.0, abs=0.01)

    jobs = (await client.get("/api/v2/planning/jobs")).json()
    (job,) = [j for j in jobs if j["id"] == saved["id"]]
    assert job["name"] == "to the shed" and job["kind"] == "taught_path"
    assert job["teach_recording_id"] == rid and job["length_m"] == pytest.approx(14.0, abs=0.01)
    assert job["zones"] == [f"teach-path:{rid}"] and job["schedule"] is None
    assert [set(w) for w in job["waypoints"]] == [{"lat", "lon", "blade_on", "speed"}] * 3
    assert all(w["blade_on"] is False and w["speed"] == 50 for w in job["waypoints"])
    last = job["waypoints"][-1]
    assert (last["lat"], last["lon"]) == pytest.approx(FRAME.to_latlon(10, 8))
    # The waypoints are exactly what the existing mission-create route accepts.
    from backend.src.models.mission import MissionCreationRequest

    assert len(MissionCreationRequest(name=job["name"], waypoints=job["waypoints"]).waypoints) == 3
    (row,) = [r for r in (await client.get(f"{T}/recordings")).json()["recordings"]
              if r["id"] == rid]  # fmt: skip
    assert row["state"] == "saved" and row["saved"] == saved


async def test_the_existing_job_start_refuses_a_taught_path(client, svc):
    """What the planning start does with a taught path today: nothing. It does not mow."""
    from backend.src.services.mission_service import get_mission_service
    from backend.src.services.navigation_service import NavigationService

    await teach_boundary(client, svc)
    rid = await record(client, svc, "path", [(2, 2), (10, 2)])
    job_id = (await save(client, rid)).json()["saved"]["id"]
    missions = get_mission_service(NavigationService.get_instance())
    before = (dict(missions.missions), dict(missions.mission_tasks))

    response = await client.post(f"/api/v2/planning/jobs/{job_id}/start")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["autonomy"]["status"] == "rejected" and body["autonomy"]["mission_id"] is None
    assert body["job"]["last_action"]["accepted"] is False
    assert body["job"].get("status", "idle") == "idle"
    assert (dict(missions.missions), dict(missions.mission_tasks)) == before


# --- nothing is commanded -----------------------------------------------------------


@pytest.fixture
def spies(monkeypatch):
    """Every method of the services that can move the mower, replaced by a recording mock."""
    from backend.src.services.autonomy_service import AutonomyService
    from backend.src.services.mission_service import MissionService
    from backend.src.services.navigation_service import NavigationService
    from backend.src.services.tractor_service import TractorControlService

    calls: list[str] = []
    for cls in (TractorControlService, MissionService, NavigationService, AutonomyService):
        for name, _ in inspect.getmembers(cls, callable):
            if name.startswith("__"):
                continue

            def note(*_args, _label=f"{cls.__name__}.{name}", **_kwargs):
                calls.append(_label)
                raise AssertionError(f"teach called {_label}")

            monkeypatch.setattr(cls, name, MagicMock(side_effect=note))
    return calls


async def test_a_whole_recording_session_never_calls_a_command_path(client, svc, spies):
    """Recording, pausing, reviewing and discarding with tractor/mission services mocked."""
    started = (await client.post(f"{T}/start", json={"kind": "boundary", "name": "b",
                                                     "allow_float": True})).json()  # fmt: skip
    rid = started["recording_id"]
    float_fix = fix(20, 5, rtk_status="RTK_FLOAT", accuracy_m=0.1)
    for sample in (fix(0, 0), fix(20, 0), None, float_fix, fix(20, 10, stale=True)):
        await svc.ingest(sample)
    await client.get(f"{T}/status")
    await client.post(f"{T}/pause")
    await client.post(f"{T}/resume")
    await svc.ingest(fix(20, 10))
    await svc.ingest(fix(0, 10))
    await client.post(f"{T}/recordings/{rid}/review", json={})
    await client.post(f"{T}/stop")
    await client.get(f"{T}/recordings")
    await client.get(f"{T}/recordings/{rid}")
    await client.post(f"{T}/recordings/{rid}/review", json={})
    assert (await client.post(f"{T}/discard")).status_code == 200
    assert spies == []


async def test_the_sampling_task_never_calls_a_command_path(svc, spies):
    """The same with the background task reading a provider, as it runs in production."""
    import asyncio

    n = 0

    async def provider():
        nonlocal n
        n += 1
        return fix(n * 1.0, 0)

    svc.set_provider(provider)
    svc.sample_period_s = 0.001
    await svc.start_recording("path", "p")
    for _ in range(2000):
        if svc._rec["points"] >= 5:
            break
        await asyncio.sleep(0.001)
    assert (await svc.stop())["points"] >= 5
    assert spies == []


async def test_saving_starts_nothing(client, svc, spies):
    """Saving a boundary, an exclusion and a path: no mission, no job run, no mode change."""
    await teach_boundary(client, svc)
    rid = await record(client, svc, "exclusion", rect(3, 3, 5, 4))
    assert (await save(client, rid)).status_code == 200
    rid = await record(client, svc, "path", [(1, 1), (4, 1)])
    response = await save(client, rid)
    assert response.status_code == 200
    assert spies == [], "saving must not touch tractor, mission, navigation or autonomy"
    (job,) = (await client.get("/api/v2/planning/jobs")).json()
    assert "status" not in job and "mission_id" not in job and "last_action" not in job


async def test_saving_leaves_missions_and_mode_as_they_were(client, svc):
    """The same without mocks: the real services are unchanged by three saves."""
    from backend.src.services.autonomy_service import get_autonomy_service
    from backend.src.services.mission_service import get_mission_service
    from backend.src.services.navigation_service import NavigationService

    nav = NavigationService.get_instance()
    missions = get_mission_service(nav)

    async def snapshot():
        return (
            dict(missions.missions),
            dict(missions.mission_statuses),
            dict(missions.mission_tasks),
            nav.navigation_state.navigation_mode,
            (await get_autonomy_service().status())["mode"],
        )

    before = await snapshot()
    await teach_boundary(client, svc)
    rid = await record(client, svc, "path", [(1, 1), (4, 1)])
    assert (await save(client, rid)).status_code == 200
    assert await snapshot() == before


# --- auth ---------------------------------------------------------------------------


async def test_mutating_routes_need_operator_auth_when_it_is_enforced(client, monkeypatch):
    monkeypatch.setenv("OPERATOR_AUTH_REQUIRED", "1")
    for method, path in (
        ("POST", f"{T}/start"),
        ("POST", f"{T}/pause"),
        ("POST", f"{T}/resume"),
        ("POST", f"{T}/stop"),
        ("POST", f"{T}/discard"),
        ("POST", f"{T}/recordings/x/review"),
        ("POST", f"{T}/recordings/x/save"),
        ("DELETE", f"{T}/recordings/x"),
    ):
        body = {"kind": "path", "name": "p"} if path.endswith("/start") else None
        response = await client.request(method, path, json=body)
        assert response.status_code == 401, (method, path, response.text)
    for path in (f"{T}/status", f"{T}/recordings"):
        assert (await client.get(path)).status_code == 200


# --- examples for the plan document -------------------------------------------------


@pytest.mark.skipif(
    not os.getenv("TEACH_EXAMPLES_OUT"),
    reason="writes the request/response examples of plan/.../08-teach-and-repeat.md; "
    "set TEACH_EXAMPLES_OUT=<file> to run",
)
async def test_write_the_examples_of_the_plan_document(client, svc, tmp_path):
    """Run every route in SIM and write what it really answered (JSON) to a file."""
    out: dict[str, dict] = {}

    async def call(label, method, path, body=None, **params):
        response = await client.request(method, path, json=body, params=params or None)
        out[label] = {
            "request": f"{method} {path}" + ("?" + "&".join(f"{k}={v}" for k, v in params.items())
                                             if params else ""),
            "body": body,
            "http_status": response.status_code,
            "response": response.json(),
        }  # fmt: skip
        return response.json()

    await call("status_idle", "GET", f"{T}/status")
    start = {"kind": "boundary", "name": "Back lawn", "allow_float": False,
             "min_spacing_m": 0.25, "max_accuracy_m": 0.05}  # fmt: skip
    rid = (await call("start", "POST", f"{T}/start", start))["recording_id"]
    await call("start_409", "POST", f"{T}/start", {"kind": "path", "name": "Other"})
    await call("start_422", "POST", f"{T}/start", {"kind": "boundary", "name": "",
                                                    "min_spacing_m": 9})  # fmt: skip
    for x, y in ((0, 0), (0.1, 0), (12, 0), (12, 8)):
        await svc.ingest(fix(x, y))
    await svc.ingest(fix(6, 8, rtk_status="RTK_FLOAT", accuracy_m=0.14))
    await call("status_recording_float", "GET", f"{T}/status", since=2)
    await call("pause", "POST", f"{T}/pause")
    await call("pause_409", "POST", f"{T}/pause")

    restarted = TeachService(data_dir=svc.store.root)  # what a backend restart finds
    out["status_after_restart"] = {
        "request": f"GET {T}/status",
        "body": None,
        "http_status": 200,
        "response": await restarted.status(since=99),
    }

    await call("resume", "POST", f"{T}/resume")
    for x, y in ((0, 8), (0, 1)):
        await svc.ingest(fix(x, y))
    await call("review_still_recording", "POST", f"{T}/recordings/{rid}/review", {})
    await call("stop", "POST", f"{T}/stop")
    await call("recordings", "GET", f"{T}/recordings")
    await call("recording", "GET", f"{T}/recordings/{rid}")
    await call("recording_404", "GET", f"{T}/recordings/nope")
    await call("review_boundary", "POST", f"{T}/recordings/{rid}/review",
               {"simplify_tolerance_m": 0.10, "close": True})  # fmt: skip
    await call("save_boundary", "POST", f"{T}/recordings/{rid}/save",
               {"simplify_tolerance_m": 0.10, "close": True, "name": "Back lawn"})  # fmt: skip
    await call("save_409", "POST", f"{T}/recordings/{rid}/save", {"simplify_tolerance_m": 0.10})
    await call("map_after_boundary", "GET", "/api/v2/map/configuration")

    bad = await record(client, svc, "exclusion", [(10, 2), (14, 2), (14, 5), (10, 5)], "Pond")
    await call("review_exclusion_outside", "POST", f"{T}/recordings/{bad}/review", {})
    await call("save_422", "POST", f"{T}/recordings/{bad}/save", {"simplify_tolerance_m": 0.10})
    await call("delete", "DELETE", f"{T}/recordings/{bad}")

    eight = await record(client, svc, "exclusion", [(2, 2), (6, 6), (6, 2), (2, 6)], "Eight")
    await call("review_figure_eight", "POST", f"{T}/recordings/{eight}/review", {})
    await call("discard", "POST", f"{T}/discard")

    pond = await record(client, svc, "exclusion", [(4, 2), (7, 2), (7, 5), (4, 5)], "Pond")
    await call("save_exclusion", "POST", f"{T}/recordings/{pond}/save",
               {"simplify_tolerance_m": 0.10})  # fmt: skip

    path = await record(client, svc, "path", [(1, 1), (2, 1.02), (3, 1), (3, 6.5), (9, 6.5)],
                        "To the shed")  # fmt: skip
    await call("review_path", "POST", f"{T}/recordings/{path}/review", {})
    job_id = (await call("save_path", "POST", f"{T}/recordings/{path}/save",
                         {"simplify_tolerance_m": 0.10}))["saved"]["id"]  # fmt: skip
    await call("planning_jobs", "GET", "/api/v2/planning/jobs")
    await call("planning_start_refused", "POST", f"/api/v2/planning/jobs/{job_id}/start")
    await call("map_final", "GET", "/api/v2/map/configuration")

    live = (await call("start_live", "POST", f"{T}/start",
                       {"kind": "path", "name": "Live"}))["recording_id"]  # fmt: skip
    await call("delete_409", "DELETE", f"{T}/recordings/{live}")
    await svc.ingest(fix(0, 0, rtk_status="RTK_FLOAT", accuracy_m=0.12))
    await call("status_float_rejected", "GET", f"{T}/status")
    await svc.ingest(fix(0, 0, age_s=4.2))
    await call("status_stale", "GET", f"{T}/status")
    await call("discard_live", "POST", f"{T}/discard")
    layout = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file())
    out["files"] = {"response": layout}
    out["header_file"] = {
        "response": json.loads((svc.store.root / rid / "header.json").read_text())
    }
    out["points_file"] = {
        "response": (svc.store.root / rid / "points.jsonl").read_text().splitlines()[:2]
    }
    with open(os.environ["TEACH_EXAMPLES_OUT"], "w") as handle:
        json.dump(out, handle, indent=2)
