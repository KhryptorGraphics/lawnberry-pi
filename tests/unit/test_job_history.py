"""Job history: the recorder against a fake mission service, and the history routes."""

import asyncio
import errno
import json
import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.api.routers import history as history_router
from backend.src.models.mission import MissionReason, MissionStatus
from backend.src.scheduler import history_recorder, schedule_runner
from backend.src.scheduler.history_recorder import (
    HISTORY_MAX,
    VANISHED_DETAIL,
    HistoryRecorder,
    load_history,
)

T0 = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    return tmp_path


class FakeMissions:
    """Just the public attributes HistoryRecorder reads from MissionService."""

    def __init__(self):
        self.missions = {}
        self.mission_statuses = {}
        self.driving = None
        self.nav_service = SimpleNamespace(
            navigation_state=SimpleNamespace(current_waypoint_index=0)
        )

    def driver(self):
        return self.driving

    def add(self, mission_id, waypoints=5, status="running", name="autonomous-mow"):
        self.missions[mission_id] = SimpleNamespace(name=name, waypoints=[object()] * waypoints)
        self.mission_statuses[mission_id] = MissionStatus(
            mission_id=mission_id, status=status, current_waypoint_index=0
        )
        return self.mission_statuses[mission_id]


@pytest.fixture
def fake():
    return FakeMissions()


@pytest.fixture
def recorder(fake):
    return HistoryRecorder(service_getter=lambda: fake)


def at(seconds):
    return T0 + timedelta(seconds=seconds)


def test_completed_run_joined_to_its_planning_job(fake, recorder, data_dir):
    job = {"id": "job-1", "name": "Back lawn", "zones": ["back", "side"], "mission_id": "m1"}
    (data_dir / "planning_jobs_v2.json").write_text(json.dumps({"job-1": job}))
    status = fake.add("m1")
    assert recorder.poll(at(0)) == []
    status.current_waypoint_index = 2
    assert recorder.poll(at(2)) == []
    status.status, status.completion_percentage = "completed", 100
    [record] = recorder.poll(at(64))
    assert record["mission_id"] == "m1" and record["mission_name"] == "autonomous-mow"
    assert (record["planning_job_id"], record["planning_job_name"]) == ("job-1", "Back lawn")
    assert record["zones"] == ["back", "side"]
    assert (record["pattern"], record["pattern_note"]) == (None, "not recorded")
    assert record["started_at_utc"] == at(0).isoformat()
    assert record["ended_at_utc"] == at(64).isoformat()
    assert record["duration_s"] == 64.0
    assert (record["outcome"], record["reason"], record["reason_detail"]) == (
        "completed",
        None,
        None,
    )
    assert (record["waypoints_total"], record["waypoints_reached"]) == (5, 5)
    assert record["completion_percentage"] == 100.0
    assert (record["distance_m"], record["distance_note"]) == (None, "not reported by navigation")
    assert load_history() == [record]


def test_aborted_run(fake, recorder):
    status = fake.add("m1")
    recorder.poll(at(0))
    status.current_waypoint_index = 3
    recorder.poll(at(2))
    status.status, status.reason_detail = "aborted", "Aborted by the operator."
    [record] = recorder.poll(at(4))
    assert (record["outcome"], record["reason"], record["reason_detail"]) == (
        "aborted",
        None,
        "Aborted by the operator.",
    )
    assert (record["waypoints_reached"], record["completion_percentage"]) == (3, 60.0)
    assert (record["planning_job_id"], record["zones"]) == (None, None)


def test_failed_run_keeps_its_reason(fake, recorder):
    status = fake.add("m1")
    recorder.poll(at(0))
    status.status = "failed"
    status.failure_reason = MissionReason.ENGINE_NOT_RUNNING
    status.reason_detail = "The engine stalled."
    [record] = recorder.poll(at(2))
    assert (record["outcome"], record["reason"], record["reason_detail"]) == (
        "failed",
        "engine_not_running",
        "The engine stalled.",
    )


def test_a_mission_that_vanishes_while_active_is_unknown(fake, recorder):
    fake.add("m1")
    recorder.poll(at(0))
    del fake.mission_statuses["m1"], fake.missions["m1"]
    [record] = recorder.poll(at(2))
    assert (record["outcome"], record["reason"], record["reason_detail"]) == (
        "unknown",
        None,
        VANISHED_DETAIL,
    )


def test_paused_then_resumed_is_one_run(fake, recorder):
    status = fake.add("m1")
    recorder.poll(at(0))
    status.status, status.pause_reason = "paused", MissionReason.OPERATOR
    status.current_waypoint_index = 1
    assert recorder.poll(at(2)) == []
    status.status, status.pause_reason, status.reason_detail = "running", None, None
    assert recorder.poll(at(4)) == []
    status.status = "completed"
    assert len(recorder.poll(at(6))) == 1
    assert recorder.poll(at(8)) == []  # never recorded twice
    assert len(load_history()) == 1
    assert load_history()[0]["started_at_utc"] == at(0).isoformat()


def test_a_mission_never_seen_active_is_not_recorded(fake, recorder):
    fake.add("m1", status="completed")
    fake.add("m2", status="idle")
    assert recorder.poll(at(0)) == []
    assert load_history() == []


def test_waypoints_reached_follows_the_live_index_while_driving(fake, recorder):
    fake.add("m1", waypoints=10)
    fake.driving = "m1"
    fake.nav_service.navigation_state.current_waypoint_index = 7
    recorder.poll(at(0))
    fake.driving = None
    fake.mission_statuses["m1"].status = "aborted"
    [record] = recorder.poll(at(2))
    assert record["waypoints_reached"] == 7


def test_no_mission_service_yet_records_nothing(data_dir):
    recorder = HistoryRecorder(service_getter=lambda: None)
    assert recorder.poll(at(0)) == []
    assert not (data_dir / "job_history_v2.json").exists()


def test_history_is_bounded(fake, recorder, monkeypatch):
    monkeypatch.setattr(history_recorder, "HISTORY_MAX", 3)
    for n in range(5):
        status = fake.add(f"m{n}")
        recorder.poll(at(n * 10))
        status.status = "completed"
        recorder.poll(at(n * 10 + 5))
    assert [r["mission_id"] for r in load_history()] == ["m2", "m3", "m4"]
    assert HISTORY_MAX == 500


def test_a_failed_write_keeps_the_record_for_the_next_poll(fake, recorder, monkeypatch):
    status = fake.add("m1")
    recorder.poll(at(0))
    status.status = "completed"
    real = os.replace

    def refuse(*_a, **_k):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(schedule_runner.os, "replace", refuse)
    assert len(recorder.poll(at(2))) == 1
    assert load_history() == []
    monkeypatch.setattr(schedule_runner.os, "replace", real)
    assert recorder.poll(at(4)) == []
    assert [r["mission_id"] for r in load_history()] == ["m1"]


async def test_recorder_task_starts_and_stops(fake):
    recorder = HistoryRecorder(interval_s=0.01, service_getter=lambda: fake)
    fake.add("m1")
    await recorder.start()
    assert recorder.running
    await asyncio.sleep(0.05)
    await recorder.stop()
    assert not recorder.running
    assert "m1" in recorder._active


# ------------------------------------------------------------------ routes


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(history_router.router, prefix="/api/v2")
    return TestClient(app)


@pytest.fixture
def seeded(data_dir):
    outcomes = ["completed", "aborted", "failed", "completed", "unknown"] * 5  # 25, oldest first
    records = [{"id": f"r{n}", "mission_id": f"m{n}", "outcome": o} for n, o in enumerate(outcomes)]
    (data_dir / "job_history_v2.json").write_text(json.dumps(records))
    return records


def test_history_pages_newest_first(client, seeded):
    first = client.get("/api/v2/history/jobs").json()
    assert first["total"] == 25 and (first["limit"], first["offset"]) == (20, 0)
    assert [r["id"] for r in first["items"]][:3] == ["r24", "r23", "r22"]
    assert len(first["items"]) == 20
    assert first["recorder"] == {"running": False, "method": "polling", "interval_s": 2.0}
    rest = client.get("/api/v2/history/jobs?limit=20&offset=20").json()
    assert [r["id"] for r in rest["items"]] == ["r4", "r3", "r2", "r1", "r0"]
    beyond = client.get("/api/v2/history/jobs?offset=99").json()
    assert (beyond["items"], beyond["total"]) == ([], 25)


def test_history_filters_by_outcome(client, seeded):
    failed = client.get("/api/v2/history/jobs?outcome=failed&limit=2").json()
    assert failed["total"] == 5
    assert [r["id"] for r in failed["items"]] == ["r22", "r17"]


@pytest.mark.parametrize(
    ("query", "field"),
    [
        ("limit=0", "limit"),
        ("limit=101", "limit"),
        ("limit=ten", "limit"),
        ("offset=-1", "offset"),
        ("outcome=exploded", "outcome"),
    ],
)
def test_history_query_is_validated(client, seeded, query, field):
    resp = client.get(f"/api/v2/history/jobs?{query}")
    assert resp.status_code == 422
    assert resp.json()["errors"][0]["field"] == field
    assert resp.json()["detail"].endswith(".")


def test_history_record_by_id(client, seeded):
    assert client.get("/api/v2/history/jobs/r3").json()["mission_id"] == "m3"
    assert client.get("/api/v2/history/jobs/nope").status_code == 404


def test_history_survives_a_new_recorder_and_app(fake, recorder, client):
    status = fake.add("m1")
    recorder.poll(at(0))
    status.status = "completed"
    recorder.poll(at(2))
    HistoryRecorder(service_getter=lambda: fake).poll(at(4))  # a new process sees nothing new
    items = client.get("/api/v2/history/jobs").json()["items"]
    assert [r["mission_id"] for r in items] == ["m1"]


def test_an_unreadable_history_file_answers_500(client, data_dir):
    (data_dir / "job_history_v2.json").write_text("[oops")
    resp = client.get("/api/v2/history/jobs")
    assert resp.status_code == 500 and "not valid JSON" in resp.json()["detail"]
