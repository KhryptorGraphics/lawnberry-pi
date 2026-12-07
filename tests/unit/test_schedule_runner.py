"""Due reminders: raise, acknowledge, skip, start-record, expire, miss. Never start anything."""

import ast
import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.api.routers import schedules as schedules_router
from backend.src.models.schedule import DAYS, Schedule
from backend.src.scheduler import schedule_runner
from backend.src.scheduler.schedule_runner import (
    LATE_NOTE,
    MISSED_NOTE,
    STILL_OPEN_NOTE,
    WEATHER_UNKNOWN_NOTE,
    ScheduleRunner,
    load_due,
    load_state,
    save_due,
    save_schedules,
)
from backend.src.services.weather_service import weather_service

ROOT = Path(__file__).resolve().parents[2]
NEW_MODULES = [
    "backend/src/api/routers/schedules.py",
    "backend/src/api/routers/history.py",
    "backend/src/scheduler/schedule_rules.py",
    "backend/src/scheduler/schedule_runner.py",
    "backend/src/scheduler/history_recorder.py",
    "backend/src/models/schedule.py",
]


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(schedules_router.router, prefix="/api/v2")
    return TestClient(app)


def minute(dt: datetime) -> datetime:
    return dt.replace(second=0, microsecond=0)


def put_schedules(*fires: datetime, **over) -> list[str]:
    """One daily-at-that-minute UTC schedule per fire time, edited long before."""
    stored = {}
    for n, fire in enumerate(fires):
        data = {
            "id": f"s{n}",
            "name": f"Schedule {n}",
            "enabled": True,
            "days": [DAYS[fire.weekday()]],
            "time": fire.strftime("%H:%M"),
            "timezone": "UTC",
            "job": {"zones": ["front"]},
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
            **over,
        }
        stored[data["id"]] = Schedule.model_validate(data).model_dump()
    save_schedules(stored)
    return list(stored)


def raise_reminder(fire: datetime, **over) -> tuple[ScheduleRunner, dict]:
    """A runner that has evaluated once before ``fire`` and once just after it."""
    put_schedules(fire, **over)
    runner = ScheduleRunner()
    assert runner.evaluate(fire - timedelta(seconds=30)) == []  # first ever: nothing missed
    changed = runner.evaluate(fire + timedelta(seconds=10))
    assert [i.status for i in changed] == ["due"]
    return runner, changed[0].model_dump()


def near_now() -> datetime:
    """A fire time two minutes ago, so its reminder is open by the routes' real clock."""
    return minute(datetime.now(UTC) - timedelta(minutes=2))


def seed_planning_job(data_dir, accepted=True, action="start", job_id="job-1"):
    job = {
        "id": job_id,
        "name": "Back",
        "zones": ["back"],
        "mission_id": "m-42",
        "last_action": {"action": action, "accepted": accepted, "result": "started"},
    }
    (data_dir / "planning_jobs_v2.json").write_text(json.dumps({job_id: job}))


# ------------------------------------------------------------------ evaluate


def test_first_ever_evaluation_marks_nothing_missed_and_records_the_time():
    fire = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
    put_schedules(fire)
    now = fire + timedelta(days=3)
    assert ScheduleRunner().evaluate(now) == []
    assert load_state()["last_evaluated_utc"] == now.isoformat()
    assert load_due() == []


def test_due_item_shape_and_window():
    fire = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
    _, item = raise_reminder(fire)
    assert item["schedule_id"] == "s0" and item["schedule_name"] == "Schedule 0"
    assert item["job"] == {"planning_job_id": None, "zones": ["front"], "pattern": None}
    assert item["due_at_utc"] == fire.isoformat()
    assert item["due_at_local"] == fire.isoformat()
    assert item["expires_at_utc"] == (fire + timedelta(minutes=60)).isoformat()
    assert item["status"] == "due" and item["note"] is None


def test_missed_while_down_marks_missed_and_raises_no_reminder(client):
    fire = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
    put_schedules(fire, days=list(DAYS))  # daily
    ScheduleRunner().evaluate(fire - timedelta(hours=1))  # last evaluated before the downtime
    restarted = ScheduleRunner()  # a new process
    changed = restarted.evaluate(fire + timedelta(days=2, minutes=1))
    assert [i.status for i in changed] == ["missed", "missed", "missed"]
    assert {i.note for i in changed} == {MISSED_NOTE}
    due = client.get("/api/v2/schedules/due").json()
    assert due["due"] == []
    assert [h["status"] for h in due["history"]] == ["missed"] * 3
    assert due["poll_interval_s"] == 15
    # and the next tick of that process raises reminders normally again
    later = restarted.evaluate(fire + timedelta(days=3, seconds=5))
    assert [i.status for i in later] == ["due"]


def test_an_occurrence_past_its_window_on_a_later_tick_is_missed_not_due():
    fire = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
    put_schedules(fire, days=list(DAYS))
    runner = ScheduleRunner()
    runner.evaluate(fire - timedelta(minutes=1))
    changed = runner.evaluate(fire + timedelta(days=1, minutes=30))  # clock stepped forward
    assert [(i.status, i.note) for i in changed] == [("missed", LATE_NOTE), ("due", None)]


def test_one_open_reminder_per_schedule():
    fire = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
    runner, item = raise_reminder(fire, days=list(DAYS))
    items = load_due()
    items[0]["expires_at_utc"] = (fire + timedelta(days=5)).isoformat()  # still open tomorrow
    save_due(items)
    changed = runner.evaluate(fire + timedelta(days=1, seconds=10))
    assert [(i.status, i.note) for i in changed] == [("skipped", STILL_OPEN_NOTE)]
    assert [i["status"] for i in load_due()] == ["due", "skipped"]


def test_open_reminders_expire_when_the_window_passes():
    fire = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
    runner, item = raise_reminder(fire)
    assert runner.evaluate(fire + timedelta(minutes=59)) == []
    changed = runner.evaluate(fire + timedelta(minutes=60))
    assert [(i.id, i.status) for i in changed] == [(item["id"], "expired")]


def test_an_acknowledged_reminder_expires_too(client):
    fire = near_now()
    runner, item = raise_reminder(fire)
    assert client.post(f"/api/v2/schedules/due/{item['id']}/acknowledge").status_code == 200
    changed = runner.evaluate(fire + timedelta(minutes=61))
    assert [(i.id, i.status, i.note) for i in changed] == [
        (item["id"], "expired", schedule_runner.EXPIRED_NOTE)
    ]


def test_no_reminder_for_an_occurrence_before_the_schedule_was_edited():
    fire = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
    put_schedules(fire, updated_at=(fire + timedelta(seconds=5)).isoformat())
    runner = ScheduleRunner()
    runner.evaluate(fire - timedelta(seconds=30))
    assert runner.evaluate(fire + timedelta(seconds=10)) == []


def test_a_failed_state_write_does_not_duplicate_the_reminder(monkeypatch):
    fire = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
    put_schedules(fire)
    runner = ScheduleRunner()
    runner.evaluate(fire - timedelta(seconds=30))
    real = schedule_runner.save_state

    def fail_once(state):
        monkeypatch.setattr(schedule_runner, "save_state", real)
        raise schedule_runner.StoreError("schedule_state_v2.json could not be saved.")

    monkeypatch.setattr(schedule_runner, "save_state", fail_once)
    with pytest.raises(schedule_runner.StoreError):
        runner.evaluate(fire + timedelta(seconds=10))
    assert runner.evaluate(fire + timedelta(seconds=30)) == []
    assert [i["status"] for i in load_due()] == ["due"]


def test_due_history_is_bounded_and_keeps_open_items():
    fire = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
    _, item = raise_reminder(fire)
    filler = [
        {**item, "id": f"old{n}", "status": "missed", "due_at_utc": f"2026-05-01T00:{n % 60:02d}"}
        for n in range(250)
    ]
    save_due(load_due() + filler)
    items = load_due()
    assert len(items) == 200
    assert item["id"] in {i["id"] for i in items}


# ------------------------------------------------------------------ weather skip rules


async def test_tick_applies_skip_rules_with_the_weather_it_reads(monkeypatch):
    fire = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
    put_schedules(fire, days=list(DAYS), skip_if={"raining": True})
    readings = iter([{}, {"raining": True}, {"source": "fake"}])  # one read per tick

    async def snapshot(*_a, **_k):
        return next(readings)

    monkeypatch.setattr(weather_service, "get_current_async", snapshot)
    published = []

    async def publish(topic, data):
        published.append((topic, data))

    runner = ScheduleRunner(publish=publish)
    await runner.tick(fire - timedelta(seconds=30))
    rained = await runner.tick(fire + timedelta(seconds=10))
    assert [(i.status, i.note) for i in rained] == [("skipped", "Skipped: it was raining.")]
    unknown = await runner.tick(fire + timedelta(days=1, seconds=10))
    assert [(i.status, i.note) for i in unknown] == [("due", WEATHER_UNKNOWN_NOTE)]
    assert [d["event"] for _, d in published] == ["due"]  # skipped is not an event


# ------------------------------------------------------------------ notification


async def test_tick_publishes_due_expired_and_survives_a_failing_hub():
    fire = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
    put_schedules(fire)
    calls = []

    async def broken(topic, data):
        calls.append((topic, data["event"], data["item"]["status"]))
        raise RuntimeError("hub down")

    runner = ScheduleRunner(publish=broken)
    await runner.tick(fire - timedelta(seconds=30))
    changed = await runner.tick(fire + timedelta(seconds=10))
    await runner.tick(fire + timedelta(hours=2))
    assert [i.status for i in changed] == ["due"]
    assert calls == [("schedules.due", "due", "due"), ("schedules.due", "expired", "expired")]
    assert load_state()["last_evaluated_utc"] == (fire + timedelta(hours=2)).isoformat()


async def test_the_websocket_hub_delivers_the_topic_without_a_whitelist():
    from backend.src.services.websocket_hub import websocket_hub

    class FakeSocket:
        def __init__(self):
            self.sent = []

        async def send_text(self, text):
            self.sent.append(json.loads(text))

    sock = FakeSocket()
    websocket_hub.clients["sched-test"] = sock
    websocket_hub.subscriptions.setdefault("schedules.due", set()).add("sched-test")
    try:
        fire = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        put_schedules(fire)
        runner = ScheduleRunner()  # the default publisher: the hub
        await runner.tick(fire - timedelta(seconds=30))
        await runner.tick(fire + timedelta(seconds=10))
    finally:
        websocket_hub.disconnect("sched-test")
        if not websocket_hub.subscriptions.get("schedules.due"):
            websocket_hub.subscriptions.pop("schedules.due", None)  # leave the global hub as found
    assert len(sock.sent) == 1
    message = sock.sent[0]
    assert (message["event"], message["topic"]) == ("telemetry.data", "schedules.due")
    assert message["data"]["event"] == "due"
    assert message["data"]["item"]["schedule_id"] == "s0"


async def test_runner_task_starts_ticks_and_stops(data_dir):
    runner = ScheduleRunner(interval_s=0.01, publish=None)
    await runner.start()
    assert runner.running
    for _ in range(100):
        if (data_dir / "schedule_state_v2.json").exists():
            break
        await asyncio.sleep(0.01)
    await runner.stop()
    assert not runner.running
    assert "last_evaluated_utc" in load_state()


# ------------------------------------------------------------------ routes


def test_acknowledge_then_skip_and_illegal_transitions(client):
    _, item = raise_reminder(near_now())
    url = f"/api/v2/schedules/due/{item['id']}"
    due = client.get("/api/v2/schedules/due").json()
    assert [d["id"] for d in due["due"]] == [item["id"]]

    acked = client.post(f"{url}/acknowledge")
    assert acked.status_code == 200 and acked.json()["status"] == "acknowledged"
    again = client.post(f"{url}/acknowledge")
    assert again.status_code == 409 and again.json()["detail"].endswith(".")
    assert client.get("/api/v2/schedules/due").json()["due"][0]["status"] == "acknowledged"

    skipped = client.post(f"{url}/skip")
    assert skipped.status_code == 200
    assert (skipped.json()["status"], skipped.json()["note"]) == (
        "skipped",
        "Skipped by the operator.",
    )
    assert client.post(f"{url}/skip").status_code == 409
    assert client.post(f"{url}/acknowledge").status_code == 409
    assert client.get("/api/v2/schedules/due").json()["due"] == []
    assert client.post("/api/v2/schedules/due/nope/skip").status_code == 404


def test_started_only_records_an_accepted_start(client, data_dir):
    _, item = raise_reminder(near_now())
    url = f"/api/v2/schedules/due/{item['id']}/started"
    body = {"planning_job_id": "job-1", "mission_id": None}

    refused = client.post(url, json=body)  # no such planning job
    assert refused.status_code == 409 and "No planning job" in refused.json()["detail"]
    seed_planning_job(data_dir, accepted=False)
    refused = client.post(url, json=body)
    assert refused.status_code == 409 and "no accepted start" in refused.json()["detail"]
    seed_planning_job(data_dir, action="pause")
    assert client.post(url, json=body).status_code == 409
    assert "planning_job_id" in {e["field"] for e in client.post(url, json={}).json()["errors"]}

    seed_planning_job(data_dir)
    started = client.post(url, json=body)
    assert started.status_code == 200, started.text
    data = started.json()
    assert data["status"] == "started"
    assert data["started"] == {"planning_job_id": "job-1", "mission_id": "m-42"}
    assert client.post(url, json=body).status_code == 409  # started is final


def test_started_must_name_the_reminders_planning_job(client, data_dir):
    seed_planning_job(data_dir)  # job-1 exists and has an accepted start
    _, item = raise_reminder(near_now(), job={"planning_job_id": "job-9"})
    resp = client.post(
        f"/api/v2/schedules/due/{item['id']}/started", json={"planning_job_id": "job-1"}
    )
    assert resp.status_code == 409 and "job-9" in resp.json()["detail"]


def test_an_expired_reminder_cannot_be_acknowledged_skipped_or_started(client, data_dir):
    _, item = raise_reminder(datetime(2026, 6, 1, 8, 0, tzinfo=UTC))  # long past by the routes
    seed_planning_job(data_dir)
    url = f"/api/v2/schedules/due/{item['id']}"
    assert client.get("/api/v2/schedules/due").json()["due"] == []
    assert client.post(f"{url}/acknowledge").status_code == 409
    assert client.post(f"{url}/skip").status_code == 409
    assert client.post(f"{url}/started", json={"planning_job_id": "job-1"}).status_code == 409
    assert load_due()[0]["status"] == "expired"  # the refusal persisted the expiry


# ------------------------------------------------------------------ never starts anything


async def test_reminders_and_every_due_route_never_start_anything(client, data_dir, monkeypatch):
    from backend.src.services import autonomy_service, tractor_service
    from backend.src.services.mission_service import MissionService
    from backend.src.services.navigation_service import NavigationService

    def forbidden(*_a, **_k):
        raise AssertionError("a schedule must never start motion")

    async def forbidden_async(*_a, **_k):
        raise AssertionError("a schedule must never start motion")

    monkeypatch.setattr(autonomy_service.AutonomyService, "start", forbidden_async)
    monkeypatch.setattr(autonomy_service.AutonomyService, "resume", forbidden_async)
    monkeypatch.setattr(MissionService, "start_mission", forbidden_async)
    monkeypatch.setattr(MissionService, "resume_mission", forbidden_async)
    monkeypatch.setattr(NavigationService, "execute_mission", forbidden_async)
    monkeypatch.setattr(tractor_service, "get_tractor_service", forbidden)
    for name in ("authorize", "engage_blade", "clear_emergency", "stop_engine"):
        monkeypatch.setattr(tractor_service.TractorControlService, name, forbidden)

    fire = near_now()
    put_schedules(fire, fire, fire)  # three schedules, all due now
    runner = ScheduleRunner(publish=None)
    runner.evaluate(fire - timedelta(seconds=30))
    due = await runner.tick(fire + timedelta(seconds=10))
    assert [i.status for i in due] == ["due", "due", "due"]

    seed_planning_job(data_dir)
    a, b, c = (i.id for i in due)
    assert client.get("/api/v2/schedules/due").status_code == 200
    assert client.post(f"/api/v2/schedules/due/{a}/acknowledge").status_code == 200
    assert client.post(f"/api/v2/schedules/due/{a}/skip").status_code == 200
    assert client.post(f"/api/v2/schedules/due/{b}/acknowledge").status_code == 200
    started = client.post(f"/api/v2/schedules/due/{b}/started", json={"planning_job_id": "job-1"})
    assert started.status_code == 200
    assert client.post(f"/api/v2/schedules/due/{c}/skip").status_code == 200
    await runner.tick(fire + timedelta(hours=2))  # and expiry


def _imported_modules(tree: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


@pytest.mark.parametrize("path", NEW_MODULES)
def test_new_modules_cannot_reach_motion(path):
    source = (ROOT / path).read_text()
    imported = _imported_modules(ast.parse(source))
    for banned in ("tractor_service", "navigation_service", "autonomy_service"):
        assert not any(banned in name for name in imported), (path, banned)
    for call in (".start_mission(", "autonomy.start(", ".resume_mission(", ".engage_blade("):
        assert call not in source, (path, call)
