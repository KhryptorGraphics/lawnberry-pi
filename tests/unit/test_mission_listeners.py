"""Mission lifecycle listeners, and the job-history recorder that now rides on them.

The real mission loop on a yielding bus, fed by a sensor feed (no hand-set heading or
position once the feed runs). SIM only.
"""

import asyncio
import datetime
import logging
import threading

import pytest
from yielding_bus import SensorFeed

from backend.src.models.mission import MissionWaypoint
from backend.src.scheduler.history_recorder import HistoryRecorder, load_history
from backend.src.services import mission_service as mission_module
from backend.src.services.mission_service import (
    MissionEvent,
    add_mission_listener,
    remove_mission_listener,
)

FAR = MissionWaypoint(lat=40.01, lon=-75.0, blade_on=True)
HERE = MissionWaypoint(lat=40.0, lon=-75.0, blade_on=False)  # where the feed says the mower is


@pytest.fixture
async def rig(drive_rig):
    feed = await SensorFeed(drive_rig.nav).start()
    drive_rig.feed = feed
    drive_rig.events = []
    drive_rig.nav.fix_holdoff_s = 0.3
    drive_rig.nav.sensor_loss_grace_s = 0.5
    drive_rig.nav.heading_max_age_s = drive_rig.nav.position_max_age_s = 0.2
    drive_rig.missions.add_listener(drive_rig.events.append)
    yield drive_rig
    feed.stop()


def _kinds(rig) -> list[str]:
    return [e.kind for e in rig.events]


async def _until(predicate, limit_s: float = 4.0) -> bool:
    for _ in range(int(limit_s / 0.02)):
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return False


async def test_a_run_shorter_than_any_polling_interval_is_still_announced(rig):
    mission = await rig.missions.create_mission("short", [HERE])  # already there: done at once
    await rig.missions.start_mission(mission.id)
    assert await _until(lambda: "completed" in _kinds(rig))
    assert _kinds(rig) == ["started", "completed"]
    started, completed = rig.events
    assert started.mission_id == completed.mission_id == mission.id
    assert completed.at >= started.at


async def test_pause_resume_and_abort_carry_their_reasons(rig):
    mission = await rig.missions.create_mission("m", [FAR])
    await rig.missions.start_mission(mission.id)
    await rig.driving()
    await rig.missions.pause_mission(mission.id)
    await rig.missions.resume_mission(mission.id)
    assert await _until(lambda: rig.tractor.state.moving)  # the transit leg: blade stays off
    await rig.missions.abort_mission(mission.id)
    assert await _until(lambda: "aborted" in _kinds(rig))
    assert _kinds(rig) == ["started", "paused", "resumed", "aborted"]
    paused = rig.events[1]
    assert paused.reason == "operator" and paused.detail == "Paused by the operator."
    assert rig.events[3].reason == "operator"


async def test_a_pause_for_a_lost_heading_says_why(rig):
    mission = await rig.missions.create_mission("m", [FAR])
    await rig.missions.start_mission(mission.id)
    await rig.driving()
    rig.feed.imu = False
    assert await _until(lambda: "paused" in _kinds(rig))
    paused = next(e for e in rig.events if e.kind == "paused")
    assert paused.reason == "heading_unavailable" and "heading" in paused.detail


async def test_a_failed_mission_reports_its_reason(rig, monkeypatch):
    async def boom(*args, **kwargs):
        raise RuntimeError("the planner exploded")

    monkeypatch.setattr(rig.nav, "execute_mission", boom)
    mission = await rig.missions.create_mission("m", [FAR])
    await rig.missions.start_mission(mission.id)
    assert await _until(lambda: "failed" in _kinds(rig))
    failed = rig.events[-1]
    assert failed.reason == "error" and failed.detail == "the planner exploded"


async def test_a_listener_that_raises_or_awaits_never_reaches_the_mission(rig, caplog):
    seen = []

    def explodes(event):
        raise ValueError("listener bug")

    async def is_async(event):  # not allowed: never awaited, never run as a task
        raise AssertionError("must not run")

    rig.missions.add_listener(explodes)
    rig.missions.add_listener(is_async)
    rig.missions.add_listener(seen.append)
    mission = await rig.missions.create_mission("m", [HERE])
    with caplog.at_level(logging.ERROR):
        await rig.missions.start_mission(mission.id)
        assert await _until(lambda: "completed" in [e.kind for e in seen])
    assert rig.missions.mission_statuses[mission.id].status == "completed"
    assert [e.kind for e in seen] == ["started", "completed"]  # the others still got them
    assert "listener bug" in caplog.text and "returned an awaitable" in caplog.text


async def test_listeners_run_after_the_state_is_final_and_never_inline(rig):
    seen = []

    def look(event: MissionEvent):
        seen.append((event.kind, rig.missions.mission_statuses[event.mission_id].status))

    rig.missions.add_listener(look)
    mission = await rig.missions.create_mission("m", [FAR])
    await rig.missions.start_mission(mission.id)
    assert seen == []  # start_mission returned before any listener ran
    await rig.driving()
    await rig.missions.pause_mission(mission.id)
    assert await _until(lambda: ("paused", "paused") in seen)
    assert ("started", "running") in seen


async def test_a_stop_from_another_thread_is_not_held_up_by_listeners(rig):
    """The E-stop latch is thread-safe and calls halt_for_estop synchronously."""
    loop_thread = threading.get_ident()
    where = []
    rig.missions.add_listener(lambda e: where.append((e.kind, threading.get_ident())))
    mission = await rig.missions.create_mission("m", [FAR])
    await rig.missions.start_mission(mission.id)
    await rig.driving()

    await asyncio.to_thread(rig.missions.halt_for_estop)
    status = rig.missions.mission_statuses[mission.id]
    assert status.status == "paused" and status.pause_reason == "estop"  # decided synchronously
    assert await _until(lambda: any(k == "paused" for k, _ in where))
    assert {t for _, t in where} == {loop_thread}  # delivered on the loop, not the stopper's thread


async def test_global_listeners_see_every_service_and_can_be_removed(rig):
    seen = []
    add_mission_listener(seen.append)
    try:
        mission = await rig.missions.create_mission("m", [HERE])
        await rig.missions.start_mission(mission.id)
        assert await _until(lambda: len(seen) == 2)
    finally:
        remove_mission_listener(seen.append)
    assert mission_module._GLOBAL_LISTENERS == []


# ------------------------------------------------- the recorder, on events


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    return tmp_path


async def test_the_recorder_keeps_a_run_that_polling_every_minute_never_saw(rig, data_dir):
    recorder = HistoryRecorder(interval_s=60.0, service_getter=lambda: rig.missions)
    await recorder.start()
    try:
        mission = await rig.missions.create_mission("quick", [HERE])
        await rig.missions.start_mission(mission.id)
        assert await _until(lambda: load_history() != [])
    finally:
        await recorder.stop()
    [record] = load_history()
    assert record["mission_id"] == mission.id and record["outcome"] == "completed"
    assert record["waypoints_total"] == 1 and record["reason"] is None
    assert mission_module._GLOBAL_LISTENERS == []  # stop() unhooked it


async def test_the_recorder_records_an_aborted_run_with_the_time_it_really_ended(rig, data_dir):
    recorder = HistoryRecorder(interval_s=60.0, service_getter=lambda: rig.missions)
    await recorder.start()
    try:
        mission = await rig.missions.create_mission("m", [FAR])
        await rig.missions.start_mission(mission.id)
        await rig.driving()
        await rig.missions.pause_mission(mission.id)
        await rig.missions.resume_mission(mission.id)
        assert await _until(lambda: rig.tractor.state.moving)
        await rig.missions.abort_mission(mission.id)
        assert await _until(lambda: load_history() != [])
    finally:
        await recorder.stop()
    [record] = load_history()  # one run, whatever the pauses
    assert record["outcome"] == "aborted" and record["reason"] is None
    assert record["duration_s"] < 5.0


async def test_the_recorder_listener_reads_no_file_on_the_event_loop(rig, data_dir, monkeypatch):
    """Review 4: ``on_event`` looked the planning job up with a synchronous file read."""
    from backend.src.scheduler import history_recorder as recorder_module

    loop_thread = threading.get_ident()
    lookups: list[bool] = []  # True when the lookup ran on the event-loop thread

    def lookup(mission_id):
        lookups.append(threading.get_ident() == loop_thread)
        return {"id": "job-1", "name": "Front lawn", "zones": ["yard"], "mission_id": mission_id}

    monkeypatch.setattr(recorder_module, "_planning_job_for", lookup)
    recorder = HistoryRecorder(interval_s=60.0, service_getter=lambda: rig.missions)
    mission = await rig.missions.create_mission("quick", [HERE])
    now = datetime.datetime.now(datetime.UTC)
    rig.missions.mission_statuses[mission.id].status = "running"
    recorder.on_event(MissionEvent("started", mission.id, now))
    rig.missions.mission_statuses[mission.id].status = "completed"
    recorder.on_event(MissionEvent("completed", mission.id, now))
    assert lookups == []  # nothing was read inside the listener
    await recorder.flush()
    assert lookups and not any(lookups)  # looked up later, off the loop
    [record] = load_history()
    assert record["planning_job_id"] == "job-1" and record["planning_job_name"] == "Front lawn"
    assert record["zones"] == ["yard"] and record["outcome"] == "completed"
