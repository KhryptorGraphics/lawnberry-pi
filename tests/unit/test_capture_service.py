"""Unit tests for the W1 capture service (session format + integrity gate).

Fake clock + fake sensor/tractor/frame sources: no hardware, no wall time.
The gate under test is ``capture_integrity.check_session`` on a real session
dir written by the real service.
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from _tractor_fakes import alta_heard

from backend.src.models.tractor_control import TractorCommand
from backend.src.services import capture_service as capture_module
from backend.src.services.capture_integrity import check_session
from backend.src.services.capture_service import CaptureError, CaptureService
from backend.src.services.tractor_service import TractorControlService

# 1 ms per clock call; every stream reads the clock once per record.
_STEP = 1_000_000


class FakeClock:
    def __init__(self) -> None:
        self.t = 0

    def __call__(self) -> int:
        self.t += _STEP
        return self.t


def _gps_reading() -> SimpleNamespace:
    return SimpleNamespace(
        latitude=40.0,
        longitude=-74.0,
        altitude=10.0,
        accuracy=0.03,
        satellites=18,
        hdop=0.5,
        speed=0.0,
        rtk_status="RTK_FIXED",
    )


def _imu_reading() -> SimpleNamespace:
    return SimpleNamespace(
        roll=0.1,
        pitch=0.2,
        yaw=3.0,
        accel_x=0.0,
        accel_y=0.0,
        accel_z=9.8,
        gyro_x=0.0,
        gyro_y=0.0,
        gyro_z=0.0,
        calibration_status="stable",
    )


class FakeSensor:
    def __init__(self) -> None:
        self.gps = SimpleNamespace(last_reading=_gps_reading())
        self.imu = SimpleNamespace(last_reading=_imu_reading())


class FakeTractor:
    """Stands in for TractorControlService: only the on_change seam matters here."""

    def __init__(self) -> None:
        self.on_change = None


def _jpeg_frame(seq: int) -> dict:
    return {
        "data": base64.b64encode(b"\xff\xd8\xff\xd9").decode(),
        "metadata": {"sequence_number": seq, "width": 1280, "height": 720},
    }


async def _frame_source(n: int | None = None):
    i = 0
    while n is None or i < n:
        yield _jpeg_frame(i)
        i += 1
        await asyncio.sleep(0.002)


def _service(
    tmp_path: Path,
    *,
    frames=None,
    flush_every: int = 100,
    command_interval: float = 0.005,
    state_reads=None,
):
    clock = FakeClock()
    sensor = FakeSensor()
    tractor = FakeTractor()
    svc = CaptureService(
        data_dir=tmp_path,
        sensor_provider=lambda: sensor,
        tractor_provider=lambda: tractor,
        frame_source=(frames or (lambda: _frame_source())),
        clock=clock,
        gps_interval=0.01,
        imu_interval=0.005,
        command_interval=command_interval,
        flush_every=flush_every,
        **({"state_reads": state_reads, "state_interval": 0.005} if state_reads else {}),
    )
    return svc, clock, sensor, tractor


async def _record(svc: CaptureService, rows: int = 3) -> None:
    """Until every stream has ``rows`` more rows, however busy this computer is."""
    goal = {name: writer.records + rows for name, writer in svc._writers.items()}
    async with asyncio.timeout(20):
        while any(svc._writers[name].records < count for name, count in goal.items()):
            await asyncio.sleep(0.002)


@pytest.mark.asyncio
async def test_the_manifest_names_the_mower(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "site.env").write_text("MOWER_NAME=back-yard\n")
    monkeypatch.setenv("LAWNBERRY_SITE_FILE", str(tmp_path / "site.env"))
    svc, _, _, _ = _service(tmp_path)
    await svc.start_session("s1")
    await _record(svc)
    await svc.stop_session()
    manifest = json.loads((tmp_path / "captures" / "s1" / "manifest.json").read_text())
    assert manifest["mower"] == "back-yard"


@pytest.mark.asyncio
async def test_clean_session_passes_gate(tmp_path: Path) -> None:
    svc, _, _, _ = _service(tmp_path)
    await svc.start_session("s1")
    await _record(svc, 10)
    report = await svc.stop_session()
    assert report.ok, report.problems
    session = tmp_path / "captures" / "s1"
    assert check_session(session).ok
    manifest = json.loads((session / "manifest.json").read_text())
    assert manifest["schema"] == "capture-v1"
    assert manifest["running"] is False
    assert manifest["integrity"]["ok"] is True
    for stream in ("gps", "imu", "commands", "camera"):
        assert manifest["records"][stream] >= 2, stream
    # camera rows index files that exist
    row = json.loads((session / "camera.jsonl").read_text().splitlines()[0])
    assert (session / row["path"]).exists()
    assert not (tmp_path / "captures" / "s1.rejected").exists()


@pytest.mark.asyncio
async def test_midstream_hole_lands_rejected(tmp_path: Path) -> None:
    """A stream that stalls mid-session leaves a gap the gate must catch."""
    svc, clock, _, _ = _service(tmp_path)
    await svc.start_session("s2")
    await _record(svc)
    # Stall the IMU task while the other streams keep consuming the clock:
    # its next row lands >0.05 s (fake time) after its last one.
    svc._tasks[1].cancel()
    stalled = clock.t
    async with asyncio.timeout(20):
        while clock.t < stalled + 60 * _STEP:
            await asyncio.sleep(0.002)
    svc._tasks[1] = asyncio.create_task(
        svc._poll_loop("imu", svc._sensor_provider(), svc._imu_interval, svc._imu_record)
    )
    await _record(svc)
    report = await svc.stop_session()
    assert not report.ok
    assert any("gap" in p for p in report.problems), report.problems
    rejected = tmp_path / "captures" / "s2.rejected"
    assert rejected.is_dir()
    assert not (tmp_path / "captures" / "s2").exists()
    assert json.loads((rejected / "manifest.json").read_text())["integrity"]["ok"] is False


@pytest.mark.asyncio
async def test_tail_loss_is_bounded_and_undetected(tmp_path: Path) -> None:
    """Crash tail loss (<= flush_every rows) leaves NO trace: the gate only
    sees mid-stream holes. Assert the documented bound so the contract stays
    explicit — losing the last buffered rows is invisible by design."""
    svc, _, _, _ = _service(tmp_path, flush_every=3)
    await svc.start_session("s6")
    await _record(svc, 4)  # one flush, and a row that is lost
    for t in svc._tasks:
        t.cancel()
    paths = {s: Path(w._fh.name) for s, w in svc._writers.items()}
    buffered = {s: w.records for s, w in svc._writers.items()}
    # Crash = buffered rows never reach disk; on restart the files are as-is.
    svc._writers = {}
    await capture_module._DISK.run(lambda: None)  # what was handed over before it is written
    on_disk = {s: len(p.read_text().splitlines()) for s, p in paths.items()}
    assert all(0 <= buffered[s] - on_disk[s] < 3 for s in on_disk)
    report = await svc.stop_session()
    assert report.ok, report.problems  # hole-free to the last flushed row


@pytest.mark.asyncio
async def test_teleop_change_row_has_values_and_source(tmp_path: Path) -> None:
    svc, _, _, tractor = _service(tmp_path)
    await svc.start_session("s3")
    await _record(svc)
    tractor.on_change("levers", {"left": 0.4, "right": -0.1}, "teleop")
    await _record(svc)
    report = await svc.stop_session()
    assert report.ok, report.problems
    rows = [
        json.loads(ln)
        for ln in (tmp_path / "captures" / "s3" / "commands.jsonl").read_text().splitlines()
    ]
    change = [r for r in rows if r["kind"] == "change"]
    assert change, rows
    r = change[-1]
    assert r["left"] == 0.4 and r["right"] == -0.1
    assert r["source"] == "teleop"
    assert r["change"] == "levers"
    assert all(rows[i]["t_ns"] < rows[i + 1]["t_ns"] for i in range(len(rows) - 1))


@pytest.mark.asyncio
async def test_real_tractor_hook_feeds_capture(tmp_path: Path) -> None:
    """End-to-end with the real TractorControlService on_change seam (SIM servos)."""
    sensor = FakeSensor()
    tractor = alta_heard(TractorControlService(config={}))
    svc = CaptureService(
        data_dir=tmp_path,
        sensor_provider=lambda: sensor,
        tractor_provider=lambda: tractor,
        frame_source=lambda: _frame_source(),
        clock=FakeClock(),
        gps_interval=0.01,
        imu_interval=0.005,
        command_interval=0.005,
    )
    await svc.start_session("s4")
    tractor.authorize()  # levers and throttle are refused without it
    await tractor.apply(
        TractorCommand(left_lever=0.3, right_lever=0.5, throttle=0.2), source="teleop"
    )
    await _record(svc)
    report = await svc.stop_session()
    assert report.ok, report.problems
    rows = [
        json.loads(ln)
        for ln in (tmp_path / "captures" / "s4" / "commands.jsonl").read_text().splitlines()
    ]
    teleop = [r for r in rows if r.get("source") == "teleop"]
    assert teleop, rows
    kinds = {r["change"] for r in teleop if r["kind"] == "change"}
    assert {"throttle", "levers", "blade"} <= kinds
    # hook is detached again after stop
    assert tractor.on_change is None


def test_without_a_setting_recordings_stay_in_the_programs_own_folder(tmp_path, monkeypatch):
    """Like every other service. An absolute default of one computer took simulated recordings
    into the training data there."""
    monkeypatch.delenv("LAWNBERRY_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    assert CaptureService().data_dir.resolve() == tmp_path / "data" / "captures"


@pytest.mark.asyncio
async def test_start_rejects_bad_names_and_collisions(tmp_path: Path) -> None:
    svc, _, _, _ = _service(tmp_path)
    with pytest.raises(CaptureError):
        await svc.start_session("../escape")
    with pytest.raises(CaptureError):
        await svc.start_session("")
    await svc.start_session("ok1")
    with pytest.raises(CaptureError):
        await svc.start_session("ok2")  # one session at a time
    await svc.stop_session()
    # The session above was rejected (instant stop -> <2 records) and renamed;
    # the freed name may be reused, but an existing dir under it may not.
    (tmp_path / "captures" / "ok1").mkdir(parents=True, exist_ok=True)
    with pytest.raises(CaptureError):
        await svc.start_session("ok1")


@pytest.mark.asyncio
async def test_status_reports_activity(tmp_path: Path) -> None:
    svc, _, _, _ = _service(tmp_path)
    st = svc.status()
    assert st["active"] is False and st["session"] is None
    await svc.start_session("s5")
    await _record(svc)
    st = svc.status()
    assert st["active"] is True and st["session"] == "s5"
    assert st["records"]["imu"] >= 2
    await svc.stop_session()
    st = svc.status()
    assert st["active"] is False
    assert st["last_report"]["ok"] is True


# ------------------------------------------------------------------ the mission's state


def _rows(folder: Path, stream: str) -> list[dict]:
    return [json.loads(line) for line in (folder / f"{stream}.jsonl").read_text().splitlines()]


@pytest.mark.asyncio
async def test_a_state_that_cannot_be_read_is_null_with_the_reason_never_the_old_value(
    tmp_path: Path,
) -> None:
    link = {"dead": False}

    def read_link():
        if link["dead"]:
            raise RuntimeError("no supervisor")
        return "ok", 40

    svc, _, _, _ = _service(
        tmp_path,
        state_reads=lambda: (
            (("estop", "estop_reason"), lambda: (False, None)),
            (("link", "link_age_ms"), read_link),
        ),
    )
    await svc.start_session("st1")
    await _record(svc)
    link["dead"] = True
    await _record(svc)
    report = await svc.stop_session()
    assert report.ok, report.problems
    folder = tmp_path / "captures" / "st1"
    rows = _rows(folder, "state")
    assert (rows[0]["link"], rows[0]["link_age_ms"]) == ("ok", 40) and "why" not in rows[0]
    last = rows[-1]
    assert last["link"] is None and last["link_age_ms"] is None and last["estop"] is False
    assert last["why"] == {"link": "RuntimeError: no supervisor"}
    # The same clock as the other streams, so the rows can be laid side by side.
    commands = _rows(folder, "commands")
    assert abs(commands[0]["t_ns"] - rows[0]["t_ns"]) < 50 * _STEP
    assert rows[-1]["t_ns"] <= commands[-1]["t_ns"] + 50 * _STEP


@pytest.mark.asyncio
async def test_a_fix_is_recorded_with_its_own_time_and_the_age_of_its_corrections(
    tmp_path: Path,
) -> None:
    svc, _, sensor, _ = _service(tmp_path)
    sensor.gps.last_reading.timestamp = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)
    sensor.gps.last_reading.correction_age_s = 1.5
    await svc.start_session("fx1")
    await _record(svc)
    sensor.gps.last_reading = None  # the receiver went away
    await _record(svc)
    await svc.stop_session()
    rows = _rows(tmp_path / "captures" / "fx1.rejected", "gps")  # too few RTK fixed rows
    assert rows[0]["fix_utc"] == "2026-12-23T12:00:00+00:00" and rows[0]["corr_age_s"] == 1.5
    assert rows[-1]["fix_utc"] is None and rows[-1]["corr_age_s"] is None


@pytest.mark.asyncio
async def test_a_picture_is_recorded_with_the_time_it_was_taken(tmp_path: Path) -> None:
    """The row's own time is when the picture arrived; a label needs where the mower was before."""

    async def frames():
        for i in range(40):
            frame = _jpeg_frame(i)
            if i:
                frame["metadata"]["captured_mono_ms"] = 1000 + i
            yield frame
            await asyncio.sleep(0.002)

    svc, _, _, _ = _service(tmp_path, frames=frames)
    await svc.start_session("cam1")
    await _record(svc, 4)
    await svc.stop_session()
    folder = next((tmp_path / "captures").glob("cam1*"))
    rows = _rows(folder, "camera")
    assert rows[0]["cap_ms"] is None and [r["cap_ms"] for r in rows[1:4]] == [1001, 1002, 1003]
    # Drawn pictures must never pass for the mower's own (owner: no synthetic data).
    assert json.loads((folder / "manifest.json").read_text())["simulated"] is True


@pytest.mark.asyncio
async def test_the_backend_goes_on_while_a_stopped_recording_is_checked(
    tmp_path: Path, monkeypatch
) -> None:
    """The check reads every row of the run; the tilt check shares its event loop."""
    svc, _, _, _ = _service(tmp_path)
    await svc.start_session("th1")
    await _record(svc)
    checking, loop_ran = threading.Event(), threading.Event()
    went_on: list[bool] = []

    def slow_check(session: Path):
        checking.set()
        went_on.append(loop_ran.wait(timeout=2.0))
        return check_session(session)

    monkeypatch.setattr(capture_module, "check_session", slow_check)
    stop = asyncio.create_task(svc.stop_session())
    while not stop.done():
        await asyncio.sleep(0.01)
        if checking.is_set():
            loop_ran.set()
    assert (await stop).ok
    assert went_on == [True]


@pytest.mark.asyncio
async def test_a_second_stop_during_the_check_is_refused(tmp_path: Path, monkeypatch) -> None:
    svc, _, _, _ = _service(tmp_path)
    await svc.start_session("th2")
    await _record(svc)
    checking, go_on = threading.Event(), threading.Event()

    def slow_check(session: Path):
        checking.set()
        go_on.wait(timeout=2.0)
        return check_session(session)

    monkeypatch.setattr(capture_module, "check_session", slow_check)
    first = asyncio.create_task(svc.stop_session())
    while not checking.is_set() and not first.done():
        await asyncio.sleep(0.01)
    with pytest.raises(CaptureError):
        await svc.stop_session()
    go_on.set()
    assert (await first).ok


@pytest.mark.asyncio
async def test_the_live_state_follows_a_real_mission(rig5, tmp_path: Path) -> None:
    """The backend's own accessors on the closed-loop rig: which waypoint, and how it ended."""
    from nav_rig5 import ll, rect, until

    from backend.src.models.mission import MissionWaypoint
    from backend.src.safety.estop_handler import trigger_emergency_stop
    from backend.src.services.tractor_service import EngineState

    sim = rig5([rect(-40, -40, 40, 40)], heading=0.0)
    svc, _, _, _ = _service(tmp_path)
    svc._state_reads = capture_module.live_state_reads()  # as start_session does
    rows = [svc._state_record(None)]
    sim.plant.on_tick = lambda plant: rows.append(svc._state_record(None))
    await sim.plant.idle(1.0)
    points = [MissionWaypoint(lat=ll(0, n)[0], lon=ll(0, n)[1]) for n in (2, 5, 30)]
    mission = await sim.missions.create_mission("m", points)
    await sim.missions.start_mission(mission.id)
    nav = sim.nav.navigation_state
    assert await until(lambda: nav.current_waypoint_index == 2, sim.plant, 60)
    await sim.plant.idle(0.4)
    await trigger_emergency_stop("operator")
    await sim.plant.coast(1.0)
    assert rows[0]["mission"] is None and rows[0]["driver"] is None and rows[0]["estop"] is False
    assert rows[-1]["engine"] == "running"
    sim.tractor.state.engine = EngineState.OFF
    assert svc._state_record(None)["engine"] == "off"  # a blade that is on cuts nothing then
    driven = [r for r in rows if r["driver"] == mission.id]
    assert sorted({r["waypoint"] for r in driven}) == [0, 1, 2]
    assert driven[0]["status"] == "running" and driven[0]["heading"] == pytest.approx(0, abs=1)
    # The planned path is kept once: the backend forgets a mission when it restarts.
    assert [len(r["plan"]) for r in rows if r["plan"]] == [3]
    last = rows[-1]
    assert last["driver"] is None and last["mission"] == mission.id
    assert (last["status"], last["reason"], last["estop"]) == ("paused", "estop", True)
