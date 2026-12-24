"""Recordings are written and read without holding the event loop, and whole or not at all.

systemd kills a backend whose loop stands still for 1.25 s while the mower is authorised, so a
recording that is saved on the loop is lost together with the process.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from backend.src.api.routers import recording as recording_routes
from backend.src.models.mower_data_frame import HAS_MSGPACK
from backend.src.services import perimeter_recorder
from backend.src.services.perimeter_recorder import PerimeterRecordingService, RecordingConfig
from backend.src.services.recording_files import SessionFile
from backend.src.services.websocket_hub import websocket_hub
from tests.unit.loop_gap import longest_gap

SUFFIX = ".msgpack" if HAS_MSGPACK else ".json"


@pytest.fixture(autouse=True)
def without_sensors(monkeypatch):
    """The files are the subject here: every frame says that there are no sensors."""

    async def none():
        raise RuntimeError("not in this test")

    monkeypatch.setattr(websocket_hub, "_ensure_sensor_manager", none)


def _recorder(tmp_path: Path, **config) -> PerimeterRecordingService:
    return PerimeterRecordingService(
        config=RecordingConfig(
            storage_dir=tmp_path / "recordings", capture_pi_camera=False, **config
        )
    )


async def _recorded(recorder: PerimeterRecordingService, frames: int):
    session = await recorder.start_recording("yard")
    await _until(recorder, frames)
    return session


def _files(recorder: PerimeterRecordingService) -> list[str]:
    return sorted(p.name for p in recorder.config.storage_dir.iterdir())


def _slow_disk(monkeypatch, frame_s: float = 0.0, end_s: float = 0.0) -> None:
    for name, delay in (("add", frame_s), ("finish", end_s)):
        real = getattr(SessionFile, name)

        def late(self, *args, real=real, delay=delay):
            time.sleep(delay)
            return real(self, *args)

        monkeypatch.setattr(SessionFile, name, late)


async def test_a_slow_disk_does_not_hold_the_loop(tmp_path, monkeypatch):
    _slow_disk(monkeypatch, frame_s=0.3, end_s=0.6)
    recorder = _recorder(tmp_path)

    async def use():
        await _recorded(recorder, frames=3)
        return await recorder.stop_recording()

    longest, session = await longest_gap(use())
    assert longest < 0.2, f"the loop stood still {longest:.3f} s"
    assert session.frame_count >= 3
    assert _files(recorder) == [f"{session.session_id}{SUFFIX}"]
    [listed] = recorder.list_sessions()
    assert listed == session.to_dict()
    saved = json.loads(await recorder.get_session_json(session.session_id))
    assert [f["frame_id"] for f in saved["frames"]] == list(range(session.frame_count))


async def test_no_recording_starts_while_the_last_one_is_being_saved(tmp_path, monkeypatch):
    _slow_disk(monkeypatch, end_s=0.3)
    recorder = _recorder(tmp_path)
    first = await _recorded(recorder, frames=2)
    stopping = asyncio.create_task(recorder.stop_recording())
    await asyncio.sleep(0.05)
    with pytest.raises(RuntimeError, match="still being saved"):
        await recorder.start_recording("too early")
    assert (await stopping) is first and first.frame_count >= 2
    second = await recorder.start_recording("now")
    assert recorder.current_session is second
    await recorder.stop_recording()


async def test_two_starts_at_once_make_one_recording(tmp_path):
    recorder = _recorder(tmp_path)
    starts = [recorder.start_recording("a"), recorder.start_recording("b")]
    results = await asyncio.gather(*starts, return_exceptions=True)
    assert [type(r).__name__ for r in results] == ["RecordingSession", "RuntimeError"]
    await _until(recorder, 1)
    await recorder.stop_recording()
    assert len(_files(recorder)) == 1


async def test_a_paused_recording_gets_no_frames_and_is_not_replaced(tmp_path):
    recorder = _recorder(tmp_path, target_fps=200.0)
    session = await _recorded(recorder, frames=2)
    await recorder.pause_recording()
    await asyncio.sleep(0.05)
    paused_at = recorder.frame_count
    await asyncio.sleep(0.1)
    assert recorder.frame_count == paused_at
    with pytest.raises(RuntimeError, match="Already recording"):
        await recorder.start_recording("another")
    await recorder.resume_recording()
    await _until(recorder, paused_at + 1)
    assert (await recorder.stop_recording()) is session


async def _until(recorder: PerimeterRecordingService, frames: int) -> None:
    async with asyncio.timeout(20):
        while recorder.frame_count < frames:
            await asyncio.sleep(0.005)


async def test_a_recording_that_reaches_its_limit_saves_itself(tmp_path):
    recorder = _recorder(tmp_path, max_session_frames=3, target_fps=200.0)
    session = await recorder.start_recording("yard")
    async with asyncio.timeout(5):
        while recorder.state != "idle":
            await asyncio.sleep(0.01)
    assert _files(recorder) == [f"{session.session_id}{SUFFIX}"]
    assert session.frame_count == 3 and "limit of 3 frames" in session.ended_because
    with pytest.raises(RuntimeError, match="ended by itself.*limit of 3 frames"):
        await recorder.stop_recording()


async def test_a_disk_that_takes_no_more_frames_ends_it_with_the_ones_it_took(
    tmp_path, monkeypatch
):
    recorder = _recorder(tmp_path, target_fps=200.0)
    session = await _recorded(recorder, frames=3)
    real = SessionFile._write

    def full(self, data):
        if data[:1] not in (b"", b"]") and self._file.tell() > 0:  # head and end: room
            real(self, data[: len(data) // 2])
            raise OSError(28, "No space left on device")
        real(self, data)

    monkeypatch.setattr(SessionFile, "_write", full)
    async with asyncio.timeout(5):
        while recorder.state != "idle":
            await asyncio.sleep(0.01)
    assert "No space left on device" in session.ended_because and session.frame_count >= 3
    saved = json.loads(await recorder.get_session_json(session.session_id))
    assert [f["frame_id"] for f in saved["frames"]] == list(range(session.frame_count))


KILLED = """
    import asyncio, os, signal, sys, uuid
    from pathlib import Path
    from backend.src.services import perimeter_recorder
    from backend.src.services.perimeter_recorder import PerimeterRecordingService, RecordingConfig

    def die(*_):
        os.kill(os.getpid(), signal.SIGKILL)

    async def main(where, how):
        config = RecordingConfig(storage_dir=Path(where), target_fps=500.0)
        recorder = PerimeterRecordingService(config=config)
        perimeter_recorder.uuid.uuid4 = lambda: "same"
        await recorder.start_recording("yard")
        while recorder.frame_count < 20:
            await asyncio.sleep(0.01)
        if how == "recording":
            die()
        if how == "saving":
            os.replace = die  # all is written, the name is not given yet
        await recorder.stop_recording()

    asyncio.run(main(*sys.argv[1:]))
"""


def test_a_kill_leaves_the_old_file_whole(tmp_path):
    where = tmp_path / "recordings"

    def run(how: str) -> int:
        return subprocess.run(
            [sys.executable, "-c", textwrap.dedent(KILLED), str(where), how],
            cwd=Path(__file__).resolve().parents[2],
            env={**os.environ, "SIM_MODE": "1"},
            capture_output=True,
            timeout=120,
        ).returncode

    assert run("ended") == 0
    file = where / f"same{SUFFIX}"
    whole = file.read_bytes()
    for how in ("recording", "saving"):
        assert run(how) == -signal.SIGKILL
        assert file.read_bytes() == whole
        recorder = PerimeterRecordingService(config=RecordingConfig(storage_dir=where))
        assert [s["session_id"] for s in recorder.list_sessions()] == ["same"]
    # What the killed run left behind goes with the next recording.
    assert run("ended") == 0
    assert [p.name for p in where.iterdir()] == [file.name]


def _big_json(path: Path, frames: int = 60_000) -> float:
    """A recording of about 100 minutes; returns how long one reading of it in one piece takes."""
    row = {"timestamp": "2026-12-23T00:00:00+00:00", "gps": {"latitude": 1.5, "longitude": 2.5}}
    session = {"session_id": "big", "start_time": "2026-12-23T00:00:00+00:00", "name": "}, ["}
    document = {"session": session, "frames": [{**row, "frame_id": n} for n in range(frames)]}
    path.write_text(json.dumps(document), encoding="utf-8")
    started = time.perf_counter()
    json.loads(path.read_text(encoding="utf-8"))
    return time.perf_counter() - started


@pytest.fixture
async def page(tmp_path, monkeypatch):
    recorder = _recorder(tmp_path)
    recorder.config.storage_dir.mkdir()
    monkeypatch.setattr(perimeter_recorder, "_recorder_instance", recorder)
    app = FastAPI()
    app.include_router(recording_routes.router, prefix="/rec")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client, recorder


@pytest.mark.parametrize("path", ["/rec/sessions", "/rec/sessions/big"])
async def test_the_ops_page_can_list_a_big_recording(page, path):
    client, recorder = page
    in_one_piece = _big_json(recorder.config.storage_dir / "big.json")
    gaps = []
    for _ in range(3):
        longest, response = await longest_gap(client.get(path))
        gaps.append(longest)
    assert response.status_code == 200
    body = response.json()
    if path.endswith("big"):
        assert body["frame_count"] == 60_000 and body["session"]["name"] == "}, ["
    else:
        assert [s["session_id"] for s in body["sessions"]] == ["big"]
    assert min(gaps) < in_one_piece / 2, f"held {min(gaps):.3f} s of {in_one_piece:.3f} s"


async def test_all_frames_of_a_big_recording_come_without_holding_the_loop(page):
    client, recorder = page
    in_one_piece = _big_json(recorder.config.storage_dir / "big.json")
    gaps = []
    for _ in range(3):
        longest, response = await longest_gap(client.get("/rec/sessions/big?include_frames=true"))
        gaps.append(longest)
    body = json.loads(response.content)
    assert body == json.loads((recorder.config.storage_dir / "big.json").read_text())
    assert min(gaps) < in_one_piece / 2, f"held {min(gaps):.3f} s of {in_one_piece:.3f} s"


async def test_a_file_that_is_no_recording_is_left_out_and_the_others_are_listed(page):
    client, recorder = page
    folder = recorder.config.storage_dir
    (folder / "good.json").write_text(
        json.dumps({"session": {"session_id": "good"}, "frames": []}, indent=2), encoding="utf-8"
    )
    (folder / "torn.json").write_text('{"session": {"session_id": "to', encoding="utf-8")
    (folder / "list.json").write_text("[1, 2]", encoding="utf-8")
    body = (await client.get("/rec/sessions")).json()
    assert [s["session_id"] for s in body["sessions"]] == ["good"]
    assert (await client.get("/rec/sessions/good")).json()["frame_count"] == 0
    assert (await client.get("/rec/sessions/none")).status_code == 404
