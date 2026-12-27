"""The start button of the ops page: start, some seconds, stop, listed, readable, and honest.

The first test runs the real backend in simulation, in a process of its own. The others put the
readings of a sensor manager behind the same routes and take one source away at a time.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi import FastAPI

from backend.src.models.mower_data_frame import HAS_MSGPACK
from tests.integration.own_process import run_with_the_backend
from yard_perception.blind import LEFT_LENS_BLIND

COMMANDS = "Lever and blade commands"


def _picture(first: int, size: tuple[int, int] = (540, 960)) -> np.ndarray:
    """One with something to see: from ``first`` on the left to white on the right."""
    row = np.linspace(first, 255, size[1]).astype(np.uint8)
    return np.tile(row[:, None], (size[0], 1, 3))


def test_a_recording_with_the_simulated_mower(tmp_path):
    report = run_with_the_backend(__file__, tmp_path)
    started, status, stopped = (report[k] for k in ("started", "status", "stopped"))
    assert started["name"] == "back lawn" and started["frame_count"] == 0
    assert status["recording"] is True and status["frame_count"] > 5
    frames = stopped["frame_count"]
    assert frames >= 15 and stopped["end_time"] and stopped["ended_because"] is None
    [listed] = report["sessions"]["sessions"]
    assert listed["session_id"] == started["session_id"] and listed["frame_count"] == frames
    assert report["one"]["frame_count"] == frames
    assert report["inventory"]["recordings"] == 1, "the ops page counts it"

    rows = report["rows"]
    assert len(rows) == frames and [r["frame_id"] for r in rows] == list(range(frames))
    assert all(r["gps"]["latitude"] and r["gps"]["longitude"] for r in rows[-5:])
    assert all(r["imu"]["roll"] is not None for r in rows[-5:])
    assert len({r["timestamp"] for r in rows}) == frames
    # The platform is off as shipped, and the recording does not say "levers neutral" for it.
    assert {r["command"]["left"] for r in rows} == {r["action"]["steering"] for r in rows} == {None}
    assert any(line.startswith(COMMANDS) for line in stopped["missing"])
    # What is still running when the backend is stopped is saved, not lost.
    assert report["after_shutdown"] == 2


# ---- one source away at a time -------------------------------------------------------------------


def _reading(**values) -> SimpleNamespace:
    return SimpleNamespace(timestamp=datetime.now(UTC), **values)


class _Manager:
    """The caches of a sensor manager whose telemetry loop reads all the time."""

    def __init__(self) -> None:
        self.initialized = True
        self.stopped_at: datetime | None = None
        self.no_position = False
        self.imu = SimpleNamespace(status="online")
        self.tof = SimpleNamespace(status="offline", left_reading=None, right_reading=None)
        self.tof.unavailable_reason = "not fitted (config/hardware.yaml)"
        self.power = SimpleNamespace()
        self.gps = SimpleNamespace()
        self.stereo_camera = SimpleNamespace(capture_frames=self._pair, error=None)
        self.pair: dict | None = None

    async def _pair(self):
        return self.pair

    def read(self) -> None:
        """What the telemetry loop does five times a second."""
        self.gps.last_reading = (
            None
            if self.no_position
            else _reading(
                latitude=40.0,
                longitude=-75.0,
                altitude=100.0,
                rtk_status="RTK_FIXED",
                hdop=0.6,
                satellites=21,
                speed=None,
                heading=None,
            )
        )
        names = ("roll", "pitch", "yaw", "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y")
        self.imu.last_reading = _reading(
            **dict.fromkeys((*names, "gyro_z"), 1.0), calibration_status="good"
        )
        self.power.last_reading = _reading(battery_voltage=12.6, battery_current=0.4, stale=False)

    def __getattr__(self, name):
        raise AssertionError(f"the recording asks the sensor manager for {name}")


@pytest.fixture
async def page(tmp_path, monkeypatch):
    from backend.src.api.routers import recording as routes
    from backend.src.services import camera_ipc_client, perimeter_recorder
    from backend.src.services.websocket_hub import websocket_hub

    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(camera_ipc_client, "SOCKET_PATH", str(tmp_path / "no-camera.sock"))
    monkeypatch.setattr(perimeter_recorder, "_recorder_instance", None)
    manager = _Manager()
    manager.read()

    async def ensure():
        return manager

    monkeypatch.setattr(websocket_hub, "_ensure_sensor_manager", ensure)

    async def telemetry_loop():
        while True:
            if manager.stopped_at is None:
                manager.read()
            await asyncio.sleep(0.05)

    reading = asyncio.create_task(telemetry_loop())
    app = FastAPI()
    app.include_router(routes.router, prefix="/rec")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield SimpleNamespace(
            http=client,
            manager=manager,
            recorder=perimeter_recorder.get_perimeter_recorder,
            module=perimeter_recorder,
            folder=tmp_path / "recordings",
        )
    recorder = perimeter_recorder.get_perimeter_recorder()
    if recorder.state != "idle":
        await recorder.stop_recording()
    reading.cancel()


async def _start(page, name: str = "run") -> dict:
    answer = await page.http.post("/rec/start", json={"name": name})
    assert answer.status_code == 200, answer.text
    return answer.json()


async def _stop(page) -> tuple[dict, list[dict]]:
    answer = await page.http.post("/rec/stop")
    assert answer.status_code == 200, answer.text
    session = answer.json()
    whole = await page.http.get(f"/rec/sessions/{session['session_id']}?include_frames=true")
    return session, whole.json()["frames"]


def _about(lines: list[str], what: str) -> list[str]:
    return [line for line in lines if line.startswith(what)]


async def test_without_a_position_the_recording_runs_and_says_so(page):
    page.manager.no_position = True
    page.manager.read()
    started = await _start(page)
    assert _about(started["missing"], "Position"), "said at once, not after an hour of driving"
    await asyncio.sleep(0.5)
    session, frames = await _stop(page)
    [line] = _about(session["missing"], "Position")
    assert "all" in line and str(len(frames)) in line
    for frame in frames:
        gps = frame["gps"]
        assert (gps["latitude"], gps["longitude"], gps["speed_mps"], gps["heading"]) == (None,) * 4
    assert session["total_distance_m"] == 0.0
    assert not _about(session["missing"], "IMU") and not _about(session["missing"], "Battery")


async def test_a_position_that_goes_in_the_middle_is_counted(page):
    await _start(page)
    await asyncio.sleep(0.5)
    page.manager.no_position = True
    await asyncio.sleep(0.5)
    session, frames = await _stop(page)
    gone = [f for f in frames if f["gps"]["latitude"] is None]
    assert 0 < len(gone) < len(frames)
    assert f"{len(gone)} of {len(frames)}" in _about(session["missing"], "Position")[0]
    # The receiver gave a position but no speed and no heading: that is no standstill, no north.
    assert frames[0]["gps"]["speed_mps"] is None and frames[0]["gps"]["heading"] is None


async def test_readings_nobody_refreshes_any_more_are_not_recorded_as_new(page, monkeypatch):
    from backend.src.services import recording_sources

    monkeypatch.setattr(recording_sources, "READING_MAX_AGE_S", 0.2)
    await _start(page)
    page.manager.stopped_at = datetime.now(UTC)
    await asyncio.sleep(0.8)
    session, frames = await _stop(page)
    assert frames[0]["gps"]["latitude"] == 40.0 and frames[-1]["gps"]["latitude"] is None
    assert frames[-1]["imu"]["roll"] is None and frames[-1]["power"]["battery_voltage"] is None
    assert {line.split(":")[0] for line in session["missing"]} >= {"Position", "IMU", "Battery"}


async def test_an_absent_range_sensor_is_named_with_its_reason(page):
    started = await _start(page)
    assert "not fitted" in _about(started["missing"], "Range sensors")[0]


async def test_without_the_camera_service_the_rest_is_recorded(page, monkeypatch):
    monkeypatch.setattr(page.module, "PICTURES_KEPT", True)
    page.manager.stereo_camera.error = "The camera service is not running or cannot be reached."
    started = await _start(page)
    for camera in ("Stereo camera", "Pi Camera"):
        assert "camera service is not running" in _about(started["missing"], camera)[0]
    await asyncio.sleep(0.3)
    _, frames = await _stop(page)
    assert frames and frames[-1]["gps"]["latitude"] == 40.0


async def test_a_covered_lens_is_said_at_the_start_and_gives_no_pictures(page, monkeypatch):
    pytest.importorskip("cv2", reason="the recorder scales the pictures with OpenCV")
    from backend.src.services import recording_sources

    monkeypatch.setattr(page.module, "PICTURES_KEPT", True)
    monkeypatch.setattr(recording_sources, "_CAMERA_PAUSE_S", 0.0)
    page.manager.pair = {"left": np.full((540, 960, 3), 3, np.uint8), "right": _picture(0)}
    started = await _start(page)
    assert _about(started["missing"], "Stereo camera") == [f"Stereo camera: {LEFT_LENS_BLIND}"]
    await asyncio.sleep(0.4)
    page.manager.pair = {"left": _picture(0), "right": _picture(0)}  # the cover is off
    await asyncio.sleep(0.4)
    session, frames = await _stop(page)
    blind = [f for f in frames if f.get("stereo_left_shape") is None]
    assert 0 < len(blind) < len(frames)
    [line] = _about(session["missing"], "Stereo camera")
    assert f"{len(blind)} of {len(frames)}" in line and LEFT_LENS_BLIND in line


async def test_where_pictures_cannot_be_kept_none_are_fetched_and_it_is_said(page, monkeypatch):
    monkeypatch.setattr(page.module, "PICTURES_KEPT", False)

    async def never():
        raise AssertionError("a picture was fetched")

    page.manager.stereo_camera.capture_frames = never
    started = await _start(page)
    assert "msgpack" in _about(started["missing"], "Pictures")[0]
    assert not _about(started["missing"], "Stereo camera")


@pytest.mark.skipif(not HAS_MSGPACK, reason="pictures need msgpack")
async def test_the_thor_can_read_the_pictures_and_the_page_shows_their_shape(page):
    """Read as the training on the Thor reads it: one ``msgpack.unpack`` of the whole file."""
    pytest.importorskip("cv2", reason="the recorder scales the pictures with OpenCV")
    import msgpack

    async def pair():
        return {"left": _picture(7, (960, 1280)), "right": _picture(9, (960, 1280))}

    page.manager.stereo_camera.capture_frames = pair
    await _start(page)
    await asyncio.sleep(0.4)
    session, shown = await _stop(page)
    with open(session["data_file"], "rb") as handle:
        document = msgpack.unpack(handle, raw=False)
    assert document["session"]["frame_count"] == len(document["frames"]) == len(shown)
    left, right = (document["frames"][-1][eye] for eye in ("stereo_left", "stereo_right"))
    assert left.shape == right.shape == (540, 960, 3) and (left[0, 0, 0], right[0, 0, 0]) == (7, 9)
    assert shown[-1]["stereo_left_shape"] == [540, 960, 3]
    assert not _about(session["missing"], "Stereo camera")


async def test_the_frames_go_to_the_disk_and_not_into_memory(page, monkeypatch):
    """A pair of raw pictures is 3 MB. The backend's unit is killed at 512 MB."""
    monkeypatch.setattr(page.module, "PICTURES_KEPT", True)
    eye = _picture(0)

    async def pair():
        return {"left": eye.copy(), "right": eye.copy()}

    page.manager.stereo_camera.capture_frames = pair
    await _start(page)
    page.recorder()._capture_interval = 0.0
    tracemalloc.start()
    try:
        async with asyncio.timeout(30):
            while page.recorder().frame_count < 60:
                await asyncio.sleep(0.02)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 40e6, f"{peak / 1e6:.0f} MB held for 60 pairs"


async def test_a_low_disk_refuses_the_start_and_ends_a_running_one_whole(page, monkeypatch):
    free = [0]
    monkeypatch.setattr(page.module, "_free_bytes", lambda folder: free[0])
    refused = await page.http.post("/rec/start", json={"name": "run"})
    assert refused.status_code == 400 and "disk" in refused.json()["detail"]
    free[0] = page.module.MIN_FREE_BYTES + 1
    await _start(page)
    await asyncio.sleep(0.4)
    free[0] = page.module.MIN_FREE_BYTES - 1
    async with asyncio.timeout(5):
        while page.recorder().state != "idle":
            await asyncio.sleep(0.02)
    [session] = (await page.http.get("/rec/sessions")).json()["sessions"]
    assert "disk" in session["ended_because"] and session["frame_count"] > 0
    assert (await page.http.post("/rec/stop")).status_code == 400


async def test_a_disk_that_fails_is_reported_and_leaves_the_button_working(page, monkeypatch):
    await _start(page)
    await asyncio.sleep(0.2)

    def broken(self, session):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(page.module.SessionFile, "finish", broken)
    answer = await page.http.post("/rec/stop")
    assert answer.status_code == 500 and "Input/output error" in answer.json()["detail"]
    monkeypatch.undo()
    assert page.recorder().state == "idle"


async def test_recording_gives_the_ai_drive_loop_nothing_it_did_not_have(page):
    """That loop builds its frames with the same object. Without sensors it drives nothing, and
    pressing "record" is no decision to let it."""
    from backend.src.services.ai_inference_service import missing_model_input

    recorder = page.recorder()
    before = await recorder.capture_frame()
    await _start(page)
    await asyncio.sleep(0.2)
    during = await recorder.capture_frame()
    assert missing_model_input(before) == missing_model_input(during) == "IMU not reading"
    assert (during.gps.latitude, during.action.steering) == (0.0, 0.0), "as it always was"


def _a_tractor(monkeypatch, enabled: bool = True):
    """The one tractor service the backend has, simulated."""
    from backend.src.services import tractor_service

    tractor = tractor_service.TractorControlService(config={"enabled": enabled})
    tractor.attach_peer_link(lambda: None)  # the second controller is heard
    monkeypatch.setattr(tractor_service, "_tractor_service", tractor)
    return tractor


async def test_each_frame_has_the_last_command_and_its_age(page, monkeypatch):
    tractor = _a_tractor(monkeypatch)
    seen_by_a_capture = []
    tractor.on_change = lambda *event: seen_by_a_capture.append(event)
    started = await _start(page)
    assert "nothing has been commanded" in _about(started["missing"], COMMANDS)[0]
    await asyncio.sleep(0.3)
    tractor.authorize()
    moved = await tractor.set_levers(0.4, 0.2, source="operator", duration_ms=5000)
    assert moved["status"] == "ok", moved
    await asyncio.sleep(0.5)
    session, frames = await _stop(page)
    names = {"left", "right", "throttle", "blade", "source", "authorized", "age_s"}
    assert all(set(f["command"]) == names for f in frames)
    assert set(frames[0]["command"].values()) == {None}, "not yet: no lever at neutral is claimed"
    after = [f["command"] for f in frames if f["command"]["left"] is not None]
    assert 0 < len(after) < len(frames)
    assert after[-1]["source"] == "operator" and after[-1]["authorized"] is True
    assert (after[-1]["left"], after[-1]["right"], after[-1]["blade"]) == (
        tractor.state.left_lever,
        tractor.state.right_lever,
        False,
    )
    ages = [c["age_s"] for c in after]
    assert ages == sorted(ages) and 0.0 <= ages[0] < 0.3 < ages[-1] < 2.0
    assert f"{len(frames) - len(after)} of {len(frames)}" in _about(session["missing"], COMMANDS)[0]
    assert seen_by_a_capture, "a capture that runs at the same time still gets every command"


async def test_a_tractor_platform_that_is_off_has_no_commands(page, monkeypatch):
    _a_tractor(monkeypatch, enabled=False)
    started = await _start(page)
    assert "platform is off" in _about(started["missing"], COMMANDS)[0]
    await asyncio.sleep(0.2)
    _, frames = await _stop(page)
    assert {value for f in frames for value in f["command"].values()} == {None}


async def test_a_second_start_and_a_stop_without_a_start_are_refused(page):
    assert (await page.http.post("/rec/stop")).status_code == 400
    await _start(page)
    second = await page.http.post("/rec/start", json={"name": "again"})
    assert second.status_code == 400 and "Already recording" in second.json()["detail"]


async def test_without_a_sensor_manager_the_start_says_what_is_missing(page, monkeypatch):
    from backend.src.services.websocket_hub import websocket_hub

    async def fails():
        raise RuntimeError("no bus")

    monkeypatch.setattr(websocket_hub, "_ensure_sensor_manager", fails)
    started = await _start(page)
    assert _about(started["missing"], "Sensors") and _about(started["missing"], COMMANDS)


# ---- in the process of its own -------------------------------------------------------------------


async def _main() -> None:
    from backend.src.main import app

    report: dict = {}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test/api/v2") as client:

        async def call(method: str, path: str, **kwargs):
            answer = await client.request(method, path, **kwargs)
            assert answer.status_code == 200, (path, answer.status_code, answer.text)
            return answer.json()

        async with app.router.lifespan_context(app):
            await asyncio.sleep(0.5)
            report["started"] = await call("POST", "/recording/start", json={"name": "back lawn"})
            await asyncio.sleep(3)
            report["status"] = await call("GET", "/recording/status")
            report["stopped"] = await call("POST", "/recording/stop")
            report["sessions"] = await call("GET", "/recording/sessions")
            one = f"/recording/sessions/{report['started']['session_id']}"
            report["one"] = await call("GET", one)
            report["rows"] = (await call("GET", one + "?include_frames=true"))["frames"]
            report["inventory"] = (await call("GET", "/ops/inventory"))["datasets"]
            await call("POST", "/recording/start", json={"name": "still running"})
            await asyncio.sleep(0.5)
        report["after_shutdown"] = len(
            [p for p in Path("data/recordings").iterdir() if p.suffix in (".json", ".msgpack")]
        )
    Path("report.json").write_text(json.dumps(report))


if __name__ == "__main__":
    asyncio.run(_main())
    sys.stdout.flush()
    os._exit(0)
