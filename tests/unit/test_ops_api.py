"""The ops inventory and the one privileged action.

Three properties matter more than the shape of the JSON: the inventory must render on a host with
nothing deployed (the shipped Pi has no stereo calibration and no Thor), ``POST /backup`` must
refuse unless the deployment opted in - it runs a root-owned script - and no request may hold the
event loop, because the tilt cutoff and the deadman run on it.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import mmap
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import httpx
import pytest
import uvloop
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.api.routers import ops as ops_module
from backend.src.safety.tractor_safety_monitor import TractorSafetyMonitor
from tests.unit.loop_gap import longest_gap

#: What ``scripts/stereo_geometry.py`` writes: the camera's measured geometry.
DETECTIONS = "detections: {hfov_deg: 66.0, vfov_deg: 52.0, height_m: 1.5, pitch_down_deg: 25.0}\n"


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(ops_module.router, prefix="/api/v2/ops")
    return app


@pytest.fixture
def client(tmp_path: Path, monkeypatch):
    """A client whose config/data/repo roots are all inside the test's tmp dir."""
    config = tmp_path / "config"
    data = tmp_path / "data"
    config.mkdir()
    data.mkdir()
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(config))
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(data))
    monkeypatch.delenv(ops_module.PRIVILEGED_ENV, raising=False)
    monkeypatch.setattr(ops_module, "_repo_root", lambda: tmp_path)
    return TestClient(_app()), tmp_path, config, data


def test_the_inventory_renders_with_nothing_deployed(client, monkeypatch):
    http, root, config, data = client
    monkeypatch.setenv("LAWNBERRY_DETECTOR_HEF", str(root / "absent.hef"))

    body = http.get("/api/v2/ops/inventory").json()

    pi = next(model for model in body["models"] if model["host"] == "pi5")
    assert pi["state"] == "missing" and pi["present"] is False
    assert "does not exist" in pi["detail"]
    alta = next(model for model in body["models"] if model["host"] == "alta")
    assert alta["state"] == "not readable"
    assert body["calibration"]["present"] is False
    assert "stereo_calibrate.py" in body["calibration"]["detail"]
    assert body["datasets"]["recordings"] == 0
    assert body["backup"]["privileged"] is False


def test_a_deployed_hef_is_reported_with_its_sidecar(client, monkeypatch):
    http, root, config, data = client
    hef = root / "hailo" / "models" / "yolo26s_yard1.hef"
    hef.parent.mkdir(parents=True)
    hef.write_bytes(b"hef-bytes")
    (hef.parent / "yolo26s_yard1.json").write_text(
        json.dumps(
            {
                "schema": "lawnberry-detector/1",
                "arch": "yolo26",
                "input_size": 640,
                "class_names": ["person", "trash", "stump"],
                "tag": "yolo26s_yard1",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("LAWNBERRY_DETECTOR_HEF", str(hef))

    pi = next(
        model
        for model in http.get("/api/v2/ops/inventory").json()["models"]
        if model["host"] == "pi5"
    )
    assert pi["state"] == "deployed"
    assert pi["model"] == "yolo26s_yard1"
    assert pi["classes"] == 3
    assert len(pi["sha256"]) == 64


def test_a_hef_without_a_sidecar_says_so(client, monkeypatch):
    http, root, config, data = client
    hef = root / "detector.hef"
    hef.write_bytes(b"hef-bytes")
    monkeypatch.setenv("LAWNBERRY_DETECTOR_HEF", str(hef))
    pi = next(
        model
        for model in http.get("/api/v2/ops/inventory").json()["models"]
        if model["host"] == "pi5"
    )
    assert pi["state"] == "no sidecar"
    assert "not usable" in pi["detail"]


def test_the_calibration_block_reads_the_file_and_the_mount(client):
    http, root, config, data = client
    (config / "stereo_calibration.yaml").write_text(
        yaml.safe_dump({"rms": 0.31, "baseline_m": 0.0601, "created_at": "2026-12-10T09:00:00Z"}),
        encoding="utf-8",
    )
    (config / "stereo.yaml").write_text(
        yaml.safe_dump({"mount": {"height_m": 0.62, "pitch_down_deg": 14.5}}), encoding="utf-8"
    )

    calibration = http.get("/api/v2/ops/inventory").json()["calibration"]

    assert calibration["present"] is True
    assert calibration["rms"] == pytest.approx(0.31)
    assert calibration["mount"] == {"height_m": 0.62, "pitch_down_deg": 14.5}


def test_calibration_check_needs_all_four_conditions(client):
    http, root, config, data = client
    first = http.post("/api/v2/ops/calibration/check").json()
    assert first["ready"] is False
    assert "no calibration file" in first["problems"]
    assert "front edge is not measured" in " ".join(first["problems"])
    assert "camera geometry not measured" in " ".join(first["problems"])

    (config / "stereo_calibration.yaml").write_text(
        yaml.safe_dump({"rms": 0.31, "baseline_m": 0.06}), encoding="utf-8"
    )
    (config / "thor_link.yaml").write_text(DETECTIONS, encoding="utf-8")
    _write_mount(config, front_edge_m=2.1)
    ready = http.post("/api/v2/ops/calibration/check").json()
    assert ready["ready"] is True and ready["problems"] == []

    # A poor calibration is not usable, whatever else is in place.
    (config / "stereo_calibration.yaml").write_text(
        yaml.safe_dump({"rms": 0.9, "baseline_m": 0.06}), encoding="utf-8"
    )
    poor = http.post("/api/v2/ops/calibration/check").json()
    assert poor["ready"] is False
    assert "above 0.5" in " ".join(poor["problems"])


def _write_mount(config: Path, **mount) -> None:
    (config / "stereo.yaml").write_text(
        yaml.safe_dump({"mount": {"height_m": 1.5, "pitch_down_deg": 25.0, **mount}}),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    "mount",
    [{}, {"front_edge_m": None}, {"front_edge": 2.1}, {"front_edge_m": 0.0}],
    ids=["left out", "null", "misspelled", "outside the range"],
)
def test_the_layer_is_not_ready_while_the_guard_has_no_front_edge(client, mount):
    """Without it the guard gives no verdict, so "ready" would promise a stop that never comes."""
    http, root, config, data = client
    (config / "stereo_calibration.yaml").write_text(
        yaml.safe_dump({"rms": 0.31, "baseline_m": 0.06}), encoding="utf-8"
    )
    (config / "thor_link.yaml").write_text(DETECTIONS, encoding="utf-8")
    _write_mount(config, **mount)
    body = http.post("/api/v2/ops/calibration/check").json()
    assert body["ready"] is False
    assert len(body["problems"]) == 1
    assert "front edge is not measured" in body["problems"][0]
    assert "mount.front_edge_m" in body["problems"][0]


def test_a_commented_detections_block_is_not_active(client):
    http, root, config, data = client
    (config / "stereo_calibration.yaml").write_text(
        yaml.safe_dump({"rms": 0.2, "baseline_m": 0.06}), encoding="utf-8"
    )
    (config / "thor_link.yaml").write_text("# detections:\n#   hfov_deg: 60.0\n", encoding="utf-8")
    body = http.post("/api/v2/ops/calibration/check").json()
    assert body["ready"] is False
    assert body["detections_active"] is False


@pytest.mark.parametrize(
    ("local", "why"),
    [
        ("thor_hots: 10.0.0.5\n", "thor_link.local.yaml: thor_hots: Extra inputs"),
        ("detections: {vfov_deg: null}\n", "camera geometry not measured (vfov_deg null"),
    ],
    ids=["refused by the link", "half measured"],
)
def test_the_layer_is_not_ready_when_no_detection_would_go_up(client, local, why):
    http, root, config, data = client
    (config / "stereo_calibration.yaml").write_text(
        yaml.safe_dump({"rms": 0.31, "baseline_m": 0.06}), encoding="utf-8"
    )
    _write_mount(config, front_edge_m=2.1)
    (config / "thor_link.yaml").write_text(DETECTIONS, encoding="utf-8")
    (config / "thor_link.local.yaml").write_text(local, encoding="utf-8")

    body = http.post("/api/v2/ops/calibration/check").json()

    assert (body["ready"], body["detections_active"]) == (False, False)
    (problem,) = body["problems"]
    assert why in problem


def test_this_mowers_local_files_are_judged_over_the_tracked_ones(client):
    """stereo_geometry.py writes the local files: the page shows and judges those."""
    http, root, config, data = client
    (config / "stereo_calibration.yaml").write_text(
        yaml.safe_dump({"rms": 0.31, "baseline_m": 0.06}), encoding="utf-8"
    )
    _write_mount(config, front_edge_m=None)
    (config / "stereo.local.yaml").write_text("mount:\n  front_edge_m: 2.1\n")
    (config / "thor_link.local.yaml").write_text(DETECTIONS)

    body = http.post("/api/v2/ops/calibration/check").json()
    assert body["ready"] is True, body["problems"]
    assert body["calibration"]["mount"] == {
        "height_m": 1.5,
        "pitch_down_deg": 25.0,
        "front_edge_m": 2.1,
    }

    # A local file that is not used counts as a problem, and the tracked mount shows.
    (config / "stereo.local.yaml").write_text("mount:\n  front_edge_m: 2.1\nguard: {}\n")
    refused = http.post("/api/v2/ops/calibration/check").json()
    assert refused["ready"] is False
    assert any("stereo.local.yaml" in problem for problem in refused["problems"])
    assert refused["calibration"]["mount"]["front_edge_m"] is None


def test_the_dataset_counts_are_read_from_the_data_dir(client):
    http, root, config, data = client
    (data / "recordings").mkdir()
    (data / "recordings" / "session_a.msgpack").write_bytes(b"x")
    (data / "recordings" / "session_b.msgpack").write_bytes(b"x")
    (data / "captures" / "yard1").mkdir(parents=True)
    (data / "captures" / "yard1" / "manifest.json").write_text("{}", encoding="utf-8")

    datasets = http.get("/api/v2/ops/inventory").json()["datasets"]
    assert datasets["recordings"] == 2
    assert datasets["captures"] == 1
    assert datasets["newest_recording_at"] is not None


def test_the_page_counts_backups_and_nothing_else_in_their_folder(client):
    http, root, config, data = client
    backups = root / "backups"
    (backups / "restore-pre-20261224_120000").mkdir(parents=True)  # the newest thing there
    for day in (22, 23):
        archive = backups / f"lawnberry-backup-202612{day}_031500.tar.gz"
        archive.write_bytes(b"x")
        archive.with_name(archive.name + ".sha256").write_text("x", encoding="utf-8")
        os.utime(archive, (1_798_000_000 + day, 1_798_000_000 + day))

    backup = http.get("/api/v2/ops/inventory").json()["backup"]
    assert backup["count"] == 2
    assert datetime.fromisoformat(backup["newest_at"]).timestamp() == 1_798_000_023


def test_backup_is_refused_without_the_opt_in(client):
    http, root, config, data = client
    (root / "scripts").mkdir()
    (root / "scripts" / "backup_system.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    response = http.post("/api/v2/ops/backup")

    assert response.status_code == 403
    assert response.json()["detail"] == "OPS_ALLOW_PRIVILEGED is not enabled"
    assert not (root / "backups").exists()


def test_backup_runs_when_the_deployment_opts_in(client, monkeypatch):
    http, root, config, data = client
    monkeypatch.setenv(ops_module.PRIVILEGED_ENV, "1")
    (root / "scripts").mkdir()
    (root / "scripts" / "backup_system.sh").write_text(
        "#!/bin/sh\necho 'backup complete'\nexit 0\n", encoding="utf-8"
    )

    body = http.post("/api/v2/ops/backup").json()

    assert body == {"ok": True, "exit": 0, "last_line": "backup complete"}


def test_a_failing_backup_is_reported_not_hidden(client, monkeypatch):
    http, root, config, data = client
    monkeypatch.setenv(ops_module.PRIVILEGED_ENV, "1")
    (root / "scripts").mkdir()
    (root / "scripts" / "backup_system.sh").write_text(
        "#!/bin/sh\necho 'disk full' >&2\nexit 3\n", encoding="utf-8"
    )

    body = http.post("/api/v2/ops/backup").json()

    assert body["ok"] is False and body["exit"] == 3
    assert body["last_line"] == "disk full"


def test_a_missing_backup_script_is_a_503(client, monkeypatch):
    http, root, config, data = client
    monkeypatch.setenv(ops_module.PRIVILEGED_ENV, "1")
    response = http.post("/api/v2/ops/backup")
    assert response.status_code == 503
    assert "does not exist" in response.json()["detail"]


# ------------------------------------------------------------------ the event loop keeps turning


def _longest_gap(method: str, path: str) -> tuple[float, httpx.Response]:
    """The longest time the event loop stood still during one request, and the answer.

    On uvloop, as deployed (uvicorn[standard] picks it): there a process started from the loop
    stalls it for as long as copying the backend's page tables takes.
    """

    async def measure() -> tuple[float, httpx.Response]:
        transport = httpx.ASGITransport(app=_app())
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            return await longest_gap(http.request(method, path))

    loop = uvloop.new_event_loop()
    try:
        return loop.run_until_complete(measure())
    finally:
        loop.close()


def test_a_60_mb_model_does_not_hold_up_the_tilt_check(client, monkeypatch):
    http, root, config, data = client
    hef = root / "detector.hef"
    hef.touch()
    os.truncate(hef, 60_000_000)
    monkeypatch.setenv("LAWNBERRY_DETECTOR_HEF", str(hef))
    started = time.perf_counter()
    digest = hashlib.sha256(hef.read_bytes()).hexdigest()
    hashing_s = time.perf_counter() - started
    tilt_period_s = inspect.signature(TractorSafetyMonitor).parameters["poll_interval_s"].default

    # The best of five: a loop that does the work itself stands still in every one, a busy test
    # machine does not. Half the hashing time keeps the test sharp on a fast processor.
    measured = [_longest_gap("GET", "/api/v2/ops/inventory") for _ in range(5)]

    assert all(response.json()["models"][0]["sha256"] == digest for _, response in measured)
    longest = min(gap for gap, _ in measured)
    assert longest < min(tilt_period_s, hashing_s / 2), f"the loop stood still {longest:.3f} s"


def _slow_file(path: Path, *, first_s: float, then_s: float) -> None:
    """A file whose disk answers late: opening a pipe waits until its other end is open."""
    os.mkfifo(path)

    def answer() -> None:
        time.sleep(first_s)
        while True:
            path.write_text("mount: {height_m: 0.62}\n", encoding="utf-8")
            time.sleep(then_s)

    threading.Thread(target=answer, daemon=True).start()


@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "/api/v2/ops/inventory"), ("POST", "/api/v2/ops/calibration/check")],
)
def test_a_disk_that_answers_late_does_not_stop_the_loop(client, method, path):
    http, root, config, data = client
    _slow_file(config / "stereo.yaml", first_s=0.4, then_s=0.4)

    longest, response = _longest_gap(method, path)

    assert response.json()["calibration"]["mount"] == {"height_m": 0.62}
    assert longest < 0.2, f"the loop stood still {longest:.3f} s"


@pytest.mark.parametrize(
    ("method", "path"), [("GET", "/api/v2/ops/inventory"), ("POST", "/api/v2/ops/backup")]
)
def test_starting_a_command_does_not_hold_up_the_loop(client, monkeypatch, method, path):
    http, root, config, data = client
    monkeypatch.setenv(ops_module.PRIVILEGED_ENV, "1")
    (root / "scripts").mkdir()
    (root / "scripts" / "backup_system.sh").write_text("echo done\n", encoding="utf-8")
    # A fork takes as long as the process is large; 500 MB in small pages make it show.
    size = 500 << 20
    with mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as ballast:
        ballast.madvise(mmap.MADV_NOHUGEPAGE)
        for page in range(0, size, mmap.PAGESIZE):
            ballast[page] = 1
        started = time.perf_counter()
        child = os.fork()
        if child == 0:
            os._exit(0)
        fork_s = time.perf_counter() - started
        os.waitpid(child, 0)
        measured = [_longest_gap(method, path) for _ in range(5)]

    assert {response.status_code for _, response in measured} == {200}
    longest = min(gap for gap, _ in measured)
    assert longest < fork_s / 2, f"the loop stood still {longest:.3f} s, a fork takes {fork_s:.3f}"


def test_a_backup_that_does_not_end_is_a_503(client, monkeypatch):
    http, root, config, data = client
    monkeypatch.setenv(ops_module.PRIVILEGED_ENV, "1")
    monkeypatch.setattr(ops_module, "BACKUP_TIMEOUT_S", 0.3)
    (root / "scripts").mkdir()
    (root / "scripts" / "backup_system.sh").write_text("exec sleep 60\n", encoding="utf-8")
    response = http.post("/api/v2/ops/backup")
    assert response.status_code == 503
    assert "did not end" in response.json()["detail"]


async def test_a_running_backup_ends_with_its_request(client, monkeypatch):
    """The backend ends its requests when it is stopped; a backup takes minutes."""
    http, root, config, data = client
    monkeypatch.setenv(ops_module.PRIVILEGED_ENV, "1")
    (root / "scripts").mkdir()
    (root / "scripts" / "backup_system.sh").write_text(
        f"echo $$ > {root}/pid.part && mv {root}/pid.part {root}/pid\nexec sleep 60\n",
        encoding="utf-8",
    )
    transport = httpx.ASGITransport(app=_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as page:
        request = asyncio.create_task(page.post("/api/v2/ops/backup"))
        async with asyncio.timeout(10):
            while not (root / "pid").exists():
                await asyncio.sleep(0.01)
            # Meanwhile the inventory still answers.
            assert (await page.get("/api/v2/ops/inventory")).status_code == 200
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)

    running = Path(f"/proc/{(root / 'pid').read_text().strip()}/stat")
    async with asyncio.timeout(5):
        while running.exists() and running.read_text().split(")")[1].split()[0] != "Z":
            await asyncio.sleep(0.01)


async def test_waiting_inventories_leave_the_shared_threads_free(client):
    """The controller-link latch and the servo board's restart use the loop's shared threads."""
    http, root, config, data = client
    _slow_file(config / "stereo.yaml", first_s=2.0, then_s=0.002)
    transport = httpx.ASGITransport(app=_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as page:
        waiting = [asyncio.create_task(page.get("/api/v2/ops/inventory")) for _ in range(40)]
        await asyncio.sleep(0.2)
        assert await asyncio.wait_for(asyncio.to_thread(lambda: "free"), 1.0) == "free"
        answers = await asyncio.gather(*waiting)
    assert {answer.status_code for answer in answers} == {200}
