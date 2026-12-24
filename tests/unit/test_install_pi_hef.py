"""The Pi HEF installer: it must refuse before it can half-swap a detector.

The script is the difference between "the model file is on the Pi" and "the camera service is
running it". Every refusal below is a state where continuing would leave the mower with a
detector that cannot see, so each one exits 2 with the reason named.
"""

from __future__ import annotations

import http.server
import json
import subprocess
import threading
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "install_pi_hef.sh"


def _run(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )


def _sidecar(tmp_path: Path, names: list[str]) -> Path:
    path = tmp_path / "yolo26s_yard1.json"
    path.write_text(json.dumps({"lawnberry-detector/1": {}, "class_names": names}), "utf-8")
    return path


def test_help_names_the_flag_and_exits_zero():
    result = _run("--help")
    assert result.returncode == 0
    assert "--hef" in result.stdout


def test_no_hef_is_a_usage_error():
    result = _run()
    assert result.returncode == 1
    assert "--hef is required" in result.stderr


def test_a_missing_hef_is_refused_by_name(tmp_path):
    result = _run("--hef", str(tmp_path / "absent.hef"), "--dry-run")
    assert result.returncode == 2
    assert "absent.hef does not exist" in result.stderr


def test_a_sidecar_without_class_names_is_refused(tmp_path):
    hef = tmp_path / "yolo26s_yard1.hef"
    hef.write_bytes(b"not really a hef")
    sidecar = tmp_path / "yolo26s_yard1.json"
    sidecar.write_text(json.dumps({"lawnberry-detector/1": {}}), "utf-8")

    result = _run("--hef", str(hef), "--dry-run")

    assert result.returncode == 2
    assert "no class_names" in result.stderr


def test_a_dry_run_prints_the_destination_and_the_link_without_touching_anything(tmp_path):
    hef = tmp_path / "yolo26s_yard1.hef"
    hef.write_bytes(b"not really a hef")
    sidecar = _sidecar(tmp_path, ["person", "trash", "stump"])
    data_dir = tmp_path / "data"

    result = _run(
        "--hef",
        str(hef),
        "--json",
        str(sidecar),
        "--dry-run",
        env={"PATH": "/usr/bin:/bin", "LAWNBERRY_DATA_DIR": str(data_dir)},
    )

    assert result.returncode == 0, result.stderr
    assert "3 classes" in result.stdout
    assert f"{data_dir}/hailo/models/yolo26s_yard1.hef" in result.stdout
    assert "would run: ln -sfn models/yolo26s_yard1.hef" in result.stdout
    assert "would poll" in result.stdout
    # The model name the API reports comes from the sidecar's tag, so that is what is compared.
    assert "expecting the Hailo to report model: yolo26s_yard1" in result.stdout
    assert not (data_dir / "hailo").exists(), "a dry run must not create anything"


def test_a_sidecar_whose_confidences_nobody_measured_gets_a_warning(tmp_path):
    hef = tmp_path / "yolo26s_yard1.hef"
    hef.write_bytes(b"not really a hef")
    sidecar = _sidecar(tmp_path, ["person"])

    unmeasured = _run("--hef", str(hef), "--dry-run")
    sidecar.write_text(json.dumps({"class_names": ["person"], "logit_offset": 0}), "utf-8")
    measured = _run("--hef", str(hef), "--dry-run")

    assert unmeasured.returncode == measured.returncode == 0
    assert "the sidecar has no logit_offset" in unmeasured.stderr
    assert measured.stderr == ""


def test_a_failed_restart_restores_the_previous_link(tmp_path):
    """`set -e` must not leave a swapped detector behind: a service that will not start is a
    rollback, not an exit."""
    data = tmp_path / "data"
    hailo = data / "hailo"
    hailo.mkdir(parents=True)
    (hailo / "old.hef").write_bytes(b"old")
    (hailo / "old.json").write_text(json.dumps({"tag": "old-model", "class_names": ["a"]}), "utf-8")
    link = hailo / "detector.hef"
    link.symlink_to("old.hef")

    hef = tmp_path / "new.hef"
    hef.write_bytes(b"new")
    sidecar = tmp_path / "new.json"
    sidecar.write_text(json.dumps({"tag": "new-model", "class_names": ["a"]}), "utf-8")

    # A sudo that always refuses, so the restart fails the way it would on a host without a grant.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_sudo = bin_dir / "sudo"
    fake_sudo.write_text("#!/bin/sh\nexit 1\n", "utf-8")
    fake_sudo.chmod(0o755)

    result = subprocess.run(
        ["bash", str(SCRIPT), "--hef", str(hef), "--json", str(sidecar)],
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "LAWNBERRY_DATA_DIR": str(data),
            "LAWNBERRY_CONFIRM_S": "2",
        },
    )

    assert result.returncode == 2, result.stdout + result.stderr
    assert "did not restart" in result.stderr
    assert link.is_symlink()
    assert link.readlink() == Path("old.hef"), "the previous detector must be back"


@pytest.fixture
def older_pi(tmp_path):
    """A Pi whose decoder knows only ``lawnberry-detector/1``: ``install(**sidecar)`` on it.

    The API answers as the backend does, from the sidecar beside the HEF the link points at.
    """
    hailo = tmp_path / "data" / "hailo"
    hailo.mkdir(parents=True)
    (hailo / "old.hef").write_bytes(b"old")
    (hailo / "old.json").write_text(
        json.dumps({"schema": "lawnberry-detector/1", "tag": "old-model"}), "utf-8"
    )
    link = hailo / "detector.hef"
    link.symlink_to("old.hef")

    class Api(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            spec = json.loads(link.resolve().with_suffix(".json").read_text("utf-8"))
            entry = {"id": "hailo", "model": spec["tag"], "error": None}
            if (schema := spec["schema"]) != "lawnberry-detector/1":
                entry.update(model=None, error=f"schema {schema!r} != 'lawnberry-detector/1'")
            body = json.dumps({"detectors": [entry]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Api)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake_sudo = tmp_path / "bin" / "sudo"
    fake_sudo.parent.mkdir()
    fake_sudo.write_text("#!/bin/sh\nexit 0\n", "utf-8")
    fake_sudo.chmod(0o755)

    def install(**sidecar):
        (tmp_path / "new.hef").write_bytes(b"new")
        spec = {"tag": "new-model", "class_names": ["person"], **sidecar}
        (tmp_path / "new.json").write_text(json.dumps(spec), "utf-8")
        env = {
            "PATH": f"{fake_sudo.parent}:/usr/bin:/bin",
            "LAWNBERRY_DATA_DIR": str(tmp_path / "data"),
            "LAWNBERRY_API": f"http://127.0.0.1:{server.server_port}",
            "LAWNBERRY_CONFIRM_S": "1",
        }
        return _run("--hef", str(tmp_path / "new.hef"), env=env), link

    yield install
    server.shutdown()
    server.server_close()


def test_a_corrected_model_is_rolled_back_on_a_pi_that_would_drop_the_correction(older_pi):
    result, link = older_pi(schema="lawnberry-detector/2", logit_offset=1.07)

    assert result.returncode == 2, result.stdout + result.stderr
    assert "schema 'lawnberry-detector/2' != 'lawnberry-detector/1'" in result.stderr
    assert link.readlink() == Path("old.hef"), "the previous detector must be back"


def test_a_model_without_a_correction_still_installs_on_that_pi(older_pi):
    result, link = older_pi(schema="lawnberry-detector/1", logit_offset=0)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "the Hailo reports new-model" in result.stdout
    assert link.readlink() == Path("models/new.hef")


def test_re_running_with_the_installed_file_is_a_no_op_not_a_failure(tmp_path):
    """The documented way to re-confirm a deploy: the source is already the destination."""
    data = tmp_path / "data"
    models = data / "hailo" / "models"
    models.mkdir(parents=True)
    hef = models / "yolo26s_yard1.hef"
    hef.write_bytes(b"hef")
    sidecar = models / "yolo26s_yard1.json"
    sidecar.write_text(json.dumps({"tag": "yard1", "class_names": ["person"]}), "utf-8")

    result = _run(
        "--hef",
        str(hef),
        "--json",
        str(sidecar),
        "--dry-run",
        env={"PATH": "/usr/bin:/bin", "LAWNBERRY_DATA_DIR": str(data)},
    )

    assert result.returncode == 0, result.stderr
    assert "already in place" in result.stdout
    assert "would run: cp" not in result.stdout


def test_a_differently_named_sidecar_is_installed_under_the_hef_stem(tmp_path):
    """`spec_path_for` looks for `<hef stem>.json` beside the HEF: the sidecar follows the name."""
    hef = tmp_path / "yolo26s_yard1.hef"
    hef.write_bytes(b"hef")
    sidecar = tmp_path / "labels.json"
    sidecar.write_text(json.dumps({"tag": "yard1", "class_names": ["person"]}), "utf-8")
    data = tmp_path / "data"

    result = _run(
        "--hef",
        str(hef),
        "--json",
        str(sidecar),
        "--dry-run",
        env={"PATH": "/usr/bin:/bin", "LAWNBERRY_DATA_DIR": str(data)},
    )

    assert result.returncode == 0, result.stderr
    assert f"{data}/hailo/models/yolo26s_yard1.json" in result.stdout
    assert "installed as yolo26s_yard1.json" in result.stdout
    assert "labels.json" not in result.stdout.split("installed as")[0].split("would run: cp")[-1]
