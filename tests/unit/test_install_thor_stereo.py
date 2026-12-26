"""The stereo installer: what cannot be installed is refused by name before anything is touched,
the mower's measured mount goes into the installed settings, and each GPU track's package list
holds what its card can run. (The model check itself is in ``test_thor_stereo_detector.py``.)"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from gpu_host.tracks import data_dir
from tests.unit._onnx_fake import write_model
from thor.stereo_sense.config import ServiceConfig, installed_config

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "install_thor_stereo.sh"


def _check(*args: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), "--check-model", *args],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": os.environ["PATH"], "PYTHON": sys.executable, **env},
    )


@pytest.mark.parametrize("lb", [True, False])
def test_a_tag_is_the_runs_export_in_this_machines_data_folder(tmp_path, monkeypatch, lb):
    env = {"HOME": str(tmp_path), **({"LB": str(tmp_path / "lb")} if lb else {})}
    monkeypatch.delenv("LB", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    export = data_dir() / "models" / "yolo26s_yard9" / "weights" / "best.onnx"

    result = _check("--tag", "yard9", **env)

    assert result.returncode == 1
    assert f"{export} does not exist" in result.stderr


@pytest.mark.parametrize(
    ("args", "why"),
    [
        (["--model", "nope.onnx"], "nope.onnx does not exist"),
        (["--model", "best.pt"], "best.pt is not an .onnx export"),
        (["--model", "nope.onnx", "--tag", "t"], "--model or --tag, not both"),
        ([], "need --model or --tag"),
    ],
)
def test_what_cannot_be_installed_is_refused(tmp_path, args, why):
    (tmp_path / "best.pt").write_bytes(b"weights")
    args = [str(tmp_path / a) if a.endswith((".onnx", ".pt")) else a for a in args]

    result = _check(*args)

    assert result.returncode == 1
    assert why in result.stderr


def test_the_check_refuses_a_sidecar_of_another_model_by_name(tmp_path):
    model = write_model(tmp_path, ["person"])
    model.write_bytes(b"another export")  # yard.json still names the old bytes

    result = _check("--model", str(model))

    assert result.returncode == 1
    assert "not the sidecar of yard.onnx" in result.stderr


def _install(
    tmp_path: Path,
    script: Path,
    *args: str,
    python_without_uv: str = "",
    uv_status: int = 1,
    real: tuple[str, ...] = (),
    broken: tuple[str, ...] = (),
) -> tuple[subprocess.CompletedProcess, str]:
    """A whole install on a machine without a card, where every command that would change it is a
    stand-in that only notes that it ran and fails (uv with ``uv_status``), but for the ``real``
    ones; so are the ``broken`` ones. ``python_without_uv``: there is no uv, and python3 says it is
    this version."""
    bin_dir, touched = tmp_path / "bin", tmp_path / "touched"
    bin_dir.mkdir()
    changing = ["mkdir", "cp", "rm", "sudo", *broken] + ([] if python_without_uv else ["uv"])
    for name in set(changing) - set(real):
        status = uv_status if name == "uv" else 1
        (bin_dir / name).write_text(f'#!/bin/sh\necho "{name} $*" >> "{touched}"\nexit {status}\n')
    (bin_dir / "nvidia-smi").write_text("#!/bin/sh\necho 'No devices were found'\nexit 6\n")
    path = f"{bin_dir}:{os.environ['PATH']}"
    if python_without_uv:
        (bin_dir / "python3").write_text(
            f'#!/bin/sh\n[ "$1" = -c ] || exec "{sys.executable}" "$@"\n'
            f'exec "{sys.executable}" -c "import sys; sys.version_info = {python_without_uv}; $2"\n'
        )
        path = f"{bin_dir}:/usr/bin:/bin"  # no uv there
    for stand_in in bin_dir.iterdir():
        stand_in.chmod(0o755)
    (tmp_path / "calibration.yaml").write_text("image_size: [640, 480]\n")
    result = subprocess.run(
        ["bash", str(script), "--calibration", str(tmp_path / "calibration.yaml"), *args],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": path, "LAWNBERRY_SITE_FILE": str(tmp_path / "site.env")},
    )
    return result, touched.read_text() if touched.exists() else ""


def _checkout(tmp_path: Path) -> Path:
    checkout = tmp_path / "checkout"
    for folder in ("scripts", "config"):
        (checkout / folder).mkdir(parents=True)
    shutil.copy(SCRIPT, checkout / "scripts")
    shutil.copy(REPO / "scripts" / "site_file.sh", checkout / "scripts")
    shutil.copy(REPO / "config" / "stereo.yaml", checkout / "config")
    for package in ("thor", "gpu_host", "yard_perception"):
        (checkout / package).symlink_to(REPO / package)
    return checkout


def _installer_into(tmp_path: Path, target: Path) -> Path:
    """The installer of a checkout, with ``target`` for the folder it installs into."""
    script = _checkout(tmp_path) / "scripts" / SCRIPT.name
    text = script.read_text()
    assert text.count("TARGET=/home/kp/mower/stereo_sense\n") == 1
    script.write_text(text.replace("TARGET=/home/kp/mower/stereo_sense\n", f"TARGET={target}\n"))
    return script


def test_a_failed_download_leaves_the_installed_service_as_it_was(tmp_path):
    target = tmp_path / "stereo_sense"
    script = _installer_into(tmp_path, target)
    (target / "stereo_sense").mkdir(parents=True)
    (target / "config.yaml").write_text("semantic: {}\n")

    result, touched = _install(tmp_path, script, "--track", "v100", real=("mkdir",))

    assert result.returncode == 1
    assert [line.split()[0] for line in touched.splitlines()] == ["uv"]  # no rm, no cp, no sudo


@pytest.mark.parametrize("installed", [False, True])
def test_without_a_calibration_a_new_machine_gets_what_makes_one(tmp_path, installed):
    """scripts/stereo_calibrate.py runs in the same environment, and there is no other."""
    target = tmp_path / "stereo_sense"
    script = _installer_into(tmp_path, target)
    if installed:
        target.mkdir()
        (target / "config.yaml").write_text("semantic: {}\n")
    args = ("--track", "v100", "--calibration", str(tmp_path / "none.yaml"))

    result, touched = _install(tmp_path, script, *args, uv_status=0, real=("mkdir",))

    assert result.returncode == 1
    assert "none.yaml does not exist" in result.stderr
    assert f"{target}/.venv/bin/python scripts/stereo_calibrate.py" in result.stderr
    did = [" ".join(line.split()[:3]) for line in touched.splitlines()]
    assert did == ([] if installed else ["uv venv --quiet", "uv pip sync"])


@pytest.mark.parametrize(("version", "refused"), [("(3, 11, 9)", True), ("(3, 12, 3)", False)])
def test_without_uv_only_python_3_12_installs(tmp_path, version, refused):
    result, touched = _install(tmp_path, SCRIPT, "--track", "thor", python_without_uv=version)

    assert result.returncode == 1  # the second case stops at the first stand-in instead
    assert ("python3 must be Python 3.12" in result.stderr) == refused
    assert (touched == "") == refused


@pytest.mark.parametrize(
    ("args", "why"),
    [
        (["--track", "cuda"], "track cuda: thor or v100"),
        ([], "neither a Thor nor the V100 server"),
    ],
)
def test_an_unknown_track_and_another_machine_are_refused_before_anything(tmp_path, args, why):
    result, touched = _install(tmp_path, SCRIPT, *args)

    assert result.returncode == 1
    assert why in result.stderr
    assert touched == ""


@pytest.mark.parametrize(
    ("local", "why"),
    [
        ("mount: {height_m: 1.5}\nguard: {}\n", "may hold only mount:, not guard"),
        ("- height_m: 1.5\n", "must hold a mapping with mount:"),
        ("mount: {front_edge_m: two}\n", "front_edge_m must be a number"),
    ],
)
def test_a_local_file_the_pi_would_not_take_leaves_the_service_as_it_was(tmp_path, local, why):
    """The service's own Python reads it: the system's may have no PyYAML."""
    target = tmp_path / "stereo_sense"
    script = _installer_into(tmp_path, target)
    (script.parents[1] / "config" / "stereo.local.yaml").write_text(local)
    python = target / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)

    args = ("--track", "thor")
    result, touched = _install(
        tmp_path, script, *args, uv_status=0, real=("mkdir",), broken=("python3",)
    )

    assert result.returncode == 1
    assert why in result.stderr
    assert [line.split()[0] for line in touched.splitlines()] == ["uv"]  # no rm, no cp, no sudo


def test_the_installed_settings_take_the_measured_mount_and_the_tracks_threads(tmp_path):
    local = tmp_path / "stereo.local.yaml"
    local.write_text("mount:\n  height_m: 1.5\n  front_edge_m: 2.1\n")
    shipped = REPO / "config" / "stereo.yaml"

    config = installed_config(
        shipped,
        local,
        folder=str(tmp_path),
        relay_host="192.168.0.63",
        semantic=True,
        model_path="/models/yard.onnx",
        threads=12,
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    loaded = ServiceConfig.load(path)

    pitch = yaml.safe_load(shipped.read_text())["mount"]["pitch_down_deg"]
    assert (loaded.mount.height_m, loaded.mount.front_edge_m) == (1.5, 2.1)
    assert loaded.mount.pitch_down_deg == pitch
    assert (loaded.semantic.threads, loaded.semantic.device) == (12, "auto")
    assert loaded.semantic.model_path == "/models/yard.onnx"
    assert loaded.relay.stream_url == "http://192.168.0.63:8090/stereo.mjpeg"


def _pins(track: str) -> dict[str, str]:
    lines = (REPO / "gpu_host" / "requirements" / f"stereo-{track}.txt").read_text().split()
    return dict(line.split("==") for line in lines if "==" in line)


@pytest.mark.parametrize(("track", "runtime"), [("thor", "1.32.0"), ("v100", "1.26.0")])
def test_each_tracks_list_has_the_onnx_runtime_for_its_card(track, runtime):
    pins = _pins(track)

    # The processor-only package would take the module's place.
    assert pins["onnxruntime-gpu"] == runtime and "onnxruntime" not in pins


def test_the_v100_list_holds_a_cudnn_with_code_for_volta():
    """cuDNN 9.12 and later hold none: every convolution would fail on the V100's card."""
    version = tuple(int(part) for part in _pins("v100")["nvidia-cudnn-cu12"].split("."))

    assert version < (9, 12)
