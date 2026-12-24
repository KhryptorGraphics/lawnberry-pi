"""The Thor installer's detector arguments: a model that cannot be installed is refused by name
before anything is touched. (The model check itself is in ``test_thor_stereo_detector.py``.)"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit._onnx_fake import write_model

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "install_thor_stereo.sh"


def _check(*args: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), "--check-model", *args],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": os.environ["PATH"], "PYTHON": sys.executable, **env},
    )


def test_a_tag_is_the_runs_exported_onnx(tmp_path):
    result = _check("--tag", "yard9", LB=str(tmp_path))

    assert result.returncode == 1
    assert f"{tmp_path}/data/models/yolo26s_yard9/weights/best.onnx does not exist" in result.stderr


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
