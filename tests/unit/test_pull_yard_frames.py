"""scripts/pull_yard_frames.sh against a Pi that is a folder: ``ssh`` runs the command here."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "pull_yard_frames.sh"

pytestmark = pytest.mark.skipif(shutil.which("rsync") is None, reason="rsync is not installed")


@pytest.fixture
def pi(tmp_path):
    """The Pi's recordings and the programs that pretend to reach it."""
    tools = tmp_path / "bin"
    tools.mkdir()
    fakes = {
        # The first word that is no option is the machine; what follows is the command.
        "ssh": 'while [ $# -gt 0 ]; do case "$1" in -o|-l) shift 2;; -*) shift;; *) break;; esac;'
        ' done; shift; exec bash -c "$*"',
        "curl": 'echo "{\\"authorized\\": $AUTHORIZED}"',
    }
    for name, body in fakes.items():
        (tools / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (tools / name).chmod(0o755)
    (tmp_path / "pi").mkdir()
    return tmp_path / "pi"


def record(pi: Path, name: str, ended: bool = True, pictures: int = 3) -> Path:
    root = pi / name
    (root / "stereo_left").mkdir(parents=True)
    lines = []
    for n in range(pictures):
        body = f"{name} {n}".encode()
        (root / "stereo_left" / f"{n}.jpg").write_bytes(body)
        sha = hashlib.sha256(body).hexdigest()
        lines.append(json.dumps({"file": f"stereo_left/{n}.jpg", "sha256": sha}))
    (root / "frames.jsonl").write_text("\n".join(lines) + "\n")
    (root / "session.json").write_text(json.dumps({"stop_reason": "signal"} if ended else {}))
    return root


def pull(pi: Path, authorized: bool = False, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), str(pi.parent / "here")],
        env={
            **os.environ,
            "PATH": f"{pi.parent / 'bin'}:{os.environ['PATH']}",
            "PI": "kp@pi",
            "PI_FOLDER": str(pi),
            "AUTHORIZED": "true" if authorized else "false",
            **env,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_what_has_ended_is_copied_once_and_checked(pi):
    record(pi, "20270401-120000")
    record(pi, "20270401-130000", ended=False)
    done = pull(pi)
    here = pi.parent / "here"
    assert done.returncode == 0, done.stderr
    assert (here / "20270401-120000" / "stereo_left" / "2.jpg").read_bytes() == b"20270401-120000 2"
    assert not (here / "20270401-130000").exists()
    assert here.stat().st_mode & 0o777 == 0o700, "the pictures show the yard and who is in it"

    shutil.rmtree(pi / "20270401-120000" / "stereo_left")  # not looked at again
    assert pull(pi).returncode == 0
    assert pull(pi, ALL="1").returncode == 0 and (here / "20270401-130000" / ".verified").exists()


def test_a_damaged_picture_is_named_and_the_recording_is_not_taken_for_good(pi):
    root = record(pi, "r1")
    record(pi, "r2")
    (root / "stereo_left" / "1.jpg").write_bytes(b"half")
    done = pull(pi)
    assert done.returncode == 1 and "1 damaged: ['stereo_left/1.jpg']" in done.stdout
    here = pi.parent / "here"
    assert not (here / "r1" / ".verified").exists() and (here / "r2" / ".verified").exists()


def test_nothing_is_copied_while_the_mower_is_authorised(pi):
    """The copy would take the radio link the operator's stop travels on."""
    record(pi, "r1")
    done = pull(pi, authorized=True)
    assert done.returncode != 0 and "authorised" in done.stderr
    assert not (pi.parent / "here").exists()


def test_a_pi_without_recordings_is_no_error_but_a_wrong_folder_is(pi):
    assert "no finished recording" in pull(pi).stdout
    done = pull(pi, PI_FOLDER=str(pi / "nowhere"))
    assert done.returncode != 0 and "there is no" in done.stderr
