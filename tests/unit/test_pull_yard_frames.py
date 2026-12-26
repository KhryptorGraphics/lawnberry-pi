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
        # $AUTHORIZED: one answer after the other, the last one again and again; or an exit code.
        "curl": 'read -r now rest <"$ANSWERS"; [ -z "$rest" ] || echo "$rest" >"$ANSWERS"; '
        'case "$now" in true|false) echo "{\\"authorized\\": $now}";; *) exit "$now";; esac',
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


def long_ago(root: Path) -> None:
    """Nothing in it was written in the last minutes."""
    for path in (*root.rglob("*"), root):
        os.utime(path, (1.7e9, 1.7e9))


def pull(
    pi: Path, authorized: str = "false", to: str | None = None, **env: str
) -> subprocess.CompletedProcess:
    answers = pi.parent / "answers"
    answers.write_text(f"{authorized}\n")
    return subprocess.run(
        ["bash", str(SCRIPT), to or str(pi.parent / "here")],
        env={
            **os.environ,
            "PATH": f"{pi.parent / 'bin'}:{os.environ['PATH']}",
            "PI": "kp@pi",
            "PI_FOLDER": str(pi),
            "ANSWERS": str(answers),
            **env,
        },
        cwd=pi.parent,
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
    assert not (pi.parent / "here.incoming").exists()

    shutil.rmtree(pi / "20270401-120000" / "stereo_left")  # not looked at again
    assert pull(pi).returncode == 0
    assert pull(pi, to="here").returncode == 0, "a folder is meant from where one stands"
    assert not (SCRIPT.parents[1] / "here").exists()


def test_one_that_a_power_cut_ended_is_copied_on_request_but_never_a_running_one(pi):
    """A part of a running recording would pass for the whole of it for ever."""
    long_ago(record(pi, "cut", ended=False))
    record(pi, "running", ended=False)
    (pi / "empty").mkdir()
    (pi / "empty" / "session.json").write_text("{}")
    assert "no finished recording" in pull(pi).stdout
    assert pull(pi, ALL="1").returncode == 0
    assert [p.name for p in (pi.parent / "here").iterdir()] == ["cut"]


def test_a_damaged_picture_is_named_and_the_recording_is_not_taken_for_good(pi):
    root = record(pi, "r1")
    record(pi, "r2")
    (root / "stereo_left" / "1.jpg").write_bytes(b"half")
    done = pull(pi)
    assert done.returncode == 1 and "1 damaged: ['stereo_left/1.jpg']" in done.stdout
    assert "r1: damaged on the Pi as well" in done.stderr
    assert [p.name for p in (pi.parent / "here").iterdir()] == ["r2"]


def test_a_copy_that_went_wrong_unnoticed_is_made_good(pi):
    """The same size and date as on the Pi, another content: rsync alone would never look again."""
    root = record(pi, "r1")
    long_ago(root)
    here = pi.parent / "here.incoming" / "r1"
    shutil.copytree(root, here)
    (here / "stereo_left" / "1.jpg").write_bytes(b"xx y")
    assert (here / "stereo_left" / "1.jpg").stat().st_size == len(b"r1 1")
    long_ago(here)
    assert pull(pi).returncode == 0
    assert (pi.parent / "here" / "r1" / "stereo_left" / "1.jpg").read_bytes() == b"r1 1"


def test_a_copy_that_breaks_off_leaves_nothing_half_and_does_not_stop_the_others(pi):
    for name in ("r1", "r2"):
        record(pi, name)
    broken = pi.parent / "bin" / "rsync"
    whole = shutil.which("rsync")
    broken.write_text(
        "#!/usr/bin/env bash\n"
        f'case "$*" in *r1*) {whole} --exclude 2.jpg "$@"; exit 12;; *) exec {whole} "$@";; esac\n'
    )
    broken.chmod(0o755)
    done = pull(pi)
    here = pi.parent / "here"
    assert done.returncode == 1 and "r1: the copy broke off; run this again" in done.stderr
    assert [p.name for p in here.iterdir()] == ["r2"], "half a recording would be labelled"
    broken.unlink()
    assert pull(pi).returncode == 0
    assert (here / "r1" / "stereo_left" / "2.jpg").exists()


def test_nothing_is_copied_while_the_mower_is_authorised(pi):
    """The copy would take the radio link the operator's stop travels on."""
    record(pi, "r1")
    record(pi, "r2")
    done = pull(pi, authorized="true")
    assert done.returncode != 0 and "authorised" in done.stderr
    assert not (pi.parent / "here").exists()
    # Somebody authorises it while the first recording is on its way.
    done = pull(pi, authorized="false false true")
    assert done.returncode != 0 and "authorised" in done.stderr
    assert [p.name for p in (pi.parent / "here").iterdir()] == ["r1"]


def test_a_backend_that_does_not_answer_may_be_driving_but_one_that_is_off_is_not(pi):
    record(pi, "r1")
    done = pull(pi, authorized="28")  # curl: timed out
    assert done.returncode != 0 and "cannot ask the Pi" in done.stderr
    assert not (pi.parent / "here").exists()
    assert pull(pi, authorized="7").returncode == 0  # curl: nobody listens there
    assert (pi.parent / "here" / "r1").exists()


def test_a_pi_without_recordings_is_no_error_but_a_wrong_folder_is(pi):
    assert "no finished recording" in pull(pi).stdout
    done = pull(pi, PI_FOLDER=str(pi / "nowhere"))
    assert done.returncode != 0 and "there is no" in done.stderr
