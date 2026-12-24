"""The nightly backup, and putting it back: run for real, on scratch checkouts.

``systemctl`` and ``sudo`` are stand-ins that write down what they are asked.
"""

import hashlib
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import tarfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
#: What systemd says of the services; every other one is off on purpose.
STATES = {
    "lawnberry-backend": "active",
    "lawnberry-camera": "failed",
    "lawnberry-frontend": "activating",
}


def rows(database: Path) -> list[int]:
    with sqlite3.connect(database) as connection:
        return [x for (x,) in connection.execute("select x from t order by x")]


class Mower:
    """A checkout with the two scripts, and the folder a person happens to stand in."""

    def __init__(self, folder: Path) -> None:
        self.root = folder / "lawnberry-pi"
        self.elsewhere = folder / "elsewhere"
        self.asked = folder / "systemctl.log"
        for made in (self.root / "scripts", self.root / "config", self.elsewhere, folder / "bin"):
            made.mkdir(parents=True)
        for name in ("backup_system.sh", "restore_system.sh"):
            shutil.copy(SCRIPTS / name, self.root / "scripts" / name)
        (folder / "bin" / "sudo").write_text('#!/bin/sh\nexec "$@"\n')
        answers = "".join(f"*' {name}.service') echo {is_};;\n" for name, is_ in STATES.items())
        (folder / "bin" / "systemctl").write_text(
            f'#!/bin/sh\necho "$*" >> "{self.asked}"\n'
            '[ "$1 $2" = "stop $STUCK" ] && exit 1\n'
            f'[ "$1" = show ] || exit 0\ncase "$*" in\n{answers}*) echo inactive;;\nesac\n'
        )
        for tool in (folder / "bin").iterdir():
            tool.chmod(0o755)
        self.env = {
            "PATH": f"{folder / 'bin'}:{os.environ['PATH']}",
            "HOME": str(folder),
            "GIT_CEILING_DIRECTORIES": str(folder),
        }

    @property
    def database(self) -> Path:
        return self.root / "data" / "lawnberry.db"

    def furnish(self, limits: str, secret: str, setting: int) -> None:
        (self.root / "data" / "maps").mkdir(parents=True)
        (self.root / "config" / "limits.yaml").write_text(limits)
        (self.root / ".env").write_text(secret)
        (self.root / "data" / "settings.json").write_text(json.dumps({"x": setting}))
        (self.root / "data" / "maps" / "yard.json").write_text(json.dumps({"x": setting}))
        (self.root / "data" / "recording.msgpack").write_bytes(b"large")
        with socket.socket(socket.AF_UNIX) as camera:  # left behind by the camera service
            here = os.getcwd()
            os.chdir(self.root / "data")  # a socket's path may only be about 100 characters long
            try:
                camera.bind("camera.sock")
            finally:
                os.chdir(here)

    def run(self, script: str, *args: object, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(self.root / "scripts" / script), *map(str, args)],
            cwd=self.elsewhere,
            env={**self.env, **env},
            capture_output=True,
            text=True,
            timeout=60,
        )

    def back_up(self) -> Path:
        done = self.run("backup_system.sh")
        assert done.returncode == 0, done.stdout + done.stderr
        (archive,) = (self.root / "backups").glob("*.tar.gz")
        return archive

    def saved(self) -> Path:
        (before,) = (self.root / "backups").glob("restore-pre-*")
        return before

    def asked_to(self, verb: str) -> list[str]:
        """The services it was asked to stop, or to start."""
        lines = self.asked.read_text().splitlines() if self.asked.exists() else []
        return sorted(line.split()[1].split(".")[0] for line in lines if line.split()[0] == verb)


@pytest.fixture
def mower(tmp_path: Path) -> Mower:
    old = Mower(tmp_path / "old")
    old.furnish("max_speed: 1\n", "LINK_KEY=old\n", 1)
    return old


@pytest.fixture
def archive(mower: Mower):
    """A backup of a database that is in use: its last write is still in the file beside it."""
    writer = sqlite3.connect(mower.database)
    writer.execute("pragma journal_mode=wal")
    writer.execute("create table t(x)")
    writer.execute("insert into t values (42)")
    writer.commit()
    yield mower.back_up()
    writer.close()


def test_the_backup_holds_the_database_from_wherever_it_is_started(
    archive: Path, tmp_path: Path
) -> None:
    with tarfile.open(archive) as tar:
        tar.extractall(tmp_path / "x", filter="data")
    snapshot = tmp_path / "x" / "snapshot"

    manifest = json.loads((tmp_path / "x" / "MANIFEST.json").read_text())
    held = {str(p.relative_to(snapshot)): p for p in snapshot.rglob("*") if p.is_file()}
    assert {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in held.items()} == {
        n: f["sha256"] for n, f in manifest["files"].items()
    }
    wanted = {".env", "config/limits.yaml", "data/maps/yard.json", "db/lawnberry.db"}
    assert wanted <= set(held)
    assert "data/recording.msgpack" not in held
    assert manifest["timestamp"] in archive.name
    assert rows(snapshot / "db" / "lawnberry.db") == [42]
    assert [p.name for p in archive.parent.iterdir() if p.is_dir()] == []


def test_a_database_that_cannot_be_read_fails_the_backup(mower: Mower) -> None:
    mower.database.write_bytes(b"not a database" * 100)
    done = mower.run("backup_system.sh")
    assert done.returncode != 0
    assert "database" in done.stderr
    assert list((mower.root / "backups").iterdir()) == []  # nor a copy of .env


def test_a_new_card_gets_everything_back(archive: Path, tmp_path: Path) -> None:
    new = Mower(tmp_path / "new")
    done = new.run("restore_system.sh", archive)
    assert done.returncode == 0, done.stdout + done.stderr
    limits = new.root / "config" / "limits.yaml"
    assert limits.read_text() == "max_speed: 1\n"
    assert limits.stat().st_mode == (archive.parents[1] / "config" / "limits.yaml").stat().st_mode
    assert (new.root / ".env").read_text() == "LINK_KEY=old\n"
    assert json.loads((new.root / "data" / "maps" / "yard.json").read_text()) == {"x": 1}
    assert rows(new.database) == [42]
    assert list(new.elsewhere.iterdir()) == []


def test_a_restore_keeps_what_it_replaces_and_starts_only_what_was_on(
    archive: Path, tmp_path: Path
) -> None:
    now = Mower(tmp_path / "now")
    now.furnish("max_speed: 2\n", "LINK_KEY=new\n", 2)
    writer = sqlite3.connect(now.database)
    writer.execute("pragma journal_mode=wal")
    writer.execute("create table t(x)")
    writer.execute("insert into t values (7)")
    writer.commit()  # never closed, as after a crash: the write is still in the -wal file

    done = now.run("restore_system.sh", archive)
    assert done.returncode == 0, done.stdout + done.stderr
    writer.close()

    assert rows(now.database) == [42]
    assert (now.root / ".env").read_text() == "LINK_KEY=old\n"
    assert (now.root / "data" / "recording.msgpack").exists()
    before = now.saved()
    assert before.stat().st_mode & 0o077 == 0
    assert (before / ".env").read_text() == "LINK_KEY=new\n"
    assert (before / "config" / "limits.yaml").read_text() == "max_speed: 2\n"
    assert json.loads((before / "data" / "maps" / "yard.json").read_text()) == {"x": 2}
    assert rows(before / "data" / "lawnberry.db") == [7]
    assert not (before / "data" / "recording.msgpack").exists()
    assert now.asked_to("stop") == now.asked_to("start") == sorted(STATES)


def test_nothing_is_replaced_under_a_service_that_does_not_stop(
    archive: Path, tmp_path: Path
) -> None:
    now = Mower(tmp_path / "now")
    now.furnish("max_speed: 2\n", "LINK_KEY=new\n", 2)
    done = now.run("restore_system.sh", archive, STUCK="lawnberry-camera.service")
    assert done.returncode != 0
    assert "lawnberry-camera" in done.stderr
    assert (now.root / ".env").read_text() == "LINK_KEY=new\n"
    assert now.asked_to("start") == sorted(STATES)


def test_a_restore_that_fails_half_way_leaves_the_services_off(
    archive: Path, tmp_path: Path
) -> None:
    now = Mower(tmp_path / "now")
    now.furnish("max_speed: 2\n", "LINK_KEY=new\n", 2)
    full = now.root.parent / "bin" / "rsync"  # the card is full when the database's turn comes
    full.write_text(
        '#!/bin/sh\ncase "$*" in *db/lawnberry.db*) exit 11;; esac\n'
        f'exec {shutil.which("rsync")} "$@"\n'
    )
    full.chmod(0o755)
    done = now.run("restore_system.sh", archive)
    assert done.returncode != 0
    assert str(now.saved()) in done.stderr
    assert (now.saved() / "config" / "limits.yaml").read_text() == "max_speed: 2\n"
    assert now.asked_to("stop") == sorted(STATES)
    assert now.asked_to("start") == []


def test_a_dry_run_changes_nothing(archive: Path, tmp_path: Path) -> None:
    now = Mower(tmp_path / "now")
    now.furnish("max_speed: 2\n", "LINK_KEY=new\n", 2)
    done = now.run("restore_system.sh", archive, DRY_RUN="1")
    assert done.returncode == 0, done.stdout + done.stderr
    assert (now.root / ".env").read_text() == "LINK_KEY=new\n"
    assert now.asked_to("stop") == now.asked_to("start") == []
    assert list((now.root / "backups").iterdir()) == []
