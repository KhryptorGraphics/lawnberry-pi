"""systemd/rtk-rover/rtk-corrections.service: which RTCM3 source str2str is started with.

The unit's command is run for real. Its ExecStart is read the way systemd reads it (continued
lines joined with a space, the words split, "$$" unescaped to "$"), and the shell script it holds
runs under /bin/sh with the environment EnvironmentFile=/etc/default/rtk-ntrip gives it. A
stand-in for /usr/bin/str2str prints the arguments it was started with.
"""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
UNIT = REPO / "systemd/rtk-rover/rtk-corrections.service"
EXAMPLE = REPO / "systemd/rtk-rover/rtk-ntrip.example"
STR2STR = "/usr/bin/str2str"
BASE = "192.0.2.61"  # a documentation address, not the yard's
TO_THE_BRIDGE = ["-out", "tcpcli://127.0.0.1:5016"]
CASTER = [
    "-in",
    "ntrip://me@example.com:secret@rtk2go.com:2101/WardFontaine",
    *TO_THE_BRIDGE,
    "-p",
    "1.5",
    "2.5",
    "3.5",
    "-n",
    "60000",
    "-s",
    "30000",
    "-r",
    "30000",
]


def exec_start() -> list[str]:
    text = re.sub(r"\\\n", " ", UNIT.read_text())
    (line,) = re.findall(r"^ExecStart=(.*)$", text, re.MULTILINE)
    assert "%" not in line, "a % would be a systemd specifier"
    assert "$" not in line.replace("$$", ""), "systemd must substitute nothing: the shell does"
    return [word.replace("$$", "$") for word in shlex.split(line)]


def env_lines(text: str) -> dict[str, str]:
    """KEY=VALUE lines as EnvironmentFile= reads this file (it has no quotes)."""
    values = {}
    for line in text.splitlines():
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            values[key] = value
    return values


def settings(**changes: str | None) -> dict[str, str]:
    """The shipped example with a login and a position filled in, then CHANGES (None removes the
    key, as in a file written before the key existed)."""
    values = env_lines(EXAMPLE.read_text())
    values.update(
        NTRIP_USER="me@example.com",
        NTRIP_PASS="secret",
        RTK_LAT="1.5",
        RTK_LON="2.5",
        RTK_HGT="3.5",
    )
    for key, value in changes.items():
        if value is None:
            values.pop(key, None)
        else:
            values[key] = value
    return values


def str2str_args(tmp_path: Path, env: dict[str, str]) -> list[str]:
    argv = exec_start()
    assert argv[:2] == ["/bin/sh", "-c"] and len(argv) == 3, argv
    script = argv[2]
    assert script.count(f"exec {STR2STR} ") == 2
    stand_in = tmp_path / "str2str"
    stand_in.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    stand_in.chmod(0o755)
    done = subprocess.run(
        ["/bin/sh", "-c", script.replace(STR2STR, str(stand_in))],
        env={"PATH": "/usr/bin:/bin", **env},
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


def test_the_shipped_example_names_both_base_keys_empty():
    values = env_lines(EXAMPLE.read_text())
    assert values["RTK_BASE_ADDR"] == "" and values["RTK_BASE_PORT"] == ""


def test_without_a_base_address_the_corrections_come_from_the_caster(tmp_path):
    assert str2str_args(tmp_path, settings()) == CASTER


def test_a_file_written_before_the_base_keys_existed_still_uses_the_caster(tmp_path):
    assert str2str_args(tmp_path, settings(RTK_BASE_ADDR=None, RTK_BASE_PORT=None)) == CASTER


def test_a_base_address_takes_the_corrections_from_the_own_base_on_5017(tmp_path):
    args = str2str_args(tmp_path, settings(RTK_BASE_ADDR=BASE))
    assert args == ["-in", f"tcpcli://{BASE}:5017", *TO_THE_BRIDGE, "-s", "10000", "-r", "5000"]


def test_a_base_port_replaces_5017(tmp_path):
    args = str2str_args(tmp_path, settings(RTK_BASE_ADDR=BASE, RTK_BASE_PORT="2102"))
    assert args[:2] == ["-in", f"tcpcli://{BASE}:2102"]


def test_emptying_the_base_address_goes_back_to_the_caster(tmp_path):
    """The revert of the cutover rule: clear RTK_BASE_ADDR, restart the unit."""
    assert str2str_args(tmp_path, settings(RTK_BASE_ADDR="", RTK_BASE_PORT="2102")) == CASTER


@pytest.mark.parametrize("key", ["NTRIP_PASS", "RTK_BASE_ADDR"])
def test_a_value_is_passed_on_and_never_run_as_shell(tmp_path, key):
    ran = tmp_path / "ran"
    value = f"x$(touch {ran})`touch {ran}`;touch {ran}"
    args = str2str_args(tmp_path, settings(**{key: value}))
    assert not ran.exists()
    assert any(value in arg for arg in args)
