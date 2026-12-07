"""systemd/rtk-base/: the receiver's serial device is one setting (RTK_BASE_RECEIVER) that the
unit, the udev rule and rtk-base-configure share, and a base whose receiver does not verify never
starts str2str."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "systemd" / "rtk-base"
CP2102N = (
    "/dev/serial/by-id/usb-Silicon_Labs_CP2102N_USB_to_UART_Bridge_Controller_"
    "de1fc8fe5934f111bbaed94dbe0872e1-if00-port0"
)


def directives() -> list[tuple[str, str]]:
    found = []
    for line in (BASE / "rtk-base.service").read_text().splitlines():
        match = re.match(r"([A-Za-z]+)=(.*)$", line)
        if match:
            found.append((match.group(1), match.group(2)))
    return found


def values(name: str) -> list[str]:
    return [value for key, value in directives() if key == name]


def test_the_unit_names_the_cp2102n_path_only_as_its_default():
    assert [d for d in directives() if CP2102N in d[1]] == [
        ("Environment", f"RTK_BASE_RECEIVER={CP2102N}")
    ]
    assert values("EnvironmentFile") == [
        "-/etc/rtk-base/receiver.env",
        "/etc/rtk-base/str2str.env",
    ]
    # The shipped settings file holds the same default, so the Orange Pi install is unchanged.
    assert f"\nRTK_BASE_RECEIVER={CP2102N}\n" in (BASE / "receiver.env").read_text()


def test_every_use_of_the_receiver_goes_through_the_setting():
    pre = values("ExecStartPre")
    wait, restore, verify = pre[0], pre[1], pre[2]
    assert "$$RTK_BASE_RECEIVER" in wait and "-e" in wait
    assert restore.startswith("-/usr/local/sbin/rtk-base-configure --verify-fixed --restore-rtcm")
    assert restore.endswith("--port ${RTK_BASE_RECEIVER}")
    assert verify == "/usr/local/sbin/rtk-base-configure --verify-fixed --port ${RTK_BASE_RECEIVER}"
    (start,) = values("ExecStart")
    assert "serial://$${RTK_BASE_RECEIVER#/dev/}:115200:8:n:1" in start
    assert "/dev/ttyS0" not in (BASE / "rtk-base.service").read_text()


def test_a_failing_verification_stops_the_start_before_str2str():
    """The strict --verify-fixed pre-start has no '-' prefix and runs before the firewall load and
    str2str: on the Zero a carrier GPS still live on /dev/ttyS0 (9600 baud NMEA, no checksummed
    LC29HBS response) fails it, so nothing is served."""
    lines = [(key, value) for key, value in directives() if key in {"ExecStartPre", "ExecStart"}]
    strict = [
        i
        for i, (_, value) in enumerate(lines)
        if "--verify-fixed" in value and "--restore-rtcm" not in value
    ]
    assert len(strict) == 1 and not lines[strict[0]][1].startswith("-")
    assert lines[-1][0] == "ExecStart" and strict[0] < len(lines) - 1
    assert "str2str" in lines[-1][1]
    assert values("Restart") == ["on-failure"]


def sh_script(directive: str) -> str:
    """The script of an `sh -c '...'` directive, with systemd's $$ turned into $."""
    return re.search(r"sh -c '(.*)'$", directive).group(1).replace("$$", "$")


def test_the_wait_step_needs_a_dev_path_and_waits_for_the_device(tmp_path):
    script = sh_script(values("ExecStartPre")[0])

    def run(receiver):
        return subprocess.run(
            ["/bin/sh", "-c", script],
            env={"PATH": os.environ["PATH"], "RTK_BASE_RECEIVER": receiver},
            capture_output=True,
            text=True,
            timeout=10,
        )

    assert run("ttyS0").returncode == 1
    assert run("").returncode == 1
    # (an absent device waits up to the unit's `timeout 60`, so it is not run here)
    assert run(str(tmp_path / "x")).returncode == 1  # not under /dev/


def test_str2str_gets_the_device_relative_to_dev_and_the_outputs_as_arguments(tmp_path):
    script = sh_script(values("ExecStart")[0]).replace("/usr/bin/str2str", "printf '%s\\n'")
    for receiver, expected in (
        ("/dev/ttyS0", "serial://ttyS0:115200:8:n:1"),
        (CP2102N, "serial://" + CP2102N[len("/dev/") :] + ":115200:8:n:1"),
    ):
        done = subprocess.run(
            ["/bin/sh", "-c", script],
            env={
                "PATH": os.environ["PATH"],
                "RTK_BASE_RECEIVER": receiver,
                "STR2STR_OUTPUTS": "-out tcpsvr://:5017 -out ntripc://u:p*w@:2101/m",
            },
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.splitlines() == [
            "-in",
            expected,
            "-out",
            "tcpsvr://:5017",
            "-out",
            "ntripc://u:p*w@:2101/m",
        ]


def test_the_udev_rule_acts_only_when_the_receiver_is_on_the_usb_bridge():
    rules = (BASE / "99-lawnberry-rtk-usb.rules").read_text()
    assert 'IMPORT{file}="/etc/rtk-base/receiver.env"' in rules
    wanting = [line for line in rules.splitlines() if "SYSTEMD_WANTS" in line]
    assert wanting
    for line in wanting:
        # unset (no settings file) or a by-id path: never a header UART such as /dev/ttyS0
        assert re.search(r'ENV\{RTK_BASE_RECEIVER\}==("" ?,|"/dev/serial/by-id/\*")', line), line
