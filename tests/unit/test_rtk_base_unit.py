"""systemd/rtk-base/: the receiver's serial device is one setting (RTK_BASE_RECEIVER) that the
unit, the udev rule and rtk-base-configure share, and a base whose receiver does not verify never
starts str2str."""

from __future__ import annotations

import os
import re
import shutil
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
    wait = next(v for v in pre if "until [ -e" in v)
    restore, verify = [v for v in pre if "--verify-fixed" in v]
    assert "$$RTK_BASE_RECEIVER" in wait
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


def test_a_receiver_that_is_deaf_after_a_power_cut_is_asked_again_for_an_hour():
    """On 2026-12-22 the receiver ignored the checks of the first 86 s; five attempts within 96 s
    were all the unit made, and the base stayed down until somebody started it."""

    def seconds(value: str) -> int:
        number, unit = re.fullmatch(r"(\d+)(s|min|h)?", value).groups()
        return int(number) * {None: 1, "s": 1, "min": 60, "h": 3600}[unit]

    (interval,) = values("StartLimitIntervalSec")
    (burst,) = values("StartLimitBurst")
    (pause,) = values("RestartSec")
    # One attempt: both checks unanswered, 2 s each (measured), then the pause.
    trying_s = int(burst) * (seconds(pause) + 4)
    assert 45 * 60 <= trying_s <= 90 * 60, "it tries for about an hour, not forever"
    assert seconds(interval) > trying_s, "or the count never reaches the limit"


def sh_script(directive: str) -> str:
    """The script of an `sh -c '...'` directive, with systemd's $$ turned into $."""
    return re.search(r"sh -c '(.*)'$", directive).group(1).replace("$$", "$")


def test_the_wait_step_needs_a_dev_path_and_waits_for_the_device(tmp_path):
    script = sh_script(next(v for v in values("ExecStartPre") if "until [ -e" in v))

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


def hold_check(tmp_path, gpio, pinctrl):
    """Run the unit's hold check with a fake `pinctrl` (or none) first on PATH."""
    script = sh_script(next(v for v in values("ExecStartPre") if "RTK_BASE_UART_HOLD_GPIO" in v))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    if pinctrl is not None:
        fake = bin_dir / "pinctrl"
        fake.write_text(f"#!/bin/sh\n[ \"$1\" = get ] || exit 9\nprintf '%s\\n' '{pinctrl}'\n")
        fake.chmod(0o755)
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("grep", "cat"):
        (tools / name).symlink_to(shutil.which(name))
    return subprocess.run(
        ["/bin/sh", "-c", script],
        env={"PATH": f"{bin_dir}:{tools}", "RTK_BASE_UART_HOLD_GPIO": gpio},
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_the_hold_check_needs_nothing_when_no_hold_is_configured(tmp_path):
    assert hold_check(tmp_path, "", None).returncode == 0


def test_the_unit_refuses_to_start_unless_the_held_pin_reads_output_high(tmp_path):
    ok = hold_check(tmp_path, "25", "25: op -- -- | hi // GPIO25 = output")
    assert ok.returncode == 0, ok.stderr
    for reading in (
        "25: op -- -- | lo // GPIO25 = output",
        "25: ip -- -- | hi // GPIO25 = input",
        "25: no    pd | -- // GPIO25 = none",
    ):
        bad = hold_check(
            tmp_path / f"case{reading.split(':')[1].split()[0] + reading.split()[-3]}",
            "25",
            reading,
        )
        assert bad.returncode == 1, reading
        assert "GPIO25 is not output-high" in bad.stderr
        assert "lawnberry rtk base" in bad.stderr


def test_the_unit_refuses_a_configured_hold_it_cannot_check(tmp_path):
    missing = hold_check(tmp_path, "25", None)
    assert missing.returncode == 1 and "pinctrl is not installed" in missing.stderr


def test_the_hold_check_comes_before_the_receiver_is_touched():
    pre = values("ExecStartPre")
    first = next(i for i, v in enumerate(pre) if "RTK_BASE_UART_HOLD_GPIO" in v)
    assert first == 0 and not pre[first].startswith("-")
    assert "pinctrl get" in pre[first] and "pinctrl set" not in pre[first]  # checked, never driven
    assert "RTK_BASE_UART_HOLD_GPIO=" in values("Environment")
