import os
import subprocess
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "hardware/halow/alta-pi/halow-link.sh"
).read_text(encoding="utf-8")


def run_supervisor(tmp_path, interface_present):
    log = tmp_path / "calls.log"
    commands = tmp_path / "commands"
    commands.mkdir()
    interface = tmp_path / "wlan0"
    if interface_present:
        interface.mkdir()
    shims = {
        "ip": "#!/bin/sh\nexit 0\n",
        "iw": "#!/bin/sh\nexit 1\n",
        "logger": "#!/bin/sh\nprintf '%s\\n' \"$*\" >>\"$CALL_LOG\"\n",
        "systemctl": "#!/bin/sh\nprintf '%s\\n' \"$*\" >>\"$CALL_LOG\"\n",
        "sleep": "#!/bin/sh\nexit 0\n",
    }
    for name, content in shims.items():
        path = commands / name
        path.write_text(content, encoding="ascii")
        path.chmod(0o755)
    environment = os.environ.copy()
    environment.update(
        PATH=f"{commands}:{environment['PATH']}",
        CALL_LOG=str(log),
        HALOW_IFACE_PATH=str(interface),
        HALOW_MAX_CYCLES="8",
    )

    result = subprocess.run(
        ["sh", "-c", SCRIPT],
        env=environment,
        capture_output=True,
        text=True,
        timeout=5,
    )

    assert result.returncode == 0, result.stderr
    return log.read_text(encoding="ascii") if log.exists() else ""


def test_missing_radio_waits_without_restarting_supplicant(tmp_path):
    assert run_supervisor(tmp_path, interface_present=False) == ""


def test_present_unassociated_radio_restarts_supplicant(tmp_path):
    calls = run_supervisor(tmp_path, interface_present=True)
    assert "restart wpa_supplicant@wlan0" in calls
