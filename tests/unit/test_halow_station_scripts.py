"""scripts/halow_station_check.sh and scripts/halow_link_watch.sh: the access point's channel and
address are the station's own settings, never a constant in the script.

The scripts ran against the Pi Zero access point's numbers (channel 5520 MHz, peer 10.41.254.1)
long after that board was retired. They now read ``/etc/default/halow-routing`` (here a temp file
named by ``HALOW_ROUTING_FILE``) and say so when a value is missing instead of guessing. The
real scripts run under a real bash with stub ``iw``, ``wpa_cli``, ``ping``, ``ip`` and
``systemctl`` first on PATH: the stubs record what they were asked, so "the watch pinged the
configured address, bound to the HaLow interface" is observable.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
STATION_CHECK = REPO / "scripts" / "halow_station_check.sh"
LINK_WATCH = REPO / "scripts" / "halow_link_watch.sh"
BASH = shutil.which("bash") or "/usr/bin/bash"

pytestmark = pytest.mark.skipif(
    not Path(BASH).exists() or shutil.which("flock") is None,
    reason="the HaLow station scripts need bash and flock",
)

STUBS = {
    # `iw dev <if> link`: associated unless NOT_ASSOCIATED is set.
    "iw": '#!/bin/bash\n[ -n "${NOT_ASSOCIATED:-}" ] && { echo "Not connected."; exit 0; }\n'
    'echo "Connected to a8:dd:9f:4d:c6:b1 (on ${2:-halow0})"\n',
    # `ping ...`: records its arguments; answers unless PING_FAILS is set.
    "ping": '#!/bin/bash\necho "$*" >> "$PING_LOG"\n[ -z "${PING_FAILS:-}" ]\n',
    # `wpa_cli -i halow0 get_network 0 scan_freq`: the live pin.
    "wpa_cli": '#!/bin/bash\n[ -n "${LIVE_SCAN_FREQ:-}" ] && echo "$LIVE_SCAN_FREQ" || echo FAIL\n',
    "ip": "#!/bin/bash\nexit 0\n",
    "systemctl": "#!/bin/bash\nexit 1\n",
}


@pytest.fixture
def station(tmp_path):
    """A stub bin directory, a routing file path and the environment the scripts run in."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in STUBS.items():
        stub = bin_dir / name
        stub.write_text(body)
        stub.chmod(0o755)
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("HALOW_")},
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HALOW_ROUTING_FILE": str(tmp_path / "halow-routing"),
        "HALOW_WATCH_STATE": str(tmp_path / "state"),
        "HALOW_WATCH_DRY_RUN": "1",
        "PING_LOG": str(tmp_path / "ping.log"),
    }
    return tmp_path, env


def routing(tmp_path: Path, body: str) -> None:
    (tmp_path / "halow-routing").write_text(body)


def run(script: Path, env: dict[str, str], **extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [BASH, str(script)],
        capture_output=True,
        text=True,
        env={**env, **extra},
        timeout=60,
        stdin=subprocess.DEVNULL,
    )


def pings(tmp_path: Path) -> list[str]:
    log = tmp_path / "ping.log"
    return log.read_text().splitlines() if log.exists() else []


def scan_lines(result: subprocess.CompletedProcess[str]) -> list[str]:
    return [ln for ln in result.stdout.splitlines() if "scan_freq" in ln]


# ------------------------------------------------------------------------- station check


def test_the_station_check_expects_the_scan_pin_the_routing_file_names(station):
    tmp_path, env = station
    routing(tmp_path, "HALOW_SCAN_FREQ=5640\n")
    # The script reads /etc/wpa_supplicant/wpa_supplicant-<if>.conf; point the interface at a
    # name whose file cannot exist, so the "in file" check fails for the same reason on any host.
    result = run(STATION_CHECK, env, HALOW_IF="halowx", LIVE_SCAN_FREQ="5640")
    lines = scan_lines(result)
    assert any(ln.startswith("PASS scan_freq=5640 live") for ln in lines), result.stdout
    assert any(ln.startswith("FAIL scan_freq=5640 in /etc/wpa_supplicant/") for ln in lines)
    assert not any("SKIP" in ln for ln in lines)


def test_a_live_pin_on_another_channel_fails_the_check(station):
    tmp_path, env = station
    routing(tmp_path, "HALOW_SCAN_FREQ=5640\n")
    result = run(STATION_CHECK, env, HALOW_IF="halowx", LIVE_SCAN_FREQ="5520")
    assert any(ln.startswith("FAIL scan_freq=5640 live") for ln in scan_lines(result))
    assert result.returncode == 1


def test_without_a_configured_channel_the_scan_checks_are_skipped_not_guessed(station):
    tmp_path, env = station
    routing(tmp_path, "HALOW_IF=halowx\n")
    result = run(STATION_CHECK, env, LIVE_SCAN_FREQ="5520")
    lines = scan_lines(result)
    assert len(lines) == 2 and all(ln.startswith("SKIP ") for ln in lines), result.stdout
    # the retired access point's channel is nowhere in the output, as a pass or as an expectation
    assert "5520" not in result.stdout


def test_a_missing_routing_file_is_the_same_as_an_empty_one(station):
    _, env = station
    result = run(STATION_CHECK, env, HALOW_IF="halowx")
    assert [ln.split(" ")[0] for ln in scan_lines(result)] == ["SKIP", "SKIP"]


def test_on_the_alta_the_station_check_judges_its_watchdog_not_the_pis_lease_timer(station):
    tmp_path, env = station
    # The Alta has halow-watchdog, which renews a missing lease and keeps the source rule; the
    # Pi's halow-lan-routes timer and DHCP kick are not installed there.
    (tmp_path / "bin" / "systemctl").write_text(
        '#!/bin/bash\ncase "$*" in *halow-watchdog.service*) exit 0 ;; esac\nexit 1\n'
    )
    result = run(STATION_CHECK, env, HALOW_IF="halowx")
    assert "PASS halow-watchdog.service active" in result.stdout.splitlines(), result.stdout
    assert "halow-lan-routes" not in result.stdout, result.stdout


# ---------------------------------------------------------------------------- link watch


def test_the_link_watch_pings_the_routing_files_peer_bound_to_the_halow_interface(station):
    tmp_path, env = station
    routing(tmp_path, "HALOW_IF=halow7\nHALOW_PEER_ADDR=192.168.1.61\n")
    result = run(LINK_WATCH, env)
    assert result.returncode == 0, result.stderr
    (call,) = pings(tmp_path)
    assert "-I halow7" in call and call.split()[-1] == "192.168.1.61"
    assert (tmp_path / "state" / "down").read_text().strip() == "0"


def test_the_environment_overrides_the_routing_files_peer(station):
    tmp_path, env = station
    routing(tmp_path, "HALOW_PEER_ADDR=192.168.1.61\n")
    run(LINK_WATCH, env, HALOW_WATCH_AP="192.0.2.9")
    assert [c.split()[-1] for c in pings(tmp_path)] == ["192.0.2.9"]


def test_with_no_peer_anywhere_the_watch_judges_the_association_alone(station):
    tmp_path, env = station
    result = run(LINK_WATCH, env, PING_FAILS="1")
    assert result.returncode == 0
    assert pings(tmp_path) == [], "a ping went to an address nobody configured"
    assert (tmp_path / "state" / "down").read_text().strip() == "0"


def test_the_retired_access_points_address_is_not_a_default(station):
    tmp_path, env = station
    run(LINK_WATCH, env)
    assert not any("10.41.254.1" in c for c in pings(tmp_path))
    assert "10.41.254.1" not in LINK_WATCH.read_text().split("set -u", 1)[1]


def test_an_unanswered_peer_counts_as_a_down_check_and_is_logged(station):
    tmp_path, env = station
    routing(tmp_path, "HALOW_PEER_ADDR=192.168.1.61\n")
    run(LINK_WATCH, env, PING_FAILS="1")
    assert (tmp_path / "state" / "down").read_text().strip() == "1"
    log = (tmp_path / "state" / "link-watch.log").read_text()
    assert "link down" in log and "192.168.1.61" in log


def test_a_station_that_lost_its_association_is_down_even_when_no_peer_is_set(station):
    tmp_path, env = station
    run(LINK_WATCH, env, NOT_ASSOCIATED="1")
    assert (tmp_path / "state" / "down").read_text().strip() == "1"
    assert pings(tmp_path) == []


def test_the_watch_restarts_the_supplicant_after_the_configured_number_of_failed_checks(station):
    tmp_path, env = station
    routing(tmp_path, "HALOW_PEER_ADDR=192.168.1.61\n")
    run(LINK_WATCH, env, PING_FAILS="1", HALOW_WATCH_RELOAD_AFTER="2")
    log = tmp_path / "state" / "link-watch.log"
    assert "DRY-RUN" not in log.read_text(), "one failed check is below the threshold"
    run(LINK_WATCH, env, PING_FAILS="1", HALOW_WATCH_RELOAD_AFTER="2")
    assert "DRY-RUN: would restart wpa_supplicant@halow0" in log.read_text()
