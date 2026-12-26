#!/usr/bin/python3
"""Development launcher: the real server on loopback, safe to run unprivileged.

  /usr/bin/python3 tests/devserver.py [--port N] [--password PW] [--rtk-stage STAGE | --network-only]

* Read-only queries (`nmcli ... show/list`, `ip -j ... show/get`, `systemctl
  show/is-active`, `journalctl`, `ping`, `iw dev wlan0 link`) run for real,
  so the panel shows this machine's devices, services and reachability.
* The HaLow tools that need root (hostapd_cli_s1g, morse_cli, `iw station
  dump`, the AP's journal, debugfs) answer from the samples captured on the
  Orange Pi in tests/fixtures; `morse_cli stats` alternates between two of
  them, so the histograms show deltas.
* Everything that would change the system (nmcli modify/connect/..., busctl
  checkpoints, Wi-Fi rescans, systemctl restart, rtk-base-configure) is NOT
  executed: it is logged and answered with a simulated success.
* The access-point backend is the in-memory fake from tests/fakes.py.
* --rtk-stage runs the real base-station backend on temporary state files in
  that workflow stage; "verified" also replays the captured RTCM stream as
  the service's TCP output. Without it the Base station tab is unavailable.
* --network-only shows the panel of an access point without a base.
* The state directory is temporary and removed on exit.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import signal
import socket
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fakes import FakeApBackend  # noqa: E402

from netpanel import halow, rtkbase  # noqa: E402
from netpanel.auth import PasswordStore  # noqa: E402
from netpanel.runner import CommandResult, run_command  # noqa: E402
from netpanel.server import create_server  # noqa: E402

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
_QUERIES = (["device", "show"], ["device", "wifi", "list"], ["connection", "show"])
# The first sample, then the later one: the histograms show their difference
# until the baseline moves on (about a minute).
_STATS = itertools.chain(["morse-stats-1.json"], itertools.repeat("morse-stats-2.json"))
_MMRC = itertools.chain(["mmrc-table-1.csv"], itertools.repeat("mmrc-table-2.csv"))
RTK_STAGES = ("surveying", "survey-complete", "locked", "verified")
SURVEY_ECEF = ["-238237.5691", "-4510510.9654", "4488496.1410"]


def fixture(name: str) -> str:
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as source:
        return source.read()


def _fixture_answer(argv: list[str]) -> str | None:
    """Captured output for the root-only HaLow queries."""
    if argv[0] == halow.HOSTAPD_CLI:
        return fixture("hostapd-all-sta.txt" if argv[-1] == "all_sta" else "hostapd-status.txt")
    if argv[0] == halow.MORSE_CLI:
        return fixture(next(_STATS) if "stats" in argv else "morse-channel.txt")
    if argv[:2] == ["iw", "dev"] and "station" in argv:
        return fixture("iw-station-dump.txt")
    if argv[0] == "journalctl" and halow.AP_UNIT in argv and "json" in argv:
        return fixture("ap-journal.jsonl")
    return None


def _is_query(argv: list[str]) -> bool:
    if argv[0] == "ip" and "-j" in argv and ("show" in argv or "get" in argv):
        return True
    if argv[:2] in (["systemctl", "show"], ["systemctl", "is-active"]) or argv[0] in ("journalctl", "ping"):
        return True
    if argv == ["iw", "dev", "wlan0", "link"]:
        return True
    if argv[0] != "nmcli":
        return False
    words = argv[1:]
    while words and words[0] in ("-t", "-f"):
        words = words[2:] if words[0] == "-f" else words[1:]
    return any(words[:len(query)] == query for query in _QUERIES)


def dev_runner(argv, input=None, timeout=30):
    argv = list(argv)
    answer = _fixture_answer(argv)
    if answer is not None:
        return CommandResult(0, answer, "")
    if _is_query(argv):
        if "--rescan" in argv:
            argv[argv.index("--rescan") + 1] = "no"  # a rescan needs privileges and disturbs the radio
        return run_command(argv, None, timeout)
    # argv never carries secrets, so it is safe to log.
    print(f"[dev] simulated, not executed: {' '.join(argv)}", file=sys.stderr)
    if argv[0] == "busctl" and "CheckpointCreate" in argv:
        return CommandResult(0, '{"type":"o","data":["/org/freedesktop/NetworkManager/Checkpoint/1"]}\n', "")
    if argv[0] == "busctl":
        return CommandResult(0, '{"type":"a{su}","data":[{}]}\n', "")
    return CommandResult(0, "", "")


def dev_read(path: str) -> str:
    """debugfs needs root: the rate-control table comes from the samples."""
    if path.endswith("/morse/mmrc_table_csv"):
        return fixture(next(_MMRC))
    with open(path, encoding="utf-8", errors="replace") as source:
        return source.read()


# ---------------------------------------------------------------- base station


def _iso(seconds_ago: float) -> str:
    return datetime.fromtimestamp(time.time() - seconds_ago, timezone.utc).isoformat(timespec="seconds")


def _write(directory: str, name: str, value) -> None:
    with open(os.path.join(directory, name), "w", encoding="utf-8") as out:
        json.dump(value, out)


def _replay_rtcm() -> int:
    """A local TCP server that sends the captured RTCM once a second, like port 5017."""
    with open(os.path.join(FIXTURES, "lc29h-msm7.rtcm"), "rb") as source:
        data = source.read()
    server = socket.create_server(("127.0.0.1", 0))

    def serve(connection):
        with connection:
            try:
                while True:
                    connection.sendall(data)
                    time.sleep(1)
            except OSError:
                pass

    def accept():
        while True:
            connection, _ = server.accept()
            threading.Thread(target=serve, args=(connection,), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    return server.getsockname()[1]


def rtk_backend(stage: str, root: str) -> rtkbase.RtkBase:
    """The real backend on state files in `stage`; receiver and systemd
    actions go through dev_runner and are only logged."""
    state_dir, config_dir = os.path.join(root, "state"), os.path.join(root, "config")
    os.makedirs(state_dir)
    os.makedirs(config_dir)
    boot = os.path.join(root, "boot_id")
    with open(boot, "w") as out:
        out.write("dev-boot\n")
    _write(state_dir, "survey-started.json", {"started_at": _iso(3 * 3600 + 600), "duration_s": 43200,
                                              "sample_limit_m": 15.0})
    _write(state_dir, "survey-status.json", {
        "valid": 1 if stage == "surveying" else 2, "ecef_m": SURVEY_ECEF, "mean_accuracy_m": 1.8,
        "observations": 11234, "captured_at": _iso(600), "time_of_week": 1.0})
    if stage in ("locked", "verified"):
        _write(state_dir, "accepted-position.json", {
            "ecef_m": SURVEY_ECEF, "coordinate_source": "survey", "accepted_at": _iso(1800),
            "boot_id": "dev-boot" if stage == "verified" else "boot-before-power-cycle",
            "cold_boot_verified": stage == "verified"})
    if stage == "verified":
        _write(state_dir, "fixed-verified", {"ecef_m": SURVEY_ECEF})
    active = stage == "verified"

    def runner(argv, input=None, timeout=30):
        if argv[:3] == ["systemctl", "show", rtkbase.UNIT]:
            state = "active\nSubState=running" if active else "failed\nSubState=failed"
            return CommandResult(0, f"LoadState=loaded\nActiveState={state}\nResult=success\nNRestarts=0\n"
                                    f"StateChangeTimestamp=@{int(time.time()) - 900}\nUnitFileState=enabled\n", "")
        if argv[0] == "journalctl" and rtkbase.UNIT in argv:
            return CommandResult(0, f"{_iso(900)} orangepi4pro str2str[1234]: stream server start\n", "")
        if argv[0] == "ss":
            lines = ["LISTEN 0 5 0.0.0.0:5017 0.0.0.0:*", "LISTEN 0 5 0.0.0.0:2101 0.0.0.0:*",
                     "ESTAB 0 0 192.168.1.61:2101 192.168.1.184:40000"] if active else []
            return CommandResult(0, "\n".join(lines) + "\n", "")
        return dev_runner(argv, input, timeout)

    monitor = rtkbase.StreamMonitor(("127.0.0.1", _replay_rtcm() if active else 9))
    return rtkbase.RtkBase(runner=runner, config_dir=config_dir, state_dir=state_dir, boot_id_path=boot,
                           monitor=monitor)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=0, help="default: any free port")
    parser.add_argument("--password", default="devpassword", help="admin password (default: devpassword)")
    base = parser.add_mutually_exclusive_group()
    base.add_argument("--rtk-stage", choices=RTK_STAGES, help="run the base-station tab in this workflow stage")
    base.add_argument("--network-only", action="store_true", help="the panel of a board without a base")
    args = parser.parse_args()

    def stop(signum, frame):
        raise SystemExit(0)  # unwinds through the `with`, removing the state directory

    signal.signal(signal.SIGTERM, stop)
    halow._read_text = dev_read
    with tempfile.TemporaryDirectory(prefix="netpanel-dev-") as state_dir:
        PasswordStore(state_dir).set(args.password)
        rtk = rtk_backend(args.rtk_stage, os.path.join(state_dir, "rtk")) if args.rtk_stage else None
        server = create_server("127.0.0.1", args.port, state_dir=state_dir, runner=dev_runner,
                               ap_backend=FakeApBackend(), rtk_backend=rtk,
                               rtk_unavailable="Start the dev server with --rtk-stage to show the base station.",
                               network_only=args.network_only)
        print(f"netpanel dev server: http://127.0.0.1:{server.server_address[1]}/ "
              f"(password: {args.password})", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
