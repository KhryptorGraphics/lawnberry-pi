#!/usr/bin/env python3
"""How long the event loop is held on this computer, and how long a stop takes when it hangs.

Starts the real outputs guard and the real backend with ``SIM_MODE=1`` in a folder of its own under
/tmp, on a free port of the loopback, under the CPU and memory limits of the backend's unit. The
servo board and the relay pins are two files (``tests/integration/outputs_rig.py``). No service, no
device, no database and no port of the mower is touched. Run it from a checkout or a copy of one:

    .venv/bin/python scripts/stop_time_bench.py                 # about 30 minutes
    .venv/bin/python scripts/stop_time_bench.py --minutes 0.5 --runs 3
    .venv/bin/python scripts/stop_time_bench.py --quota none    # is it the quota that holds it?

``scripts/stop_time_bench_on_the_pi.sh`` copies what it needs to the Pi and runs it there.

It prints, with the mower authorised and its levers forward all the time:

- the longest gap between two beats (0.1 s apart when nothing holds the loop) while it idles, with
  the dashboard's requests, with a page load, a mission start, a recording and a capture, and with a
  disk that answers 0.3 s late; and how long the CPU quota stopped the whole process meanwhile;
- the time from SIGSTOP and from SIGKILL to the safe outputs, each run with a fresh backend, and
  how long that backend's first page load held the loop.

The gap may be at most ``outputs_guard_timeout_ms`` (config/limits.yaml), or the guard ends a
healthy backend; the time to the safe outputs at most 700 ms (R25, less the levers' 500 ms, R26).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests" / "unit"), str(ROOT / "tests" / "integration")]

from outputs_rig import SharedChip, SharedGpio, write_fakes  # noqa: E402

BLADE, KILL = 26, 20
NEUTRAL = {0: 1470, 2: 1535, 1: 1180}  # channel -> pulse in microseconds
MEASURED = "measured_at: bench, measured_by: bench"
CALIBRATION = f"""actuators:
  left_lever: {{ us_min: 1100, us_center: 1470, us_max: 1900, reversed: false,
    dead_band_us: [1460, 1480], {MEASURED} }}
  right_lever: {{ us_min: 1100, us_center: 1535, us_max: 1900, reversed: true,
    dead_band_us: [1525, 1545], {MEASURED} }}
  throttle: {{ us_min: 1180, us_max: 1800, reversed: false, {MEASURED} }}
"""
LAT, LON = 37.4220, -122.0841  # where the simulated GPS is


class Bench:
    def __init__(self, base: Path, quota: str, memory: str) -> None:
        self.base = base
        wanted = {"CPUQuota": quota, "MemoryMax": memory}
        self.limits = {name: value for name, value in wanted.items() if value != "none"}
        config = base / "config"
        own_files = shutil.ignore_patterns("secrets.json", "*.local.yaml")
        shutil.copytree(ROOT / "config", config, ignore=own_files)
        self._set(config / "tractor.yaml", r"^enabled: false", "enabled: true")
        (config / "tractor.local.yaml").write_text(CALIBRATION)
        limits = config / "limits.yaml"
        self.limit_ms = int(
            re.search(r"^outputs_guard_timeout_ms: (\d+)", limits.read_text(), re.M).group(1)
        )
        # What the owner still has to measure, so that a mission can start in the simulation.
        self._set(limits, r"^attestation_clear_distance_m: null", "attestation_clear_distance_m: 5")
        self._set(limits, r"^engine_running_voltage: null", "engine_running_voltage: 1.0")
        self._set(limits, r"^engine_running_sustain_s: null", "engine_running_sustain_s: 0")
        for name in ("data", "logs"):
            (base / name).mkdir()
        write_fakes(base / "fakes")
        self.chip, self.gpio = SharedChip(base), SharedGpio(base)
        self.chip.power_on()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        path = [base / "fakes", ROOT / "tests/unit", ROOT / "tests/integration", ROOT]
        own = ("LAWNBERRY_", "HALOW_", "NTRIP_", "THOR_", "LAWN_")
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(own)}
        self.env.update(
            PYTHONPATH=os.pathsep.join(map(str, path)),
            PYTHONUNBUFFERED="1",
            RIG_DIR=str(base),
            OPERATOR_AUTH_REQUIRED="0",
            GLOBAL_RATE_LIMIT_RATE="1000000",
            GLOBAL_RATE_LIMIT_BURST="1000000",
            LAWNBERRY_CONFIG_DIR=str(config),
            LAWNBERRY_DATA_DIR=str(base / "data"),
            LAWNBERRY_LOG_DIR=str(base / "logs"),
            DB_PATH=str(base / "data" / "lawnberry.db"),
            GPS_DEVICE="/nonexistent",
            LAWNBERRY_OUTPUTS_GUARD=str(base / "guard.sock"),
        )
        self.log = open(base / "bench.log", "a")
        self.guard = self._run([sys.executable, "-m", "backend.src.cli.outputs_guard"], "0")
        self.backend: subprocess.Popen | None = None
        self.pid = 0

    @staticmethod
    def _set(path: Path, pattern: str, to: str) -> None:
        text, count = re.subn(pattern, to, path.read_text(), flags=re.M)
        assert count == 1, f"{path.name}: {pattern}"
        path.write_text(text)

    def _run(self, command: list[str], sim_mode: str) -> subprocess.Popen:
        env = {**self.env, "SIM_MODE": sim_mode}
        return subprocess.Popen(command, cwd=self.base, env=env, stdout=self.log, stderr=self.log)

    # ---- the backend ----------------------------------------------------------------------------

    def start(self, patient: bool = False) -> float:
        """Start the backend and wait until it serves; how long that took. ``patient``: the guard
        leaves it alone however long its event loop is held, so that the hold can be measured."""
        started = time.monotonic()
        self.env.pop("RIG_GUARD_LIMIT_S", None)
        if patient:
            self.env["RIG_GUARD_LIMIT_S"] = "60"
        command = [sys.executable, "-m", "uvicorn", "outputs_rig:app", "--host", "127.0.0.1"]
        command += ["--port", str(self.port), "--workers", "1", "--no-proxy-headers"]
        command += ["--http", "backend.src.core.uvicorn_protocol:LawnBerryHttpProtocol"]
        command += ["--ws-max-size", "65536", "--timeout-keep-alive", "5", "--backlog", "128"]
        command += ["--timeout-graceful-shutdown", "1"]
        scope = ["systemd-run", "--user", "--scope", "--quiet", "--collect"]
        properties = [part for limit in self.limits.items() for part in ("-p", "=".join(limit))]
        self.backend = self._run([*scope, *properties, *command] if self.limits else command, "1")
        while True:
            try:
                socket.create_connection(("127.0.0.1", self.port), 0.2).close()
                break
            except OSError:
                if self.backend.poll() is not None or time.monotonic() - started > 180:
                    sys.exit(f"the backend did not start; see {self.base}/bench.log")
                time.sleep(0.05)
        self.pid = self.backend.pid  # a scope runs its command in place
        return time.monotonic() - started

    def _group(self, file: str) -> str:
        """A file of the backend's control group; empty when the system does not have it."""
        group = Path(f"/proc/{self.pid}/cgroup").read_text().strip().split("::")[1]
        path = Path("/sys/fs/cgroup") / group.lstrip("/") / file
        return path.read_text() if path.exists() else ""

    def applied(self) -> str:
        """The limits, and which of them this system did not apply."""
        files = {"CPUQuota": "cpu.max", "MemoryMax": "memory.max"}
        said = []
        for name, value in self.limits.items():
            off = self._group(files[name]).split()[:1] in ([], ["max"])
            said.append(f"{name}={value}" + (" (NOT APPLIED on this system)" if off else ""))
        return ", ".join(said) or "none"

    def stopped_ms(self) -> float | None:
        """How long the CPU quota has stopped the backend so far; None without a quota."""
        found = re.search(r"^throttled_usec (\d+)", self._group("cpu.stat"), re.M)
        return int(found.group(1)) / 1000 if found and "CPUQuota" in self.limits else None

    def ask(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = None if method == "GET" else json.dumps(body or {}).encode()
        url = f"http://127.0.0.1:{self.port}{path}"
        head = {"Content-Type": "application/json"}
        request = urllib.request.Request(url, data=data, method=method, headers=head)
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                text = answer.read()
                status = answer.status
        except urllib.error.HTTPError as exc:
            text, status = exc.read(), exc.code
        try:
            return status, json.loads(text)
        except ValueError:
            return status, {}

    def drive(self) -> None:
        for _ in range(5):  # a backend that has just started may still stop itself once
            self.ask("POST", "/api/v2/tractor/clear-emergency")
            status, _ = self.ask("POST", "/rig/drive")
            if status == 200 and self.gpio.levels[BLADE] == 1:
                return
            time.sleep(0.5)
        sys.exit(f"the backend does not drive ({status}); see {self.base}/bench.log")

    def safe(self) -> bool:
        if self.gpio.levels[BLADE] or self.gpio.levels[KILL] or not self.chip.running():
            return False
        return all(
            (ticks := self.chip.pulse_ticks(ch)) is not None and abs(ticks * 4.8828 - us) < 4
            for ch, us in NEUTRAL.items()
        )

    # ---- the measurements -----------------------------------------------------------------------

    def held(self, what: str, work) -> float:
        """Run ``work`` while the mower is driving; print the longest gap between two beats."""
        self.drive()
        self.ask("POST", "/rig/beats")
        before = self.stopped_ms()
        note = work()
        _, gaps = self.ask("POST", "/rig/beats")
        after = self.stopped_ms()
        stopped = "" if after is None or before is None else f"{after - before:.0f}"
        longest = gaps["longest_ms"] or 0.0
        print(
            f"{what:<44}{gaps['beats']:>7}{longest:>10.0f}{gaps['over_150_ms']:>7}"
            f"{gaps['over_250_ms']:>7}{stopped:>10}  {note or ''}",
            flush=True,
        )
        return longest

    def first_page_load(self) -> float | None:
        """The longest gap a fresh backend shows; None when the guard ended it for that."""
        try:
            self.drive()
            self.ask("POST", "/rig/beats")
            page_load(self)
            return self.ask("POST", "/rig/beats")[1]["longest_ms"] or 0.0
        except OSError:
            self.backend.wait(10)
            return None

    def stop_time(self, signum: int) -> float:
        self.drive()
        os.kill(self.pid, signum)
        started = time.monotonic()
        while not self.safe():
            if time.monotonic() - started > 10:
                sys.exit(f"the outputs did not become safe; see {self.base}/bench.log")
            time.sleep(0.0005)
        took = time.monotonic() - started
        self.backend.wait()
        return took * 1000

    def end(self) -> None:
        for process in (self.backend, self.guard):
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()


def requests_of_the_dashboard(bench: Bench, seconds: float) -> str:
    """Four clients that call every GET route in turn, five times a second each: more than the
    pages do, which poll a few routes every 1.5 to 30 s."""
    _, spec = bench.ask("GET", "/openapi.json")
    skip = ("{", "stream", "mjpeg", "selftest")  # the self-test asks for the real cameras and buses
    paths = [p for p, m in spec["paths"].items() if "get" in m and not any(s in p for s in skip)]
    until = time.monotonic() + seconds
    counts = [0] * 4

    def client(n: int) -> None:
        while time.monotonic() < until:
            bench.ask("GET", paths[(counts[n] * 4 + n) % len(paths)])
            counts[n] += 1
            time.sleep(0.2)

    _together([(client, n) for n in range(4)])
    return f"{sum(counts)} requests, {len(paths)} routes"


def _together(work: list[tuple]) -> None:
    threads = [threading.Thread(target=target, args=args) for target, *args in work]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def page_load(bench: Bench) -> str:
    """What a browser asks for when the dashboard, the map and the mower's page open at once."""
    paths = ["/openapi.json", "/health", "/api/v2/dashboard/status", "/api/v2/dashboard/telemetry"]
    paths += ["/api/v2/tractor/state", "/api/v2/controllers", "/api/v2/map/configuration"]
    paths += ["/api/v2/ops/inventory", "/api/v2/diagnostics", "/api/v2/settings/system"]
    paths += ["/api/v2/missions/list", "/api/v2/ai/detectors"]
    _together([(bench.ask, "GET", path) for path in paths])
    return f"{len(paths)} requests at once"


def mission(bench: Bench) -> str:
    """Save a map, preview the coverage, attest and start a mission of 400 waypoints."""
    d = 0.0009  # about 100 m
    ring = [[LON - d, LAT - d], [LON + d, LAT - d], [LON + d, LAT + d], [LON - d, LAT + d]]
    lawn = {"type": "Polygon", "coordinates": [[*ring, ring[0]]]}
    zone = {"zone_id": "lawn", "zone_type": "boundary", "name": "Lawn", "geometry": lawn}
    said = [("map", bench.ask("PUT", "/api/v2/map/configuration", {"zones": [zone]})[0])]
    said.append(("preview", bench.ask("POST", "/api/v2/coverage/preview")[0]))
    points = [
        {"lat": LAT + (n % 20 - 10) * 3e-5, "lon": LON + (n // 20 - 10) * 3e-5} for n in range(400)
    ]
    _, made = bench.ask("POST", "/api/v2/missions/create", {"name": "bench", "waypoints": points})
    _, attest = bench.ask("GET", "/api/v2/tractor/attest")
    said_so = {"sentence": attest.get("sentence"), "distance_m": attest.get("required_distance_m")}
    bench.ask("POST", "/api/v2/tractor/attest", said_so)
    status, answer = bench.ask("POST", f"/api/v2/missions/{made.get('id')}/start")
    said.append(("start", f"{status} {answer.get('detail', '')}".strip()))
    time.sleep(5)
    bench.ask("POST", f"/api/v2/missions/{made.get('id')}/abort")
    return ", ".join(f"{what} {result}" for what, result in said)


def recording(bench: Bench, seconds: float, name: str = "bench") -> str:
    first = bench.ask("POST", "/api/v2/recording/start", {"name": name})[0]
    second = bench.ask("POST", "/api/v2/capture/start", {"name": name})[0]
    time.sleep(seconds)
    ends = [bench.ask("POST", f"/api/v2/{what}/stop")[0] for what in ("recording", "capture")]
    return f"start {first} {second}, stop {ends[0]} {ends[1]}"


def slow_disk(bench: Bench, seconds: float) -> str:
    bench.ask("POST", "/rig/disk?late_s=0.3")
    said = recording(bench, 3, "slow")
    asked = requests_of_the_dashboard(bench, seconds)
    bench.ask("POST", "/rig/disk?late_s=0")
    return f"{said}; {asked}"


def _spread(ms: list[float]) -> str:
    if not ms:
        return "0 runs"
    ms = sorted(ms)
    return (
        f"{len(ms)} runs: shortest {ms[0]:.0f}, median {ms[len(ms) // 2]:.0f}, "
        f"longest {ms[-1]:.0f} ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minutes", type=float, default=10.0, help="idle, and with requests")
    parser.add_argument("--runs", type=int, default=30, help="stops per signal")
    parser.add_argument("--quota", default="80%", help="CPUQuota of the backend, or none")
    parser.add_argument("--memory", default="512M", help="MemoryMax of it, or none")
    parser.add_argument("--keep", action="store_true", help="leave the folder in /tmp")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # each line as it comes, over ssh too
    for signum in (signal.SIGTERM, signal.SIGHUP):  # stopped from outside: end what it started
        signal.signal(signum, lambda n, _: sys.exit(f"stopped by {signal.Signals(n).name}"))

    base = Path(tempfile.mkdtemp(prefix="lawnberry-bench-"))
    bench = Bench(base, args.quota, args.memory)
    try:
        took = bench.start(patient=True)
        model = Path("/proc/device-tree/model")
        host = model.read_text().strip("\0\n") if model.exists() else os.uname().machine
        load = ", ".join(f"{n:.1f}" for n in os.getloadavg())
        print(f"{host}, {os.cpu_count()} CPUs, load {load}, nice {os.nice(0)}")
        print(f"code {ROOT}, limits: {bench.applied()}; the backend started in {took:.1f} s\n")
        print(f"{'gaps between beats, mower driving':<44}{'beats':>7}{'longest':>10}", end="")
        print(f"{'>150':>7}{'>250':>7}{'stopped':>10}  (ms; stopped = by the CPU quota)")
        seconds = args.minutes * 60
        longest = [
            bench.held("first page load", lambda: page_load(bench)),
            bench.held("map, coverage preview, mission start", lambda: mission(bench)),
            bench.held("idle", lambda: time.sleep(seconds)),
            bench.held("requests", lambda: requests_of_the_dashboard(bench, seconds)),
            bench.held("recording and capture", lambda: recording(bench, 10)),
            bench.held("slow disk (0.3 s late)", lambda: slow_disk(bench, 20)),
        ]
        worst = max(longest)
        print(f"\nlongest gap {worst:.0f} ms, limit {bench.limit_ms} ms, margin ", end="")
        print(f"{bench.limit_ms - worst:.0f} ms\n")
        bench.backend.kill()
        bench.backend.wait()
        first: list[float] = []
        ended = 0
        for signum in (signal.SIGSTOP, signal.SIGKILL):
            times: list[float] = []
            while len(times) < args.runs:
                bench.start()
                gap = bench.first_page_load()
                if gap is None:
                    ended += 1
                    if ended > args.runs:
                        sys.exit(f"the guard ended {ended} healthy backends; see {base}/bench.log")
                    continue
                first.append(gap)
                times.append(bench.stop_time(signum))
            print(f"{signal.Signals(signum).name} to safe outputs, {_spread(times)} (at most 700)")
        print(f"first page load of a fresh backend, {_spread(first)} (at most {bench.limit_ms})")
        print(f"healthy backends the guard ended: {ended}")
    finally:
        bench.end()
        if args.keep:
            print(f"kept: {base}")
        else:
            shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    main()
