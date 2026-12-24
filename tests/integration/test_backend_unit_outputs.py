"""Whatever ends or hangs the backend, levers go neutral, throttle idle and relays off.

Each test starts two throw-away systemd *user* units rendered from the shipped
``systemd/lawnberry-backend.service`` and ``lawnberry-outputs-guard.service``: start types,
watchdogs, order, kill and restart settings, CPU and memory limits, ``ExecStopPost`` and the uvicorn
flags are the real ones, and so are the backend, the guard and the helper. The servo board and the
relay pins are the files of ``outputs_rig.py``. Skipped where no user manager answers.

The limits asserted here are loose (the suite shares its host); the measured time of each case is
printed (``pytest -s``).
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
from contextlib import suppress
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BACKEND, GUARD = "lawnberry-backend", "lawnberry-outputs-guard"
RUNTIME = Path(os.environ.get("XDG_RUNTIME_DIR", "/nonexistent"))
sys.path[:0] = [str(ROOT / "tests" / "unit"), str(Path(__file__).parent)]

from outputs_rig import SharedChip, SharedGpio, write_fakes  # noqa: E402

BLADE, KILL = 26, 20
LEFT, THROTTLE, RIGHT = 0, 1, 2
#: The pulses "measured at the mower": none of them is an example value of tractor.yaml.
NEUTRAL = {LEFT: 1470, RIGHT: 1535, THROTTLE: 1180}
LIMIT_S = 6.0

TRACTOR = """
enabled: true
pca9685: { address: 0x41, bus: 3, frequency_hz: 50 }
actuators:
  left_lever:  { channel: 0, us_min: 1000, us_center: 1500, us_max: 2000 }
  throttle:    { channel: 1, us_min: 1100, us_max: 1900, bidirectional: false }
  right_lever: { channel: 2, us_min: 1000, us_center: 1500, us_max: 2000 }
relays:
  blade_pto: { gpio: 26 }
  engine_kill: { gpio: 20 }
"""
_LEVER = "us_min: 1100, us_max: 1900, reversed: {reversed}, measured_at: x, measured_by: y"
CALIBRATION = f"""
actuators:
  left_lever:  {{ us_center: 1470, dead_band_us: [1460, 1480], {_LEVER.format(reversed="false")} }}
  right_lever: {{ us_center: 1535, dead_band_us: [1525, 1545], {_LEVER.format(reversed="true")} }}
  throttle: {{ us_min: 1180, us_max: 1800, reversed: false, measured_at: x, measured_by: y }}
"""

# What a user manager cannot apply (accounts, capabilities, the mount sandbox) or what would read
# this machine's own settings and secrets. Everything else in [Service] stays as shipped.
NOT_IN_A_USER_UNIT = re.compile(
    r"(User|Group|SupplementaryGroups|AmbientCapabilities|CapabilityBoundingSet|Protect\w+"
    r"|PrivateTmp|ReadWritePaths|EnvironmentFile|WorkingDirectory|Environment|SyslogIdentifier"
    r"|StandardOutput|StandardError|Nice|OOMScoreAdjust)="
)


def _user_manager() -> bool:
    if shutil.which("systemctl") is None:
        return False
    asked = subprocess.run(
        ["systemctl", "--user", "show", "-p", "Version"], capture_output=True, timeout=10
    )
    return asked.returncode == 0


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _user_manager(), reason="no systemd user manager"),
]


class BackendUnit:
    def __init__(self, base: Path) -> None:
        self.base = base
        self.units = {real: f"{real}-test-{uuid.uuid4().hex[:8]}" for real in (GUARD, BACKEND)}
        self.name, self.guard = f"{self.units[BACKEND]}.service", f"{self.units[GUARD]}.service"
        self.folder = RUNTIME / "systemd" / "user"
        self.config = base / "config"
        shutil.copytree(ROOT / "config", self.config)
        (self.config / "hardware.yaml").write_text("{}\n")  # no sensor of this host is opened
        (self.config / "tractor.yaml").write_text(TRACTOR)
        (self.config / "tractor.local.yaml").write_text(CALIBRATION)
        for name in ("data", "logs"):
            (base / name).mkdir()
        write_fakes(base / "fakes")
        self.chip, self.gpio = SharedChip(base), SharedGpio(base)
        self.chip.power_on()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.log = base / "unit.log"

    def install(self, app: str = "outputs_rig:app") -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        for real, here in self.units.items():
            (self.folder / f"{here}.service").write_text(self.rendered(real, app))

    def rendered(self, name: str, app: str) -> str:
        text = (ROOT / "systemd" / f"{name}.service").read_text()
        text = re.sub(r"\\\n\s*", " ", text.replace("@LB_ROOT@", str(ROOT)))
        unit, service = text.split("[Install]")[0].split("[Service]")
        order = []  # what the two units say about each other
        for line in unit.splitlines():
            key, _, names = line.partition("=")
            ours = [n for n in names.split() if n.removesuffix(".service") in self.units]
            if ours and not line.startswith("#"):
                order.append(f"{key}={' '.join(ours)}")
        lines = [
            line
            for line in service.splitlines()
            if line and not line.startswith("#") and not NOT_IN_A_USER_UNIT.match(line)
        ]
        service = "\n".join(["[Unit]", *order, "[Service]", *lines])
        changes = [(f"{ROOT}/.venv/bin/python", sys.executable)]
        if name == BACKEND:
            changes += [
                (f"{ROOT}/.venv/bin/uvicorn", f"{sys.executable} -m uvicorn"),
                ("backend.src.main:app --host 0.0.0.0 --port 8081", f"{app} --port {self.port}"),
                ("RestartSec=10", "RestartSec=1"),  # only the wait before the next start
            ]
        for real, here in (*changes, *self.units.items()):
            assert real in service, real
            service = service.replace(real, here)
        path = [self.base / "fakes", ROOT / "tests/unit", ROOT / "tests/integration", ROOT]
        env = {
            "PYTHONPATH": ":".join(map(str, path)),
            "PYTHONUNBUFFERED": "1",
            "SIM_MODE": "0",
            "RIG_DIR": self.base,
            "OPERATOR_AUTH_REQUIRED": "0",
            "LAWNBERRY_CONFIG_DIR": self.config,
            "LAWNBERRY_DATA_DIR": self.base / "data",
            "LAWNBERRY_LOG_DIR": self.base / "logs",
            "GPS_DEVICE": "/nonexistent",
            "LAWNBERRY_OUTPUTS_GUARD": RUNTIME / self.units[GUARD] / "socket",
            # Without a second controller's heartbeat configured the platform does not enable (R36).
            "LAWNBERRY_CONTROLLER_ROLE": "primary",
            "LAWNBERRY_CONTROLLER_ADDRESS": "127.0.0.1",
            "LAWNBERRY_CONTROLLER_PEER_ADDRESS": "127.0.0.2",
            "LAWNBERRY_CONTROLLER_LINK_TRANSPORT": "ethernet",
            "LAWNBERRY_CONTROLLER_LINK_PORT": "47800",
            "LAWNBERRY_CONTROLLER_LINK_KEY": "test-key",
        }
        extra = [f"Environment={key}={value}" for key, value in env.items()]
        extra += [f"WorkingDirectory={self.base}", "Nice=19"]
        extra += [f"StandardOutput=append:{self.log}", f"StandardError=append:{self.log}"]
        return service + "\n" + "\n".join(extra) + "\n"

    def systemctl(self, *args: str, timeout: float = 60.0) -> str:
        done = subprocess.run(
            ["systemctl", "--user", *args], capture_output=True, text=True, timeout=timeout
        )
        return done.stdout.strip()

    def show(self, key: str, unit: str | None = None) -> str:
        return self.systemctl("show", "-p", key, "--value", unit or self.name)

    def start(self) -> None:
        self.install()
        self.systemctl("start", self.name)
        assert self.show("ActiveState") == "active", self.tail()
        self.wait(self.answers, 10.0)

    def answers(self) -> bool:
        with suppress(OSError):
            socket.create_connection(("127.0.0.1", self.port), 0.2).close()
            return True
        return False

    def post(self, path: str) -> None:
        url = f"http://127.0.0.1:{self.port}{path}"
        with urllib.request.urlopen(urllib.request.Request(url, method="POST"), timeout=10):
            pass

    def drive(self) -> None:
        self.post("/rig/drive")
        assert self.gpio.levels[BLADE] == self.gpio.levels[KILL] == 1
        now = self.pulses()
        assert now[LEFT] > 1750 and now[THROTTLE] > 1750, now
        assert now[RIGHT] < 1250, "this lever's servo is mounted the other way round"

    def pulses(self) -> dict[int, int | None]:
        """Microseconds each servo gets now; None without a pulse."""
        ticks = {ch: self.chip.pulse_ticks(ch) for ch in (LEFT, RIGHT, THROTTLE)}
        running = self.chip.running()
        return {
            ch: None if t is None or not running else round(t * 20_000 / 4096)
            for ch, t in ticks.items()
        }

    def safe(self) -> bool:
        off = self.gpio.levels[BLADE] == self.gpio.levels[KILL] == 0
        now = self.pulses()
        return off and all(
            now[ch] is not None and abs(now[ch] - us) <= 3 for ch, us in NEUTRAL.items()
        )

    def wait(self, condition, limit_s: float) -> float:
        started = time.monotonic()
        while not condition():
            assert time.monotonic() - started < limit_s, self.tail()
            time.sleep(0.002)
        return time.monotonic() - started

    def time_to_safe(self, case: str) -> float:
        took = self.wait(self.safe, LIMIT_S)
        print(f"\n{case}: levers neutral, throttle idle, relays off after {took * 1000:.0f} ms")
        return took

    def said(self, who: str = "safe outputs:") -> list[str]:
        """What the helper (or "outputs guard:") reported so far, one line per run. Not that a user
        manager may lock less memory than the guard asks for (GitHub's runners)."""
        if not self.log.exists():
            return []
        lines = self.log.read_text().splitlines()
        return [x for x in lines if x.startswith(who) and "memory not locked" not in x]

    def tail(self) -> str:
        log = self.log.read_text()[-3000:] if self.log.exists() else "(no log)"
        return f"{self.pulses()} {bytes(self.gpio.levels[20:27])}\n{log}"

    def remove(self) -> None:
        self.systemctl("kill", "-s", "KILL", self.name, self.guard)
        self.systemctl("stop", self.name, self.guard)
        self.systemctl("reset-failed", self.name, self.guard)
        for name in (self.name, self.guard):
            (self.folder / name).unlink(missing_ok=True)


@pytest.fixture
def unit(tmp_path):
    made = BackendUnit(tmp_path)
    try:
        yield made
    finally:
        made.remove()


@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGSTOP, signal.SIGSEGV])
def test_a_dead_or_hung_backend_leaves_the_outputs_safe_and_comes_back(unit, sig):
    unit.start()
    unit.drive()
    pid = int(unit.show("MainPID"))
    if sig == signal.SIGKILL:  # the neutral is the one it used, whatever the files say by now
        (unit.config / "tractor.yaml").write_text("enabled: [")
    os.kill(pid, sig)
    unit.time_to_safe(signal.Signals(sig).name)
    for who in ("outputs guard:", "safe outputs:"):
        unit.wait(lambda who=who: len(unit.said(who)) == 1, LIMIT_S)
        [line] = unit.said(who)
        assert "NOT CONFIRMED" not in line and "left_lever 1470 us" in line, line

    unit.wait(lambda: unit.show("NRestarts") == "1" and unit.answers(), 30.0)
    assert int(unit.show("MainPID")) not in (0, pid)
    assert unit.safe(), "the next backend parks too and drives nothing by itself"


def test_a_clean_stop_parks_at_once_although_a_camera_stream_is_open(unit):
    unit.start()
    unit.drive()
    stream = urllib.request.urlopen(f"http://127.0.0.1:{unit.port}/rig/stream", timeout=10)
    assert stream.read(1) == b"."
    started = time.monotonic()
    unit.systemctl("stop", "--no-block", unit.name)
    unit.time_to_safe("clean stop with an open stream")
    unit.wait(lambda: unit.show("ActiveState") == "inactive", 25.0)
    print(f"stopped after {time.monotonic() - started:.1f} s")
    assert unit.show("Result") == "success"
    assert unit.safe() and len(unit.said()) == 1
    assert unit.said("outputs guard:") == [], "a wanted stop is no fault"
    log = unit.log.read_text()  # uvicorn ends itself with the signal: nothing runs at exit
    for last in ("tractor outputs parked", "shutdown complete", "Finished server process"):
        assert last in log, f"lost from the log: {last}"
    stream.close()


def test_the_guard_and_the_backend_hung_together_leave_it_to_systemd(unit):
    unit.start()
    unit.drive()
    for name in (unit.guard, unit.name):
        os.kill(int(unit.show("MainPID", name)), signal.SIGSTOP)
    unit.time_to_safe("SIGSTOP of both")
    unit.wait(lambda: len(unit.said()) == 1, LIMIT_S)


@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGSTOP])
def test_the_backend_stops_the_mower_itself_when_the_guard_is_lost(unit, sig):
    unit.start()
    unit.drive()
    pid = unit.show("MainPID")
    os.kill(int(unit.show("MainPID", unit.guard)), sig)
    unit.time_to_safe(f"guard lost ({signal.Signals(sig).name})")
    assert unit.show("MainPID") == pid and unit.said() == []
    assert "Stopping the mower: the outputs guard" in unit.log.read_text()
    unit.wait(lambda: unit.show("NRestarts", unit.guard) == "1", 15.0)


def test_a_backend_that_crashes_at_its_start_leaves_the_outputs_safe(unit):
    """The outputs still are where an earlier process left them, and there is no record."""
    unit.chip.write_mode1(0x20)
    unit.chip.regs[0xFE] = 0x79  # 50 Hz
    for channel in (LEFT, THROTTLE, RIGHT):
        unit.chip.regs[6 + 4 * channel : 10 + 4 * channel] = bytes([0, 0, 0x99, 0x01])  # 1997 us
    unit.gpio.levels[BLADE] = unit.gpio.levels[KILL] = 1
    assert unit.pulses() == {LEFT: 1997, RIGHT: 1997, THROTTLE: 1997}
    unit.install(app="no_such_module:app")
    unit.systemctl("start", "--no-block", unit.name)
    unit.time_to_safe("crash at start (from the start command)")
    unit.wait(unit.said, LIMIT_S)
    assert "from the configuration" in unit.said()[0]


def test_a_held_event_loop_below_the_limit_does_not_end_the_backend(unit):
    unit.start()
    pid = unit.show("MainPID")
    unit.post("/rig/block?seconds=2.5")  # nothing is driven: a stall harms nobody
    unit.drive()
    unit.post("/rig/block?seconds=0.3")  # outputs_guard_timeout_ms 500, less one beat of 100
    time.sleep(0.5)
    assert (unit.show("MainPID"), unit.show("NRestarts")) == (pid, "0"), unit.tail()
    assert unit.said() == unit.said("outputs guard:") == []
