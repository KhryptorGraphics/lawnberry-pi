"""``cli/outputs_guard.py``: who it ends, who it leaves alone, and which write is the last one.

The guard is the real program, in a process of its own; the backends are small programs that speak
to it through the real ``GuardLink``. The servo board and the pins are the shared files of
``tests/integration/outputs_rig.py``: they outlive the process that wrote them. The whole backend
in its unit is in ``tests/integration/test_backend_unit_outputs.py``.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from backend.src.cli import outputs_guard, safe_outputs
from backend.src.cli.outputs_guard import GuardLink

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests" / "unit"), str(ROOT / "tests" / "integration")]

from outputs_rig import SharedChip, SharedGpio, write_fakes  # noqa: E402

LIMIT_S = 0.4
LATE_S = 5.0  # a loaded host
BLADE, KILL = 26, 20
OUTPUTS = {
    "bus": 3,
    "address": 0x41,
    "frequency_hz": 50.0,
    "servos": {"left_lever": [0, 1470], "right_lever": [2, 1535], "throttle": [1, 1180]},
    "relays": {"blade_pto": [BLADE, True], "engine_kill": [KILL, True]},
}
SAFE = {0: 301, 1: 242, 2: 314}  # ticks of a 20 ms period

BACKEND = """
import json, os, sys, time
from outputs_rig import SharedChip, install_hardware
install_hardware()
import smbus2, lgpio
from backend.src.cli.outputs_guard import GuardLink
link = GuardLink(json.loads(os.environ["OUTPUTS"]), float(os.environ["LIMIT_S"]))

def drive():
    with smbus2.SMBus(3) as bus:
        bus.write_byte_data(0x41, 0xFE, 0x79)
        bus.write_byte_data(0x41, 0, 0x20)
        for channel in (0, 1, 2):
            bus.write_i2c_block_data(0x41, 6 + 4 * channel, [0, 0, 0x99, 0x01])
    for pin in (26, 20):
        lgpio.gpio_claim_output(0, pin, 1)

def beats(in_use, seconds):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        link.beat(in_use)
        time.sleep(0.05)

def say(what):
    print(what, link.refusal(), flush=True)
"""


class Rig:
    def __init__(self, base: Path) -> None:
        self.base, self.socket = base, base / "guard.sock"
        write_fakes(base / "fakes")
        self.chip, self.gpio = SharedChip(base), SharedGpio(base)
        self.chip.power_on()
        path = [base / "fakes", ROOT / "tests/unit", ROOT / "tests/integration", ROOT]
        self.env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(map(str, path)),
            "PYTHONUNBUFFERED": "1",
            "SIM_MODE": "0",
            "RIG_DIR": str(base),
            "OUTPUTS": json.dumps(OUTPUTS),
            "LIMIT_S": str(LIMIT_S),
            outputs_guard.SOCKET_ENV: str(self.socket),
        }
        self.started: list[subprocess.Popen] = []
        self.said = base / "guard.log"
        self.guard = self.start_guard()

    def start_guard(self) -> subprocess.Popen:
        self.socket.unlink(missing_ok=True)
        with open(self.said, "a") as log:
            guard = subprocess.Popen(
                [sys.executable, "-m", "backend.src.cli.outputs_guard"],
                env=self.env,
                cwd=self.base,
                stdout=log,
                stderr=log,
            )
        self.started.append(guard)
        self.wait(self.socket.exists)
        return guard

    def backend(self, does: str) -> subprocess.Popen:
        made = subprocess.Popen(
            [sys.executable, "-c", BACKEND + does],
            env=self.env,
            cwd=self.base,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.started.append(made)
        return made

    def wait(self, condition, limit_s: float = LATE_S) -> None:
        until = time.monotonic() + limit_s
        while not condition():
            assert time.monotonic() < until, self.said.read_text() if self.said.exists() else ""
            time.sleep(0.005)

    def safe(self) -> bool:
        pulses = {channel: self.chip.pulse_ticks(channel) for channel in SAFE}
        return pulses == SAFE and self.gpio.levels[BLADE] == self.gpio.levels[KILL] == 0

    def driven(self) -> bool:
        return self.chip.pulse_ticks(1) == 0x199 and self.gpio.levels[KILL] == 1

    def fired(self) -> int:
        return self.said.read_text().count("killed")


@pytest.fixture
def rig(tmp_path):
    made = Rig(tmp_path)
    yield made
    for process in made.started:
        process.kill()
        process.wait()


@pytest.mark.parametrize("fault", ["os.kill(os.getpid(), 19)", "time.sleep(60)", "os._exit(1)"])
def test_a_backend_that_hangs_or_dies_while_driving_is_ended_and_the_outputs_are_safe(rig, fault):
    backend = rig.backend(f"beats(True, 0.3); drive(); say('driven'); {fault}")
    assert backend.stdout.readline() == "driven None\n"
    rig.wait(rig.safe)
    assert backend.wait(LATE_S) in (-signal.SIGKILL, 1)
    rig.wait(lambda: rig.fired() == 1)
    assert "left_lever 1470 us" in rig.said.read_text()
    assert "NOT CONFIRMED" not in rig.said.read_text()


def test_the_last_pulse_is_the_safe_one_when_the_backend_hung_in_its_own_write(rig):
    """One lever's pulse is written, the next is on its way: a thread goes on writing full travel
    until the process is really gone."""
    backend = rig.backend(
        "import threading\n"
        "beats(True, 0.3); drive()\n"
        "def write():\n"
        "    with smbus2.SMBus(3) as bus:\n"
        "        while True:\n"
        "            for channel in (0, 1, 2):\n"
        "                bus.write_i2c_block_data(0x41, 6 + 4 * channel, [0, 0, 0x99, 0x01])\n"
        "threading.Thread(target=write, daemon=True).start()\n"
        "say('driven'); time.sleep(60)"
    )
    backend.stdout.readline()
    assert backend.wait(LATE_S) == -signal.SIGKILL
    rig.wait(rig.safe)
    time.sleep(0.2)
    assert rig.safe()


def test_a_transfer_that_outlives_the_kill_is_written_over(monkeypatch, capsys):
    """The kernel finishes a transfer it has begun: here one lands after the guard's first write."""
    written: list[str] = []
    gone = threading.Event()

    class Backend:
        pid, outputs = 7, OUTPUTS

        def gone_within(self, seconds: float) -> bool:
            return gone.wait(seconds)

    def make_safe(outputs):
        written.append("safe")
        return ["levers neutral"], []

    monkeypatch.setattr(safe_outputs, "make_safe", make_safe)

    def land() -> None:
        written.append("full travel")
        gone.set()

    threading.Timer(outputs_guard.DEATH_S + 0.3, land).start()
    outputs_guard.write_safe(Backend(), "its event loop hung")
    assert written == ["safe", "full travel", "safe"]
    assert "NOT" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "ends",
    [
        "beats(True, 0.3); drive(); beats(True, 0.2); link.goodbye(); time.sleep(1.2)",
        "beats(True, 0.3); drive(); beats(False, 0.2); time.sleep(1.2)",  # parked, then a long hold
        "beats(False, 0.3); drive()",  # ended while idle: ExecStopPost writes
        "drive(); time.sleep(1.2)",  # never sent a beat
    ],
    ids=["goodbye", "idle", "ended idle", "never armed"],
)
def test_nothing_is_done_to_a_backend_that_is_not_driving(rig, ends):
    backend = rig.backend(ends)
    assert backend.wait(20) == 0
    time.sleep(0.2)
    assert rig.driven() and rig.fired() == 0, rig.said.read_text()


def test_after_it_fired_it_waits_for_the_next_backend_and_protects_that_one_too(rig):
    for n in (1, 2):
        backend = rig.backend("beats(True, 0.3); drive(); say('driven'); time.sleep(60)")
        assert backend.stdout.readline() == "driven None\n"
        rig.wait(rig.safe)
        rig.wait(lambda n=n: rig.fired() == n)


def test_the_guard_opens_no_bus_and_no_pin_without_a_fault(rig):
    """As it runs on a mower whose platform is disabled, and beside a healthy backend."""
    before = rig.chip.regs[:]
    backend = rig.backend("beats(True, 0.3); say('up'); time.sleep(0.1); link.goodbye()")
    backend.wait(LATE_S)
    assert not list(rig.base.glob("gpio*.lock")), "a pin was claimed"
    assert rig.chip.regs[:] == before


@pytest.mark.parametrize("signum", [signal.SIGKILL, signal.SIGSTOP])
def test_a_lost_guard_is_noticed_within_the_limit_and_a_new_one_is_found(rig, monkeypatch, signum):
    """SIGSTOP: the guard keeps the socket open and the kernel still takes the beats; only the
    missing answer tells."""
    monkeypatch.setenv(outputs_guard.SOCKET_ENV, str(rig.socket))
    link = GuardLink(OUTPUTS, LIMIT_S)
    assert "not connected yet" in link.refusal()

    def beat_until(condition) -> float:
        started = time.monotonic()
        while not condition():
            assert time.monotonic() - started < LATE_S, link.refusal()
            link.beat(False)
            time.sleep(0.02)
        return time.monotonic() - started

    beat_until(lambda: link.refusal() is None)
    rig.guard.send_signal(signum)
    took = beat_until(lambda: link.refusal() is not None)
    assert "outputs guard" in link.refusal() and took < LIMIT_S + 0.5
    if signum == signal.SIGSTOP:
        assert took >= LIMIT_S and link.refusal() == "the outputs guard does not answer"
        rig.guard.send_signal(signal.SIGCONT)
    else:
        rig.guard.wait()
        rig.guard = rig.start_guard()
    beat_until(lambda: link.refusal() is None)
    link.goodbye()


def test_a_loop_that_was_held_does_not_blame_the_guard(rig, monkeypatch):
    monkeypatch.setenv(outputs_guard.SOCKET_ENV, str(rig.socket))
    link = GuardLink(OUTPUTS, LIMIT_S)
    for _ in range(5):
        link.beat(False)
        time.sleep(0.05)
    link.beat(False)
    time.sleep(2 * LIMIT_S)
    assert link.refusal() is None, "the answer has been there for a long time"
    link.goodbye()
