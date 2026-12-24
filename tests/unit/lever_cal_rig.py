"""The lever calibration as a program under a pseudo terminal, on the fake servo board.

Not a test. ``Session`` (used by the tests) starts this file as a process of its own, so that a
lost terminal, a signal and a kill are the real thing; run as a program it puts the PCA9685 model
behind ``smbus2``, writes what the three channels emit to ``pulses.jsonl`` after every bus write,
and hands over to ``lever_calibration.main``.

Files in the working directory steer it: ``fault`` (``brownout`` once, ``dead`` for good),
``unit_state`` (what systemd says about the backend), ``proc/`` (the process list it sees) and
``end_now`` (a SIGTERM that arrives while it reads that list).
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import pty
import re
import select
import signal
import subprocess
import sys
import termios
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHANNELS = {"left_lever": 0, "throttle": 1, "right_lever": 2}
STUCK_S = 20.0


class Session:
    """One run of the command, driven the way a person at the terminal drives it."""

    def __init__(self, work: Path, *args: str, by: str | None = "kp", **env: str) -> None:
        self.work, self.text, self.us = work, "", 0
        self.log = work / "pulses.jsonl"
        self.log.write_text("")
        if by and (not args or args[0] == "calibrate"):
            args = (*(args or ("calibrate",)), "--by", by)
        self._fd, child = pty.openpty()
        self.process = subprocess.Popen(
            [sys.executable, __file__, str(work), *args],
            stdin=child,
            stdout=child,
            stderr=child,
            start_new_session=True,
            cwd=ROOT,
            env={
                **os.environ,
                "PYTHONPATH": str(ROOT),
                "PATH": f"{work / 'bin'}:{os.environ['PATH']}",
                "LAWNBERRY_CONFIG_DIR": str(work / "config"),
                "SIM_MODE": "0",
                **env,
            },
        )
        os.close(child)

    def _more(self, timeout: float) -> bool:
        if not select.select([self._fd], [], [], timeout)[0]:
            return False
        try:
            data = os.read(self._fd, 65536)
        except OSError:  # the program has closed its side
            data = b""
        self.text += re.sub(r"\x1b\[K|\r", "", data.decode(errors="replace"))
        return bool(data)

    def expect(self, wanted: str) -> None:
        """Read on until ``wanted`` appears; what came before it is dropped."""
        end = time.monotonic() + STUCK_S
        while wanted not in self.text:
            if not self._more(max(0.0, end - time.monotonic())):
                raise AssertionError(f"waited for {wanted!r}, the screen shows:\n{self.text}")
        self.text = self.text.split(wanted, 1)[1]

    def send(self, keys: str) -> None:
        os.write(self._fd, keys.encode())

    def answer(self, question: str, reply: str = "y") -> None:
        self.expect(question)
        self.expect("[y/n]")
        self.send(reply)

    def conditions(self) -> None:
        for part in ("engine is off", "wheels are off", "blade is", "servo power from"):
            self.answer(part)

    def at(self, us: int) -> None:
        self.expect(f"pulse {us} µs")
        self.us = us

    def go(self, us: int) -> None:
        """Step to ``us``, one key at a time, waiting for each step."""
        while self.us != us:
            left = us - self.us
            size, keys = (20, "><") if abs(left) >= 20 else (5, "+-")
            self.send(keys[left < 0])
            self.at(self.us + (size if left > 0 else -size))

    def take(self, us: int) -> None:
        self.go(us)
        self.send("\n")
        self.expect(f"{us} µs taken")

    def lever(self, name: str, start: int, points: tuple[int, int, int, int, int]) -> None:
        """Measure a lever: neutral, forward begins, full forward, reverse begins, full reverse."""
        neutral, forward_edge, forward, reverse_edge, reverse = points
        self.expect(f"=== {name}")
        self.answer("Hands off")
        self.at(start)
        self.take(neutral)
        self.at(neutral)
        self.take(forward_edge)
        self.at(forward_edge)
        self.take(forward)
        self.at(neutral)
        self.take(reverse_edge)
        self.at(reverse_edge)
        self.take(reverse)

    def hang_up(self) -> None:
        os.close(self._fd)
        self._fd = -1

    def end(self) -> int:
        """Wait for the program to end; its exit status."""
        if self._fd >= 0:
            end = time.monotonic() + STUCK_S
            while time.monotonic() < end and self._more(end - time.monotonic()):
                pass
        return self.process.wait(timeout=STUCK_S)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        if self._fd >= 0:
            self.hang_up()

    def pulses(self) -> list[list[int | None]]:
        """What channels 0, 1 and 2 emitted after each bus write, in timer ticks (None: nothing)."""
        return [json.loads(line) for line in self.log.read_text().splitlines()]


def ticks(us: int) -> int:
    """The timer ticks of a pulse at 50 Hz: 4096 ticks in 20 ms."""
    return round(us * 4096 / 20000)


def _run(work: Path, args: list[str]) -> int:
    import pytest
    from pca9685_chip import Chip, install

    from backend.src.cli import lever_calibration as cli

    fcntl.ioctl(0, termios.TIOCSCTTY, 0)  # the pseudo terminal is ours: closing it hangs us up
    chip, log, fault = Chip(), open(work / "pulses.jsonl", "a", buffering=1), work / "fault"
    if (work / "held.json").exists():  # what the board still emits from the program before
        chip.write_mode1(0x20)
        for channel, count in enumerate(json.loads((work / "held.json").read_text())):
            chip.regs[0x06 + 4 * channel : 0x0A + 4 * channel] = bytes(
                [0, 0, count & 0xFF, count >> 8]
            )
    install(pytest.MonkeyPatch(), chip)
    bus = sys.modules["smbus2"].SMBus

    def steered(name: str) -> None:
        plain = getattr(bus, name)

        def call(self, *a):
            what = fault.read_text().strip() if fault.exists() else ""
            if what == "dead":
                raise OSError(errno.EREMOTEIO, "Remote I/O error")
            if what == "brownout":
                chip.power_on()
                fault.unlink()
            result = plain(self, *a)
            if name.startswith("write"):
                live = chip.running()
                log.write(json.dumps([chip.pulse_ticks(c) if live else None for c in range(3)]))
                log.write("\n")
            return result

        setattr(bus, name, call)

    for name in ("write_byte_data", "write_i2c_block_data", "read_i2c_block_data"):
        steered(name)

    replace, on_replace = os.replace, os.environ.get("ON_REPLACE")

    def replaced(src, dst):
        if Path(dst).name == "tractor.local.yaml":
            if on_replace == "kill":
                os.kill(os.getpid(), signal.SIGKILL)
            if on_replace == "full":
                raise OSError(errno.ENOSPC, "No space left on device")
        replace(src, dst)

    os.replace = replaced
    look = cli.backend_running

    def looked() -> str | None:
        if (work / "end_now").exists():
            (work / "end_now").unlink()
            os.kill(os.getpid(), signal.SIGTERM)
        return look()

    cli.backend_running = looked
    cli.PROC, cli.BUS_NODE = work / "proc", str(work / "i2c-{bus}")
    cli.STEP_PAUSE_S = cli.GLIDE_PAUSE_S = 0.001
    cli.SETTLE_S, cli.WATCH_S = 0.01, 0.05
    cli.IDLE_S = float(os.environ.get("IDLE_S", "60"))
    return cli.main(args)


if __name__ == "__main__":
    raise SystemExit(_run(Path(sys.argv[1]), sys.argv[2:]))
