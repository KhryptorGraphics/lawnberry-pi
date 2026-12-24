"""Calibrate the drive levers and the throttle at the mower, one key press at a time.

    .venv/bin/python -m backend.src.cli.lever_calibration            # measure and store
    .venv/bin/python -m backend.src.cli.lever_calibration verify     # neutral right? self-centring?
    .venv/bin/python -m backend.src.cli.lever_calibration undo       # back to the values before

For one person at the mower: engine off, drive wheels lifted, blade disconnected. The steps and
what to write down are in ``docs/runbooks/bench-bring-up.md``.

- Only one servo has a pulse at a time, and every pulse goes out through ``Servo.move``, which
  keeps it within ``us_min``..``us_max`` of ``config/tractor.yaml``.
- However a session ends (``q``, Ctrl-C, a lost terminal, a bus error, no key for ``IDLE_S``), the
  servo gets its last known neutral and then no pulse at all. A killed program or a computer
  without power cannot do that: the servo board holds its last pulse, so the servo power has to
  be within reach.
- It does not run beside the backend, which writes the same channels.
- The values go to ``config/tractor.local.yaml`` (``services/tractor_config.py`` lays it over
  ``tractor.yaml``) in one step and only after a yes. The file before it is kept as ``.bak``.

Exit status: 0 done, 1 stopped or not stored, 2 not started, 3 the servo board did not confirm
the end.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import logging
import os
import select
import signal
import subprocess
import sys
import tempfile
import termios
import time
import tty
from collections.abc import Callable, Iterator
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from ..core.simulation import is_simulation_mode
from ..drivers.actuators import ServoActuator, ServoCalibration
from ..drivers.actuators.pca9685_driver import PCA9685Driver
from .safe_outputs import outputs_of, run_limited, tractor_config_module, write_servo_board

if TYPE_CHECKING:
    from ..services.tractor_config import ServoSettings, TractorSettings

#: ``services/tractor_config.py`` alone: its package would load the whole backend.
tractor_config = tractor_config_module()
COMMAND = tractor_config.CALIBRATE_COMMAND
CONFIG_FILE = tractor_config.CONFIG_FILE
SERVO_NAMES = tractor_config.SERVO_NAMES

MODES = ("calibrate", "verify", "undo")
LABELS = {"left_lever": "Left lever", "right_lever": "Right lever", "throttle": "Throttle"}
LEVERS = ("left_lever", "right_lever")

#: What a key adds to the pulse, in µs. One tick of the servo board is 4.9 µs, about half a degree.
STEPS = {"+": 5, "=": 5, "-": -5, "_": -5, ">": 20, ".": 20, "<": -20, ",": -20}
KEYS = "  + -  small step    > <  larger step    n  back to neutral    Enter  this is it    q  stop"
#: Pause after a step. Keys that arrive meanwhile are dropped, so a held key or a slow network
#: link never leaves steps waiting that go on after the key is released.
STEP_PAUSE_S = 0.1
#: The way back to neutral, in small steps so that the lever is not thrown.
GLIDE_US = 20
GLIDE_PAUSE_S = 0.04
#: Time for a servo to arrive before its pulse is taken away: twice the 500 ms of R26.
SETTLE_S = 1.0
#: Longest a disturbed bus is given to take the neutral, and again to take the end of the pulse.
END_WRITE_S = 1.5
#: No key for this long while a servo has a pulse ends the session: the operator is gone, or a
#: dead network link has not been noticed yet, and a servo at a stop overheats.
IDLE_S = 120.0
#: How often a session looks whether the backend has been started.
WATCH_S = 1.0
#: Least travel between neutral and each end. The software calls 5 % of travel neutral
#: (LEVER_NEUTRAL_EPS); below 100 µs one tick of the servo board is more than that.
MIN_TRAVEL_US = 100

PROC = Path("/proc")
BUS_NODE = "/dev/i2c-{bus}"
BACKEND_APP = b"backend.src.main"
BACKEND_UNIT = "lawnberry-backend"

NO_CALIBRATION = "actuators: {}\n"

CONDITIONS = (
    "The engine is off and the key is out.",
    "Both drive wheels are off the ground, on rated stands.",
    "The blade is disconnected.",
    "You can cut the servo power from where you stand, and nobody else is near the levers.",
)

LEVER_POINTS = (
    ("neutral", "NEUTRAL", "Step until the lever stands in its neutral."),
    (
        "forward_edge",
        "WHERE FORWARD BEGINS",
        "Step until the lever just begins to move FORWARD.\n"
        "  If it moves backward, press n and take the other key.",
    ),
    (
        "forward",
        "FULL FORWARD",
        "Go on until the lever is as far forward as it should ever go, short of its stop.",
    ),
    (
        "reverse_edge",
        "WHERE REVERSE BEGINS",
        "Step until the lever just begins to move BACKWARD.",
    ),
    (
        "reverse",
        "FULL REVERSE",
        "Go on until the lever is as far back as it should ever go, short of its stop.",
    ),
)
THROTTLE_POINTS = (
    ("idle", "IDLE", "Step until the throttle lever stands at idle (Slow)."),
    ("full", "FULL", "Step until the throttle lever stands at full (Fast), short of its stop."),
)


class Refused(Exception):
    """The command does not start; nothing has moved."""


class Stop(Exception):
    """The session ends here: the operator, the terminal, the servo board or the backend."""


class NotStored(Exception):
    """The values could not be written; the file before is still in force."""


class NotSafe(Exception):
    """The servo board did not confirm neutral or the end of the pulses."""


# ------------------------------------------------------------------------------- the operator


STOP_SIGNALS = {
    signal.SIGHUP: "the terminal is gone",
    signal.SIGINT: "you pressed Ctrl-C",
    signal.SIGQUIT: "you pressed Ctrl-\\",
    signal.SIGTSTP: "you pressed Ctrl-Z",
    signal.SIGTERM: "the system ended the program",
}


class Console:
    """Single keys from the operator's terminal. Whatever ends the session raises ``Stop`` here.

    A signal only sets a mark, so it can never cut short the writing of a neutral or of a file.
    """

    def __init__(self, watch: Callable[[], str | None] = lambda: None) -> None:
        self._in, self._out = sys.stdin.fileno(), sys.stdout.fileno()
        self._watch, self._next_watch = watch, 0.0
        self._stopped: str | None = None
        #: Set while a servo has a pulse: the longest wait for a key.
        self.idle_s: float | None = None

    def __enter__(self) -> Console:
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_w, False)
        for signum in STOP_SIGNALS:
            signal.signal(signum, self._on_signal)
        self._saved = termios.tcgetattr(self._in)
        tty.setcbreak(self._in)
        attrs = termios.tcgetattr(self._in)
        attrs[0] &= ~termios.IXON  # Ctrl-S would freeze the program with a lever out of neutral
        termios.tcsetattr(self._in, termios.TCSANOW, attrs)
        return self

    def __exit__(self, *exc: object) -> None:
        with contextlib.suppress(termios.error):
            termios.tcsetattr(self._in, termios.TCSADRAIN, self._saved)
        for signum in STOP_SIGNALS:  # only the last line and the exit status are left
            signal.signal(signum, signal.SIG_IGN)
        os.close(self._wake_r)
        os.close(self._wake_w)

    def _on_signal(self, signum: int, _frame: Any) -> None:
        self._stopped = self._stopped or STOP_SIGNALS[signal.Signals(signum)]
        with contextlib.suppress(OSError):
            os.write(self._wake_w, b"\0")  # ends the wait for a key

    def _check(self) -> None:
        if not self._stopped and time.monotonic() >= self._next_watch:
            self._next_watch = time.monotonic() + WATCH_S
            # A signal may set the mark during the look: "nothing found" must not erase it.
            if found := self._watch():
                self._stopped = found
        if self._stopped:
            raise Stop(self._stopped)

    def _read(self, timeout: float | None) -> str:
        """What was typed, or "" after ``timeout`` seconds without a key."""
        end = None if timeout is None else time.monotonic() + timeout
        while True:
            self._check()
            wait = WATCH_S if end is None else max(0.0, min(WATCH_S, end - time.monotonic()))
            ready, _, _ = select.select([self._in, self._wake_r], [], [], wait)
            if self._in in ready:
                try:
                    data = os.read(self._in, 1024)
                except OSError:
                    data = b""
                if not data:
                    self._stopped = self._stopped or "the terminal is gone"
                elif not data.startswith(b"\x1b"):  # an arrow or function key is none of ours
                    typed = data.decode("ascii", "ignore").lower()
                    if "q" in typed:
                        raise Stop("you pressed q")
                    if typed:
                        return typed
            elif end is not None and time.monotonic() >= end:
                return ""

    def key(self) -> str:
        typed = self._read(self.idle_s)
        if not typed:
            raise Stop(f"no key for {self.idle_s:.0f} s")
        return typed[0]

    def pause(self, seconds: float) -> None:
        """Wait, dropping every key but the ones that stop."""
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            self._read(left)

    def yes(self, question: str) -> bool:
        while self._read(0):  # an answer typed before the question was asked is not an answer
            pass
        self.say(f"{question}  [y/n] ")
        while (typed := self.key()) not in ("y", "n"):
            pass
        self.say("yes\n" if typed == "y" else "no\n")
        return typed == "y"

    def say(self, text: str) -> None:
        data = text.encode()
        try:
            while data:
                data = data[os.write(self._out, data) :]
        except OSError:
            self._stopped = self._stopped or "the terminal is gone"
            raise Stop(self._stopped) from None

    def tell(self, text: str) -> None:
        """``say`` after the end, when nobody may be there to read it."""
        with contextlib.suppress(Stop):
            self.say(text)


# ------------------------------------------------------------------------------- the servo board


def backend_running() -> str | None:
    """Why the backend may be driving the servo board, or None."""
    for entry in PROC.iterdir():
        if entry.name.isdigit():
            with contextlib.suppress(OSError):
                argv = (entry / "cmdline").read_bytes().split(b"\0")
                if any(arg.startswith(BACKEND_APP) for arg in argv):
                    return f"the backend is running (process {entry.name})"
    return None


def backend_unit_active() -> str | None:
    """The backend's unit is up or about to be: systemd starts it again 10 s after a crash."""
    try:
        state = subprocess.run(
            ["systemctl", "show", "--property=ActiveState", "--value", BACKEND_UNIT],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None  # no systemd here: the process list decides
    return None if state in ("", "inactive", "failed") else f"{BACKEND_UNIT} is {state}"


@contextlib.contextmanager
def hold_board(bus: int) -> Iterator[None]:
    """Keep a second calibration off the servo board. The kernel drops the lock with the process."""
    node = BUS_NODE.format(bus=bus)
    try:
        fd = os.open(node, os.O_RDWR | os.O_CLOEXEC)
    except FileNotFoundError:
        raise Refused(f"I2C bus {bus} is not enabled on this computer (no {node})") from None
    except OSError as exc:
        raise Refused(f"{node} cannot be opened: {exc.strerror} (group i2c?)") from None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused(f"another program holds the servo board ({node})") from None
        yield
    finally:
        os.close(fd)


class Servo:
    """The one actuator that moves. Leaving the ``with`` block gives it neutral, then no pulse."""

    def __init__(self, con: Console, plan: Plan, name: str) -> None:
        self._con = con
        limits: ServoSettings = getattr(plan.limits, name)
        stored: ServoSettings = getattr(plan.now, name)
        self._low, self._high = sorted((limits.us_min, limits.us_max))
        self._channel = stored.channel
        self._all_off = dict.fromkeys(getattr(plan.now, n).channel for n in SERVO_NAMES)
        self._board = plan.board
        #: The last known neutral (throttle: idle).
        self.neutral = stored.us_center if stored.bidirectional else stored.us_min
        self.us = self.neutral
        self._timeout = plan.now.safing_write_timeout_s
        self._driver = PCA9685Driver(dict(plan.now.pca9685))
        self._loop = asyncio.new_event_loop()
        self._live = False

    def __enter__(self) -> Servo:
        return self

    def _run(self, coro: Any) -> Any:
        return self._loop.run_until_complete(asyncio.wait_for(coro, self._timeout))

    def start(self) -> None:
        """The first pulse. The servo turns to neutral at once, wherever it stands."""
        self._bus_step(self._driver.initialize)
        if self._driver.unavailable_reason:
            raise Stop(self._driver.unavailable_reason)
        fault = self._write(self._all_off)
        if fault:
            raise Stop(f"the servo board failed: {fault}")
        self._con.idle_s = IDLE_S
        self._live = True
        self.move(self.neutral)
        self._con.pause(SETTLE_S)

    def _bus_step(self, step: Callable[..., Any], *args: Any) -> None:
        try:
            self._run(step(*args))
        except Exception as exc:  # whatever the bus or the read-back reports ends the session
            raise Stop(f"the servo board failed: {exc or type(exc).__name__}") from exc

    def move(self, us: int) -> None:
        """Send ``us``, kept within what ``tractor.yaml`` allows, and read it back."""
        self.us = max(self._low, min(self._high, us))
        self._bus_step(self._driver.set_pwm_us, self._channel, self.us)
        self._bus_step(self._driver.verify_outputs)

    def glide(self, us: int) -> None:
        while self.us != us:
            self.move(self.us + max(-GLIDE_US, min(GLIDE_US, us - self.us)))
            self._con.pause(GLIDE_PAUSE_S)

    def __exit__(self, *exc: object) -> None:
        self._con.idle_s = None
        try:
            if not self._live:
                return
            self._driver.hold(self._channel, self.neutral)  # nothing queued comes after this
            neutral = self._write({self._channel: self.neutral})
            if neutral is None:
                time.sleep(SETTLE_S)
            off = self._write(self._all_off)
            if off is not None:
                raise NotSafe(f"The servo may still be pushing ({off}). Cut the servo power now.")
            if neutral is not None:
                raise NotSafe(f"The servo is off, but it may not stand at neutral ({neutral}).")
        finally:
            self._loop.close()

    def _write(self, pulses: dict[int, int | None]) -> str | None:
        """Write straight to the board, past the driver and its queue; why it failed, or None."""
        write = partial(write_servo_board, *self._board, pulses)
        return run_limited({"board": write}, END_WRITE_S)["board"]


# ------------------------------------------------------------------------------- the files


def atomic_write(path: Path, text: str) -> None:
    """Replace ``path`` in one step: after a crash at any moment it is the old file or the new."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            os.fchmod(fh.fileno(), 0o644)  # the service user reads it, whoever measured
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    folder = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


class Plan:
    """The configuration in force, and the calibration file that changes it."""

    def __init__(self) -> None:
        self.dir = Path(os.getenv("LAWNBERRY_CONFIG_DIR") or "config").resolve()
        self.path = self.dir / tractor_config.CALIBRATION_FILE
        self.backup = self.dir / f"{tractor_config.CALIBRATION_FILE}.bak"
        if not (self.dir / CONFIG_FILE).is_file():
            raise Refused(f"there is no {self.dir / CONFIG_FILE}. Run this in the project folder")
        try:
            self._base = tractor_config.load_tractor_config(str(self.dir), calibrated=False)
            #: ``tractor.yaml`` alone: the travel no pulse may leave.
            self.limits = tractor_config.validate_tractor_config(self._base)
        except tractor_config.TractorConfigError as exc:
            raise Refused(str(exc)) from None
        self.fault: str | None = None
        try:
            self.now = tractor_config.validate_tractor_config(
                tractor_config.load_tractor_config(str(self.dir))
            )
        except tractor_config.TractorConfigError as exc:
            self.now, self.fault = self.limits, str(exc)
        board = outputs_of(self.now)
        #: I2C bus, address and PWM rate of the servo board.
        self.board = (board["bus"], board["address"], board["frequency_hz"])

    def settings(self, text: str) -> TractorSettings:
        """What the backend would make of ``text`` as the calibration file."""
        try:
            return tractor_config.validate_tractor_config(
                tractor_config.apply_calibration(self._base, yaml.safe_load(text))
            )
        except yaml.YAMLError as exc:
            raise tractor_config.TractorConfigError([str(exc)]) from exc

    def with_measured(self, measured: dict[str, dict[str, Any]]) -> str:
        """The calibration file with ``measured`` in it; the other actuators stay as stored."""
        stored = yaml.safe_load(self.path.read_text())["actuators"] if self.path.exists() else {}
        return (
            f"# Measured at the mower by {COMMAND}\n"
            f"# and laid over {CONFIG_FILE}. Measure again instead of editing.\n"
            + yaml.safe_dump({"actuators": {**stored, **measured}}, sort_keys=False)
        )

    def store(self, text: str) -> None:
        """Put ``text`` in force, keep the file before as ``.bak``, and read it back."""
        before = self.path.read_text() if self.path.exists() else NO_CALIBRATION
        expected = self.settings(text)
        try:
            atomic_write(self.backup, before)
            atomic_write(self.path, text)
            try:
                read = tractor_config.validate_tractor_config(
                    tractor_config.load_tractor_config(str(self.dir))
                )
            except tractor_config.TractorConfigError:
                read = None
            if read != expected:
                atomic_write(self.path, before)
                raise NotStored(f"{self.path} does not read back as written")
        except OSError as exc:
            raise NotStored(f"{self.path} cannot be written: {exc.strerror or exc}") from exc


def table(before: TractorSettings, after: TractorSettings, names: tuple[str, ...]) -> str:
    """The values of ``names`` in both settings, in µs; ``*`` marks what nobody has measured."""

    def values(s: ServoSettings) -> list[tuple[str, str]]:
        star = "" if s.calibrated else "*"
        longer = "longer" if s.us_max > s.us_min else "shorter"
        if not s.bidirectional:
            return [
                ("idle", f"{s.us_min}{star}"),
                ("full", f"{s.us_max}{star}"),
                ("full is the", f"{longer} pulse"),
            ]
        edges = s.dead_band_us or ("-", "-")
        reverse_edge, forward_edge = edges if s.us_max > s.us_min else edges[::-1]
        return [
            ("full reverse", f"{s.us_min}{star}"),
            ("reverse begins", str(reverse_edge)),
            ("neutral", f"{s.us_center}{star}"),
            ("forward begins", str(forward_edge)),
            ("full forward", f"{s.us_max}{star}"),
            ("forward is the", f"{longer} pulse"),
        ]

    lines = []
    for name in names:
        lines.append(f"\n{LABELS[name]:<18}{'before':>16}{'after':>16}")
        rows = zip(values(getattr(before, name)), values(getattr(after, name)), strict=True)
        lines += [f"  {label:<16}{old:>16}{new:>16}" for (label, old), (_, new) in rows]
    if any(not getattr(s, n).calibrated for s in (before, after) for n in names):
        lines.append("  * example value, never measured")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------- measuring


def point_fault(points: dict[str, int], key: str, us: int) -> str | None:
    """Why ``us`` cannot be the point ``key`` after the ``points`` before it, or None."""
    if key in ("neutral", "idle"):
        return None
    start = points["idle" if key == "full" else "neutral"]
    if us == start:
        return "that is still the same place"
    if key.startswith("reverse") and (us > start) == (points["forward"] > start):
        return "that is on the forward side of neutral"
    edge = points.get(f"{key}_edge")
    if edge is not None:
        if (us > start) != (edge > start):
            return "that is on the other side of neutral"
        if abs(us - start) <= abs(edge - start):
            return "that is not past the place where the lever begins to move"
    if not key.endswith("_edge") and abs(us - start) < MIN_TRAVEL_US:
        return f"only {abs(us - start)} µs of travel, at least {MIN_TRAVEL_US} are needed"
    return None


def entry_for(points: dict[str, int], by: str) -> dict[str, Any]:
    """The measured points of one actuator as the calibration file holds them."""
    first, last = (points.get(k) for k in ("reverse", "forward"))
    if first is None or last is None:
        first, last = points["idle"], points["full"]
    entry: dict[str, Any] = {"us_min": min(first, last)}
    if "neutral" in points:
        entry["us_center"] = points["neutral"]
    entry |= {"us_max": max(first, last), "reversed": last < first}
    if "neutral" in points:
        entry["dead_band_us"] = sorted((points["reverse_edge"], points["forward_edge"]))
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    return entry | {"measured_at": now, "measured_by": by}


def find(con: Console, servo: Servo, points: dict[str, int], key: str) -> int:
    """Let the operator step to one point and return its pulse."""
    note = ""
    while True:
        con.say(f"\r  pulse {servo.us} µs{note}\x1b[K")
        note, typed = "", con.key()
        if typed in STEPS:
            before = servo.us
            servo.move(before + STEPS[typed])
            if servo.us != before + STEPS[typed]:
                note = f"   the limit in {CONFIG_FILE}"
            con.pause(STEP_PAUSE_S)
        elif typed == "n":
            servo.glide(servo.neutral)
        elif typed in "\r\n":
            fault = point_fault(points, key, servo.us)
            if fault is None:
                con.say(f"\r  {servo.us} µs taken\x1b[K\n")
                return servo.us
            note = f"   not taken: {fault}"


def measure(con: Console, plan: Plan, name: str, by: str) -> dict[str, Any]:
    """Measure one actuator until its values pass the check by eye; returns its entry."""
    stored: ServoSettings = getattr(plan.now, name)
    label, lever = LABELS[name], stored.bidirectional
    steps = LEVER_POINTS if lever else THROTTLE_POINTS
    with Servo(con, plan, name) as servo:
        con.say(f"\n=== {label} (servo channel {stored.channel}) ===\n")
        if not stored.calibrated:
            con.say(
                "Nobody has measured this one yet. Take the rod off the lever, so that the servo "
                "turns free.\nPut it back on when the servo stands where the rod fits with the "
                "lever at " + ("neutral.\n" if lever else "idle.\n")
            )
        con.say(f"The servo turns to {servo.neutral} µs at once, wherever it stands.\n")
        if not con.yes("Hands off the lever and the rod. Ready?"):
            raise Stop("you were not ready")
        servo.start()
        while True:
            points: dict[str, int] = {}
            for number, (key, title, text) in enumerate(steps, 1):
                con.say(f"\n{label}, {number} of {len(steps)}: {title}\n  {text}\n{KEYS}\n")
                points[key] = find(con, servo, points, key)
                if number == 1:
                    servo.neutral = points[key]
                elif not key.endswith("_edge"):
                    con.say("  The lever goes back.\n")
                    servo.glide(servo.neutral)
            entry = entry_for(points, by)
            if checked_by_eye(con, plan, servo, name, entry):
                return entry
            con.say("\nThen these values are wrong. Measure again, or press q to stop.\n")


def checked_by_eye(
    con: Console, plan: Plan, servo: Servo, name: str, entry: dict[str, Any]
) -> bool:
    """Send a forward command the way the backend will, and ask where the lever went.

    This is what makes "forward" the same for both levers: their servos are mounted as mirror
    images, so their pulses usually run opposite ways and cannot be compared.
    """
    s: ServoSettings = getattr(plan.settings(plan.with_measured({name: entry})), name)
    actuator = ServoActuator(
        name, ServoCalibration(s.channel, s.us_min, s.us_center, s.us_max, s.bidirectional)
    )
    forward, where = " forward", "forward of neutral"
    if not s.bidirectional:
        forward, where = "", "between idle and full"
    con.say(f"\nCheck: the servo now goes half of the way to full{forward}, then back.\n")
    servo.glide(actuator.microseconds(0.5))
    if not con.yes(f"Does the {LABELS[name].lower()} stand {where}?"):
        return False
    servo.glide(actuator.microseconds(0.0))
    return con.yes(f"Is it back at {'neutral' if s.bidirectional else 'idle'}?")


# ------------------------------------------------------------------------------- the three modes


def ask_conditions(con: Console) -> None:
    con.say("\nBefore anything moves:\n")
    for condition in CONDITIONS:
        if not con.yes(f"  {condition}"):
            raise Stop("that has to be so first")


def calibrate(con: Console, plan: Plan, names: tuple[str, ...], by: str) -> int:
    ask_conditions(con)
    text = plan.with_measured({name: measure(con, plan, name, by) for name in names})
    con.say("\nNo servo has a pulse now. The values in µs:\n")
    con.say(table(plan.now, plan.settings(text), names))
    if not con.yes(f"\nStore these values in {plan.path}?"):
        raise Stop("you said no")
    plan.store(text)
    con.tell(
        f"\nStored. The values before are in {plan.backup.name}; to go back:\n"
        f"  {COMMAND} undo\n"
        "Write the values down (docs/runbooks/bench-bring-up.md, step 5), then check them:\n"
        f"  {COMMAND} verify\n"
        "The backend uses them from its next start.\n"
    )
    return 0


def verify(con: Console, plan: Plan, names: tuple[str, ...]) -> int:
    """Is the stored neutral the lever's neutral, and does the lever return without the servo?"""
    for name in names:
        if not getattr(plan.now, name).calibrated:
            raise Refused(f"the {LABELS[name].lower()} is not calibrated: there is no neutral yet")
    ask_conditions(con)
    results = []
    for name in names:
        with Servo(con, plan, name) as servo:
            con.say(f"\n{LABELS[name]}: the servo turns to its stored neutral, {servo.us} µs.\n")
            if not con.yes("Hands off the lever and the rod. Ready?"):
                raise Stop("you were not ready")
            servo.start()
            question = f"{LABELS[name]} stands at neutral at {servo.us} µs"
            results.append((question, con.yes("Does the lever stand in its neutral?")))
    con.say("\nNo servo has a pulse now. Switch the servo power off for the rest.\n")
    if not con.yes("Is the servo power off?"):
        raise Stop("the levers are only free without servo power")
    for name in names:
        for way in ("forward", "backward"):
            ok = con.yes(f"{LABELS[name]}: push it {way}, let go. Does it return to neutral?")
            results.append((f"{LABELS[name]} returns by itself from {way}", ok))
    passed = all(ok for _, ok in results)
    con.tell("\nWrite this down:\n")
    con.tell("".join(f"  {'yes' if ok else 'NO ':<5}{what}\n" for what, ok in results))
    if not passed:
        con.tell(
            "Do not switch the mower on with this. A wrong neutral has to be measured again. A\n"
            "lever that does not return stays where it is when the servo power is cut\n"
            "(docs/runbooks/safety-acceptance.md, section 10).\n"
        )
    return 0 if passed else 1


def undo(con: Console, plan: Plan) -> int:
    if not plan.backup.exists():
        raise Refused(f"there is no {plan.backup.name}, so nothing to go back to")
    text = plan.backup.read_text()
    try:
        after = plan.settings(text)
    except tractor_config.TractorConfigError as exc:
        raise Refused(f"{plan.backup.name} cannot be used: {exc}") from None
    if plan.fault:
        con.say(f"\nThe calibration in force cannot be used: {plan.fault}\n")
    con.say(f"\nThe values in µs:\n{table(plan.now, after, SERVO_NAMES)}")
    if not con.yes("\nGo back to the values on the right?"):
        raise Stop("you said no")
    plan.store(text)
    con.tell("\nDone. Another undo takes this back. The backend uses them from its next start.\n")
    return 0


def _session(args: argparse.Namespace) -> int:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise Refused("it needs a terminal with a person at it")
    plan = Plan()
    if args.mode == "undo":
        with Console() as con:
            return undo(con, plan)
    if is_simulation_mode():
        raise Refused("SIM_MODE=1: there is no servo board in simulation")
    if plan.fault:
        raise Refused(f"{plan.fault}\nGo back with '{COMMAND} undo', or move the file away")
    busy = backend_unit_active() or backend_running()
    if busy:
        raise Refused(f"{busy} and drives the servos. sudo systemctl stop {BACKEND_UNIT}")
    names = tuple(n for n in SERVO_NAMES if n in args.actuators) or SERVO_NAMES
    with hold_board(plan.board[0]):
        if args.mode == "verify":
            with Console(backend_running) as con:
                return verify(con, plan, tuple(n for n in names if n in LEVERS) or LEVERS)
        if not os.access(plan.dir, os.W_OK):  # better now than after all the measuring
            raise Refused(f"you may not write in {plan.dir}")
        by = args.by or input("Who is measuring? ").strip()
        if not by:
            raise Refused("the calibration records who measured it")
        with Console(backend_running) as con:
            return calibrate(con, plan, names, by)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=COMMAND,
        description="Calibrate the drive levers and the throttle at the mower.",
    )
    parser.add_argument("mode", nargs="?", default="calibrate", choices=MODES)
    parser.add_argument(
        "actuators", nargs="*", default=[], metavar="actuator", help=f"only: {', '.join(LABELS)}"
    )
    parser.add_argument("--by", help="who is measuring (asked for when left out)")
    args = parser.parse_args(argv)
    unknown = set(args.actuators) - set(SERVO_NAMES)
    if unknown:
        parser.error(f"no such actuator: {', '.join(sorted(unknown))}")
    logging.disable(logging.CRITICAL)  # the dialogue says what failed; log lines would cut into it
    try:
        return _session(args)
    except Refused as exc:
        message, status = f"Not started: {exc}.", 2
    except (KeyboardInterrupt, EOFError):
        message, status = "Not started.", 2
    except Stop as exc:
        message, status = f"Stopped: {exc}. Nothing was stored.", 1
    except NotStored as exc:
        message, status = f"NOT STORED: {exc}. The values before are still in force.", 1
    except NotSafe as exc:
        message, status = f"NOT CONFIRMED by the servo board. {exc} Nothing was stored.", 3
    with contextlib.suppress(OSError):
        os.write(sys.stdout.fileno(), f"\n{message}\n".encode())
    return status


if __name__ == "__main__":
    raise SystemExit(main())
