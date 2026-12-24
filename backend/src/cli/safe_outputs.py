"""Put the mower's outputs in their safe state without the backend: levers neutral, throttle idle,
blade and engine-kill relays off.

``systemd/lawnberry-backend.service`` runs this whenever the backend ends (``ExecStopPost=``): a
crash, a kill, a hang its watchdog ended, a clean stop, a start that failed. Nothing else would do
it: the PCA9685 repeats its last pulse for ever, and the Pi 5 keeps a GPIO output at its last level
after the process that set it is gone (``pinctrl-rp1``, ``persist_gpio_outputs``).

What is written comes from the record the backend leaves in its runtime directory (tmpfs) before it
touches an output (:func:`record_outputs`): the pulses and pins it was really using, whatever has
happened to the configuration files since. Without a record the backend drove nothing, and
``config/tractor.yaml`` with its calibration decides. An actuator whose neutral nobody has measured
gets no pulse at all (FULL OFF) instead of a guess. A disabled platform and ``SIM_MODE=1`` write
nothing.

Run by hand it does the same: ``.venv/bin/python -m backend.src.cli.safe_outputs``. While a backend
runs, that backend holds the relay pins, so they are reported as not confirmed, and it answers the
foreign pulse with an E-stop. Exit status: 0 safe or nothing to do, 1 something is not confirmed.

Only the standard library is imported at the top, and each output runs in its own thread with its
own imports: a broken module, a hung bus or a busy pin costs that output only. The servo board is
written here and not through ``drivers/actuators/pca9685_driver.py``, which needs an event loop
and takes an absent chip for a simulation; ``tests/unit/test_safe_outputs.py`` holds the registers
the two leave behind equal.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

#: Longest the whole run may take. One pass takes well under 0.1 s; the rest is for repeating it
#: on a disturbed bus. The backend parks the outputs again when systemd restarts it after 10 s.
LIMIT_S = 3.0
RETRY_S = 0.1

RECORD_NAME = "outputs.json"
#: ``RuntimeDirectory=`` of the unit, for a run by hand (systemd sets RUNTIME_DIRECTORY).
DEFAULT_RUNTIME_DIR = "/run/lawnberry-backend"

SERVOS = ("left_lever", "right_lever", "throttle")
RELAYS = ("blade_pto", "engine_kill")

# PCA9685 registers and bits (datasheet).
_MODE1, _MODE2, _LED0, _PRESCALE = 0x00, 0x01, 0x06, 0xFE
_RESTART, _AUTOINCREMENT, _SLEEP, _OUTDRV, _FULL_OFF = 0x80, 0x20, 0x10, 0x04, 0x10


# ---- which outputs, and what is safe for each -------------------------------------------------


def outputs_of(settings: Any, *, neutral_known: bool = True) -> dict[str, Any]:
    """The outputs a validated ``TractorSettings`` names, as the plain data of the record.

    ``servos``: name -> [channel, safe pulse in microseconds or None when it was never measured].
    ``relays``: name -> [gpio, active_high]; a relay without a pin is not in it.
    """
    board = settings.pca9685
    servos = {}
    for name in SERVOS:
        servo = getattr(settings, name)
        neutral = servo.us_center if servo.bidirectional else servo.us_min
        servos[name] = [servo.channel, neutral if neutral_known and servo.calibrated else None]
    relays = {name: getattr(settings, name) for name in RELAYS}
    return {
        "bus": board.get("bus", 1),
        "address": board.get("address", 0x40),
        "frequency_hz": board.get("frequency_hz", 50.0),
        "servos": servos,
        "relays": {n: [r.gpio, r.active_high] for n, r in relays.items() if r.gpio is not None},
    }


def record_outputs(settings: Any) -> str | None:
    """Leave the outputs this backend is about to drive for the run after its end.

    Returns the file, or None when systemd did not start this process (nothing will read it).
    Raises OSError when the record cannot be written: the caller must not drive the outputs then.
    """
    directory = os.getenv("RUNTIME_DIRECTORY", "").split(":")[0]
    if not directory:
        return None
    path = os.path.join(directory, RECORD_NAME)
    with open(f"{path}.partial", "w", encoding="utf-8") as fh:
        json.dump(outputs_of(settings), fh)
    os.replace(f"{path}.partial", path)
    return path


def _recorded() -> dict[str, Any] | None:
    directory = os.getenv("RUNTIME_DIRECTORY", "").split(":")[0] or DEFAULT_RUNTIME_DIR
    try:
        with open(os.path.join(directory, RECORD_NAME), encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None


def _configured() -> dict[str, Any] | None:
    """The outputs of the configuration files; None when the platform is disabled.

    A calibration that cannot be used leaves the board and the pins of ``tractor.yaml``, without a
    trusted neutral. An invalid ``tractor.yaml`` raises: its pins must not be driven.
    """
    config = tractor_config_module()
    neutral_known = True
    try:
        settings = config.validate_tractor_config(config.load_tractor_config())
    except config.TractorConfigError:
        neutral_known = False
        settings = config.validate_tractor_config(config.load_tractor_config(calibrated=False))
    return outputs_of(settings, neutral_known=neutral_known) if settings.enabled else None


def tractor_config_module() -> Any:
    """``services/tractor_config.py`` by its path: its package would import the whole backend."""
    from importlib import util

    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, os.pardir, "services", "tractor_config.py")
    spec = util.spec_from_file_location("lawnberry_tractor_config", path)
    module = util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up
    spec.loader.exec_module(module)
    return module


# ---- the writes ---------------------------------------------------------------------------------


def write_servo_board(
    bus: int, address: int, frequency_hz: float, pulses: Mapping[int, int | None]
) -> None:
    """Write one pulse (microseconds) per PCA9685 channel and read it back; blocking.

    ``None`` switches the channel off: no pulse at all. A chip that is not running (it lost power,
    or a set-up was cut short) is set up while it sleeps, so the first pulse it sends is one of
    these; when every value is None it is left as it is. Raises on any fault.
    """
    from smbus2 import SMBus

    prescale = max(3, min(255, round(25_000_000 / (4096 * frequency_hz)) - 1))
    period_us = 1_000_000.0 / frequency_hz
    want: dict[int, list[int]] = {}  # first register -> bytes
    for channel, us in pulses.items():
        first = _LED0 + 4 * channel
        if us is None:
            want[first + 3] = [_FULL_OFF]
        else:
            off = max(0, min(4095, round(us / period_us * 4096)))
            want[first] = [0, 0, off & 0xFF, off >> 8]
    pulsing = any(us is not None for us in pulses.values())

    with SMBus(bus) as i2c:

        def running() -> bool:
            mode1 = i2c.read_i2c_block_data(address, _MODE1, 1)[0]
            rate = i2c.read_i2c_block_data(address, _PRESCALE, 1)[0]
            return mode1 & 0xF0 == _AUTOINCREMENT and rate == prescale

        set_up = pulsing and not running()
        if set_up:
            i2c.write_byte_data(address, _MODE1, _SLEEP | _AUTOINCREMENT)
            i2c.write_byte_data(address, _PRESCALE, prescale)
            i2c.write_byte_data(address, _MODE2, _OUTDRV)
        for register, data in want.items():
            i2c.write_i2c_block_data(address, register, data)
        if set_up:
            i2c.write_byte_data(address, _MODE1, _AUTOINCREMENT)
            time.sleep(0.0005)  # datasheet: 500 us for the oscillator before RESTART
            i2c.write_byte_data(address, _MODE1, _AUTOINCREMENT | _RESTART)
        for register, data in want.items():
            got = list(i2c.read_i2c_block_data(address, register, len(data)))
            if got != data:
                raise OSError(f"register {register:#04x} reads {got}, {data} was written")
        if pulsing and not running():
            raise OSError("the chip is not running after its set-up")


def _relay_off(name: str, gpio: int, active_high: bool) -> Callable[[], None]:
    """The job that writes one relay's off level and reads it back. One relay object for every
    attempt: it holds the pin from the first one on, and a second would find it busy."""
    relays: list[Any] = []

    def off() -> None:
        if not relays:
            from ..drivers.actuators import RelayActuator

            relays.append(RelayActuator(name, gpio, active_high))
        relays[0].set(False)

    return off


def run_limited(jobs: Mapping[str, Callable[[], object]], limit_s: float) -> dict[str, str | None]:
    """Run every job in its own thread, a failed one again until ``limit_s`` is over.

    Per job: None when it succeeded, else why not. A job that hangs is left behind.
    """
    deadline = time.monotonic() + limit_s
    results: dict[str, str | None] = dict.fromkeys(jobs, f"no answer within {limit_s:g} s")

    def run(name: str, job: Callable[[], object]) -> None:
        while True:
            try:
                job()
            except Exception as exc:
                results[name] = f"{type(exc).__name__}: {exc}"
            else:
                results[name] = None
                return
            if time.monotonic() + RETRY_S >= deadline:
                return
            time.sleep(RETRY_S)

    threads = [
        threading.Thread(target=run, args=item, name=item[0], daemon=True) for item in jobs.items()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    return dict(results)


def make_safe(outputs: Mapping[str, Any], limit_s: float = LIMIT_S) -> tuple[list[str], list[str]]:
    """Write the safe state of ``outputs``: (what is confirmed, what is not and why)."""
    pulses = {channel: us for channel, us in outputs["servos"].values()}
    said = {
        "servo board": ", ".join(
            f"{name} no pulse (not calibrated)" if us is None else f"{name} {us} us"
            for name, (_channel, us) in outputs["servos"].items()
        )
    }
    jobs: dict[str, Callable[[], object]] = {
        "servo board": partial(
            write_servo_board,
            outputs["bus"],
            outputs["address"],
            outputs["frequency_hz"],
            pulses,
        )
    }
    for name, (gpio, active_high) in outputs["relays"].items():
        said[name] = f"{name} off (GPIO{gpio})"
        jobs[name] = _relay_off(name, gpio, active_high)
    results = run_limited(jobs, limit_s)
    done = [said[name] for name, why in results.items() if why is None]
    failed = [f"{said[name]}: {why}" for name, why in results.items() if why is not None]
    return done, failed


def main() -> int:
    from ..core.simulation import is_simulation_mode

    logging.getLogger("backend").addHandler(logging.NullHandler())  # the one line says it all
    if is_simulation_mode():
        print("safe outputs: simulation, nothing written")
        return 0
    try:
        try:
            outputs = _recorded()
        except (OSError, ValueError) as exc:
            print(f"safe outputs: the backend's record is unreadable ({exc})", file=sys.stderr)
            outputs = None
        source = "the backend's record"
        if outputs is None:
            source = "the configuration"
            outputs = _configured()
        if outputs is None:
            print("safe outputs: the tractor platform is disabled, nothing written")
            return 0
        done, failed = make_safe(outputs)
    except Exception as exc:
        print(f"safe outputs: NOTHING WRITTEN: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if failed:
        confirmed = f"; confirmed: {', '.join(done)}" if done else ""
        print(f"safe outputs: NOT CONFIRMED: {'; '.join(failed)}{confirmed}", file=sys.stderr)
        return 1
    print(f"safe outputs: {', '.join(done)} (from {source})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
