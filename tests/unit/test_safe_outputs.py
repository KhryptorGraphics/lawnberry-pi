"""``cli/safe_outputs.py``: the safe state of the outputs, written without the backend.

The servo board is the register model of ``pca9685_chip.py``, the pins are ``gpio_chip.py``. What
systemd does with it is in ``tests/integration/test_backend_unit_outputs.py``.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml
from gpio_chip import GpioChip
from pca9685_chip import Chip, install

from backend.src.cli import safe_outputs
from backend.src.services import tractor_service as tractor_module
from backend.src.services.tractor_config import load_tractor_config, validate_tractor_config
from backend.src.services.tractor_service import TractorControlService

ROOT = Path(__file__).resolve().parents[2]
LEFT, THROTTLE, RIGHT = 0, 1, 2
BLADE, KILL = 26, 20

MACHINE = {
    "enabled": True,
    "pca9685": {"address": 0x41, "bus": 3, "frequency_hz": 50},
    "actuators": {
        "left_lever": {"channel": LEFT},
        "throttle": {"channel": THROTTLE, "bidirectional": False},
        "right_lever": {"channel": RIGHT},
    },
    "relays": {
        "blade_pto": {"gpio": BLADE, "active_high": True},
        "engine_kill": {"gpio": KILL, "active_high": False},
    },
}
MEASURED = {"measured_at": "2026-12-23", "measured_by": "test", "us_min": 1100, "us_max": 1900}
CALIBRATION = {
    "actuators": {
        "left_lever": {
            **MEASURED,
            "us_center": 1470,
            "dead_band_us": [1460, 1480],
            "reversed": False,
        },
        "right_lever": {
            **MEASURED,
            "us_center": 1535,
            "dead_band_us": [1525, 1545],
            "reversed": True,
        },
        "throttle": {**MEASURED, "us_min": 1180, "reversed": True},  # idle is the longer pulse
    }
}


def ticks(us: int) -> int:
    return round(us * 4096 / 20_000)


NEUTRAL = {LEFT: ticks(1470), RIGHT: ticks(1535), THROTTLE: ticks(1900)}


class Site:
    """A machine whose backend has just died with the levers forward and both relays on."""

    def __init__(self, base: Path, monkeypatch) -> None:
        self.config, self.run = base / "config", base / "run"
        self.config.mkdir()
        self.run.mkdir()
        self.write(MACHINE, CALIBRATION)
        monkeypatch.setenv("SIM_MODE", "0")
        monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(self.config))
        monkeypatch.setenv("RUNTIME_DIRECTORY", str(self.run))
        self.chip, self.gpio = Chip(), GpioChip().install(monkeypatch)
        install(monkeypatch, self.chip)
        self.set_up(prescale=0x79)
        self.gpio.levels.update({BLADE: 1, KILL: 0})

    def write(self, machine: dict, calibration: dict | None) -> None:
        (self.config / "tractor.yaml").write_text(yaml.safe_dump(machine))
        if calibration is not None:
            (self.config / "tractor.local.yaml").write_text(yaml.safe_dump(calibration))

    def set_up(self, prescale: int) -> None:
        self.chip.write_mode1(0x20)
        self.chip.regs[0xFE] = prescale
        for channel in (LEFT, THROTTLE, RIGHT):
            self.chip.regs[6 + 4 * channel : 10 + 4 * channel] = bytes([0, 0, 0x99, 0x01])

    def record(self) -> None:
        assert safe_outputs.record_outputs(validate_tractor_config(load_tractor_config()))

    def emitted(self) -> dict[int, int | None]:
        assert self.chip.running()
        return {ch: self.chip.pulse_ticks(ch) for ch in (LEFT, THROTTLE, RIGHT)}

    def relays_off(self) -> bool:
        return (self.gpio.levels[BLADE], self.gpio.levels[KILL]) == (0, 1)


@pytest.fixture
def site(tmp_path, monkeypatch) -> Site:
    return Site(tmp_path, monkeypatch)


@pytest.mark.parametrize("recorded", [True, False])
def test_levers_neutral_throttle_idle_relays_off_in_one_line_and_again(site, capsys, recorded):
    if recorded:
        site.record()
    for _ in range(2):
        assert safe_outputs.main() == 0
        assert site.emitted() == NEUTRAL and site.relays_off()
        out, err = capsys.readouterr()
        assert err == "" and out.count("\n") == 1
        assert "left_lever 1470 us" in out and "blade_pto off (GPIO26)" in out


async def test_it_leaves_the_registers_the_backends_own_park_leaves(site, monkeypatch):
    monkeypatch.setattr(tractor_module, "i2c_bus_fault", lambda bus: None)
    site.chip.power_on()
    tractor = TractorControlService()
    await tractor.initialize()
    assert await tractor.park() == []
    parked = bytes(site.chip.regs)

    site.chip.power_on()
    site.gpio.levels.update({BLADE: 1, KILL: 0})
    assert safe_outputs.main() == 0
    assert bytes(site.chip.regs) == parked and site.relays_off()


@pytest.mark.parametrize(
    "now",
    [
        "enabled: [",
        yaml.safe_dump({**MACHINE, "enabled": False}),
        yaml.safe_dump({**MACHINE, "relays": {"blade_pto": {"gpio": 5}}}),
        None,
    ],
    ids=["unreadable", "disabled", "other pins", "gone"],
)
def test_what_the_backend_was_using_wins_over_what_the_files_say_now(site, now):
    site.record()
    (site.config / "tractor.local.yaml").write_text("actuators: {left_lever: {us_center: 1300}}")
    if now is None:
        (site.config / "tractor.yaml").unlink()
    else:
        (site.config / "tractor.yaml").write_text(now)
    assert safe_outputs.main() == 0
    assert site.emitted() == NEUTRAL and site.relays_off()
    assert set(site.gpio.levels) == {BLADE, KILL}


@pytest.mark.parametrize("calibration", [None, "broken"])
def test_without_a_trusted_neutral_the_pulses_end_and_the_relays_drop(site, capsys, calibration):
    path = site.config / "tractor.local.yaml"
    path.unlink() if calibration is None else path.write_text("actuators: [")
    assert safe_outputs.main() == 0
    assert site.emitted() == {LEFT: None, THROTTLE: None, RIGHT: None}
    assert site.relays_off()
    assert "left_lever no pulse (not calibrated)" in capsys.readouterr().out


def test_one_lever_without_a_calibration_costs_only_its_own_pulse(site):
    entries = CALIBRATION["actuators"]
    site.write(MACHINE, {"actuators": {n: entries[n] for n in ("left_lever", "throttle")}})
    assert safe_outputs.main() == 0
    assert site.emitted() == {**NEUTRAL, RIGHT: None}


def test_a_board_that_lost_power_sends_no_other_pulse_first(site, monkeypatch):
    """Set up again, but never awake with a pulse in a register that is not the safe one."""
    site.chip.regs[0], site.chip.regs[0xFE] = 0x11, 0x1E  # asleep at 200 Hz, old pulses in it
    seen: list[dict] = []
    write = site.chip.write_mode1

    def watched(value: int) -> None:
        write(value)
        if not value & 0x10:
            seen.append({ch: site.chip.pulse_ticks(ch) for ch in NEUTRAL})

    monkeypatch.setattr(site.chip, "write_mode1", watched)
    assert safe_outputs.main() == 0
    assert seen and all(pulses == NEUTRAL for pulses in seen)
    assert site.emitted() == NEUTRAL and site.chip.regs[0xFE] == 0x79


@pytest.mark.parametrize("why", ["disabled", "simulation", "no file"])
def test_nothing_is_touched_without_an_enabled_platform_on_real_hardware(site, monkeypatch, why):
    if why == "disabled":
        site.write({**MACHINE, "enabled": False}, None)
    elif why == "simulation":
        site.record()
        monkeypatch.setenv("SIM_MODE", "1")
    else:
        (site.config / "tractor.yaml").unlink()
        (site.config / "tractor.local.yaml").unlink()
    monkeypatch.setitem(sys.modules, "smbus2", None)
    monkeypatch.setitem(sys.modules, "lgpio", None)
    assert safe_outputs.main() == 0


def test_an_invalid_file_and_no_record_drive_no_pin_and_fail(site, capsys):
    site.write({**MACHINE, "relays": {"blade_pto": {"gpio": 99}}}, None)
    before = bytes(site.chip.regs)
    assert safe_outputs.main() == 1
    assert "NOTHING WRITTEN" in capsys.readouterr().err
    assert bytes(site.chip.regs) == before and site.gpio.writes == []


def test_a_hung_bus_neither_holds_up_the_relays_nor_the_end(site, monkeypatch, capsys):
    release = threading.Event()

    class Hung:
        def __init__(self, bus):
            release.wait(20)

    monkeypatch.setattr(sys.modules["smbus2"], "SMBus", Hung)
    monkeypatch.setattr(safe_outputs.make_safe, "__defaults__", (0.4,))
    started = time.monotonic()
    try:
        assert safe_outputs.main() == 1
    finally:
        release.set()
    assert time.monotonic() - started < 3.0
    err = capsys.readouterr().err
    assert "NOT CONFIRMED: left_lever 1470 us" in err and "no answer within 0.4 s" in err
    assert site.relays_off() and "confirmed: blade_pto off (GPIO26)" in err


@pytest.mark.parametrize("fails", ["error", "lost write"])
def test_a_disturbed_transfer_is_repeated(site, monkeypatch, fails):
    bus = sys.modules["smbus2"].SMBus
    write, bad = bus.write_i2c_block_data, [3]

    def disturbed(self, address, register, data):
        if bad[0]:
            bad[0] -= 1
            if fails == "error":
                raise OSError(121, "Remote I/O error")
            return
        write(self, address, register, data)

    monkeypatch.setattr(bus, "write_i2c_block_data", disturbed)
    assert safe_outputs.main() == 0
    assert site.emitted() == NEUTRAL


def test_a_pin_somebody_holds_is_reported_and_the_rest_is_safe(site, monkeypatch, capsys):
    """What a run by hand meets while a backend is alive."""
    site.gpio.busy = {BLADE}
    monkeypatch.setattr(safe_outputs.make_safe, "__defaults__", (0.3,))
    assert safe_outputs.main() == 1
    assert "GPIO26" in capsys.readouterr().err.split("confirmed:")[0]
    assert site.emitted() == NEUTRAL and site.gpio.levels[KILL] == 1


def test_it_starts_without_the_backends_packages(tmp_path):
    """Fast, and not taken down by what took the backend down."""
    probe = (
        "import sys; from backend.src.cli import safe_outputs as s; s.tractor_config_module();"
        "print([m for m in ('asyncio', 'fastapi', 'pydantic', 'backend.src.services') "
        "if m in sys.modules])"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True, timeout=60
    )
    assert done.stdout.strip() == "[]", done.stderr
