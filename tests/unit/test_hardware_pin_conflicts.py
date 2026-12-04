"""scripts/check_hardware_pin_conflicts.py and the hardware-guard INA3221 step."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_hardware_pin_conflicts.py"
WORKFLOW = ROOT / ".github" / "workflows" / "hardware-guard.yml"


@pytest.fixture(scope="module")
def checker():
    spec = importlib.util.spec_from_file_location("check_hardware_pin_conflicts", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def hardware(checker):
    return checker._load_yaml(checker.HARDWARE_YAML)


def test_the_script_self_test_passes():
    done = subprocess.run([sys.executable, str(SCRIPT), "--self-test"], capture_output=True)
    assert done.returncode == 0, done.stderr.decode()


@pytest.mark.parametrize("gpio", [3, 4, 5, 9, 10, 11])
def test_a_tractor_relay_on_a_halow_pin_is_a_conflict(checker, hardware, gpio):
    tractor = {"relays": {"starter": {"gpio": gpio}}}
    conflicts = checker.find_conflicts(checker.collect_gpio_claims(hardware, tractor))
    assert gpio in conflicts
    assert any("HaLow" in claim for claim in conflicts[gpio])
    assert "config/tractor.yaml relays.starter" in conflicts[gpio]


def test_the_earlier_placeholder_assignment_fails_the_check(checker, hardware):
    """starter GPIO 5 / blade PTO GPIO 26, as config/tractor.yaml had them."""
    tractor = {"relays": {"starter": {"gpio": 5}, "blade_pto": {"gpio": 26}}}
    conflicts = checker.remaining_gpio_conflicts(hardware, tractor)
    assert list(conflicts) == [5]
    assert conflicts[5][0] == "spec/hardware.yaml: HaLow card RESET"


def test_the_shipped_config_claims_no_gpio_and_lists_both_relays_unassigned(checker, hardware):
    tractor = checker._load_yaml(checker.TRACTOR_YAML)
    assert checker.remaining_gpio_conflicts(hardware, tractor) == {}
    assert checker.unassigned_relays(tractor) == ["starter", "blade_pto"]


PIN_32 = {32: ["spec/hardware.yaml: ToF Right Interrupt", "spec/hardware.yaml: BNO085 TX"]}
SENSE_HAT_PINS = {
    5: ["HaLow card WAKE (GPIO3 is also SCL1)", "Sense HAT I2C1 SCL"],
    16: ["ToF Right Shutdown", "Sense HAT joystick interrupt (keys-int)"],
    22: [
        "HaLow card (halow-dw overlay, per docs/imu-bno085.md)",
        "Sense HAT ATtiny88 programming reset",
    ],
    24: ["HaLow card SPI0 CE0", "Sense HAT ATtiny88 programming chip select"],
}


def test_the_sense_hat_pins_are_reported_as_known_and_do_not_fail_the_check(
    checker, hardware, capsys
):
    conflicts = checker.find_conflicts(checker.collect_header_pin_claims(hardware))
    found = {pin: sorted(c.split(": ", 1)[1] for c in roles) for pin, roles in conflicts.items()}
    # still detected; pin 32 has one role since ruling R24
    assert found == {pin: sorted(roles) for pin, roles in SENSE_HAT_PINS.items()}
    known, remaining, bad = checker.split_known_pin_conflicts(hardware, conflicts)
    assert sorted(known) == [5, 16, 22, 24] and all("row 18" in d for d in known.values())
    assert remaining == {} and bad == []
    assert checker.main() == 0  # CI stays green on the open decision
    out = capsys.readouterr().out
    assert "KNOWN conflict, not failing: header pin 16" in out


@pytest.mark.parametrize("gpio", [3, 8, 23, 25])
def test_a_relay_on_a_sense_hat_pin_still_fails(checker, hardware, gpio):
    relay = {"relays": {"blade_pto": {"gpio": gpio}}}
    conflicts = checker.remaining_gpio_conflicts(hardware, relay)
    assert list(conflicts) == [gpio]
    assert "config/tractor.yaml relays.blade_pto" in conflicts[gpio]


def test_an_xshut_on_the_sense_hat_joystick_line_is_refused(checker, hardware):
    """The deployed backend drove GPIO23 low as an XSHUT while the HAT used it as an input."""
    hwcfg = {"sensors": {"tof_config": {"right_shutdown_gpio": 23}}}
    problems = checker.cross_check_hardware_config(hardware, hwcfg)
    assert any("header pin 16" in p and "open conflict" in p for p in problems), problems


def test_a_new_conflict_still_fails_beside_the_known_one(checker, hardware, monkeypatch):
    rows = [*hardware["pins"]["gpio_used"], {"pin": 15, "gpio": 27, "role": "Something new"}]
    changed = {**hardware, "pins": {**hardware["pins"], "gpio_used": rows}}
    monkeypatch.setattr(
        checker, "_load_yaml", lambda path: changed if path == checker.HARDWARE_YAML else {}
    )
    assert checker.main() == 1


@pytest.mark.parametrize(
    "entry",
    [
        {"pin": 32, "roles": ["ToF Right Interrupt", "BNO085 TX"]},  # no decision named
        {"pin": 32, "roles": ["ToF Right Interrupt"], "decision": "row 16"},  # not the same roles
        {"pin": 31, "roles": ["ToF Left Interrupt", "X"], "decision": "row 16"},  # no such conflict
    ],
)
def test_the_waiver_is_exact(checker, entry):
    hardware = {"pins": {"known_conflicts": [entry]}}
    known, remaining, bad = checker.split_known_pin_conflicts(hardware, PIN_32)
    assert known == {} and remaining == PIN_32 and len(bad) == 1


# The INA3221 channel step of hardware-guard.yml is exercised by
# tests/unit/test_hardware_guard_workflow.py, which runs the workflow's own steps.


# ---- values are validated before anything is compared ------------------------------------


def _tractor() -> dict:
    return yaml.safe_load((ROOT / "config" / "tractor.yaml").read_text())


def _hwcfg() -> dict:
    return yaml.safe_load((ROOT / "config" / "hardware.yaml").read_text())


def test_the_shipped_files_are_valid_and_agree(checker, hardware):
    assert checker.validate(hardware, _tractor()) == []
    assert checker.cross_check_hardware_config(hardware, _hwcfg()) == []


@pytest.mark.parametrize("gpio", [0, 1, 28, -1, "5", True, 4.0])
def test_a_relay_gpio_that_cannot_be_a_usable_header_gpio_is_refused(checker, hardware, gpio):
    tractor = {**_tractor(), "relays": {"starter": {"gpio": gpio}}}
    assert any("relays.starter.gpio" in p for p in checker.validate(hardware, tractor))


def test_a_registry_row_whose_pin_and_gpio_disagree_is_refused(checker, hardware):
    rows = [dict(row) for row in hardware["pins"]["gpio_used"]]
    rows[0]["gpio"] = 24  # ToF Left Shutdown is header pin 15 = GPIO22
    bad = {**hardware, "pins": {**hardware["pins"], "gpio_used": rows}}
    assert any("header pin 15 is GPIO22" in p for p in checker.validate(bad, _tractor()))


@pytest.mark.parametrize(
    "actuators",
    [
        {"left_lever": {"channel": 0}, "right_lever": {"channel": 0}},
        {"left_lever": {"channel": 16}},
        {"left_lever": {"channel": None}},
    ],
)
def test_a_pca9685_channel_out_of_range_or_shared_is_refused(checker, hardware, actuators):
    assert checker.validate(hardware, {**_tractor(), "actuators": actuators})


def test_a_missing_pca9685_address_is_the_default_0x40_and_collides_with_the_ina3221(
    checker, hardware
):
    tractor = _tractor()
    tractor["pca9685"] = {k: v for k, v in tractor["pca9685"].items() if k != "address"}
    conflicts = checker.find_conflicts(checker.collect_i2c_claims(hardware, tractor))
    assert "config/tractor.yaml pca9685.address" in conflicts["bus1:0x40"]


def test_i2c_addresses_conflict_only_on_the_same_bus(checker, hardware):
    tractor = _tractor()
    tractor["pca9685"] = {**tractor["pca9685"], "address": 0x40, "bus": 3}
    assert checker.find_conflicts(checker.collect_i2c_claims(hardware, tractor)) == {}
    tractor["pca9685"]["bus"] = 1
    assert checker.find_conflicts(checker.collect_i2c_claims(hardware, tractor))


@pytest.mark.parametrize(
    ("key", "value", "needle"),
    [
        ("left_address", 0x2A, "VL53L0X Left at 0x29"),
        ("right_shutdown_gpio", 24, "ToF Right Shutdown on GPIO 23"),
        ("bus", 3, "sensors.tof_config.bus=3"),
    ],
)
def test_config_hardware_yaml_must_agree_with_the_registry(checker, hardware, key, value, needle):
    hwcfg = _hwcfg()
    assert checker.cross_check_hardware_config(hardware, hwcfg) == []
    hwcfg["sensors"]["tof_config"] = {**hwcfg["sensors"]["tof_config"], key: value}
    problems = checker.cross_check_hardware_config(hardware, hwcfg)
    assert any(needle in p for p in problems), problems


def test_an_invalid_value_fails_the_script_before_any_comparison(checker, monkeypatch, capsys):
    monkeypatch.setattr(checker, "_load_yaml", _bad_loader(checker._load_yaml))
    assert checker.main() == 1
    assert "INVALID VALUES" in capsys.readouterr().err


def _bad_loader(real):
    def load(path):
        data = real(path)
        if path.name == "tractor.yaml":
            data = {**data, "relays": {"starter": {"gpio": 1}}}
        return data

    return load
