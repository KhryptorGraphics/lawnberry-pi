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


def test_the_shipped_config_assigns_the_owners_pins_without_a_conflict(checker, hardware):
    """R23: PTO on GPIO 26 and the engine kill on GPIO 20; nothing is unassigned."""
    tractor = checker._load_yaml(checker.TRACTOR_YAML)
    assert checker.remaining_gpio_conflicts(hardware, tractor) == {}
    assert checker.unassigned_relays(tractor) == []
    assert set(tractor["relays"]) == {"blade_pto", "engine_kill"}


PIN_32 = {32: ["spec/hardware.yaml: ToF Right Interrupt", "spec/hardware.yaml: BNO085 TX"]}
# The four Sense HAT conflicts (pins 5, 16, 22, 24) are settled: the HAT moved to the Alta on
# 2026-12-07, and no pin carries two roles on the Pi any more.
FORMER_SENSE_HAT_PINS = (5, 16, 22, 24)


def test_the_former_sense_hat_pins_no_longer_conflict(checker, hardware, capsys):
    conflicts = checker.find_conflicts(checker.collect_header_pin_claims(hardware))
    assert not [pin for pin in FORMER_SENSE_HAT_PINS if pin in conflicts]
    known, remaining, bad = checker.split_known_pin_conflicts(hardware, conflicts)
    assert known == {} and remaining == {} and bad == []
    assert checker.main() == 0
    assert "KNOWN conflict" not in capsys.readouterr().out


@pytest.mark.parametrize("gpio", [3, 8, 23, 25])
def test_a_relay_on_a_sense_hat_pin_still_fails(checker, hardware, gpio):
    relay = {"relays": {"blade_pto": {"gpio": gpio}}}
    conflicts = checker.remaining_gpio_conflicts(hardware, relay)
    assert list(conflicts) == [gpio]
    assert "config/tractor.yaml relays.blade_pto" in conflicts[gpio]


def test_a_config_that_disagrees_with_the_registry_is_refused(checker, hardware):
    """config/hardware.yaml may not drive a pin the registry does not name for that job."""
    hwcfg = {"sensors": {"tof_config": {"bus": 3, "right_shutdown_gpio": 25}}}
    problems = checker.cross_check_hardware_config(hardware, hwcfg)
    assert any("right_shutdown_gpio=25" in p and "GPIO 27" in p for p in problems), problems


def test_the_xshut_pins_are_the_registered_ones_and_not_the_bus_pins(checker, hardware):
    """GPIO22/23 are the software bus now; the ToF XSHUT lines are GPIO17 and GPIO27."""
    hwcfg = _hwcfg()
    tof = hwcfg["sensors"]["tof_config"]
    hwcfg["sensors"]["tof_config"] = {**tof, "left_shutdown_gpio": 17, "right_shutdown_gpio": 27}
    assert checker.cross_check_hardware_config(hardware, hwcfg) == []
    hwcfg["sensors"]["tof_config"]["left_shutdown_gpio"] = 22
    problems = checker.cross_check_hardware_config(hardware, hwcfg)
    assert any("left_shutdown_gpio=22" in p for p in problems)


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
    assert "config/tractor.yaml pca9685.address" in conflicts["bus3:0x40"]


def test_i2c_addresses_conflict_only_on_the_same_bus(checker, hardware):
    tractor = _tractor()
    tractor["pca9685"] = {**tractor["pca9685"], "address": 0x40, "bus": 1}
    assert checker.find_conflicts(checker.collect_i2c_claims(hardware, tractor)) == {}
    tractor["pca9685"]["bus"] = 3
    assert checker.find_conflicts(checker.collect_i2c_claims(hardware, tractor))


def test_the_servo_board_and_every_sensor_are_on_the_software_bus(checker, hardware):
    """R22: config/tractor.yaml and config/hardware.yaml put their I2C devices on bus 3."""
    assert _tractor()["pca9685"]["bus"] == 3
    hwcfg = _hwcfg()
    assert hwcfg["sensors"]["tof_config"]["bus"] == 3
    assert hwcfg["ina3221"]["bus"] == 3 and hwcfg["bme280"]["bus"] == 3
    assert [(b, d) for _, _, b, d in checker.configured_i2c_devices(hwcfg)] == [
        (3, 0x29), (3, 0x30), (3, 0x40), (3, 0x76)
    ]  # fmt: skip


def test_the_bus_is_declared_by_the_overlay_line_the_deployment_guide_gives(checker, hardware):
    line = hardware["pins"]["i2c_buses"][3]["overlay"]
    assert line == "dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=22,i2c_gpio_scl=23"
    assert line in (ROOT / "docs" / "deployment-guide.md").read_text()


def test_the_bus_pins_cannot_be_taken_by_a_relay(checker, hardware):
    for gpio in (22, 23):
        conflicts = checker.remaining_gpio_conflicts(hardware, {"relays": {"x": {"gpio": gpio}}})
        assert "config/tractor.yaml relays.x" in conflicts[gpio]
        assert any("I2C bus 3" in claim for claim in conflicts[gpio])


def test_a_bus_whose_pins_are_not_registered_rows_is_refused(checker, hardware):
    rows = [r for r in hardware["pins"]["gpio_used"] if "I2C bus 3 SDA" not in r.get("role", "")]
    bad = {**hardware, "pins": {**hardware["pins"], "gpio_used": rows}}
    assert any("GPIO 22" in p and "SDA" in p for p in checker.validate(bad, _tractor()))


def test_a_pca9685_on_an_undeclared_bus_is_refused(checker, hardware):
    tractor = {**_tractor(), "pca9685": {"address": 0x41, "bus": 1}}
    assert any("pca9685.bus=1" in p for p in checker.validate(hardware, tractor))


@pytest.mark.parametrize(
    ("key", "value", "needle"),
    [
        ("left_address", 0x2A, "VL53L0X Left at 0x29"),
        ("right_shutdown_gpio", 24, "ToF Right Shutdown on GPIO 27"),
        ("bus", 1, "sensors.tof_config puts the VL53L0X Left at '0x29' on bus 1"),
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
