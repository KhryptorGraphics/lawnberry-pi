"""scripts/check_hardware_pin_conflicts.py and the hardware-guard INA3221 step."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import textwrap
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
    conflicts = checker.find_conflicts(checker.collect_gpio_claims(hardware, tractor))
    assert list(conflicts) == [5]
    assert conflicts[5][0] == "spec/hardware.yaml: HaLow card RESET"


def test_the_shipped_config_claims_no_gpio_and_lists_both_relays_unassigned(checker, hardware):
    tractor = checker._load_yaml(checker.TRACTOR_YAML)
    assert checker.find_conflicts(checker.collect_gpio_claims(hardware, tractor)) == {}
    assert checker.unassigned_relays(tractor) == ["starter", "blade_pto"]


PIN_32 = {32: ["spec/hardware.yaml: ToF Right Interrupt", "spec/hardware.yaml: BNO085 TX"]}


def test_header_pin_32_is_reported_as_known_and_does_not_fail_the_check(checker, hardware, capsys):
    conflicts = checker.find_conflicts(checker.collect_header_pin_claims(hardware))
    assert conflicts == PIN_32  # still detected
    known, remaining, bad = checker.split_known_pin_conflicts(hardware, conflicts)
    assert list(known) == [32] and "row 16" in known[32]
    assert remaining == {} and bad == []
    assert checker.main() == 0  # CI stays green on the one open decision
    assert "KNOWN conflict, not failing: header pin 32" in capsys.readouterr().out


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


def _ina_step() -> str:
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["manifest-check"]["steps"]
    run = next(s["run"] for s in steps if "INA3221" in s.get("name", ""))
    lines = run.splitlines()
    assert lines[0].startswith("python3 - <<") and lines[-1].strip() == "PY"
    return textwrap.dedent("\n".join(lines[1:-1]))


def _run_ina_step(tmp_path, channels) -> subprocess.CompletedProcess:
    (tmp_path / "spec").mkdir(exist_ok=True)
    spec = {"power": {"monitoring": {"ina3221": {"channels": channels}}}}
    (tmp_path / "spec" / "hardware.yaml").write_text(yaml.safe_dump(spec))
    return subprocess.run([sys.executable, "-c", _ina_step()], cwd=tmp_path, capture_output=True)


def test_the_ina3221_step_passes_on_the_current_spec():
    done = subprocess.run([sys.executable, "-c", _ina_step()], cwd=ROOT, capture_output=True)
    assert done.returncode == 0, done.stderr.decode()


def test_the_ina3221_step_fails_when_the_battery_is_not_on_channel_3(tmp_path):
    good = {
        "channel_1": {"name": "Unused"},
        "channel_2": {"name": "Unused"},
        "channel_3": {"name": "Battery"},
    }
    assert _run_ina_step(tmp_path, good).returncode == 0
    swapped = {**good, "channel_1": {"name": "Battery"}, "channel_3": {"name": "Unused"}}
    done = _run_ina_step(tmp_path, swapped)  # the old grep step passed on this
    assert done.returncode != 0 and b"INA3221 channel mapping" in done.stderr
