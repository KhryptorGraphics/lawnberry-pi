"""``config/tractor.local.yaml``: the measured lever pulses laid over ``config/tractor.yaml``.

A stop commands "neutral", so a calibration that is broken, incomplete or changes anything else
must switch the platform off and never fall back to the example pulses of ``tractor.yaml``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from backend.src.drivers.actuators import ServoActuator, ServoCalibration
from backend.src.services.tractor_config import (
    CALIBRATE_COMMAND,
    TractorConfigError,
    load_tractor_config,
    uncalibrated_message,
    validate_tractor_config,
)

SHIPPED = Path("config/tractor.yaml")
MEASURED = {"measured_at": "2026-12-23T14:03:11-06:00", "measured_by": "kp"}
LEFT = {
    "us_min": 1120,
    "us_center": 1480,
    "us_max": 1890,
    "reversed": False,
    "dead_band_us": [1460, 1505],
    **MEASURED,
}
RIGHT = {
    "us_min": 1150,
    "us_center": 1530,
    "us_max": 1900,
    "reversed": True,
    "dead_band_us": [1510, 1550],
    **MEASURED,
}
THROTTLE = {"us_min": 1180, "us_max": 1720, "reversed": True, **MEASURED}
FULL = {"actuators": {"left_lever": LEFT, "right_lever": RIGHT, "throttle": THROTTLE}}


@pytest.fixture
def config_dir(tmp_path, monkeypatch) -> Path:
    (tmp_path / "tractor.yaml").write_text(SHIPPED.read_text())
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    return tmp_path


def calibrate(config_dir: Path, data) -> None:
    text = data if isinstance(data, str) else yaml.safe_dump(data)
    (config_dir / "tractor.local.yaml").write_text(text)


def servo(name: str) -> ServoActuator:
    """The actuator the way the tractor service builds it from the settings."""
    s = getattr(validate_tractor_config(load_tractor_config()), name)
    return ServoActuator(
        name, ServoCalibration(s.channel, s.us_min, s.us_center, s.us_max, s.bidirectional)
    )


def problems(config_dir: Path, data) -> str:
    calibrate(config_dir, data)
    with pytest.raises(TractorConfigError) as err:
        validate_tractor_config(load_tractor_config())
    return str(err.value)


def test_the_measured_pulses_are_what_each_command_becomes(config_dir):
    calibrate(config_dir, FULL)
    left, right, throttle = servo("left_lever"), servo("right_lever"), servo("throttle")
    assert [left.microseconds(v) for v in (-1, 0, 1)] == [1120, 1480, 1890]
    # The servo mounts are mirror images: forward is the shorter pulse on this lever.
    assert [right.microseconds(v) for v in (-1, 0, 1)] == [1900, 1530, 1150]
    assert [throttle.microseconds(v) for v in (0, 1)] == [1720, 1180]
    assert (left.command(0.0), right.command(0.0), throttle.command(0.0)) == (1480, 1530, 1720)


def test_the_rest_of_tractor_yaml_stays_as_it_is(config_dir):
    calibrate(config_dir, FULL)
    merged, shipped = load_tractor_config(), yaml.safe_load(SHIPPED.read_text())
    for name, entry in merged.pop("actuators").items():
        assert entry["channel"] == shipped["actuators"][name]["channel"]
        assert entry["bidirectional"] == shipped["actuators"][name]["bidirectional"]
    shipped.pop("actuators")
    assert merged == shipped
    settings = validate_tractor_config(load_tractor_config())
    assert settings.left_lever.dead_band_us == (1460, 1505)
    assert settings.throttle.dead_band_us is None


def test_without_a_calibration_the_settings_say_so_and_name_the_command(config_dir):
    assert load_tractor_config() == yaml.safe_load(SHIPPED.read_text())
    settings = validate_tractor_config(load_tractor_config())
    assert settings.uncalibrated == ("left_lever", "right_lever", "throttle")
    text = uncalibrated_message(settings)
    assert CALIBRATE_COMMAND in text and "left lever" in text and "throttle" in text

    calibrate(config_dir, {"actuators": {"left_lever": LEFT}})
    settings = validate_tractor_config(load_tractor_config())
    assert settings.left_lever.calibrated and not settings.right_lever.calibrated
    assert settings.uncalibrated == ("right_lever", "throttle")

    calibrate(config_dir, FULL)
    settings = validate_tractor_config(load_tractor_config())
    assert settings.uncalibrated == () and uncalibrated_message(settings) is None


def _without(entry: dict, key: str) -> dict:
    return {k: v for k, v in entry.items() if k != key}


@pytest.mark.parametrize(
    ("data", "needle"),
    [
        ({**FULL, "enabled": True}, "enabled"),
        ({**FULL, "relays": {"blade_pto": {"gpio": 5}}}, "relays"),
        ({"actuators": {"left_lever": {**LEFT, "channel": 7}}}, "channel"),
        ({"actuators": {"left_lever": {**LEFT, "bidirectional": False}}}, "bidirectional"),
        ({"actuators": {"steering": LEFT}}, "steering"),
        *[
            ({"actuators": {"left_lever": _without(LEFT, key)}}, f"left_lever.{key}")
            for key in LEFT
        ],
        *[
            ({"actuators": {"throttle": _without(THROTTLE, key)}}, f"throttle.{key}")
            for key in THROTTLE
        ],
        ({"actuators": {"left_lever": None}}, "left_lever"),
        ({"actuators": {"left_lever": {**LEFT, "us_center": 1480.5}}}, "us_center"),
        ({"actuators": {"left_lever": {**LEFT, "us_center": "1480"}}}, "us_center"),
        ({"actuators": {"left_lever": {**LEFT, "us_center": 1000}}}, "us_center"),
        ({"actuators": {"left_lever": {**LEFT, "reversed": "no"}}}, "reversed"),
        ({"actuators": {"left_lever": {**LEFT, "dead_band_us": 40}}}, "dead_band_us"),
        ({"actuators": {"left_lever": {**LEFT, "dead_band_us": [1500, 1520]}}}, "dead_band_us"),
        ({"actuators": {"left_lever": {**LEFT, "dead_band_us": [900, 1520]}}}, "dead_band_us"),
        ({"actuators": {"left_lever": {**LEFT, "measured_by": ""}}}, "measured_by"),
        ({"actuators": {"throttle": {**THROTTLE, "dead_band_us": [1200, 1300]}}}, "dead_band_us"),
        ({}, "actuators"),
        ("", "actuators"),
        ("- 1\n", "mapping"),
        ("actuators:\n  left_lever: {us_min: 1120, us_ce", "cannot be read"),
    ],
)
def test_a_file_that_is_not_a_whole_calibration_is_refused(config_dir, data, needle):
    text = problems(config_dir, data)
    assert needle in text and "tractor.local.yaml" in text


def test_a_calibration_never_widens_the_travel_tractor_yaml_allows(config_dir):
    for key, us in (("us_min", 999), ("us_max", 2001)):
        text = problems(config_dir, {"actuators": {"left_lever": {**LEFT, key: us}}})
        assert "1000..2000" in text and str(us) in text


def test_a_file_the_service_may_not_read_is_refused_not_skipped(config_dir):
    (config_dir / "tractor.local.yaml").mkdir()  # reading it fails for every user, root included
    with pytest.raises(TractorConfigError, match="cannot be read"):
        load_tractor_config()


def test_the_calibration_command_can_ask_for_the_limits_alone(config_dir):
    calibrate(config_dir, FULL)
    assert load_tractor_config(calibrated=False) == yaml.safe_load(SHIPPED.read_text())


def test_the_module_loads_by_path_without_the_backend():
    """The helper that runs after a crash loads this one file and nothing else."""
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('tc', sys.argv[1])\n"
        "m = importlib.util.module_from_spec(spec); sys.modules['tc'] = m\n"
        "spec.loader.exec_module(m)\n"
        "assert 'yaml' not in sys.modules\n"
        "s = m.validate_tractor_config(m.load_tractor_config(sys.argv[2]))\n"
        "print(s.left_lever.us_center, [n for n in sys.modules if n.startswith('backend')])\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, "backend/src/services/tractor_config.py", "config"],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "PYTHONPATH": ""},
    )
    assert done.stdout.split() == ["1500", "[]"], done.stderr
