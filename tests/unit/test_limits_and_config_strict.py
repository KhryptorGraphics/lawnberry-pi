"""``limits.yaml`` is validated strictly and read from where the unit says (audit SAF-08, SAF-09).

``.nan``/``.inf`` and absurd values used to load silently and could switch a protection off
(``tilt_threshold_degrees: .nan`` never fires, a 24 h watchdog is no watchdog), and a missing
``limits.yaml`` became the built-in defaults, which are not the shipped values. The navigation
keys review 5 added (fix ages, fence margin, heading estimator) are bound too; ultrasonic and the
GNSS-degradation block are not on this trunk (D4; GPS policy is persisted separately).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from backend.src.core.config_loader import ConfigFileError, ConfigLoader
from backend.src.models.safety_limits import SafetyLimits

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"


def load(tmp_path: Path, text: str):
    (tmp_path / "limits.yaml").write_text(text, encoding="utf-8")
    return ConfigLoader(config_dir=str(tmp_path)).load()[1]


BAD_LIMITS = [
    # top level
    ("tilt_threshold_degrees", ".nan"),
    ("tilt_threshold_degrees", ".inf"),
    ("tilt_threshold_degrees", "0"),
    ("tilt_threshold_degrees", "-5"),
    ("tilt_threshold_degrees", "400"),
    ("watchdog_timeout_ms", "86400000"),
    ("watchdog_timeout_ms", "0"),
    ("battery_low_voltage", ".nan"),
    ("battery_critical_voltage", "-1"),
    ("motor_current_max_amps", ".inf"),
    ("motor_current_max_amps", "100000"),
    ("geofence_buffer_meters", "-0.5"),
    ("geofence_buffer_meters", ".nan"),
    ("high_temperature_celsius", "1000000"),
    ("tof_obstacle_distance_meters", "0"),
    ("tof_obstacle_distance_meters", ".nan"),
    ("tilt_treshold_degrees", "30"),  # a typo must not silently run the default
    # the navigation keys of review 5
    ("position_max_age_s", "3600"),
    ("position_max_age_s", ".nan"),
    ("position_max_accuracy_m", "50"),
    ("autonomy_min_fix", "rtk_flaot"),
    ("geofence_margin_m", "-1"),
    ("geofence_reaction_s", ".inf"),
    ("coverage_turn", "spin"),
    ("hold_blade_off_s", ".nan"),
    ("heading_imu_drift_deg_per_min", ".nan"),
    ("heading_yaw_sign", "2"),
    ("heading_course_allow_float", "'yes'"),
    ("heading_offset_max_age_s", "-60"),
]
BAD_OBSTACLE = [
    ("max_reading_age_s", ".inf"),
    ("max_reading_age_s", "3600"),
    ("clear_dwell_s", ".nan"),
    ("clear_dwell_s", "-1"),
    ("clear_dwell_s", "100000"),
    ("deceleration_mps2", "1000"),
    ("deceleration_mps2", ".inf"),
    ("full_lever_speed_mps", "0.001"),
    ("full_lever_speed_mps", ".nan"),
    ("reaction_latency_s", ".inf"),
    ("actuation_latency_s", ".nan"),
    ("sensor_uncertainty_m", "-0.1"),
    ("margin_m", ".inf"),
    ("slow_zone_m", "-1"),
    ("detection_range_m", "500"),
    ("detection_range_m", ".nan"),
    ("min_motion_speed_mps", ".nan"),
    ("frozen_reading_count", "1"),
    ("validated", "'yes'"),
    ("apply_to_manual", "'maybe'"),
    ("ignored_sources", "[tof_lef]"),
    ("ignored_sources", "['ultrasonic:inner_left']"),  # the array is deleted (D4)
]


@pytest.mark.parametrize(("field", "value"), BAD_LIMITS)
def test_a_top_level_limit_that_is_not_a_sane_number_is_refused_by_name(tmp_path, field, value):
    with pytest.raises((ValidationError, ValueError)) as excinfo:
        load(tmp_path, f"{field}: {value}\n")
    assert field in str(excinfo.value)


@pytest.mark.parametrize(("field", "value"), BAD_OBSTACLE)
def test_an_obstacle_stop_limit_that_is_not_sane_is_refused_by_name(tmp_path, field, value):
    with pytest.raises((ValidationError, ValueError)) as excinfo:
        load(tmp_path, f"obstacle_stop:\n  {field}: {value}\n")
    assert field in str(excinfo.value)


def test_the_shipped_limits_and_the_edges_of_the_ranges_are_accepted(tmp_path):
    shipped = ConfigLoader(config_dir=str(REPO_CONFIG)).load()[1]
    assert shipped.obstacle_stop.frozen_reading_count == 50
    assert shipped.obstacle_stop.validated is False
    assert shipped.position_max_accuracy_m == 2.0 and shipped.heading_yaw_sign == 0
    edge = load(
        tmp_path,
        "tilt_threshold_degrees: 60\nwatchdog_timeout_ms: 10000\n"
        "position_max_accuracy_m: 2.0\nautonomy_min_fix: rtk_float\n"
        "obstacle_stop:\n  clear_dwell_s: 0\n  ignored_sources: [tof_left]\n",
    )
    assert edge.tilt_threshold_degrees == 60 and edge.obstacle_stop.clear_dwell_s == 0
    assert edge.obstacle_stop.ignored_sources == ["tof_left"]
    assert edge.autonomy_min_fix == "rtk_float"
    assert SafetyLimits().tilt_threshold_degrees == 30.0


# ------------------------------------------------------------------------------ SAF-09


def test_a_missing_or_empty_limits_file_is_an_error_on_the_mower(tmp_path, monkeypatch):
    monkeypatch.setenv("SIM_MODE", "0")
    with pytest.raises(ConfigFileError, match="does not exist"):
        ConfigLoader(config_dir=str(tmp_path)).load()
    (tmp_path / "limits.yaml").write_text("# nothing here\n")
    with pytest.raises(ConfigFileError, match="empty"):
        ConfigLoader(config_dir=str(tmp_path)).load()


@pytest.mark.parametrize("sim", ["0", "1"])
def test_a_limits_file_that_cannot_be_read_is_an_error_in_every_mode(tmp_path, monkeypatch, sim):
    monkeypatch.setenv("SIM_MODE", sim)
    (tmp_path / "limits.yaml").mkdir()  # exists, cannot be read as a file
    with pytest.raises(ConfigFileError, match="cannot read"):
        ConfigLoader(config_dir=str(tmp_path)).load()
    (tmp_path / "limits.yaml").rmdir()
    (tmp_path / "limits.yaml").write_text("estop_latency_ms: [unclosed\n")
    with pytest.raises(ConfigFileError, match="cannot read"):
        ConfigLoader(config_dir=str(tmp_path)).load()


def test_in_simulation_a_missing_limits_file_is_defaults_with_a_warning(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setenv("SIM_MODE", "1")
    with caplog.at_level(logging.WARNING, logger="backend.src.core.config_loader"):
        limits = ConfigLoader(config_dir=str(tmp_path)).load()[1]
    assert limits.estop_latency_ms == 100
    assert any("built-in default limits" in r.getMessage() for r in caplog.records)
    shipped = yaml.safe_load((REPO_CONFIG / "limits.yaml").read_text())
    assert shipped["position_max_age_s"] == 2.0
    assert limits.position_max_age_s is None  # why defaults must not stand in on the mower
