"""GPS-degradation policy: persisted limits, and a monitor that re-reads them each tick."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import math
import os

import pytest

from backend.src.core.robot_state_manager import get_robot_state_manager
from backend.src.models.robot_state import NavigationMode
from backend.src.nav import gps_degradation as gd
from backend.src.nav.gps_degradation import (
    GPSDegradationConfig,
    GPSDegradationMonitor,
    GPSPolicyError,
    load_gps_policy,
    save_gps_policy,
)


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def state():
    """The process-wide RobotState, put back afterwards."""
    st = get_robot_state_manager().get_state()
    saved = (st.navigation_mode, st.position.accuracy_m, st.last_updated)
    st.navigation_mode = NavigationMode.AUTONOMOUS
    st.position.accuracy_m = 1.0
    st.touch()
    yield st
    st.navigation_mode, st.position.accuracy_m, st.last_updated = saved


def _field_errors(exc: GPSPolicyError) -> dict[str, str]:
    return {e["field"]: e["message"] for e in exc.errors}


# --- the stored policy ----------------------------------------------------------------------


def test_defaults_when_nothing_is_saved():
    policy = load_gps_policy()
    assert (policy.max_accuracy_m, policy.max_fix_age_s, policy.enabled) == (2.0, 10.0, True)
    assert policy.updated_at is None
    assert not (gd._policy_path()).exists()


def test_round_trip_merge_and_atomic_file(data_dir):
    saved = save_gps_policy({"max_accuracy_m": 1.5, "enabled": False})
    assert (saved.max_accuracy_m, saved.max_fix_age_s, saved.enabled) == (1.5, 10.0, False)
    assert saved.updated_at
    assert load_gps_policy() == saved
    save_gps_policy({"max_fix_age_s": 30})  # a partial update keeps the other fields
    again = load_gps_policy()
    assert (again.max_accuracy_m, again.max_fix_age_s, again.enabled) == (1.5, 30.0, False)
    assert sorted(p.name for p in data_dir.iterdir()) == ["gps_policy_v2.json"]  # no temp files
    assert json.loads((data_dir / "gps_policy_v2.json").read_text())["max_fix_age_s"] == 30.0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_accuracy_m", 0.04),
        ("max_accuracy_m", 50.1),
        ("max_accuracy_m", "5"),
        ("max_accuracy_m", None),
        ("max_accuracy_m", True),
        ("max_accuracy_m", math.nan),
        ("max_accuracy_m", math.inf),
        ("max_fix_age_s", 0.9),
        ("max_fix_age_s", 120.1),
        ("max_fix_age_s", [10]),
        ("enabled", "yes"),
        ("enabled", 1),
        ("enabled", None),
        ("surprise", 1),
    ],
)
def test_each_bad_value_names_its_field_and_writes_nothing(key, value, data_dir):
    with pytest.raises(GPSPolicyError) as exc:
        save_gps_policy({key: value})
    assert key in _field_errors(exc.value)
    assert not (data_dir / "gps_policy_v2.json").exists()


def test_every_error_is_reported_at_once():
    with pytest.raises(GPSPolicyError) as exc:
        save_gps_policy({"max_accuracy_m": 0, "max_fix_age_s": 500, "enabled": "x", "foo": 1})
    assert set(_field_errors(exc.value)) == {"max_accuracy_m", "max_fix_age_s", "enabled", "foo"}


def test_limits_are_inclusive():
    save_gps_policy({"max_accuracy_m": 0.05, "max_fix_age_s": 1.0})
    save_gps_policy({"max_accuracy_m": 2.0, "max_fix_age_s": 120.0})
    assert load_gps_policy().max_accuracy_m == 2.0


def test_a_failed_write_raises_and_keeps_the_old_file(data_dir, monkeypatch):
    save_gps_policy({"max_accuracy_m": 2.0})
    before = (data_dir / "gps_policy_v2.json").read_text()

    def boom(src, dst):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", boom)
        with pytest.raises(OSError, match="No space"):
            save_gps_policy({"max_accuracy_m": 1.0})
    assert (data_dir / "gps_policy_v2.json").read_text() == before
    assert [p.name for p in data_dir.iterdir()] == ["gps_policy_v2.json"]  # temp file removed


def test_unreadable_storage_raises(data_dir, monkeypatch):
    (data_dir / "blocker").write_text("a file, not a directory")
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(data_dir / "blocker" / "sub"))
    with pytest.raises(OSError):
        save_gps_policy({"enabled": False})


def test_a_corrupt_or_out_of_range_file_falls_back_to_defaults(data_dir):
    path = data_dir / "gps_policy_v2.json"
    path.write_text("{not json")
    assert load_gps_policy().max_accuracy_m == 2.0
    path.write_text(json.dumps({"max_accuracy_m": 9999, "max_fix_age_s": 20, "enabled": "no"}))
    policy = load_gps_policy()
    # 9999 is capped at 2.0, not kept
    assert (policy.max_accuracy_m, policy.max_fix_age_s, policy.enabled) == (2.0, 20.0, True)
    path.write_text("[1, 2]")
    assert load_gps_policy().enabled is True


# --- the monitor ----------------------------------------------------------------------------


def test_monitor_picks_up_a_saved_change_on_the_next_tick(state):
    monitor = GPSDegradationMonitor()  # no config, as main.py builds it
    state.position.accuracy_m = 1.5
    monitor._tick()
    assert state.navigation_mode == NavigationMode.AUTONOMOUS  # 1.5 m is inside the 2 m default
    save_gps_policy({"max_accuracy_m": 1.0})  # no restart, same monitor object
    monitor._tick()
    assert state.navigation_mode == NavigationMode.MANUAL


@pytest.mark.asyncio
async def test_a_running_monitor_applies_a_change_without_restart(state):
    monitor = GPSDegradationMonitor()
    monitor.cfg.check_interval_s = 0.02
    state.position.accuracy_m = 1.5
    await monitor.start()
    try:
        await asyncio.sleep(0.1)
        assert state.navigation_mode == NavigationMode.AUTONOMOUS
        save_gps_policy({"max_accuracy_m": 1.0})
        for _ in range(50):
            if state.navigation_mode == NavigationMode.MANUAL:
                break
            await asyncio.sleep(0.02)
    finally:
        await monitor.stop()
    assert state.navigation_mode == NavigationMode.MANUAL


def test_fix_age_is_the_age_of_robot_state_last_updated(state):
    state.last_updated = dt.datetime.now(dt.UTC) - dt.timedelta(seconds=20)
    save_gps_policy({"max_fix_age_s": 30})
    GPSDegradationMonitor()._tick()
    assert state.navigation_mode == NavigationMode.AUTONOMOUS
    save_gps_policy({"max_fix_age_s": 10})
    GPSDegradationMonitor()._tick()
    assert state.navigation_mode == NavigationMode.MANUAL


def test_an_explicit_config_wins_over_the_saved_policy(state):
    save_gps_policy({"max_accuracy_m": 1.5})  # the policy would trip at 4 m ...
    state.position.accuracy_m = 4.0
    GPSDegradationMonitor(GPSDegradationConfig(max_accuracy_m=5.0))._tick()
    assert state.navigation_mode == NavigationMode.AUTONOMOUS  # ... the explicit 5 m does not
    save_gps_policy({"enabled": False})
    state.position.accuracy_m = 9.0
    GPSDegradationMonitor(GPSDegradationConfig(max_accuracy_m=5.0))._tick()
    assert state.navigation_mode == NavigationMode.MANUAL  # the switch is ignored too


def test_disabled_policy_makes_the_monitor_do_nothing(state):
    save_gps_policy({"enabled": False})
    state.position.accuracy_m = 99.0
    state.last_updated = dt.datetime.now(dt.UTC) - dt.timedelta(seconds=999)
    before = state.last_updated
    GPSDegradationMonitor()._tick()
    assert state.navigation_mode == NavigationMode.AUTONOMOUS and state.last_updated == before
    save_gps_policy({"enabled": True})
    GPSDegradationMonitor()._tick()
    assert state.navigation_mode == NavigationMode.MANUAL


def test_the_monitor_only_acts_in_autonomous_mode(state):
    state.navigation_mode = NavigationMode.IDLE
    state.position.accuracy_m = 99.0
    GPSDegradationMonitor()._tick()
    assert state.navigation_mode == NavigationMode.IDLE


# --- review 4: the accuracy limit is capped for a machine with blades -------------------------


def test_the_accuracy_limit_cannot_be_saved_above_two_metres(data_dir):
    assert gd.GPS_POLICY_LIMITS["max_accuracy_m"]["max"] == 2.0
    with pytest.raises(GPSPolicyError) as exc:
        save_gps_policy({"max_accuracy_m": 2.1})
    assert "max_accuracy_m" in _field_errors(exc.value)
    assert save_gps_policy({"max_accuracy_m": 2.0}).max_accuracy_m == 2.0


def test_a_policy_saved_before_the_cap_loads_capped(data_dir):
    (data_dir / "gps_policy_v2.json").write_text(
        json.dumps({"max_accuracy_m": 50.0, "max_fix_age_s": 20, "enabled": True})
    )
    policy = load_gps_policy()
    assert (policy.max_accuracy_m, policy.max_fix_age_s) == (2.0, 20.0)
