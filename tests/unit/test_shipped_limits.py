"""Review 5, item 5: the shipped ``config/limits.yaml`` must not undo the navigation fixes.

The estimator's code defaults were fixed (6 deg/min of assumed drift, one 60 s offset
expiry standing or driving) but the checked-in file still set 1 deg/min and 300 s, and
the deployed service reads the file. These tests load the file that ships, as the
service does on the Pi (``LAWNBERRY_CONFIG_DIR``), and check the settings in force.
"""

from dataclasses import fields
from pathlib import Path

import pytest
import yaml

from backend.src.nav.fence_limits import FenceLimits
from backend.src.nav.heading_estimator import HeadingConfig
from backend.src.nav.mower_outline import MowerOutline
from backend.src.services.navigation_service import NavigationService

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


@pytest.fixture
def shipped(monkeypatch) -> dict:
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(CONFIG_DIR))
    return yaml.safe_load((CONFIG_DIR / "limits.yaml").read_text())


def test_the_shipped_limits_keep_the_heading_fix(shipped):
    nav = NavigationService()
    cfg = nav._heading.cfg
    assert cfg.imu_drift_deg_per_min == 6.0
    assert cfg.offset_max_age_s == 60.0
    # 60 s at 6 deg/min reaches the 8 degree gate before the offset expires: never under.
    assert cfg.imu_drift_deg_per_min * cfg.offset_max_age_s / 60.0 >= 5.0


def test_every_heading_key_in_the_shipped_file_is_read(shipped):
    """A key the estimator does not know is silently ignored: the removed moving-time
    expiry stayed in the file and read as if it still applied."""
    known = {f"heading_{f.name}" for f in fields(HeadingConfig)}
    known |= {"heading_max_age_s", "heading_max_uncertainty_deg"}  # read by the fix gate
    stray = sorted(k for k in shipped if k.startswith("heading_") and k not in known)
    assert stray == []


def test_the_shipped_limits_keep_the_blade_fence_and_ai_fixes(shipped):
    nav = NavigationService()
    assert nav.hold_blade_off_s == 6.0 and nav.hold_blade_off_s > nav.fix_holdoff_s
    assert nav.blade_reengage_delay_s == 1.0
    assert nav.ai_no_prediction_stop_s == 2.0
    assert nav.fence == FenceLimits.load() == FenceLimits()
    assert nav.fence.margin_at(0.4) == pytest.approx(nav.fence.reach_m + 0.9)
    assert MowerOutline.load() == MowerOutline()
    assert nav.waypoint_tolerance == 0.2  # pivot turns stop on the spot
