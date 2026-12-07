"""``rtk_max_correction_age_s`` is read again when config/limits.yaml changes (WP9.7).

Both readers of the limit, the GPS driver (``EpochAssembler``, the accuracy it reports for an
RTK fix) and the navigation service (the autonomy fix gate), see an edited file without a
restart, and neither reads it more often than ``fix_limits.POLICY_CACHE_S``.
"""

from backend.src.drivers.sensors.nmea_feed import EpochAssembler
from backend.src.models.sensor_data import GpsMode
from backend.src.nav import fix_limits
from backend.src.services.navigation_service import NavigationService


def test_an_edited_limit_reaches_the_gps_driver_and_navigation_without_a_restart(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(fix_limits, "POLICY_CACHE_S", 0.0)  # read on every call
    limits = tmp_path / "limits.yaml"
    limits.write_text("rtk_max_correction_age_s: 60.0\n")
    nav = NavigationService()
    gps = EpochAssembler(GpsMode.LC29H_UART)
    assert nav.rtk_max_correction_age_s == 60.0
    assert gps._correction_age_limit() == 60.0

    limits.write_text("rtk_max_correction_age_s: 10.0\n")

    assert nav.rtk_max_correction_age_s == 10.0
    assert gps._correction_age_limit() == 10.0


def test_the_file_is_read_at_most_once_per_cache_period(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    limits = tmp_path / "limits.yaml"
    limits.write_text("rtk_max_correction_age_s: 60.0\n")
    now = [0.0]
    limit = fix_limits.CorrectionAgeLimit(clock=lambda: now[0])
    assert limit.get() == 60.0

    limits.write_text("rtk_max_correction_age_s: 10.0\n")
    now[0] = 0.5
    assert limit.get() == 60.0
    now[0] = 1.0
    assert limit.get() == 10.0
