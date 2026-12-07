"""An RTK fix whose corrections are known to be stale is not good enough to drive on.

The receiver may still say "RTK fixed" while its corrections (GGA field 13, the age of the
differential data) are minutes old: the centimetres are no longer backed by anything. An age
above ``rtk_max_correction_age_s`` (limits.yaml, default 30 s) takes the same path as a non-RTK
fix: refused at start, held neutral and then paused mid-run. An RTK fix (fixed, or float where
``autonomy_min_fix`` allows it) that reports NO age is refused too, "correction age unknown"
(R12): an unknown age is not a fresh one, so a receiver (or a reassembled GGA) that lost the field
cannot pass as RTK. Only a non-RTK fix is judged by its type alone.
"""

from __future__ import annotations

import asyncio
from functools import reduce

import pytest
from pydantic import ValidationError
from yielding_bus import SAFE_US, SensorFeed

from backend.src.drivers.sensors.nmea_feed import EpochAssembler
from backend.src.models import SensorData
from backend.src.models.mission import MissionReason, MissionWaypoint
from backend.src.models.safety_limits import SafetyLimits
from backend.src.models.sensor_data import GpsMode, GpsReading, ImuReading
from backend.src.services.mission_service import MissionRefused
from backend.src.services.navigation_service import NavigationService

FAR = MissionWaypoint(lat=40.01, lon=-75.0, blade_on=True)


def _nmea(body: str) -> str:
    return f"${body}*{reduce(lambda a, b: a ^ b, body.encode(), 0):02X}"


async def _nav_with(age: float | None, *, rtk: str = "RTK_FIXED") -> NavigationService:
    nav = NavigationService()
    nav._clock = lambda: 100.0
    await nav.update_navigation_state(
        SensorData(
            gps=GpsReading(
                latitude=40.0,
                longitude=-75.0,
                accuracy=0.02,
                rtk_status=rtk,
                correction_age_s=age,
            ),
            imu=ImuReading(yaw=0.0),
        )
    )
    return nav


def test_the_reading_carries_the_age_of_its_corrections():
    asm = EpochAssembler(GpsMode.LC29H_UART)
    pos = "4807.038,N,01131.000,E"
    asm.feed(_nmea(f"GNGGA,120000.00,{pos},4,12,0.9,545.4,M,46.9,M,45.0,0000"))
    fix = asm.feed(_nmea(f"GNRMC,120000.00,A,{pos},0.02,0.00,221126,,,R,V"))
    assert fix.rtk_status == "RTK_FIXED" and fix.correction_age_s == 45.0


@pytest.mark.parametrize("age", [0.0, 10.0, 30.0])
async def test_recent_corrections_do_not_block(age):
    nav = await _nav_with(age)
    assert nav.fix_blocker() is None


async def test_an_rtk_fix_with_no_correction_age_is_refused():
    """R12: the field is missing, so nothing says the corrections are current."""
    nav = await _nav_with(None)
    reason, detail = nav.fix_blocker()
    assert reason is MissionReason.POSITION_UNAVAILABLE
    assert detail.startswith("correction age unknown")


@pytest.mark.parametrize(
    ("age", "refused_with"),
    [(1.0, None), (45.0, "45 s old"), (None, "correction age unknown")],
)
async def test_a_float_fix_is_judged_by_its_correction_age_where_float_is_allowed(
    age, refused_with
):
    """R12 holds for every RTK fix the gate admits, not only RTK fixed: fresh, stale, unknown."""
    nav = await _nav_with(age, rtk="RTK_FLOAT")
    nav.autonomy_min_fix = "rtk_float"
    blocker = nav.fix_blocker()
    if refused_with is None:
        assert blocker is None
    else:
        assert blocker[0] is MissionReason.POSITION_UNAVAILABLE and refused_with in blocker[1]


async def test_a_non_rtk_fix_is_judged_by_type_not_by_a_missing_age():
    nav = await _nav_with(None, rtk="RTK_FLOAT")
    reason, detail = nav.fix_blocker()
    assert reason is MissionReason.POSITION_UNAVAILABLE
    assert "RTK_FLOAT" in detail or "rtk_float" in detail.lower()


@pytest.mark.parametrize("age", [30.1, 45.0, 999.0])
async def test_known_stale_corrections_are_a_missing_position(age):
    nav = await _nav_with(age)
    reason, detail = nav.fix_blocker()
    assert reason is MissionReason.POSITION_UNAVAILABLE
    assert "corrections" in detail and f"{age:.0f} s" in detail


async def test_the_limit_comes_from_the_limits_file(monkeypatch, tmp_path):
    (tmp_path / "limits.yaml").write_text("rtk_max_correction_age_s: 60.0\n")
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    nav = await _nav_with(45.0)
    assert nav.rtk_max_correction_age_s == 60.0 and nav.fix_blocker() is None


@pytest.mark.parametrize("value", [".nan", "0", "-5", "100000"])
def test_the_limit_has_a_physical_range(value):
    import yaml

    with pytest.raises(ValidationError, match="rtk_max_correction_age_s"):
        SafetyLimits(**yaml.safe_load(f"rtk_max_correction_age_s: {value}"))


async def test_a_fresh_reading_with_a_fresh_age_lifts_the_block():
    nav = await _nav_with(45.0)
    assert nav.fix_blocker() is not None
    await nav.update_navigation_state(
        SensorData(
            gps=GpsReading(
                latitude=40.0, longitude=-75.0, accuracy=0.02,
                rtk_status="RTK_FIXED", correction_age_s=1.0,
            )
        )
    )  # fmt: skip
    assert nav.fix_blocker() is None


# --------------------------- the real drive loop, fed ---------------------------


async def test_a_mission_is_refused_at_start_with_stale_corrections(drive_rig):
    nav = drive_rig.nav
    feed = SensorFeed(nav)
    feed.correction_age_s = 45.0
    await feed.start()
    try:
        mission = await drive_rig.missions.create_mission("m", [FAR])
        with pytest.raises(MissionRefused) as refused:
            await drive_rig.missions.start_mission(mission.id)
        assert "corrections" in str(refused.value)
        assert not drive_rig.tractor.state.moving
    finally:
        feed.stop()


async def test_corrections_going_stale_mid_run_hold_neutral_then_pause(drive_rig):
    nav = drive_rig.nav
    nav.heading_max_age_s = nav.position_max_age_s = 0.15
    nav.sensor_loss_grace_s = 0.5
    nav.fix_holdoff_s = 0.6
    feed = await SensorFeed(nav).start()
    feed.correction_age_s = 2.0
    try:
        mission = await drive_rig.missions.create_mission("m", [FAR])
        await drive_rig.missions.start_mission(mission.id)
        await drive_rig.driving()
        status = drive_rig.missions.mission_statuses[mission.id]

        feed.correction_age_s = 45.0  # the corrections stop arriving; the receiver says RTK
        for _ in range(20):  # the next feed tick (5 Hz); a loaded CI box may take a few
            last = drive_rig.bus.last()
            if last[0] == SAFE_US[0] and last[2] == SAFE_US[2]:
                break
            await asyncio.sleep(0.05)
        assert last[0] == SAFE_US[0] and last[2] == SAFE_US[2], "levers neutral, not driving on"
        for _ in range(60):
            if status.status == "paused":
                break
            await asyncio.sleep(0.05)
        assert status.status == "paused" and status.pause_reason == "position_unavailable"
        await drive_rig.bus.assert_safe()  # blade off, levers neutral, throttle idle

        feed.correction_age_s = 1.0  # back: nothing moves by itself
        await asyncio.sleep(0.3)
        await drive_rig.bus.assert_safe()
        assert status.status == "paused"
    finally:
        feed.stop()


@pytest.mark.parametrize(("limit", "typical"), [("30.0", False), ("60.0", True)])
def test_the_same_key_sets_the_cut_off_of_the_typical_rtk_accuracy(
    monkeypatch, tmp_path, limit, typical
):
    """One limit: the accuracy figure the dashboard shows and the autonomy gate move together."""
    (tmp_path / "limits.yaml").write_text(f"rtk_max_correction_age_s: {limit}\n")
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    asm = EpochAssembler(GpsMode.LC29H_UART)
    pos = "4807.038,N,01131.000,E"
    asm.feed(_nmea(f"GNGGA,120000.00,{pos},4,12,0.9,545.4,M,46.9,M,45.0,0000"))
    fix = asm.feed(_nmea(f"GNRMC,120000.00,A,{pos},0.02,0.00,221126,,,R,V"))
    assert fix.correction_age_s == 45.0
    assert (fix.accuracy == pytest.approx(0.03)) is typical
    assert (fix.accuracy is None) is not typical
    blocked = NavigationService().rtk_max_correction_age_s < fix.correction_age_s
    assert blocked is not typical, "the autonomy gate reads the same key"
