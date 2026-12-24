"""The gates review 4 found open, one at a time. SIM only: nothing here has been driven."""

import asyncio

import pytest
from _tractor_fakes import alta_heard

from backend.src.models import LatLng, SensorData
from backend.src.models.mission import MissionReason
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.nav.fix_limits import MAX_ACCURACY_CAP_M, FixLimitsCache
from backend.src.nav.geofence_validator import Containment
from backend.src.services import tractor_service as tractor_module
from backend.src.services.navigation_service import NavigationService
from backend.src.services.tractor_service import TractorControlService


@pytest.fixture
def nav(monkeypatch, tmp_path):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path / "no-config"))  # defaults only
    service, now = NavigationService(), [100.0]
    service._clock = lambda: now[0]
    service.now = now
    return service


async def _feed(nav, rtk="RTK_FIXED", accuracy=0.02, imu=None):
    await nav.update_navigation_state(
        SensorData(
            gps=GpsReading(
                latitude=40.0,
                longitude=-75.0,
                accuracy=accuracy,
                rtk_status=rtk,
                # An RTK fix carries the age of its corrections (R12 refuses one without).
                correction_age_s=1.0 if rtk in ("RTK_FIXED", "RTK_FLOAT") else None,
            ),
            imu=imu or ImuReading(yaw=90.0),
        )
    )


# ------------------------------------------------------------------ 1a: the position gate


@pytest.mark.parametrize("rtk", ["GPS_FIX", "DGPS", "NO_FIX", "SIMULATION", None])
async def test_a_non_rtk_fix_is_a_missing_position_whatever_accuracy_it_claims(nav, rtk):
    await _feed(nav, rtk=rtk, accuracy=0.05)
    blocker = nav.fix_blocker()
    assert blocker is not None and blocker[0] is MissionReason.POSITION_UNAVAILABLE
    assert "RTK" in blocker[1]


async def test_rtk_fixed_is_required_by_default_and_float_is_a_config_choice(nav):
    assert nav.autonomy_min_fix == "rtk_fixed"
    await _feed(nav, rtk="RTK_FIXED")
    assert nav.fix_blocker() is None
    nav.now[0] += 0.2
    await _feed(nav, rtk="RTK_FLOAT", accuracy=0.3)
    assert nav.fix_blocker()[0] is MissionReason.POSITION_UNAVAILABLE
    nav.autonomy_min_fix = "rtk_float"
    assert nav.fix_blocker() is None


def test_an_unknown_autonomy_min_fix_falls_back_to_rtk_fixed(monkeypatch, tmp_path):
    (tmp_path / "limits.yaml").write_text("autonomy_min_fix: dgps\ngeofence_margin_m: 0.8\n")
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    service = NavigationService()
    assert service.autonomy_min_fix == "rtk_fixed"
    assert service.fence.clearance_m == 0.8
    assert service.geofence_margin_m == pytest.approx(0.8 + service.fence.reach_m)


def test_no_source_can_set_an_accuracy_limit_above_the_cap(monkeypatch, tmp_path):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    assert MAX_ACCURACY_CAP_M == 2.0
    limits = FixLimitsCache().get(0.0, config_accuracy_m=50.0, config_grace_s=2.0)
    assert limits.max_accuracy_m == 2.0 and limits.source == "config"
    (tmp_path / "gps_policy_v2.json").write_text(
        '{"max_accuracy_m": 50.0, "max_fix_age_s": 5, "enabled": true, "updated_at": "x"}'
    )
    limits = FixLimitsCache().get(0.0, config_accuracy_m=1.0, config_grace_s=2.0)
    assert limits.max_accuracy_m == 2.0 and limits.source == "policy"


# ------------------------------------------------------------------ 1d and 3: the heading


async def test_a_heading_more_uncertain_than_the_limit_is_a_missing_heading(nav):
    assert nav.heading_max_uncertainty_deg == 8.0
    await _feed(nav)  # an absolute yaw: 2 degrees of uncertainty
    assert nav.fix_blocker() is None
    nav.heading_max_uncertainty_deg = 1.0
    nav.now[0] += 0.2
    await _feed(nav)
    blocker = nav.fix_blocker()
    assert blocker[0] is MissionReason.HEADING_UNAVAILABLE and "uncertain" in blocker[1]
    assert nav.navigation_state.heading is None
    assert nav.heading_report()["heading_source"] == "none"


async def test_the_heading_ages_from_its_sample_not_from_the_tick_that_read_it(nav):
    await _feed(nav, imu=ImuReading(yaw=90.0, age_s=0.9))  # a sample already 0.9 s old
    assert nav.fix_blocker() is None
    nav.now[0] += 0.3  # 1.2 s after the sample was taken: past heading_max_age_s (1.0)
    assert nav.fix_blocker()[0] is MissionReason.HEADING_UNAVAILABLE


# ------------------------------------------------------------------ 1c: the fence


def _square(half_m: float, east: float = 0.0, north: float = 0.0) -> list[LatLng]:
    lat_m, lon_m = 111_000.0, 111_000.0 * 0.7660444431  # cos(40 deg)
    return [
        LatLng(latitude=40.0 + (north + dn) / lat_m, longitude=-75.0 + (east + de) / lon_m)
        for de, dn in ((-half_m, -half_m), (half_m, -half_m), (half_m, half_m), (-half_m, half_m))
    ]


def _at(east: float, north: float) -> tuple[float, float]:
    return 40.0 + north / 111_000.0, -75.0 + east / (111_000.0 * 0.7660444431)


def test_containment_is_the_boundary_less_the_margin_and_exclusions_plus_it():
    fence = Containment([_square(10.0)], [_square(1.0, east=5.0)], margin_m=0.5)
    assert fence.breach(*_at(0.0, 0.0)) is None
    assert fence.breach(*_at(9.4, 0.0)) is None
    assert "boundary" in fence.breach(*_at(9.6, 0.0))  # inside the yard, inside the margin
    assert "boundary" in fence.breach(*_at(30.0, 0.0))
    assert "exclusion" in fence.breach(*_at(5.0, 0.5))
    assert "exclusion" in fence.breach(*_at(5.0, 1.2))  # the same margin, outwards
    assert fence.breach(*_at(5.0, 1.6)) is None


def test_containment_without_a_boundary_cannot_be_built():
    with pytest.raises(ValueError):
        Containment([], [], margin_m=0.5)


async def test_the_ai_loop_is_refused_without_a_saved_boundary(nav, monkeypatch):
    tractor = alta_heard(TractorControlService(config={"enabled": True}))
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    tractor.authorize()
    monkeypatch.setattr(NavigationService, "_instance", nav)
    await _feed(nav)
    assert nav.fix_blocker() is None
    assert await nav.start_ai_navigation() is False  # no map: nothing to stay inside
    assert not nav.ai_driving()


# ------------------------------------------------------------------ 6: lever events


async def test_the_tractor_records_every_non_straight_lever_command(monkeypatch):
    tractor = alta_heard(TractorControlService(config={"enabled": True}))
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    tractor.authorize()
    tractor.state.engine = tractor_module.EngineState.RUNNING
    assert tractor.last_non_straight_command_at is None and tractor.lever_command_seq == 0

    await tractor.set_levers(0.5, 0.5)  # straight ahead
    await tractor.set_levers(0.5, 0.45)  # a steering correction is still straight
    await tractor.set_levers(0.0, 0.0)
    assert tractor.lever_command_seq == 3 and tractor.last_non_straight_command_at is None

    await tractor.set_levers(1.0, -1.0)  # a pivot
    first = tractor.last_non_straight_command_at
    assert first is not None and tractor.non_straight_seq == 4
    await tractor.set_levers(0.0, 0.0)
    assert tractor.last_non_straight_command_at == first  # neutral is not a turn

    await asyncio.sleep(0.01)
    await tractor.set_levers(0.6, 0.2)  # an arc
    assert tractor.last_non_straight_command_at > first
    await tractor.set_levers(0.5, 0.5)
    seq = tractor.non_straight_seq
    await tractor.set_levers(-0.5, -0.5)  # forward to reverse: the course flips
    assert tractor.non_straight_seq > seq

    before = tractor.lever_command_seq
    result = await tractor.set_levers(float("nan"), 0.0)  # refused: not a command
    assert result["status"] != "ok" and tractor.lever_command_seq == before


async def test_one_lever_to_neutral_and_back_is_a_recorded_turn(monkeypatch):
    """Both levers forward, ONE dropped to neutral (a pivot about that wheel), then back.

    The one-lever neutral does not go through ``set_levers``; it used to be uncounted, so
    a tap between two looks left the held heading valid.
    """
    tractor = alta_heard(TractorControlService(config={"enabled": True}))
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    tractor.authorize()
    tractor.state.engine = tractor_module.EngineState.RUNNING
    await tractor.set_levers(0.5, 0.5)
    assert tractor.last_non_straight_command_at is None
    seq = tractor.lever_command_seq

    await tractor.set_right_lever(0.0)  # left still 0.5: the mower pivots about its right wheel
    assert tractor.lever_command_seq == seq + 1
    assert tractor.non_straight_seq == seq + 1
    assert tractor.last_non_straight_command_at is not None
    await tractor.set_right_lever(0.5)  # straight again: no new turn
    assert tractor.non_straight_seq == seq + 1

    await tractor.set_levers(0.0, 0.0)
    turn = tractor.non_straight_seq
    await tractor.set_left_lever(0.0)  # already stopped: neutral on a stopped mower is no turn
    assert tractor.non_straight_seq == turn
