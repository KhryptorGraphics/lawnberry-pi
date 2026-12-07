"""Losing the heading or the position must be noticed (review 3, item 2). SIM only.

Nothing here sets ``navigation_state`` to None by hand: the samples stop
arriving (or stop being fresh) and the service has to notice by itself.
"""

import asyncio

import pytest
from yielding_bus import SAFE_US, SensorFeed, settled

from backend.src.models import Position, SensorData
from backend.src.models.mission import MissionReason, MissionWaypoint
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.services.navigation_service import NavigationService

FAR = MissionWaypoint(lat=40.01, lon=-75.0, blade_on=True)


def _fix(yaw: float = 90.0) -> SensorData:
    return SensorData(
        gps=GpsReading(
            latitude=40.0,
            longitude=-75.0,
            accuracy=0.02,
            rtk_status="RTK_FIXED",
            correction_age_s=1.0,
        ),
        imu=ImuReading(yaw=yaw),
    )


@pytest.fixture
def clocked():
    nav, now = NavigationService(), [100.0]
    nav._clock = lambda: now[0]
    return nav, now


# ------------------------------ ageing (fake clock) ------------------------------


async def test_a_heading_and_a_position_age_out(clocked):
    nav, now = clocked
    assert (nav.heading_max_age_s, nav.position_max_age_s) == (1.0, 2.0)
    await nav.update_navigation_state(_fix())
    assert nav.fix_blocker() is None

    now[0] += 0.9
    assert nav.fix_blocker() is None
    now[0] += 0.2  # heading 1.1 s old
    assert nav.fix_blocker()[0] is MissionReason.HEADING_UNAVAILABLE
    assert nav.navigation_state.heading is None  # what the API reports
    assert (await nav.get_navigation_status())["heading"] is None

    now[0] += 1.0  # position 2.1 s old; the heading is fresh again
    await nav.update_navigation_state(SensorData(imu=ImuReading(yaw=91.0)))
    assert nav.fix_blocker()[0] is MissionReason.POSITION_UNAVAILABLE
    assert nav.navigation_state.current_position is None


async def test_empty_ticks_neither_keep_the_fix_alive_nor_invent_a_position(clocked):
    """r15: GPS and IMU both gone for 50 ticks."""
    nav, now = clocked
    await nav.update_navigation_state(_fix())
    fixed = nav.navigation_state.current_position
    for _ in range(50):
        now[0] += 0.1
        await nav.update_navigation_state(SensorData(gps=None, imu=None))
        position = nav.navigation_state.current_position
        assert position is None or position == fixed  # never a dead-reckoned step
    assert nav.navigation_state.current_position is None
    assert nav.navigation_state.heading is None
    assert nav.fix_blocker() is not None
    assert nav.navigation_state.dead_reckoning_active is False


async def test_a_heading_alone_never_makes_a_position(clocked):
    nav, now = clocked
    for _ in range(5):
        now[0] += 0.1
        await nav.update_navigation_state(SensorData(imu=ImuReading(yaw=10.0)))
    assert nav.navigation_state.current_position is None
    assert nav.fix_blocker()[0] is MissionReason.POSITION_UNAVAILABLE


async def test_a_replayed_imu_sample_is_not_a_fresh_heading(clocked):
    """Item 2c: the same reading handed out again must not look fresh."""
    nav, now = clocked
    cached = ImuReading(yaw=90.0)
    for _ in range(15):
        await nav.update_navigation_state(SensorData(gps=_fix().gps, imu=cached))
        now[0] += 0.1
    assert nav.fix_blocker()[0] is MissionReason.HEADING_UNAVAILABLE


async def test_an_old_sample_in_a_new_wrapper_is_aged_by_its_own_age(clocked):
    nav, now = clocked
    await nav.update_navigation_state(
        SensorData(
            gps=GpsReading(
                latitude=40.0, longitude=-75.0, rtk_status="RTK_FIXED", correction_age_s=1.0
            ),
            imu=ImuReading(yaw=1.0, age_s=5),
        )
    )
    assert nav.fix_blocker()[0] is MissionReason.HEADING_UNAVAILABLE


async def test_once_fed_a_value_set_by_hand_is_not_a_fix(clocked):
    nav, _ = clocked
    await nav.update_navigation_state(SensorData())  # the feed is live, with nothing in it
    nav.navigation_state.heading = 0.0
    nav.navigation_state.current_position = Position(latitude=40.0, longitude=-75.0)
    assert nav.fix_blocker() is not None


def test_the_limits_come_from_limits_yaml(monkeypatch, tmp_path):
    (tmp_path / "limits.yaml").write_text(
        "heading_max_age_s: 0.7\nposition_max_age_s: 1.5\nfix_holdoff_s: 4.0\n"
        "fix_loss_window_s: 20\nsensor_loss_grace_s: 1.0\n"
    )
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    nav = NavigationService()
    assert (nav.heading_max_age_s, nav.position_max_age_s) == (0.7, 1.5)
    assert (nav.fix_holdoff_s, nav.fix_loss_window_s, nav.sensor_loss_grace_s) == (4.0, 20.0, 1.0)


def test_the_shipped_limits_file_still_loads():
    from backend.src.core.config_loader import ConfigLoader

    _, limits = ConfigLoader().load()
    assert limits.sensor_loss_grace_s == 2.0
    nav = NavigationService()
    assert (nav.heading_max_age_s, nav.position_max_age_s, nav.fix_holdoff_s) == (1.0, 2.0, 3.0)


# --------------------------- the real drive loop, fed ---------------------------


@pytest.fixture
async def fed(drive_rig):
    nav = drive_rig.nav
    nav.heading_max_age_s = nav.position_max_age_s = 0.15
    nav.sensor_loss_grace_s = 0.5
    nav.fix_holdoff_s = 0.6
    drive_rig.feed = await SensorFeed(nav).start()
    mission = await drive_rig.missions.create_mission("m", [FAR])
    await drive_rig.missions.start_mission(mission.id)
    await drive_rig.driving()
    drive_rig.status = drive_rig.missions.mission_statuses[mission.id]
    yield drive_rig
    drive_rig.feed.stop()


def _levers_neutral(rig) -> bool:
    last = rig.bus.last()
    return last[0] == SAFE_US[0] and last[2] == SAFE_US[2]


async def _paused(rig, limit_s: float = 3.0) -> None:
    for _ in range(int(limit_s / 0.05)):
        if rig.status.status == "paused":
            # Paused is set before the loop's safe stop lands: wait for the loop to end.
            await settled(rig.missions.mission_tasks.get(rig.status.mission_id))
            return
        await asyncio.sleep(0.05)


@pytest.mark.parametrize(
    ("sensor", "reason"), [("imu", "heading_unavailable"), ("gps", "position_unavailable")]
)
async def test_a_feed_that_stops_holds_neutral_then_pauses(fed, sensor, reason):
    setattr(fed.feed, sensor, False)
    await asyncio.sleep(0.45)  # stale, inside the grace: not driving on the old value
    assert _levers_neutral(fed) and fed.status.status == "running"
    await _paused(fed)
    assert fed.status.status == "paused" and fed.status.pause_reason == reason

    setattr(fed.feed, sensor, True)  # it comes back: nothing may move by itself
    await fed.bus.assert_safe()
    assert fed.status.status == "paused"


async def test_the_whole_feed_dying_pauses_the_mission(fed):
    fed.feed.stop()  # the telemetry loop itself is gone
    await _paused(fed)
    assert fed.status.status == "paused"
    await fed.bus.assert_safe()


async def test_a_short_dropout_holds_off_before_driving_again(fed):
    fed.feed.imu = False
    await asyncio.sleep(0.35)
    fed.feed.imu = True
    mark = len(fed.bus.writes)
    await asyncio.sleep(0.35)  # good again, but inside the hold-off
    moved = [w for w in fed.bus.writes[mark:] if w[0] in (0, 2) and w[1] != SAFE_US[w[0]]]
    assert moved == [] and fed.status.status == "running"
    await fed.driving()  # after the hold-off it drives again by itself
    assert fed.status.status == "running"


async def test_a_heading_that_flaps_faster_than_the_grace_pauses(fed):
    async def flap():
        while True:
            fed.feed.imu = False
            await asyncio.sleep(0.4)
            fed.feed.imu = True
            await asyncio.sleep(0.2)

    flapping = asyncio.create_task(flap())
    await asyncio.sleep(0.45)
    mark = len(fed.bus.writes)
    await _paused(fed, 6.0)
    flapping.cancel()
    assert fed.status.status == "paused" and fed.status.pause_reason == "heading_unavailable"
    moved = [w for w in fed.bus.writes[mark:] if w[0] in (0, 2) and w[1] != SAFE_US[w[0]]]
    assert moved == [], "the mower drove between two losses"
    await fed.bus.assert_safe()


async def test_a_resume_is_refused_while_the_fix_is_stale(fed):
    await fed.missions.pause_mission(fed.status.mission_id)
    fed.feed.gps = False
    await asyncio.sleep(0.3)
    with pytest.raises(ValueError, match="position"):
        await fed.missions.resume_mission(fed.status.mission_id)
