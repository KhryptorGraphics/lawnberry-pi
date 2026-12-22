"""NavigationService's heading, position gate and sensor feed, fed like the telemetry loop.

A fake clock and a scripted sensor feed; the lever state comes from a stand-in tractor
service. Nothing assigns ``heading`` or ``current_position``. SIM only.
"""

import asyncio
import math
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from backend.src.models import SensorData
from backend.src.models.mission import MissionReason
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.nav.heading_estimator import angle_diff
from backend.src.services.navigation_feed import read_nav_sample
from backend.src.services.navigation_service import NavigationService

LAT0, LON0 = 40.0, -75.0
M_PER_DEG = math.pi / 180.0 * 6_371_000.0
EPOCH = datetime(2026, 11, 22, tzinfo=UTC)


@pytest.fixture
def rig(monkeypatch, tmp_path):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    levers = SimpleNamespace(left_lever=0.0, right_lever=0.0)
    tractor = SimpleNamespace(enabled=True, state=levers)
    monkeypatch.setattr("backend.src.services.tractor_service.get_tractor_service", lambda: tractor)
    nav = NavigationService()
    clock = SimpleNamespace(t=500.0, n=0.0, e=0.0)
    nav._clock = lambda: clock.t

    async def tick(heading=None, speed=0.0, imu=None, accuracy=0.02, quality="RTK_FIXED", dt=0.2):
        clock.t += dt
        if heading is not None:
            clock.n += speed * dt * math.cos(math.radians(heading))
            clock.e += speed * dt * math.sin(math.radians(heading))
        stamp = EPOCH + timedelta(seconds=clock.t)
        gps = GpsReading(
            latitude=LAT0 + clock.n / M_PER_DEG,
            longitude=LON0 + clock.e / (M_PER_DEG * math.cos(math.radians(LAT0))),
            accuracy=accuracy,
            rtk_status=quality,
            # An RTK fix carries the age of its corrections (R12 refuses one without).
            correction_age_s=1.0 if quality in ("RTK_FIXED", "RTK_FLOAT") else None,
            timestamp=stamp,
        )
        imu_reading = None if imu is None else imu.model_copy(update={"timestamp": stamp})
        await nav.update_navigation_state(SensorData(gps=gps, imu=imu_reading))

    async def run(seconds, **kw):
        for _ in range(round(seconds / 0.2)):
            await tick(**kw)

    return SimpleNamespace(nav=nav, clock=clock, levers=levers, tick=tick, run=run)


def forward(rig):
    rig.levers.left_lever = rig.levers.right_lever = 0.5


def stop(rig):
    rig.levers.left_lever = rig.levers.right_lever = 0.0


# ---------------------------------------------------------------- the sources


async def test_a_relative_yaw_is_never_taken_as_a_heading(rig):
    for _ in range(20):
        await rig.tick(imu=ImuReading(yaw_relative=123.0, heading_reference="power_on"))
    assert rig.nav.navigation_state.heading is None
    blocker = rig.nav.fix_blocker()
    assert blocker[0] is MissionReason.HEADING_UNAVAILABLE
    assert "drive the mower forward" in blocker[1].lower() and "straight" in blocker[1]
    report = rig.nav.heading_report()
    assert report["heading"] is None and report["heading_source"] == "none"
    assert "Drive the mower forward" in report["heading_reason"]


async def test_driving_forward_by_hand_establishes_the_heading(rig):
    forward(rig)
    await rig.run(4.0, heading=135.0, speed=0.5)
    assert rig.nav.fix_blocker() is None
    state = rig.nav.navigation_state
    assert angle_diff(state.heading, 135.0) < 2.0 and state.heading_source == "gps_course"
    report = rig.nav.heading_report()
    assert report["heading_source"] == "gps_course" and report["heading_reason"] is None
    assert report["heading_uncertainty_deg"] < 5.0


async def test_the_heading_survives_a_stop_and_a_pivot_ends_it_at_once(rig):
    forward(rig)
    await rig.run(4.0, heading=40.0, speed=0.5)
    stop(rig)
    await rig.run(3.0)
    assert rig.nav.navigation_state.heading is not None  # held, no IMU, no pivot since
    rig.levers.left_lever, rig.levers.right_lever = 0.5, -0.5  # a pivot is commanded
    await rig.tick()
    assert rig.nav.navigation_state.heading is None
    assert "turned" in rig.nav.heading_report()["heading_reason"]
    stop(rig)
    await rig.run(2.0)
    assert rig.nav.fix_blocker()[0] is MissionReason.HEADING_UNAVAILABLE


async def test_an_unreadable_lever_state_gives_no_gps_heading(rig, monkeypatch):
    monkeypatch.setattr(
        "backend.src.services.tractor_service.get_tractor_service",
        lambda: SimpleNamespace(enabled=False, state=rig.levers),
    )
    await rig.run(6.0, heading=0.0, speed=0.5)
    assert rig.nav.navigation_state.heading is None
    assert "lever state is unknown" in rig.nav.heading_report()["heading_reason"]


async def test_a_non_rtk_fix_is_not_a_heading_source(rig):
    forward(rig)
    await rig.run(30.0, heading=90.0, speed=0.5, quality="DGPS", accuracy=1.0)
    assert rig.nav.navigation_state.heading is None
    assert "not RTK" in rig.nav.heading_report()["heading_reason"]


async def test_an_absolute_imu_yaw_is_a_heading_and_goes_stale(rig):
    await rig.run(1.0, imu=ImuReading(yaw=359.0))
    assert rig.nav.navigation_state.heading == pytest.approx(359.0)
    assert rig.nav.navigation_state.heading_source == "imu_absolute"
    assert rig.nav.fix_blocker() is None
    rig.clock.t += 1.2  # the feed dies: nothing calls update_navigation_state
    assert rig.nav.fix_blocker()[0] is MissionReason.HEADING_UNAVAILABLE
    report = rig.nav.heading_report()
    assert report["heading"] is None and "feed stopped" in report["heading_reason"]


async def test_a_replayed_sample_is_not_a_fresh_heading(rig):
    forward(rig)
    await rig.run(4.0, heading=0.0, speed=0.5)
    assert rig.nav.navigation_state.heading is not None
    stop(rig)
    await rig.run(12.0)  # held for 10 s at most
    assert rig.nav.navigation_state.heading is None
    assert rig.nav.heading_report()["heading_reason"].startswith("No heading")


# ------------------------------------------------------------- accuracy limit


async def test_an_accuracy_worse_than_the_limit_is_a_missing_position(rig):
    await rig.run(1.0, imu=ImuReading(yaw=10.0), accuracy=2.0)
    assert rig.nav.fix_blocker() is None
    await rig.run(1.0, imu=ImuReading(yaw=10.0), accuracy=2.5)
    blocker = rig.nav.fix_blocker()
    assert blocker[0] is MissionReason.POSITION_UNAVAILABLE and "2.50 m" in blocker[1]
    assert "2 m limit" in blocker[1]
    await rig.run(1.0, imu=ImuReading(yaw=10.0), accuracy=0.5)  # recovers
    assert rig.nav.fix_blocker() is None


async def test_no_reported_accuracy_is_not_degraded(rig):
    await rig.run(1.0, imu=ImuReading(yaw=10.0), accuracy=None)
    assert rig.nav.fix_blocker() is None


# ------------------------------------------------------------- the sensor feed


async def test_the_navigation_feed_runs_at_its_own_rate_whatever_the_telemetry_cadence(rig):
    from backend.src.services.websocket_hub import websocket_hub

    seen: list[float] = []

    async def read():
        seen.append(asyncio.get_running_loop().time())
        return SensorData(imu=ImuReading(yaw=1.0))

    saved = websocket_hub.telemetry_cadence_hz
    websocket_hub.telemetry_cadence_hz = 5.0  # the slowest telemetry a client can ask for (R1)
    try:
        rig.nav.start_sensor_feed(read, hz=50.0)
        await asyncio.sleep(0.3)
        await rig.nav.stop_sensor_feed()
    finally:
        websocket_hub.telemetry_cadence_hz = saved
    assert len(seen) >= 8  # about 15 at 50 Hz in 0.3 s; the 5 Hz client changed nothing


async def test_the_hub_starts_the_feed_with_its_telemetry_loop_and_stops_it(rig, monkeypatch):
    from backend.src.services.websocket_hub import WebSocketHub

    monkeypatch.setattr(NavigationService, "_instance", rig.nav)
    hub = WebSocketHub()

    async def idle():
        await asyncio.sleep(3600)

    monkeypatch.setattr(hub, "_telemetry_loop", idle)
    await hub.start_telemetry_loop()
    try:
        assert rig.nav._feed_task is not None and not rig.nav._feed_task.done()
        await asyncio.sleep(0.05)  # no sensor manager yet: the feed reads nothing, and lives
        assert not rig.nav._feed_task.done()
    finally:
        await hub.stop_telemetry_loop()
    assert rig.nav._feed_task is None


async def test_a_failing_read_is_a_missing_sample_not_a_dead_feed(rig):
    calls = []

    async def read():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("bus fault")
        return SensorData(imu=ImuReading(yaw=1.0))

    rig.nav.start_sensor_feed(read, hz=100.0)
    await asyncio.sleep(0.2)
    await rig.nav.stop_sensor_feed()
    assert len(calls) > 3 and rig.nav._feed_task is None


async def test_read_nav_sample_takes_only_position_and_heading():
    class _Gps:
        async def read_gps(self):
            return GpsReading(latitude=1.0, longitude=2.0)

    class _Imu:
        async def read_imu(self):
            raise OSError("imu down")

    sample = await read_nav_sample(SimpleNamespace(gps=_Gps(), imu=_Imu()))
    assert sample.gps.latitude == 1.0 and sample.imu is None
