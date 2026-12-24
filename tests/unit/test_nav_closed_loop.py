"""The real mission loop, closed over a kinematic mower: levers in, GPS and IMU out.

Nothing sets ``navigation_state.heading`` or the position. The mower is a few lines of
geometry (a twin-lever machine: a faster LEFT lever turns it RIGHT); every tick it
reads the levers the real ``TractorControlService`` holds, moves, and feeds
``update_navigation_state`` with the GPS fix and the IMU yaw it would produce. Time is
a fake clock that moves only when the navigation loop sleeps: each ``asyncio.sleep(d)`` the
loop makes becomes "``d`` seconds pass under the levers now held, then one sensor tick".
SIM only: no physical mower has ever driven any of this.
"""

import asyncio
import json
import math
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from _tractor_fakes import alta_heard
from ai_frames import model_ready_frame
from yielding_bus import YieldingBus, finish, settled

from backend.src.models import NavigationMode, SensorData
from backend.src.models.mission import MissionWaypoint
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.nav.heading_estimator import angle_diff
from backend.src.services import mission_service as mission_module
from backend.src.services import navigation_ai as nav_ai_module
from backend.src.services import navigation_mission as nav_mission_module
from backend.src.services import navigation_service as nav_module
from backend.src.services import tractor_service as tractor_module
from backend.src.services.mission_service import MissionService
from backend.src.services.navigation_service import NavigationService
from backend.src.services.tractor_service import TractorControlService

LAT0, LON0 = 40.0, -75.0
M_PER_DEG_LAT = math.pi / 180.0 * 6_371_000.0
TRACK_M = 1.0  # distance between the drive wheels
EPOCH = datetime(2026, 11, 22, tzinfo=UTC)
V_MAX = 0.8  # NavigationService.max_speed: a lever value of 1.0 is this many m/s


class Mower:
    """Position, true compass heading, and the sensors that would observe them."""

    def __init__(self, nav, tractor, heading: float, imu: str, rel_sign: int, rel_zero: float):
        self.nav, self.tractor = nav, tractor
        self.t = 1000.0
        self.e = self.n = 0.0
        self.heading = heading
        self.imu, self.rel_sign, self.rel_zero = imu, rel_sign, rel_zero  # off|relative|absolute
        self.gps = True
        self.accuracy = 0.02
        self.target: tuple[float, float] | None = None
        self.errors: list[float] = []  # |true heading - bearing to the target| per tick

    def latlon(self) -> tuple[float, float]:
        return (
            LAT0 + self.n / M_PER_DEG_LAT,
            LON0 + self.e / (M_PER_DEG_LAT * math.cos(math.radians(LAT0))),
        )

    def offset(self, e: float, n: float) -> tuple[float, float]:
        return (
            LAT0 + n / M_PER_DEG_LAT,
            LON0 + e / (M_PER_DEG_LAT * math.cos(math.radians(LAT0))),
        )

    async def advance_by(self, dt: float) -> None:
        """``dt`` seconds under the levers now held, then one sensor tick."""
        st = self.tractor.state
        v_left, v_right = st.left_lever * V_MAX, st.right_lever * V_MAX
        omega = (v_left - v_right) / TRACK_M  # rad/s, clockwise positive
        self.heading = (self.heading + math.degrees(omega * dt)) % 360.0
        speed = (v_left + v_right) / 2.0
        self.e += speed * dt * math.sin(math.radians(self.heading))
        self.n += speed * dt * math.cos(math.radians(self.heading))
        self.t += dt
        stamp = EPOCH + timedelta(seconds=self.t)
        lat, lon = self.latlon()
        imu = None
        if self.imu == "relative":
            yaw = (self.rel_sign * self.heading + self.rel_zero + 180.0) % 360.0 - 180.0
            imu = ImuReading(yaw_relative=yaw, heading_reference="power_on", timestamp=stamp)
        elif self.imu == "absolute":
            imu = ImuReading(yaw=self.heading, timestamp=stamp)
        gps = (
            GpsReading(
                latitude=lat,
                longitude=lon,
                accuracy=self.accuracy,
                rtk_status="RTK_FIXED",
                correction_age_s=1.0,
                timestamp=stamp,
            )
            if self.gps
            else None
        )
        await self.nav.update_navigation_state(SensorData(gps=gps, imu=imu))
        if self.target is not None:
            bearing = math.degrees(math.atan2(self.target[0] - self.e, self.target[1] - self.n))
            self.errors.append(angle_diff(bearing % 360.0, self.heading))

    async def hand_drive(self, seconds: float, left: float, right: float) -> None:
        """What the operator does with the levers, then lets go."""
        await self.tractor.set_levers(left, right)
        for _ in range(round(seconds / 0.2)):
            await self.advance_by(0.2)
        await self.tractor.set_levers(0.0, 0.0)
        await self.advance_by(0.2)


@pytest.fixture
async def world(monkeypatch, tmp_path):
    ring = [[-75.01, 39.99], [-74.99, 39.99], [-74.99, 40.02], [-75.01, 40.02]]
    zone = {"zone_id": "yard", "zone_type": "boundary", "geometry": {"coordinates": [ring]}}
    (tmp_path / "map_configuration_v2.json").write_text(json.dumps({"zones": [zone]}))
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path / "no-config"))  # defaults only

    tractor = alta_heard(TractorControlService(config={"enabled": True}))
    bus = YieldingBus(tractor)
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    tractor.authorize()
    tractor.state.engine = tractor_module.EngineState.RUNNING
    nav = NavigationService()
    sim_t = SimpleNamespace(mower=None)
    nav._clock = lambda: sim_t.mower.t

    class _Shim:
        """The navigation module's ``asyncio``: its sleeps are the passage of time."""

        def __getattr__(self, name):
            return getattr(asyncio, name)

        @staticmethod
        async def sleep(delay, *args):
            if sim_t.mower is not None:
                await sim_t.mower.advance_by(delay)
            await asyncio.sleep(0)

    # The loops live in the modules NavigationService is assembled from.
    for module in (nav_module, nav_mission_module, nav_ai_module):
        monkeypatch.setattr(module, "asyncio", _Shim())
    monkeypatch.setattr(NavigationService, "_instance", nav)
    missions = MissionService(nav)
    monkeypatch.setattr(mission_module, "_mission_service_instance", missions)
    monkeypatch.setattr(mission_module, "get_mission_service", lambda *a, **k: missions)

    def build(heading=300.0, imu="relative", rel_sign=-1, rel_zero=37.0, yaw_sign=0):
        mower = Mower(nav, tractor, heading, imu, rel_sign, rel_zero)
        sim_t.mower = mower
        if yaw_sign:
            from backend.src.nav.heading_estimator import HeadingConfig, HeadingEstimator

            nav._heading = HeadingEstimator(HeadingConfig(yaw_sign=yaw_sign))
        return mower

    yield SimpleNamespace(nav=nav, tractor=tractor, bus=bus, missions=missions, build=build)
    await finish(*missions.mission_tasks.values(), nav._ai_task)


async def _run_to_end(world, mission_id: str, limit_s: float = 8.0) -> str:
    status = world.missions.mission_statuses[mission_id]
    for _ in range(int(limit_s / 0.01)):
        if status.status != "running":
            break
        await asyncio.sleep(0.01)
    if status.status != "running":  # paused or ended: wait for the loop's own safe stop
        await settled(world.missions.mission_tasks.get(mission_id))
    return status.status


async def _mission_to(world, mower, east: float, north: float):
    lat, lon = mower.offset(east, north)
    mission = await world.missions.create_mission(
        "m", [MissionWaypoint(lat=lat, lon=lon, blade_on=False, speed=60)]
    )
    await world.missions.start_mission(mission.id)
    return mission


def _bearing_error(mower, east: float, north: float) -> float:
    bearing = math.degrees(math.atan2(east - mower.e, north - mower.n)) % 360.0
    return angle_diff(bearing, mower.heading)


# ------------------------------------------------------------------ the loop


async def test_a_mower_that_must_turn_right_turns_right_and_arrives(world):
    """Compass heading, target clockwise of it: the controller must turn clockwise."""
    mower = world.build(imu="absolute", heading=300.0)
    await mower.advance_by(0.2)
    start_error = _bearing_error(mower, 5.0, 8.0)
    assert start_error > 60.0  # the target is 120 degrees clockwise of where it faces
    mower.target = (5.0, 8.0)
    mission = await _mission_to(world, mower, 5.0, 8.0)
    status = await _run_to_end(world, mission.id)
    assert mower.errors[10] < start_error - 20.0  # a few ticks in, it is turning the right way
    assert max(mower.errors[20:]) < 25.0  # and never swings back out
    assert status == "completed"
    assert math.hypot(mower.e - 5.0, mower.n - 8.0) <= world.nav.waypoint_tolerance + 0.1


async def test_a_mower_that_must_turn_left_turns_left_and_arrives(world):
    mower = world.build(imu="absolute", heading=60.0)
    await mower.advance_by(0.2)
    mower.target = (-6.0, 5.0)
    mission = await _mission_to(world, mower, -6.0, 5.0)  # counter-clockwise of 60 degrees
    assert await _run_to_end(world, mission.id) == "completed"
    assert math.hypot(mower.e + 6.0, mower.n - 5.0) <= world.nav.waypoint_tolerance + 0.1


@pytest.mark.parametrize("rel_sign", [1, -1])
async def test_with_only_a_relative_imu_the_operator_drives_forward_then_the_mission_runs(
    world, rel_sign
):
    """The real mower's case: no compass. One straight drive, a learned sign, then pivots."""
    mower = world.build(imu="relative", rel_sign=rel_sign, rel_zero=37.0, heading=300.0)
    for _ in range(5):
        await mower.advance_by(0.2)
    # the refusal says what to do
    assert world.nav.fix_blocker()[0] == "heading_unavailable"
    assert "Drive the mower forward" in world.nav.fix_blocker()[1]

    await mower.hand_drive(8.0, 0.5, 0.5)  # a straight run: GPS course
    assert world.nav.navigation_state.heading_source == "gps_course"
    assert angle_diff(world.nav.navigation_state.heading, 300.0) < 3.0
    # one straight run teaches the offset but not the turn direction: the IMU is not
    # yet trusted to steer a pivot.
    assert world.nav._heading.snapshot()["yaw_sign"] is None
    await mower.hand_drive(2.0, 0.6, -0.6)  # the operator turns it (about 10 s of pivot is a lot)
    await mower.hand_drive(8.0, 0.5, 0.5)  # and drives straight again
    state = world.nav.navigation_state
    assert world.nav._heading.snapshot()["yaw_sign"] == rel_sign
    assert angle_diff(state.heading, mower.heading) < 4.0

    tracked: list[float] = []
    real = mower.advance_by

    async def advance_and_compare(dt):
        await real(dt)
        if world.nav.navigation_state.heading is not None:
            tracked.append(angle_diff(world.nav.navigation_state.heading, mower.heading))

    mower.advance_by = advance_and_compare
    mower.target = (mower.e + 8.0, mower.n - 6.0)
    mission = await _mission_to(world, mower, *mower.target)
    status = world.missions.mission_statuses[mission.id]
    assert await _run_to_end(world, mission.id) == "completed", (
        status.pause_reason,
        status.reason_detail,
    )
    assert tracked and max(tracked) < 6.0  # the fused heading tracked the pivots, seam included
    assert mower.errors[-1] < 90.0


async def test_without_an_imu_a_mission_that_has_to_turn_pauses_and_does_not_guess(world):
    """A GPS course ends with a turn on the spot, so the mission pauses BEFORE the pivot
    (review 5: pivot turns) and says an IMU heading is needed; it never turns blind."""
    mower = world.build(imu="off", heading=300.0)
    await mower.hand_drive(8.0, 0.5, 0.5)
    assert world.nav.fix_blocker() is None  # a course is enough to START
    mission = await _mission_to(world, mower, 8.0, -4.0)  # but the target is behind it
    status = world.missions.mission_statuses[mission.id]
    assert await _run_to_end(world, mission.id) == "paused"
    assert status.status == "paused" and status.pause_reason == "heading_unavailable"
    await world.bus.assert_safe()  # levers neutral, blade off
    assert "turn on the spot" in status.reason_detail
    assert "so an IMU heading is learned" in status.reason_detail


async def test_no_heading_at_all_means_the_mission_is_refused_with_what_to_do(world):
    mower = world.build(imu="relative", heading=10.0)
    for _ in range(5):
        await mower.advance_by(0.2)
    lat, lon = mower.offset(3.0, 3.0)
    mission = await world.missions.create_mission(
        "m", [MissionWaypoint(lat=lat, lon=lon, blade_on=False)]
    )
    with pytest.raises(ValueError) as refused:
        await world.missions.start_mission(mission.id)
    assert refused.value.reason == "heading_unavailable"
    assert "forward a few metres" in str(refused.value)
    assert world.nav.navigation_state.navigation_mode != NavigationMode.AUTO


# ------------------------------------------------------- the saved GPS policy


async def _far_mission(world, mower, east=40.0, north=0.0):
    mower.target = (east, north)
    return await _mission_to(world, mower, east, north)


async def _until(predicate, limit_s: float = 5.0) -> bool:
    for _ in range(int(limit_s / 0.01)):
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


async def test_the_saved_policy_pauses_a_degraded_fix_and_resume_is_explicit(world):
    from backend.src.nav.gps_degradation import save_gps_policy

    save_gps_policy({"max_accuracy_m": 1.0, "max_fix_age_s": 3.0})
    mower = world.build(imu="absolute", heading=90.0)
    await mower.advance_by(0.2)
    mission = await _far_mission(world, mower)
    status = world.missions.mission_statuses[mission.id]
    assert await _until(lambda: world.tractor.state.moving)

    mower.accuracy = 1.5  # inside the 2 m config default, outside the saved 1 m
    assert await _until(lambda: status.status == "paused")
    assert status.pause_reason == "position_unavailable"
    assert "1.50 m" in status.reason_detail and "1 m limit" in status.reason_detail
    await world.bus.assert_safe()

    mower.accuracy = 0.02  # the fix is good again: nothing moves by itself
    await mower.advance_by(0.2)
    await asyncio.sleep(0.1)
    assert status.status == "paused"
    await world.missions.resume_mission(mission.id)  # the operator resumes
    assert status.status == "running"


async def test_without_a_saved_policy_the_config_limit_applies(world):
    mower = world.build(imu="absolute", heading=90.0)
    mower.accuracy = 1.5
    await mower.advance_by(0.2)
    assert world.nav.fix_limits().source == "config"
    assert world.nav.fix_blocker() is None  # 1.5 m is inside the config's 2 m
    mower.accuracy = 2.5
    await mower.advance_by(0.2)
    assert world.nav.fix_blocker()[0] == "position_unavailable"


async def test_the_policy_time_limit_is_how_long_neutral_is_held_before_the_pause(world):
    from backend.src.nav.gps_degradation import save_gps_policy

    save_gps_policy({"max_fix_age_s": 8.0})  # longer than the config's 2 s grace
    mower = world.build(imu="absolute", heading=90.0)
    await mower.advance_by(0.2)
    mission = await _far_mission(world, mower)
    status = world.missions.mission_statuses[mission.id]
    assert await _until(lambda: world.tractor.state.moving)
    mower.gps = False  # the position stops arriving
    lost_from = mower.t
    assert await _until(lambda: status.status == "paused")
    held = mower.t - lost_from  # the sim clock stops when the loop does
    assert 6.0 < held < 12.0, held  # about the policy's 8 s, not the config's 2 s
    assert status.pause_reason == "position_unavailable"


# ------------------------------------------------------------------ AI mode


class _FakeRecorder:
    async def capture_frame(self):

        return model_ready_frame()


class _FakeAI:
    initialized = True
    _model_loaded = True

    async def infer(self, frame, coverage_grid=None, datum=None):
        from backend.src.models.action_prediction import ActionPrediction

        return ActionPrediction(steering=0.0, throttle=0.5, blade=False, confidence=0.9)

    async def enable(self):
        return True

    async def disable(self):
        return True


@pytest.fixture
def ai_fakes(monkeypatch):
    from backend.src.services import ai_inference_service, perimeter_recorder

    monkeypatch.setattr(perimeter_recorder, "get_perimeter_recorder", lambda: _FakeRecorder())
    monkeypatch.setattr(ai_inference_service, "get_ai_inference_service", lambda: _FakeAI())


async def test_ai_mode_is_refused_without_a_heading_and_never_moves(world, ai_fakes):
    mower = world.build(imu="off", heading=90.0)
    await mower.advance_by(0.2)  # a position, no heading
    assert await world.nav.start_ai_navigation() is False
    assert world.nav._ai_task is None and not world.tractor.state.moving


async def test_ai_motion_needs_the_fix_and_a_lost_one_ends_ai_mode(world, ai_fakes):
    mower = world.build(imu="absolute", heading=90.0)
    await mower.advance_by(0.2)
    assert await world.nav.start_ai_navigation() is True
    assert await _until(lambda: world.tractor.state.moving)

    mower.gps = False  # the position stops arriving
    assert await _until(lambda: not world.tractor.state.moving)  # neutral at the first stale tick
    assert await _until(lambda: world.nav.navigation_state.navigation_mode != NavigationMode.AI)
    await settled(world.nav._ai_task)  # the mode flips before the loop's own safe stop lands
    await world.bus.assert_safe()  # AI mode left, outputs safe

    mower.gps = True  # it comes back: AI mode does not restart itself
    for _ in range(30):
        await mower.advance_by(0.2)
    assert not world.tractor.state.moving and world.nav._ai_task.done()


async def test_a_direct_prediction_without_a_fix_is_not_applied(world, ai_fakes):
    from backend.src.models.action_prediction import ActionPrediction

    mower = world.build(imu="off", heading=90.0)
    await mower.advance_by(0.2)
    world.nav.navigation_state.navigation_mode = NavigationMode.AI
    world.nav.navigation_state.target_velocity = 0.6
    prediction = ActionPrediction(steering=0.0, throttle=0.5, blade=False, confidence=0.9)
    assert await world.nav.apply_ai_prediction(prediction) is False
    assert not world.tractor.state.moving
