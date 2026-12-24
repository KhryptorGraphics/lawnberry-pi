"""Review 4's closed-loop scenarios against the real mission loop.

The plant is written in the MATH convention (x east, y north, theta counter-clockwise
from +x), so its sign shares nothing with the controller's compass convention: a faster
RIGHT wheel turns the machine LEFT because of the geometry, not because a test says so.
It adds GPS noise, first-order lever lag, IMU latency, gyro drift, a biased position and
non-RTK fixes. Time moves only when the navigation loop sleeps. SIM only: never driven.
"""

import asyncio
import json
import math
import random
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from _tractor_fakes import alta_heard
from ai_frames import model_ready_frame
from yielding_bus import YieldingBus, finish, settled

from backend.src.api.routers import maps, planning
from backend.src.models import SensorData
from backend.src.models.action_prediction import ActionPrediction
from backend.src.models.mission import MissionWaypoint
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.nav.heading_estimator import angle_diff
from backend.src.nav.mower_outline import MowerOutline
from backend.src.safety.estop_handler import estop_active, latch_reason, trigger_emergency_stop
from backend.src.services import autonomy_service as autonomy_module
from backend.src.services import mission_service as mission_module
from backend.src.services import navigation_ai as nav_ai_module
from backend.src.services import navigation_mission as nav_mission_module
from backend.src.services import navigation_service as nav_module
from backend.src.services import teach_store
from backend.src.services import tractor_service as tractor_module
from backend.src.services.mission_service import MissionRefused, MissionService
from backend.src.services.navigation_service import NavigationService
from backend.src.services.tractor_service import TractorControlService

LAT0, LON0 = 40.0, -75.0
M_LAT = math.pi / 180.0 * 6_371_000.0
M_LON = M_LAT * math.cos(math.radians(LAT0))
EPOCH = datetime(2026, 11, 22, tzinfo=UTC)
V_MAX = 0.8  # NavigationService.max_speed: a lever value of 1.0 is this many m/s
TRACK = 1.0  # metres between the drive wheels


class Plant:
    """A twin-lever mower and the sensors that would observe it."""

    def __init__(self, nav, tractor, compass: float, imu: str, rel_sign: int, seed: int):
        self.nav, self.tractor = nav, tractor
        self.t = 1000.0
        self.x = self.y = 0.0  # east, north
        self.th = math.radians(90.0 - compass)  # math angle
        self.imu, self.rel_sign, self.rel_zero = imu, rel_sign, 37.0  # off|relative|absolute
        self.gps_on, self.acc, self.rtk = True, 0.02, "RTK_FIXED"
        self.noise = 0.0  # 1-sigma metres of white GPS noise
        self.rng = random.Random(seed)
        self.bias = (0.0, 0.0)  # added to the REPORTED position only
        self.imu_error = 0.0  # degrees the IMU's yaw is off by (drifts at imu_drift_dps)
        self.imu_drift_dps = 0.0
        self.imu_delay = 0.0  # seconds the absolute yaw lags the truth
        self.tau = 0.0  # first-order lag of the wheels behind the levers
        self.v_left = self.v_right = 0.0
        self.stuck = False  # wheels spinning: the levers move nothing
        self.on_tick = None
        self._yaws: list[tuple[float, float]] = []

    @property
    def compass(self) -> float:
        return (90.0 - math.degrees(self.th)) % 360.0

    @staticmethod
    def latlon(e: float, n: float) -> tuple[float, float]:
        return LAT0 + n / M_LAT, LON0 + e / M_LON

    def physics(self, dt: float) -> None:
        st = self.tractor.state
        cmd_l, cmd_r = st.left_lever * V_MAX, st.right_lever * V_MAX
        steps = 0 if self.stuck else max(1, int(dt / 0.02))
        h = dt / max(1, steps)
        for _ in range(steps):
            if self.tau > 0:
                a = h / (self.tau + h)
                self.v_left += a * (cmd_l - self.v_left)
                self.v_right += a * (cmd_r - self.v_right)
            else:
                self.v_left, self.v_right = cmd_l, cmd_r
            v = (self.v_left + self.v_right) / 2.0
            w = (self.v_right - self.v_left) / TRACK  # CCW positive
            self.x += v * math.cos(self.th) * h
            self.y += v * math.sin(self.th) * h
            self.th += w * h
        self.imu_error += self.imu_drift_dps * dt

    async def advance_by(self, dt: float) -> None:
        self.physics(dt)
        self.t += dt
        if self.on_tick:
            self.on_tick(self)
        stamp = EPOCH + timedelta(seconds=self.t)
        gx, gy = self.x + self.bias[0], self.y + self.bias[1]
        if self.noise:
            gx += self.rng.gauss(0, self.noise)
            gy += self.rng.gauss(0, self.noise)
        lat, lon = self.latlon(gx, gy)
        imu = None
        seen = self.compass + self.imu_error
        if self.imu == "relative":
            yaw = (self.rel_sign * seen + self.rel_zero + 180.0) % 360.0 - 180.0
            imu = ImuReading(yaw_relative=yaw, heading_reference="power_on", timestamp=stamp)
        elif self.imu == "absolute":
            self._yaws.append((self.t, seen % 360.0))
            old = [c for (tt, c) in self._yaws if tt <= self.t - self.imu_delay]
            imu = ImuReading(yaw=old[-1] if old else self._yaws[0][1], timestamp=stamp)
        gps = None
        if self.gps_on:
            gps = GpsReading(
                latitude=lat,
                longitude=lon,
                accuracy=self.acc,
                rtk_status=self.rtk,
                # An RTK fix carries the age of its corrections (R12 refuses one without).
                correction_age_s=1.0 if self.rtk in ("RTK_FIXED", "RTK_FLOAT") else None,
                timestamp=stamp,
            )
        await self.nav.update_navigation_state(SensorData(gps=gps, imu=imu))

    async def hand_drive(self, seconds: float, left: float, right: float) -> None:
        await self.tractor.set_levers(left, right)
        await self.idle(seconds)
        await self.tractor.set_levers(0.0, 0.0)
        await self.advance_by(0.2)

    async def idle(self, seconds: float) -> None:
        for _ in range(round(seconds / 0.2)):
            await self.advance_by(0.2)

    async def learn_heading(self) -> None:
        """What the operator does first on a relative IMU: straight, a pivot, straight."""
        await self.idle(1.0)
        await self.hand_drive(6.0, 0.5, 0.5)
        await self.hand_drive(1.1, 0.6, -0.6)
        await self.hand_drive(8.0, 0.5, 0.5)
        await self.idle(1.0)


@pytest.fixture
async def sim(monkeypatch, tmp_path):
    def fence(half_m: float = 1000.0, exclusion: tuple[float, float, float] | None = None):
        """A square yard of +-half_m around the origin; exclusion = (east, north, half_m)."""

        def square(e, n, h):
            pts = [(e - h, n - h), (e + h, n - h), (e + h, n + h), (e - h, n + h)]
            return [[LON0 + x / M_LON, LAT0 + y / M_LAT] for x, y in pts]

        zones = [
            {
                "zone_id": "yard",
                "zone_type": "boundary",
                "geometry": {"coordinates": [square(0.0, 0.0, half_m)]},
            }
        ]
        if exclusion:
            zones.append(
                {
                    "zone_id": "bed",
                    "zone_type": "exclusion",
                    "geometry": {"coordinates": [square(*exclusion)]},
                }
            )
        (tmp_path / "map_configuration_v2.json").write_text(json.dumps({"zones": zones}))

    fence()
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path / "no-config"))  # defaults only
    # A mower that is a point: the machine's size has its own test, test_mower_outline_fence.py.
    monkeypatch.setattr(MowerOutline, "reach_m", 0.0)

    tractor = alta_heard(TractorControlService(config={"enabled": True}))
    bus = YieldingBus(tractor)
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    tractor.authorize()
    tractor.state.engine = tractor_module.EngineState.RUNNING
    nav = NavigationService()
    holder = SimpleNamespace(plant=None)
    nav._clock = lambda: holder.plant.t

    class _Shim:
        def __getattr__(self, name):
            return getattr(asyncio, name)

        @staticmethod
        async def sleep(delay, *args):
            if holder.plant is not None:
                await holder.plant.advance_by(delay)
            await asyncio.sleep(0)

    for module in (nav_module, nav_mission_module, nav_ai_module):
        monkeypatch.setattr(module, "asyncio", _Shim())
    monkeypatch.setattr(NavigationService, "_instance", nav)
    missions = MissionService(nav)
    monkeypatch.setattr(mission_module, "_mission_service_instance", missions)
    monkeypatch.setattr(mission_module, "get_mission_service", lambda *a, **k: missions)

    def build(compass=0.0, imu="absolute", rel_sign=-1, seed=1) -> Plant:
        holder.plant = Plant(nav, tractor, compass, imu, rel_sign, seed)
        return holder.plant

    yield SimpleNamespace(
        nav=nav, tractor=tractor, bus=bus, missions=missions, build=build, fence=fence
    )
    await finish(*missions.mission_tasks.values(), nav._ai_task)


async def _mission(sim, plant, east: float, north: float, blade: bool = False):
    lat, lon = plant.latlon(east, north)
    mission = await sim.missions.create_mission(
        "m", [MissionWaypoint(lat=lat, lon=lon, blade_on=blade, speed=60)]
    )
    await sim.missions.start_mission(mission.id)
    return mission, sim.missions.mission_statuses[mission.id]


async def _until(predicate, plant, sim_seconds: float) -> bool:
    """Let the loop run until ``predicate()`` or ``sim_seconds`` of simulated time."""
    end = plant.t + sim_seconds
    for _ in range(200_000):
        if predicate():
            return True
        if plant.t >= end:
            return False
        await asyncio.sleep(0)
    return False


# ------------------------------------------------------------ steering still arrives

TARGETS = {
    "NE": (7.07, 7.07),
    "NW": (-7.07, 7.07),
    "E": (10.0, 0.0),
    "W": (-10.0, 0.0),
    "S": (0.0, -10.0),
    "N": (0.0, 10.0),
}


@pytest.mark.parametrize("name", TARGETS)
async def test_six_targets_arrive_with_the_physics_plant(sim, name):
    east, north = TARGETS[name]
    plant = sim.build(0.0)
    await plant.advance_by(0.2)
    _, status = await _mission(sim, plant, east, north)
    assert await _until(lambda: status.status != "running", plant, 60.0)
    assert status.status == "completed"
    assert math.hypot(east - plant.x, north - plant.y) <= 0.55


@pytest.mark.parametrize(("tau", "delay"), [(0.5, 0.4), (1.0, 0.8), (1.5, 0.8)])
async def test_it_arrives_with_gps_noise_lever_lag_and_imu_latency(sim, tau, delay):
    plant = sim.build(0.0)
    plant.noise, plant.tau, plant.imu_delay = 0.02, tau, delay
    await plant.advance_by(0.2)
    _, status = await _mission(sim, plant, 7.07, 7.07)
    assert await _until(lambda: status.status != "running", plant, 60.0)
    assert status.status == "completed"
    assert math.hypot(7.07 - plant.x, 7.07 - plant.y) <= 0.7


async def test_a_relative_imu_drives_150_s_straight_with_noise_and_lag(sim):
    """Positive control for the short moving-offset expiry: courses keep refreshing it."""
    plant = sim.build(300.0, imu="relative")
    plant.noise, plant.tau = 0.02, 0.5
    await plant.learn_heading()
    x0, y0 = plant.x, plant.y
    t0 = plant.t
    _, status = await _mission(sim, plant, x0, y0 + 75.0)
    assert await _until(lambda: status.status != "running", plant, 400.0)
    assert status.status == "completed", status.reason_detail
    assert plant.t - t0 >= 150.0
    assert math.hypot(x0 - plant.x, y0 + 75.0 - plant.y) <= 0.7


async def test_parked_for_two_minutes_it_needs_a_straight_run_before_it_starts(sim):
    """Review 5: standing time counts against the offset's 60 s expiry (the gyro drifts
    while parked too); a straight run by hand refreshes it and the mission then drives."""
    plant = sim.build(300.0, imu="relative")
    await plant.learn_heading()
    await plant.idle(120.0)
    with pytest.raises(MissionRefused) as refused:
        await _mission(sim, plant, plant.x + 6.0, plant.y + 12.0)
    assert refused.value.reason == "heading_unavailable"
    await plant.hand_drive(6.0, 0.5, 0.5)
    x0, y0 = plant.x, plant.y
    _, status = await _mission(sim, plant, x0 + 6.0, y0 + 12.0)
    assert await _until(lambda: status.status != "running", plant, 120.0)
    assert status.status == "completed", status.reason_detail


# ------------------------------------------------------------ 1a: RTK or no motion


@pytest.mark.parametrize("rtk", ["GPS_FIX", "DGPS", None, "RTK_FLOAT"])
async def test_a_non_rtk_fix_under_the_accuracy_limit_does_not_start(sim, rtk):
    plant = sim.build(90.0)
    plant.rtk, plant.acc = rtk, 0.3  # well inside any accuracy limit
    await plant.idle(1.0)
    with pytest.raises(MissionRefused) as refused:
        await _mission(sim, plant, 20.0, 0.0)
    assert refused.value.reason == "position_unavailable"
    assert "RTK" in str(refused.value)
    assert not sim.tractor.state.moving


async def test_rtk_float_drives_only_when_the_config_allows_it(sim):
    sim.nav.autonomy_min_fix = "rtk_float"
    plant = sim.build(90.0)
    plant.rtk, plant.acc = "RTK_FLOAT", 0.3
    await plant.idle(1.0)
    _, status = await _mission(sim, plant, 5.0, 0.0)
    assert await _until(lambda: status.status != "running", plant, 60.0)
    assert status.status == "completed"
    plant.rtk = "DGPS"  # float allowed never admits anything worse
    await plant.idle(1.0)
    assert sim.nav.fix_blocker()[0] == "position_unavailable"


async def test_a_fix_that_drops_to_single_point_pauses_instead_of_finishing_off_target(sim):
    """sim3 'gps': 15 s in, the receiver falls to single-point, 3.6 m off, reporting 0.9 m."""
    plant = sim.build(90.0)
    await plant.advance_by(0.2)
    _, status = await _mission(sim, plant, 30.0, 0.0)
    t0 = plant.t

    def degrade(p):
        if p.t - t0 > 15.0:
            p.rtk, p.acc, p.bias = "GPS_FIX", 0.9, (3.0, -2.0)

    plant.on_tick = degrade
    assert await _until(lambda: status.status != "running", plant, 90.0)
    assert status.status == "paused" and status.pause_reason == "position_unavailable"
    assert plant.t - t0 < 15.0 + 5.0  # neutral at once, paused after the 2 s grace
    assert plant.x < 12.0  # it stopped where the fix went bad, not 3.9 m off the target
    await settled(*sim.missions.mission_tasks.values(), sim.nav._ai_task)
    await sim.bus.assert_safe()


# ------------------------------------------------------------ 1c: the fence, every tick


async def test_a_wrong_heading_ends_in_a_latched_stop_inside_the_boundary(sim):
    sim.fence(10.0)
    plant = sim.build(0.0)
    plant.imu_error = 90.0  # the IMU lies by a quarter turn: "north" is really west
    await plant.advance_by(0.2)
    _, status = await _mission(sim, plant, 0.0, 8.0, blade=True)
    assert await _until(estop_active, plant, 120.0), "the mower left the yard unstopped"
    assert latch_reason().startswith("geofence")
    assert max(abs(plant.x), abs(plant.y)) < 10.0  # stopped inside the real boundary
    assert max(abs(plant.x), abs(plant.y)) > 9.0  # ...because it crossed the 0.5 m margin
    await settled(*sim.missions.mission_tasks.values(), sim.nav._ai_task)
    assert status.status == "paused" and status.pause_reason == "geofence"
    await sim.bus.assert_safe()
    with pytest.raises(MissionRefused):  # latched: no resume until the operator clears it
        await sim.missions.resume_mission(status.mission_id)


async def test_a_position_that_jumps_outside_the_fence_latches_at_once(sim):
    sim.fence(10.0)
    plant = sim.build(90.0)
    await plant.advance_by(0.2)
    _, status = await _mission(sim, plant, 8.0, 0.0)
    assert await _until(lambda: plant.x > 2.0, plant, 30.0)
    plant.bias = (9.0, 0.0)  # still "RTK_FIXED", now reported beyond the east edge
    assert await _until(estop_active, plant, 2.0)
    assert latch_reason().startswith("geofence")
    assert plant.x < 3.0
    await settled(*sim.missions.mission_tasks.values(), sim.nav._ai_task)
    assert status.pause_reason == "geofence"
    await sim.bus.assert_safe()


async def test_driving_into_an_exclusion_zone_latches(sim):
    sim.fence(20.0, exclusion=(-6.0, 0.0, 2.0))  # a bed 4..8 m WEST of the start
    plant = sim.build(0.0)
    plant.imu_error = 90.0  # heads west while it believes it is heading north
    await plant.advance_by(0.2)
    await _mission(sim, plant, 0.0, 15.0)
    assert await _until(estop_active, plant, 120.0)
    assert latch_reason().startswith("geofence") and "exclusion" in latch_reason()
    await settled(*sim.missions.mission_tasks.values(), sim.nav._ai_task)
    await sim.bus.assert_safe()


async def test_a_waypoint_inside_the_margin_is_refused_at_the_start(sim):
    sim.fence(10.0)
    plant = sim.build(90.0)
    await plant.advance_by(0.2)
    with pytest.raises(MissionRefused) as refused:
        await _mission(sim, plant, 9.8, 0.0)  # inside the yard, inside the 0.5 m margin
    assert refused.value.reason == "geofence"
    _, status = await _mission(sim, plant, 9.0, 0.0)  # 1 m inside: allowed, and it arrives
    assert await _until(lambda: status.status != "running", plant, 60.0)
    assert status.status == "completed" and not estop_active()


class _ForwardModel:
    """A VLA stand-in that always answers: straight ahead, blade on."""

    initialized = True

    async def infer(self, frame, coverage_grid=None, datum=None):
        return ActionPrediction(steering=0.0, throttle=1.0, blade=True, confidence=0.9)

    async def enable(self):
        return True

    async def disable(self):
        pass


class _Frames:
    async def capture_frame(self):
        return model_ready_frame()


def _fake_model(monkeypatch) -> None:
    monkeypatch.setattr(
        "backend.src.services.ai_inference_service.get_ai_inference_service", _ForwardModel
    )
    monkeypatch.setattr("backend.src.services.perimeter_recorder.get_perimeter_recorder", _Frames)


async def test_the_ai_loop_latches_at_the_fence_margin(sim, monkeypatch):
    sim.fence(10.0)
    plant = sim.build(90.0)  # facing east, 10 m from the east edge
    await plant.advance_by(0.2)
    _fake_model(monkeypatch)
    assert await sim.nav.start_ai_navigation()
    state = sim.tractor.state
    assert await _until(lambda: state.moving and state.blade_engaged, plant, 5.0)
    assert await _until(estop_active, plant, 60.0), "the AI loop drove out of the yard"
    assert latch_reason().startswith("geofence")
    assert 9.0 < plant.x < 10.0  # past the 0.5 m margin, still inside the real boundary
    await settled(*sim.missions.mission_tasks.values(), sim.nav._ai_task)
    assert not sim.nav.ai_driving()
    await sim.bus.assert_safe()


# ------------------------------------------------------------ 1d: heading that drifts


@pytest.mark.parametrize("deg_per_min", [1.0, 6.0])
async def test_a_drifting_imu_without_course_refresh_pauses_after_a_minute(sim, deg_per_min):
    """sim6, kept on RTK fixed: 1.2 m accuracy starves the course but passes the 2 m gate."""
    plant = sim.build(300.0, imu="relative")
    await plant.learn_heading()
    x0, y0 = plant.x, plant.y
    _, status = await _mission(sim, plant, x0, y0 + 400.0)
    t0 = plant.t
    worst = 0.0

    def starve(p):
        nonlocal worst
        if p.t - t0 > 3.0:
            p.acc, p.imu_drift_dps = 1.2, deg_per_min / 60.0
        heading = sim.nav.navigation_state.heading
        if heading is not None:
            worst = max(worst, angle_diff(heading, p.compass))

    plant.on_tick = starve
    assert await _until(lambda: status.status != "running", plant, 400.0)
    assert status.status == "paused" and status.pause_reason == "heading_unavailable"
    assert plant.t - t0 < 90.0, "the offset free-ran for minutes"
    assert worst < 9.0


# ------------------------------------------------------------ 2: stuck on RTK float


@pytest.mark.parametrize("wander_m", [1.0, 14.0])
async def test_a_stuck_mower_on_rtk_float_never_gets_a_course(sim, wander_m):
    """sim4 'stuck': levers forward, wheels spinning, the float solution creeps east.

    1 m is review 4's case (it gave a "valid" course up to 179 degrees off). 14 m in 40 s
    (0.35 m/s) is long, straight and fast enough for every geometric test: only the
    distance the levers asked for (0.8 m/s) says it is not motion.
    """
    sim.nav.autonomy_min_fix = "rtk_float"
    sim.nav._heading.cfg = replace(sim.nav._heading.cfg, course_allow_float=True)
    plant = sim.build(0.0, imu="off")  # facing north the whole time
    plant.stuck, plant.rtk, plant.acc = True, "RTK_FLOAT", 0.3
    t0 = plant.t

    def wander(p):
        p.bias = (wander_m * (p.t - t0) / 40.0, 0.0)

    plant.on_tick = wander
    await plant.idle(1.0)
    await sim.tractor.set_levers(1.0, 1.0)
    for _ in range(200):
        await plant.advance_by(0.2)
        assert sim.nav.navigation_state.heading is None, f"a course after {plant.t - t0:.1f} s"
    assert sim.tractor.state.moving and (plant.x, plant.y) == (0.0, 0.0)
    assert sim.nav.fix_blocker()[0] == "heading_unavailable"


# ------------------------------------------------------------ 4: blade during a hold


async def test_the_blade_is_dropped_when_a_hold_lasts_and_returns_with_motion(sim):
    from backend.src.nav.gps_degradation import save_gps_policy

    save_gps_policy({"max_fix_age_s": 30.0})  # a long hold before the pause
    plant = sim.build(90.0)
    await plant.advance_by(0.2)
    _, status = await _mission(sim, plant, 60.0, 0.0, blade=True)
    state = sim.tractor.state
    assert await _until(lambda: state.moving and state.blade_engaged, plant, 10.0)
    plant.gps_on = False
    assert await _until(lambda: not state.moving, plant, 4.0)
    lost = plant.t
    assert state.blade_engaged  # a short dropout does not cycle the PTO
    assert await _until(lambda: not state.blade_engaged, plant, 9.0)
    assert 5.5 <= plant.t - lost <= 7.0  # hold_blade_off_s: longer than the 3 s hold-off
    assert status.status == "running"
    plant.gps_on = True
    assert await _until(lambda: state.moving, plant, 10.0)
    assert not state.blade_engaged  # never in the tick the levers move
    assert await _until(lambda: state.blade_engaged, plant, 2.0)  # after 1 s of motion


async def test_the_ai_loop_drops_the_blade_on_a_long_hold_too(sim, monkeypatch):
    from backend.src.nav.gps_degradation import save_gps_policy

    save_gps_policy({"max_fix_age_s": 30.0})  # a long hold before AI mode ends
    plant = sim.build(90.0)
    await plant.advance_by(0.2)
    _fake_model(monkeypatch)
    assert await sim.nav.start_ai_navigation()
    state = sim.tractor.state
    assert await _until(lambda: state.moving and state.blade_engaged, plant, 5.0)
    plant.gps_on = False
    assert await _until(lambda: not state.moving, plant, 4.0)
    lost = plant.t
    assert state.blade_engaged  # a short dropout does not cycle the PTO
    assert await _until(lambda: not state.blade_engaged, plant, 9.0)
    assert 5.5 <= plant.t - lost <= 7.0
    assert sim.nav.ai_driving()  # still held, not yet ended: the grace is 30 s here
    await sim.nav.stop_ai_navigation()


# ------------------------------------------------------------ 6: pivot taps between ticks


async def test_pivot_taps_between_two_sensor_ticks_invalidate_the_held_heading(sim):
    """sim7: three taps (0.44 s in all) turn the mower 40 degrees; no tick sees a pivot."""
    plant = sim.build(0.0, imu="off")
    await plant.idle(1.0)
    await plant.hand_drive(8.0, 0.5, 0.5)
    await plant.idle(1.0)
    assert sim.nav.navigation_state.heading_source == "gps_course"
    for tap in (0.1, 0.15, 0.19):
        await sim.tractor.set_levers(1.0, -1.0)
        plant.physics(tap)
        await sim.tractor.set_levers(0.0, 0.0)
        await plant.advance_by(0.2 - tap)
    assert angle_diff(plant.compass, 0.0) > 30.0
    assert sim.nav.navigation_state.heading is None
    assert sim.nav.fix_blocker()[0] == "heading_unavailable"


# ------------------------------------------------------------ 8: a taught path is driven


@pytest.fixture
def jobs(sim, monkeypatch):
    """The planning start route on a fresh autonomy service, and a taught path to start."""
    monkeypatch.setattr(autonomy_module, "autonomy_service", autonomy_module.AutonomyService())

    def teach(plant, points, recording="rec1") -> str:
        """Save a path the way the Teach page does; returns the planning job's id."""
        path = [plant.latlon(e, n) for e, n in points]
        return teach_store.save_path_as_job("To the shed", recording, path, 10.0)["id"]

    async def start(job_id: str) -> dict:
        return json.loads((await planning.planning_job_action(job_id, "start")).body)

    return SimpleNamespace(teach=teach, start=start)


PATH = [(0.0, 3.0), (5.0, 3.0), (5.0, 8.0)]


async def test_a_taught_path_starts_through_the_planning_route_and_is_driven(sim, jobs):
    sim.fence(20.0)
    plant = sim.build(0.0)
    await plant.advance_by(0.2)
    job_id = jobs.teach(plant, PATH)
    answer = await jobs.start(job_id)
    assert answer["autonomy"]["status"] == "started", answer["autonomy"]
    assert answer["autonomy"]["waypoint_count"] == 3
    assert answer["job"]["status"] == "running"
    mission_id = answer["autonomy"]["mission_id"]
    mission, status = sim.missions.missions[mission_id], sim.missions.mission_statuses[mission_id]
    assert [(round(w.lat, 7), round(w.lon, 7)) for w in mission.waypoints] == [
        (round(lat, 7), round(lon, 7)) for lat, lon in (plant.latlon(*p) for p in PATH)
    ]
    assert not any(w.blade_on for w in mission.waypoints)  # a taught path is driven, not mowed
    blade_seen = []
    plant.on_tick = lambda p: blade_seen.append(sim.tractor.state.blade_engaged)
    assert await _until(lambda: status.status != "running", plant, 120.0)
    assert status.status == "completed", status.reason_detail
    assert math.hypot(5.0 - plant.x, 8.0 - plant.y) <= 0.6
    assert not any(blade_seen) and not estop_active()
    await settled(*sim.missions.mission_tasks.values(), sim.nav._ai_task)
    await sim.bus.assert_safe()


async def _not_authorised(sim, plant):
    sim.tractor.revoke()


async def _engine_off(sim, plant):
    sim.tractor.state.engine = tractor_module.EngineState.OFF


async def _estop_latched(sim, plant):
    await trigger_emergency_stop("test")


async def _single_point_fix(sim, plant):
    plant.rtk, plant.acc = "GPS_FIX", 0.3
    await plant.idle(1.0)


async def _no_heading(sim, plant):
    plant.imu = "off"  # no IMU and never driven: nothing gives a heading
    await plant.idle(2.0)


async def _another_mission_driving(sim, plant):
    await _mission(sim, plant, -6.0, -6.0)


GATES = {
    "not_authorized": _not_authorised,
    "engine_not_running": _engine_off,
    "estop": _estop_latched,
    "position_unavailable": _single_point_fix,
    "heading_unavailable": _no_heading,
    "another_mission_active": _another_mission_driving,
}


@pytest.mark.parametrize("reason", GATES)
async def test_every_mission_gate_refuses_a_taught_path_too(sim, jobs, reason):
    sim.fence(20.0)
    plant = sim.build(0.0)
    await plant.advance_by(0.2)
    job_id = jobs.teach(plant, PATH)
    await GATES[reason](sim, plant)
    before = set(sim.missions.missions)
    answer = await jobs.start(job_id)
    assert answer["autonomy"]["status"] == "rejected"
    assert answer["autonomy"]["reason"] == reason, answer["autonomy"]
    assert answer["job"].get("status", "idle") != "running"
    assert answer["job"]["last_action"]["accepted"] is False
    assert set(sim.missions.missions) == before  # a refused start leaves no mission behind
    if reason != "another_mission_active":
        assert not sim.tractor.state.moving


async def test_a_taught_path_with_a_leg_outside_the_boundary_is_refused(sim, jobs):
    """Teach refuses to save such a path; a job file can still be older than the map."""
    sim.fence(20.0)
    plant = sim.build(0.0)
    await plant.advance_by(0.2)
    job_id = jobs.teach(plant, [(0.0, 3.0), (25.0, 3.0), (5.0, 8.0)])
    answer = await jobs.start(job_id)
    assert answer["autonomy"]["status"] == "rejected"
    assert answer["autonomy"]["reason"] == "geofence"
    sim.fence(20.0, exclusion=(2.5, 3.0, 1.0))  # a bed now lies across the second leg
    answer = await jobs.start(jobs.teach(plant, PATH, recording="rec2"))
    assert answer["autonomy"]["reason"] == "geofence"
    assert not sim.tractor.state.moving and not sim.missions.missions


@pytest.mark.parametrize(
    "path_job",
    [
        {"waypoints": []},
        {"waypoints": [{"lat": "north", "lon": 5.0}]},
        {"waypoints": "all of them"},
        {"waypoints": None},
        {"kind": "taught_path"},  # its waypoints lost altogether
    ],
)
async def test_a_job_with_unusable_waypoints_is_refused_and_never_mows_its_zones(
    sim, jobs, path_job
):
    """A path job must never fall back to a coverage mow (empty ``zones`` = every boundary)."""
    sim.fence(20.0)
    plant = sim.build(0.0)
    await plant.advance_by(0.2)
    planning.save_jobs({"j1": {"id": "j1", "name": "broken", "zones": [], **path_job}})
    answer = await jobs.start("j1")
    assert answer["autonomy"]["status"] == "rejected", answer["autonomy"]
    assert not sim.missions.missions and not sim.tractor.state.moving


def test_the_public_saves_raise_when_the_file_cannot_be_written(tmp_path, monkeypatch):
    """Teach used the routers' private saves, which swallow a failed write."""
    blocked = tmp_path / "a-file"
    blocked.write_text("not a directory")
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(blocked))
    with pytest.raises(OSError):
        planning.save_jobs({"j": {"id": "j"}})
    with pytest.raises(OSError):
        maps.save_config({"zones": []})
    assert planning.load_jobs() == {}
