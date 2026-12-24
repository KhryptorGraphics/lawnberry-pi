"""What ends a mission by itself while it drives: the engine stops or can no longer be checked,
or the mower is told to move and does not.

Closed loop on ``nav_rig5`` (real services, fake clock) with the real voltage judge
(``safety/live_triggers.py``) behind a simulated INA3221. SIM only: the engine-running voltage
used here is made up, the owner has not measured one.
"""

import asyncio
import math
from datetime import timedelta
from types import SimpleNamespace

import pytest
from nav_rig5 import EPOCH, ll, rect, until

from backend.src.models.mission import MissionWaypoint
from backend.src.models.sensor_data import PowerReading
from backend.src.models.tractor_control import EngineState
from backend.src.safety.live_triggers import LiveSafetyTriggers
from backend.src.safety.safety_triggers import SafetyTriggerManager
from backend.src.services.mission_service import MissionRefused

BIG = [rect(-200, -200, 200, 200)]
RUNS, STOPPED = 14.2, 12.4  # volts with the engine running, and standing
TICK = 0.45  # one reading (0.2 s), one drive tick (0.2 s), and rounding room


class Monitor:
    """The INA3221 behind the sensor manager, read once per plant tick, and the live judge."""

    def __init__(self, sim) -> None:
        self.volts: float | None = RUNS
        self.fault: str | None = None  # "failing": the bus read fails | "silent": nobody reads
        self.judged = True  # the safety loop that hands the voltage on is alive
        self.last_reading: PowerReading | None = None
        self.each_read = None  # called before every read
        self.plant, self.tractor = sim.plant, sim.tractor
        self.tractor._clock = lambda: self.plant.t
        self.tractor.engine_running_voltage = 13.5
        self.tractor.engine_running_sustain_s = 1.0
        self.tractor.state.engine = EngineState.OFF  # only the voltage may say it runs
        self.live = LiveSafetyTriggers(
            SafetyTriggerManager(),
            low_voltage_v=12.0,
            critical_voltage_v=11.5,
            sustain_s=10.0,
            high_temperature_c=80.0,
            clock=lambda: self.plant.t,
            tractor=self.tractor,
        )
        self.plant.on_tick = self._tick

    def _tick(self, plant) -> None:
        if self.each_read:
            self.each_read(self)
        if self.fault == "failing" and self.last_reading:
            self.last_reading.stale = True
        elif self.fault is None:
            self.last_reading = PowerReading(
                battery_voltage=self.volts, timestamp=EPOCH + timedelta(seconds=plant.t)
            )
        if self.judged:
            self.live.update(self, None)


async def start(sim, east: float, north: float, speed: int = 50):
    lat, lon = ll(east, north)
    mission = await sim.missions.create_mission(
        "m", [MissionWaypoint(lat=lat, lon=lon, blade_on=True, speed=speed)]
    )
    await sim.missions.start_mission(mission.id)
    return mission.id, sim.missions.mission_statuses[mission.id]


def levers(sim) -> tuple[float, float]:
    return sim.tractor.state.left_lever, sim.tractor.state.right_lever


def outputs_safe(sim) -> bool:
    state = sim.tractor.state
    return levers(sim) == (0.0, 0.0) and state.throttle == 0.0 and not state.blade_engaged


async def mowing(sim, east: float = 0.0, north: float = 100.0, speed: int = 50):
    """A mission under way with the blade on, driving straight."""
    mission_id, status = await start(sim, east, north, speed)
    ahead = lambda: sim.tractor.state.blade_engaged and min(levers(sim)) > 0.05  # noqa: E731
    assert await until(ahead, sim.plant, 30.0), status
    await until(lambda: False, sim.plant, 3.0)
    assert status.status == "running"
    return mission_id, status


async def time_to_safe(sim, limit_s: float = 60.0) -> float:
    begun = sim.plant.t
    assert await until(lambda: outputs_safe(sim), sim.plant, limit_s), "it drove on"
    return sim.plant.t - begun


async def stays_put(sim, status, seconds: float = 30.0) -> None:
    """Nothing starts it again by itself, whatever comes back."""
    begun = len(sim.plant.log)
    await sim.plant.coast(seconds)
    assert status.status == "paused"
    assert all(row[3:] == (0.0, 0.0, False) for row in sim.plant.log[begun:])


def slip(plant, drive: float, turn: float | None = None) -> None:
    """The wheels bring only this share of the way (and of the turn) the levers ask for."""
    turn = drive if turn is None else turn
    plain = type(plant).physics

    def physics(dt: float) -> None:
        e, n, h = plant.e, plant.n, plant.h
        plain(plant, dt)
        plant.e, plant.n = e + drive * (plant.e - e), n + drive * (plant.n - n)
        plant.h = h + turn * (plant.h - h)

    plant.physics = physics


@pytest.fixture
async def engine(rig5):
    """The rig with the engine judged by its voltage, started and running."""

    async def make(**kw):
        sim = rig5(BIG, tau=0.5, **kw)
        sim.monitor = Monitor(sim)
        await sim.plant.idle(3.0)
        assert sim.tractor.state.engine_running
        return sim

    return make


# ------------------------------------------------------------------ the engine stops


async def test_an_engine_that_stops_in_a_pass_ends_the_mission(engine):
    """The audit's case: ten seconds later the mission still ran, levers at 50 %, blade on."""
    sim = await engine()
    mission_id, status = await mowing(sim)
    sim.monitor.volts = STOPPED
    assert await time_to_safe(sim) <= TICK
    assert (status.status, status.pause_reason) == ("paused", "engine_not_running")
    assert "engine is not running" in status.reason_detail
    assert "charging voltage is 12.4 V" in status.reason_detail
    sim.monitor.volts = RUNS  # somebody starts it again: still a person's decision to go on
    await stays_put(sim, status)
    await sim.missions.resume_mission(mission_id)
    assert await until(lambda: levers(sim) != (0.0, 0.0), sim.plant, 5.0)


async def test_an_engine_that_stops_in_a_turn_ends_the_mission(engine):
    sim = await engine()
    _, status = await start(sim, 100.0, 0.0)  # the mower faces north: it turns on the spot
    assert await until(lambda: levers(sim)[0] > 0.0 > levers(sim)[1], sim.plant, 5.0)
    sim.monitor.volts = STOPPED
    assert await time_to_safe(sim) <= TICK
    assert (status.status, status.pause_reason) == ("paused", "engine_not_running")
    await stays_put(sim, status)


async def test_an_engine_that_stops_during_a_pause_is_not_driven_with(engine):
    sim = await engine()
    mission_id, status = await mowing(sim)
    await sim.missions.pause_mission(mission_id)
    assert outputs_safe(sim)
    sim.monitor.volts = STOPPED
    await stays_put(sim, status, 5.0)
    with pytest.raises(MissionRefused) as refused:
        await sim.missions.resume_mission(mission_id)
    assert refused.value.reason == "engine_not_running"
    sim.monitor.volts = RUNS
    await stays_put(sim, status)


async def test_an_engine_that_stops_while_the_mower_waits_for_a_fix_ends_the_mission(engine):
    """Else it would drive on, engine or not, when the fix is back."""
    sim = await engine()
    _, status = await mowing(sim)
    sim.plant.gps_mode = "float"
    assert await until(lambda: levers(sim) == (0.0, 0.0), sim.plant, 1.0)
    assert status.status == "running"  # a hold
    sim.monitor.volts = STOPPED
    assert await time_to_safe(sim) <= TICK
    assert (status.status, status.pause_reason) == ("paused", "engine_not_running")
    sim.plant.gps_mode = "fixed"
    await stays_put(sim, status)


# ------------------------------------------------------------------ nobody can tell any more


def _lead_off(sim) -> None:
    sim.monitor.volts = None  # the monitor answers, its battery lead does not


def _failing(sim) -> None:
    sim.monitor.fault = "failing"


def _silent(sim) -> None:
    sim.monitor.fault = "silent"


def _judge_dead(sim) -> None:
    sim.monitor.judged = False


@pytest.mark.parametrize("dies", [_failing, _silent, _lead_off, _judge_dead])
async def test_without_fresh_evidence_that_the_engine_runs_the_mission_ends(engine, dies):
    """The last 14.2 V stood there for ever and the engine counted as running."""
    sim = await engine()
    _, status = await mowing(sim)
    dies(sim)
    assert await time_to_safe(sim) <= 2.0 + TICK
    assert (status.status, status.pause_reason) == ("paused", "engine_not_running")
    assert "no charging voltage was read" in status.reason_detail
    await stays_put(sim, status)


async def test_single_missed_readings_do_not_stop_a_mission(engine):
    sim = await engine()
    _, status = await mowing(sim)
    reads = []

    def flicker(monitor) -> None:
        reads.append(1)
        monitor.fault = "failing" if len(reads) % 8 else None  # one in eight gets through

    sim.monitor.each_read = flicker
    await until(lambda: False, sim.plant, 30.0)
    assert status.status == "running" and sim.tractor.state.blade_engaged


async def test_a_voltage_that_drops_for_one_reading_stops_it_once_and_for_good(engine):
    """No threshold is measured yet, so a dip counts as a stopped engine."""
    sim = await engine()
    _, status = await mowing(sim)
    sim.monitor.volts = STOPPED
    await until(lambda: False, sim.plant, 0.2)
    sim.monitor.volts = RUNS
    assert await time_to_safe(sim) <= TICK
    await stays_put(sim, status)


# ------------------------------------------------------------------ the battery


@pytest.mark.parametrize("waiting", [False, True])
async def test_the_low_battery_interlock_ends_a_running_mission_too(rig5, monkeypatch, waiting):
    """It only refused the next start: the running mission drove on at 11.4 V.

    The engine is not judged by its voltage here: 11.5 V is under any charging voltage, so the
    engine rule would come first.
    """
    triggers = SafetyTriggerManager()
    monkeypatch.setattr("backend.src.safety.safety_triggers._manager", triggers)
    sim = rig5(BIG, tau=0.5)
    await sim.plant.idle(1.0)
    mission_id, status = await mowing(sim)
    if waiting:
        sim.plant.gps_mode = "float"
        assert await until(lambda: levers(sim) == (0.0, 0.0), sim.plant, 1.0)
    triggers.trigger_low_battery(11.4, 11.5)
    assert await time_to_safe(sim) <= TICK
    assert (status.status, status.pause_reason) == ("paused", "low_battery")
    assert "battery is low (11.4 V)" in status.reason_detail
    assert sim.tractor.state.engine_running, "the engine is left alone: it charges the battery"
    sim.plant.gps_mode = "fixed"
    with pytest.raises(MissionRefused):
        await sim.missions.resume_mission(mission_id)
    triggers.clear_low_battery()
    await stays_put(sim, status)


async def test_a_drive_command_the_tractor_refuses_ends_the_mission(rig5, monkeypatch):
    """Any gate of the tractor's own: the leg went on asking for ever, the blade relay on."""
    sim = rig5(BIG, tau=0.5)
    await sim.plant.idle(1.0)
    _, status = await mowing(sim)
    refuse = type(sim.tractor)._blocker

    def blocker(self, command, *, safe=False):
        if command == "levers" and not safe:
            return SimpleNamespace(id="servo_bus"), "the servo board does not answer"
        return refuse(self, command, safe=safe)

    monkeypatch.setattr(type(sim.tractor), "_blocker", blocker)
    assert await time_to_safe(sim) <= TICK
    assert (status.status, status.pause_reason) == ("paused", "not_moving")
    assert "refuses to drive: the servo board does not answer" in status.reason_detail


# ------------------------------------------------------------------ told to move, and does not


@pytest.mark.parametrize("imu", ["absolute", "relative"])
@pytest.mark.parametrize("noise", [0.0, 0.03])
async def test_wheels_that_spin_without_progress_end_the_mission(rig5, imu, noise):
    """The audit's case: it drove on for 55 s, and then only the heading had expired. With an
    absolute heading it never stopped."""
    sim = rig5(BIG, tau=0.5, imu=imu)
    await (sim.plant.learn_heading() if imu == "relative" else sim.plant.idle(1.0))
    mission_id, status = await mowing(sim, sim.plant.e, sim.plant.n + 100.0)
    sim.plant.noise = noise
    slip(sim.plant, 0.0)
    assert await time_to_safe(sim) <= 5.0
    assert (status.status, status.pause_reason) == ("paused", "not_moving")
    assert "told to drive but has not moved" in status.reason_detail
    slip(sim.plant, 1.0)  # freed: it waits for a person all the same
    await stays_put(sim, status)
    await sim.missions.resume_mission(mission_id)
    assert await until(lambda: levers(sim) != (0.0, 0.0), sim.plant, 5.0)


async def test_a_turn_that_does_not_happen_ends_the_mission(rig5):
    sim = rig5(BIG, tau=0.5)
    await sim.plant.idle(1.0)
    slip(sim.plant, 0.0)
    _, status = await start(sim, 100.0, 0.0)
    assert await until(lambda: levers(sim) != (0.0, 0.0), sim.plant, 2.0)
    assert await time_to_safe(sim) <= 5.0
    assert status.pause_reason == "not_moving"
    assert "told to turn but has not turned" in status.reason_detail


async def test_a_mower_that_only_swings_on_the_spot_is_found_too(rig5):
    """One wheel digs in: told to drive it slews, the loop turns it back, and so on."""
    sim = rig5(BIG, tau=0.5, antenna_fwd=0.5)
    await sim.plant.idle(1.0)
    _, status = await mowing(sim)
    plant, plain = sim.plant, type(sim.plant).physics

    def physics(dt: float) -> None:
        e, n = plant.e, plant.n
        plain(plant, dt)
        plant.e, plant.n = e, n
        if min(levers(sim)) > 0.0:
            plant.h += math.radians(20.0) * dt

    plant.physics = physics
    assert await time_to_safe(sim, 60.0) <= 30.0
    assert status.pause_reason == "not_moving"


@pytest.mark.parametrize("speed", [15, 50, 100])
async def test_a_slow_but_moving_mower_on_a_slope_is_left_alone(rig5, speed):
    """A quarter of the way and of the turn it is asked for, with noise on the position."""
    sim = rig5(BIG, tau=1.5)
    await sim.plant.idle(1.0)
    sim.plant.noise = 0.02
    slip(sim.plant, 0.25)
    _, status = await start(sim, 6.0, -1.0, speed)
    await until(lambda: status.status != "running", sim.plant, 600.0)
    assert status.status == "completed", status.reason_detail


async def test_short_gps_gaps_do_not_look_like_standing_still(rig5):
    sim = rig5(BIG, tau=1.5)
    plant = sim.plant
    await plant.idle(1.0)
    _, status = await mowing(sim)

    def gaps(p) -> None:
        p.gps_mode = "none" if p.t % 2.2 < 1.7 else "fixed"  # 1.7 s without a position each time

    plant.on_tick = gaps
    await until(lambda: False, plant, 60.0)
    assert status.status == "running" and levers(sim) != (0.0, 0.0)


async def test_waiting_and_pausing_do_not_count_as_standing_still(rig5):
    sim = rig5(BIG, tau=1.5)
    await sim.plant.idle(1.0)
    mission_id, status = await mowing(sim)
    for _ in range(4):
        sim.plant.gps_mode = "float"  # a blip: neutral until the hold-off is over
        await sim.plant.advance_by(0.2)
        sim.plant.gps_mode = "fixed"
        await until(lambda: False, sim.plant, 6.0)
        assert status.status == "running"
    await sim.missions.pause_mission(mission_id)
    await sim.plant.coast(20.0)
    await sim.missions.resume_mission(mission_id)
    await until(lambda: False, sim.plant, 10.0)
    assert status.status == "running"


async def test_a_normal_mission_is_driven_exactly_as_without_the_watch(rig5, monkeypatch):
    """Three passes with turns: the same track, tick for tick."""

    async def drive() -> tuple[str, list]:
        sim = rig5(BIG, tau=1.0)
        await sim.plant.idle(1.0)
        corners = [(0, 8), (1, 8), (1, 0), (2, 0), (2, 8)]
        points = [ll(e, n) for e, n in corners]
        mission = await sim.missions.create_mission(
            "m", [MissionWaypoint(lat=a, lon=o, blade_on=True, speed=50) for a, o in points]
        )
        await sim.missions.start_mission(mission.id)
        status = sim.missions.mission_statuses[mission.id]
        await until(lambda: status.status != "running", sim.plant, 600.0)
        return status.status, sim.plant.log

    watched = await drive()
    monkeypatch.setattr(
        "backend.src.nav.motion_watch.MotionWatch.update", lambda self, *a, **k: None
    )
    assert watched == await drive()
    assert watched[0] == "completed"


# ------------------------------------------------------------------ a leg of no mission


@pytest.mark.parametrize("what", ["engine", "stuck"])
async def test_a_leg_of_no_mission_ends_the_same_way_and_says_why(engine, what):
    """The Thor plan follower and the return to base: the reason comes back, nothing resumes."""
    sim = await engine()
    lat, lon = ll(0.0, 100.0)
    ended = SimpleNamespace(why=None)

    async def leg() -> None:
        ended.why = await sim.nav.drive_caller_leg(MissionWaypoint(lat=lat, lon=lon), lambda: True)

    task = asyncio.create_task(leg())
    assert await until(lambda: levers(sim) != (0.0, 0.0), sim.plant, 5.0)
    if what == "engine":
        sim.monitor.volts = STOPPED
    else:
        slip(sim.plant, 0.0)
    await time_to_safe(sim)
    await task
    assert ended.why == sim.nav._leg_end_reason
    assert ("engine is not running" if what == "engine" else "has not moved") in ended.why
    assert not sim.nav._leg_arrived and not sim.nav.autonomy_active()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 181.0, -181.0])
def test_a_waypoint_is_a_place_on_the_globe(bad):
    """Python's JSON reads NaN, and the steering would make full speed of it."""
    assert MissionWaypoint(lat=-90.0, lon=180.0).lon == 180.0
    for place in ({"lat": bad, "lon": 0.0}, {"lat": 0.0, "lon": bad}):
        with pytest.raises(ValueError):
            MissionWaypoint(**place)
