"""Obstacle stop from the ToF sensors (finish F26; audit N-11, SAF-10, SAF-S2).

Before this, the only caller of ``trigger_obstacle`` was the SIM debug injector and nav's
``ObstacleDetector`` only listed obstacles: nothing stopped an autonomous run for one. Now the
fail-closed ``ObstacleGuard`` turns ToF readings into a speed cap and a hold, the mission leg and
the AI loop obey it once a guard is attached, and ``ObstacleStopMonitor`` raises the obstacle
interlock (which latches the E-stop on this trunk) for a measured obstacle at the stop line
during an autonomous run. Fault injection on fakes; the guard runs on a fake clock.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from backend.src.models import NavigationMode, SensorData
from backend.src.models.action_prediction import ActionPrediction
from backend.src.models.mission import MissionWaypoint
from backend.src.models.safety_interlock import InterlockState, InterlockType
from backend.src.models.safety_limits import ObstacleStopLimits, SafetyLimits
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.safety.obstacle_stop import (
    ObstacleGuard,
    ObstacleStatus,
    ObstacleStopMonitor,
    build_obstacle_guard,
    limit_pair,
    sample_sensor_manager,
)
from backend.src.safety.safety_triggers import SafetyTriggerManager
from backend.src.services.navigation_service import NavigationService


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def make_guard(clock=None, **limits) -> tuple[ObstacleGuard, Clock]:
    clock = clock or Clock()
    guard = ObstacleGuard(ObstacleStopLimits(**limits), clock=clock)
    guard.register_source("tof_left", "tof")
    guard.register_source("tof_right", "tof")
    return guard, clock


def see(guard, clock, left=2.0, right=2.0, age=0.0) -> None:
    guard.observe_range("tof_left", left, clock.t - age)
    guard.observe_range("tof_right", right, clock.t - age)


def settle(guard, clock, **kw):
    """Feed fresh readings for 2.5 s (longer than the dwell) and return the last verdict."""
    for _ in range(25):
        clock.t += 0.1
        see(guard, clock, **kw)
        guard.assess()
    return guard.assess()


def active(triggers: SafetyTriggerManager) -> set:
    return {i.interlock_type for i in triggers.list_active() if i.state is InterlockState.ACTIVE}


# ------------------------------------------------------------------------------ guard


def test_no_data_at_all_holds_the_machine():
    guard, _ = make_guard()
    a = guard.assess()
    assert a.status is ObstacleStatus.STOP and a.speed_cap_mps == 0.0
    assert set(a.faults) == {"tof_left", "tof_right"}


def test_no_sources_configured_is_a_hold_not_a_free_pass():
    guard = ObstacleGuard(ObstacleStopLimits(), clock=Clock())
    a = guard.assess()
    assert a.hold and "no_sources" in a.faults


def test_clear_path_is_released_only_after_the_dwell():
    guard, clock = make_guard()
    see(guard, clock)
    assert guard.assess().hold  # starts held: nothing proves the path has been clear for long
    clock.t += 1.0
    see(guard, clock)
    assert guard.assess().hold  # 1 s clear < 2 s dwell
    clock.t += 1.0
    see(guard, clock)
    a = guard.assess()
    assert not a.hold and a.speed_cap_mps > 0


def test_a_stale_reading_holds_even_though_it_said_clear():
    guard, clock = make_guard()
    assert not settle(guard, clock).hold
    clock.t += 1.2  # nothing refreshes the readings: a dead producer
    a = guard.assess()
    assert a.hold and any("stale" in r for r in a.reasons)


def test_one_unknown_source_holds_even_if_the_other_sees_clear_ground():
    guard, clock = make_guard()
    settle(guard, clock)
    guard.observe_unknown("tof_right", clock.t, "range_status=signal_fail")
    a = guard.assess()
    assert a.hold and a.faults == ("tof_right",) and not a.obstacles


def test_an_obstacle_inside_the_stop_line_holds_and_names_the_source():
    guard, clock = make_guard()
    settle(guard, clock)
    see(guard, clock, left=0.15)  # at or below the 0.2 m static stop line
    a = guard.assess()
    assert a.hold and a.obstacles == (("tof_left", 0.15),)


def test_a_measured_obstacle_caps_speed_to_the_model_and_older_readings_cap_it_lower():
    guard, clock = make_guard()
    settle(guard, clock)
    see(guard, clock, right=0.9)
    a = guard.assess()
    expected = guard.model.max_speed_for_range(0.9)
    assert a.status is ObstacleStatus.SLOW and a.speed_cap_mps == pytest.approx(expected)
    assert 0 < a.speed_cap_mps < guard.limits.full_lever_speed_mps
    guard.observe_range("tof_right", 0.9, clock.t - 0.5)  # same range, half a second old
    assert guard.assess().speed_cap_mps < a.speed_cap_mps


def test_nothing_in_view_is_still_bounded_by_the_sensor_reach():
    guard, clock = make_guard()
    a = settle(guard, clock, left=5.0, right=5.0)
    assert a.status is ObstacleStatus.CLEAR
    assert a.speed_cap_mps == pytest.approx(guard.model.max_speed_for_range(1.0))
    assert a.speed_cap_mps < guard.limits.full_lever_speed_mps


def test_hold_is_released_only_after_the_path_stays_clear_for_the_whole_dwell():
    guard, clock = make_guard()
    settle(guard, clock)
    see(guard, clock, left=0.15)
    assert guard.assess().hold
    clock.t += 0.5
    see(guard, clock)  # obstacle gone ...
    assert guard.assess().hold
    clock.t += 1.5
    see(guard, clock, left=0.15)  # ... and back: the dwell restarts
    assert guard.assess().hold
    clock.t += 1.5
    see(guard, clock)
    assert guard.assess().hold
    clock.t += 1.9
    see(guard, clock)
    assert guard.assess().hold  # 1.9 s < 2.0 s
    clock.t += 0.2
    see(guard, clock)
    assert not guard.assess().hold


def test_ignored_sources_are_dropped_from_the_required_set():
    guard, clock = make_guard(ignored_sources=["tof_right"])
    for _ in range(25):
        clock.t += 0.1
        guard.observe_range("tof_left", 2.0, clock.t)
        guard.assess()
    assert not guard.assess().hold  # tof_right never reports, and is not required


def test_manual_sources_are_not_limited_unless_configured():
    guard, _ = make_guard()
    assert guard.applies_to("navigation") and guard.applies_to(None)
    assert not guard.applies_to("operator") and not guard.applies_to("teleop")
    strict, _ = make_guard(apply_to_manual=True)
    assert strict.applies_to("operator")


@pytest.mark.parametrize(
    ("pair", "cap", "expected"),
    [
        ((0.8, 0.4), 0.2, (0.2, 0.1)),  # ratio (the curve) is kept
        ((0.8, 0.4), 0.9, (0.8, 0.4)),  # already inside the cap
        ((0.5, -0.5), 0.0, (0.0, 0.0)),  # a pivot is held too
        ((-0.6, -0.6), 0.0, (-0.6, -0.6)),  # reverse is not forward motion
        ((0.0, 0.0), 0.0, (0.0, 0.0)),
    ],
)
def test_limit_pair(pair, cap, expected):
    assert limit_pair(*pair, cap) == pytest.approx(expected)


def test_the_guard_is_built_from_the_limits_with_both_tof_sources():
    guard = build_obstacle_guard(SafetyLimits(tof_obstacle_distance_meters=0.25))
    assert set(guard.sources) == {"tof_left", "tof_right"}
    assert guard.floor("tof") == 0.25 and guard.assess().hold


# ------------------------------------------------------------------------------ sensors


def fake_manager(*, tof_mm=(2000, 2000), tof_status="online", range_status="valid", age_s=0.0):
    stamp = datetime.now(UTC) - timedelta(seconds=age_s)

    def reading(side, mm):
        return SimpleNamespace(
            distance=mm, range_status=range_status, timestamp=stamp, sensor_side=side
        )

    tof = SimpleNamespace(
        status=tof_status,
        left_reading=reading("left", tof_mm[0]),
        right_reading=reading("right", tof_mm[1]),
    )
    return SimpleNamespace(tof=tof)


def real_guard(**limits) -> ObstacleGuard:
    guard = ObstacleGuard(ObstacleStopLimits(clear_dwell_s=0.0, **limits))
    guard.register_source("tof_left", "tof")
    guard.register_source("tof_right", "tof")
    return guard


def test_sampler_turns_fresh_tof_readings_into_observations():
    guard = real_guard()
    sample_sensor_manager(guard, fake_manager(tof_mm=(1500, 900)))
    a = guard.assess()
    assert a.nearest_m == pytest.approx(0.9) and not a.hold
    assert a.status is ObstacleStatus.SLOW


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tof_status": "offline"},
        {"tof_status": "error"},
        {"range_status": "stale"},  # a replayed value: the driver's last read failed
        {"range_status": "unknown"},
        {"age_s": 5.0},  # the telemetry loop stopped refreshing the cache
        {"tof_mm": (None, 2000)},
    ],
)
def test_sampler_never_reads_a_bad_tof_as_clear(kwargs):
    guard = real_guard()
    sample_sensor_manager(guard, fake_manager(**kwargs))
    assert guard.assess().hold


def test_sampler_with_no_sensor_manager_ages_out_into_a_hold():
    clock = Clock()
    guard, _ = make_guard(clock)
    settle(guard, clock)
    sample_sensor_manager(guard, None)  # records nothing
    clock.t += 1.5
    assert guard.assess().hold


async def test_tof_interface_marks_a_value_the_driver_replayed_as_stale_not_valid():
    from backend.src.models.sensor_data import SensorStatus
    from backend.src.services.sensor_manager import SensorCoordinator, ToFSensorInterface

    class Driver:
        def __init__(self, mm, ok):
            self.mm, self.last_read_ok = mm, ok

        async def read_distance_mm(self):
            return self.mm

    iface = ToFSensorInterface(SensorCoordinator())
    iface._left, iface._right = Driver(1200, True), Driver(1200, False)
    iface.status = SensorStatus.ONLINE
    left, right = await iface.read_tof_sensors()
    assert left.range_status == "valid"
    assert right.range_status == "stale" and right.distance == 1200.0  # visible, not trusted

    guard = real_guard()
    sample_sensor_manager(guard, SimpleNamespace(tof=iface))
    assert guard.assess().hold and "tof_right" in guard.assess().faults


async def test_a_failed_tof_read_does_not_renew_the_read_time(monkeypatch):
    from backend.src.drivers.sensors import vl53l0x_driver
    from backend.src.drivers.sensors.vl53l0x_driver import VL53L0XDriver

    monkeypatch.setenv("SIM_MODE", "0")
    monkeypatch.setattr(vl53l0x_driver, "is_simulation_mode", lambda: False)

    async def no_reinit(_driver) -> None:
        return None

    monkeypatch.setattr(vl53l0x_driver, "_reinit_if_needed", no_reinit)
    driver = VL53L0XDriver("left", {})
    driver.initialized = True
    driver._driver = None  # no backend: every read fails
    driver._last_distance_mm, driver._last_read_mono = 1200, 5.0
    assert await driver.read_distance_mm() == 1200  # the previous value, handed back
    assert driver.last_read_ok is False and driver._last_read_mono == 5.0


# ---------------------------------------------------------------------------- monitor


async def test_an_obstacle_at_the_stop_line_during_a_run_raises_the_interlock_and_stands_down():
    guard = real_guard()
    manager = fake_manager()
    triggers = SafetyTriggerManager()
    held: list = []
    autonomous = True

    async def handler(a):
        held.append(a)

    monitor = ObstacleStopMonitor(
        guard,
        lambda: manager,
        hold_handlers=[handler],
        triggers=triggers,
        autonomy_active=lambda: autonomous,
    )
    monitor._triggers._activate = _no_latch(monitor._triggers)
    a = await monitor.step()
    assert not a.hold and not active(triggers) and not held

    manager.tof.left_reading.distance = 150  # 15 cm ahead of the left sensor
    manager.tof.left_reading.timestamp = datetime.now(UTC)
    a = await monitor.step()
    assert a.hold and a.obstacle_sources == ("tof_left",) and held
    assert active(triggers) == {InterlockType.OBSTACLE_DETECTED}

    manager.tof.left_reading.distance = 2000
    manager.tof.left_reading.timestamp = datetime.now(UTC)
    a = await monitor.step()
    assert not a.hold and not active(triggers)


def _no_latch(triggers: SafetyTriggerManager):
    """``_activate`` without the E-stop latch a stop-class interlock takes on this trunk."""
    from backend.src.safety import safety_triggers

    original = triggers._activate

    def activate(itype, description, value=None):
        saved = safety_triggers.STOP_CLASS_INTERLOCKS
        safety_triggers.STOP_CLASS_INTERLOCKS = frozenset()
        try:
            return original(itype, description, value)
        finally:
            safety_triggers.STOP_CLASS_INTERLOCKS = saved

    return activate


async def test_an_obstacle_while_driving_by_hand_raises_no_interlock():
    """The interlock latches the E-stop: an operator driving past a hedge must not trip it."""
    guard = real_guard()
    triggers = SafetyTriggerManager()
    monitor = ObstacleStopMonitor(
        guard, lambda: fake_manager(tof_mm=(150, 2000)), triggers=triggers
    )
    a = await monitor.step()
    assert a.hold and a.obstacle_sources == ("tof_left",)
    assert not active(triggers)


async def test_a_sensor_fault_holds_without_claiming_an_obstacle():
    guard = real_guard()
    triggers = SafetyTriggerManager()
    monitor = ObstacleStopMonitor(
        guard,
        lambda: fake_manager(tof_status="error"),
        triggers=triggers,
        autonomy_active=lambda: True,
    )
    a = await monitor.step()
    assert a.hold and not a.obstacles and set(a.faults) == {"tof_left", "tof_right"}
    assert not active(triggers)


async def test_monitor_survives_a_failing_handler_and_a_failing_sensor_provider():
    guard = real_guard()

    async def broken(_a):
        raise RuntimeError("actuator bus down")

    monitor = ObstacleStopMonitor(
        guard,
        lambda: fake_manager(tof_status="error"),
        hold_handlers=[broken],
        triggers=SafetyTriggerManager(),
        interval_s=0.005,
    )
    await monitor.start()
    await asyncio.sleep(0.1)
    assert monitor.cycles >= 3 and monitor.errors >= 3  # kept cycling, failures counted
    await monitor.stop()

    calls = 0

    def provider():
        nonlocal calls
        calls += 1
        raise RuntimeError("no sensor manager")

    monitor = ObstacleStopMonitor(
        guard, provider, triggers=SafetyTriggerManager(), interval_s=0.005
    )
    await monitor.start()
    await asyncio.sleep(0.05)
    await monitor.stop()
    assert calls >= 3 and monitor.errors >= 3
    assert guard.assess().hold  # nothing was sampled: fail closed


# ----------------------------------------------------------------------------- navigation


class _Tractor:
    """Records every call the nav makes, in order."""

    enabled = True
    initialized = True

    def __init__(self, hook=None) -> None:
        self.state = SimpleNamespace(
            engine_running=True,
            authorized=True,
            moving=True,
            blade_engaged=False,
            left_lever=0.0,
            right_lever=0.0,
        )
        self.calls: list[tuple] = []
        self.hook = hook

    async def apply(self, cmd, source: str = "operator"):
        self.calls.append(("apply", cmd.left_lever, cmd.right_lever, cmd.blade_engaged))
        self.state.blade_engaged = bool(cmd.blade_engaged)
        if self.hook:
            self.hook(self)
        return {"status": "applied"}

    async def set_levers(self, left, right, source: str = "operator"):
        self.calls.append(("levers", left, right))
        return {"status": "ok"}

    async def engage_blade(self, on, source: str = "operator"):
        self.calls.append(("blade", bool(on)))
        self.state.blade_engaged = bool(on)
        return {"status": "ok"}

    async def emergency_stop(self):
        self.calls.append(("estop",))
        return {"status": "emergency_stop"}

    async def safe_stop(self, source: str = "navigation"):
        self.calls.append(("safe_stop", source))
        return []

    async def hold_command_in_force(self):
        self.calls.append(("hold_in_force",))
        return None

    def engine_evidence_age_s(self):
        return None  # never judged: the real one is in test_mission_guards.py


async def _fed_nav(monkeypatch, tractor, guard) -> NavigationService:
    monkeypatch.setattr("backend.src.services.tractor_service.get_tractor_service", lambda: tractor)
    monkeypatch.setattr(
        "backend.src.services.mission_service.get_mission_service",
        lambda: SimpleNamespace(missions={}, mission_statuses={}),
    )
    nav = NavigationService()
    nav._clock = lambda: 100.0  # frozen: the fix below never goes stale
    nav.blade_reengage_delay_s = 0.0
    await _feed(nav, 40.0, -83.0)
    nav.attach_obstacle_guard(guard)
    return nav


async def _feed(nav, lat, lon) -> None:
    await nav.update_navigation_state(
        SensorData(
            gps=GpsReading(
                latitude=lat,
                longitude=lon,
                accuracy=0.02,
                rtk_status="RTK_FIXED",
                correction_age_s=1.0,
            ),
            imu=ImuReading(yaw=0.0),
        )
    )


async def test_a_mission_leg_holds_for_an_obstacle_then_drives_capped_when_it_clears(monkeypatch):
    guard, clock = make_guard()
    settle(guard, clock, left=0.9, right=0.9)  # something 0.9 m ahead: slow, not stop
    nav: NavigationService | None = None
    applies = 0

    def script(tractor) -> None:
        nonlocal applies
        applies += 1
        if applies == 1:
            see(guard, clock, left=0.15)  # an obstacle steps in front
        elif applies == 2:
            asyncio.get_running_loop().create_task(_feed(nav, 40.0009, -83.0))  # arrive

    tractor = _Tractor(script)

    original_stop = NavigationService._stop_platform
    neutral_holds = 0

    async def counting_stop(self):
        nonlocal neutral_holds
        neutral_holds += 1
        if neutral_holds == 3:  # held for a few ticks: the obstacle leaves, the dwell elapses
            see(guard, clock)
            guard.assess()
            clock.t += 2.5
            see(guard, clock, left=0.9, right=0.9)
        await original_stop(self)

    monkeypatch.setattr(NavigationService, "_stop_platform", counting_stop)
    nav = await _fed_nav(monkeypatch, tractor, guard)
    waypoint = MissionWaypoint(lat=40.0009, lon=-83.0, blade_on=True, speed=100)

    await asyncio.wait_for(nav.go_to_waypoint(waypoint), timeout=20)

    applies_at = [i for i, c in enumerate(tractor.calls) if c[0] == "apply"]
    held = tractor.calls[applies_at[0] + 1 : applies_at[1]]
    assert ("blade", False) in held, "the blade is dropped at once during the hold"
    assert held.index(("blade", False)) < held.index(("levers", 0.0, 0.0)), "blade first"
    assert not any(c[0] == "apply" for c in held), "no motion command during the hold"
    cap = guard.model.max_speed_for_range(0.9) / nav.max_speed
    for call in (tractor.calls[i] for i in applies_at):
        assert max(call[1], call[2]) <= cap + 1e-9, "commanded more than the cap allows"
    assert ("estop",) not in tractor.calls  # a hold is not an E-stop


async def test_an_ai_prediction_is_not_applied_during_a_hold_and_is_capped_after(monkeypatch):
    guard, clock = make_guard()
    tractor = _Tractor()
    nav = await _fed_nav(monkeypatch, tractor, guard)
    nav.navigation_state.navigation_mode = NavigationMode.AI
    nav.navigation_state.target_velocity = 1.0
    tractor.state.blade_engaged = True
    go = ActionPrediction(steering=0.0, throttle=1.0, blade=True, confidence=0.95)

    assert await nav.apply_ai_prediction(go) is False  # no data yet: held
    assert ("blade", False) in tractor.calls and not any(c[0] == "apply" for c in tractor.calls)

    settle(guard, clock, left=0.9, right=0.9)
    # The neutral of the hold went through set_speed, which overwrites target_velocity with
    # the commanded 0 (a pre-existing trunk behaviour, reported separately): restore the run's.
    nav.navigation_state.target_velocity = 1.0
    assert await nav.apply_ai_prediction(go) is True
    _kind, left, right, _blade = tractor.calls[-1]
    assert max(left, right) == pytest.approx(guard.assess().lever_cap)


async def test_a_guard_that_raises_is_a_hold_never_a_free_pass(monkeypatch):
    class Broken:
        def assess(self):
            raise RuntimeError("guard bug")

    tractor = _Tractor()
    nav = await _fed_nav(monkeypatch, tractor, Broken())
    nav.navigation_state.navigation_mode = NavigationMode.AI
    nav.navigation_state.target_velocity = 1.0
    go = ActionPrediction(steering=0.0, throttle=1.0, blade=True, confidence=0.95)
    assert await nav.apply_ai_prediction(go) is False
    assert not any(c[0] == "apply" for c in tractor.calls)


async def test_the_monitor_hold_handler_stands_an_autonomous_run_down_and_leaves_manual_alone(
    monkeypatch,
):
    guard, _clock = make_guard()
    tractor = _Tractor()
    nav = await _fed_nav(monkeypatch, tractor, guard)
    tractor.state.blade_engaged = True

    await nav.hold_for_obstacle(guard.assess())  # no run: manual driving is the operator's
    assert tractor.calls == [("hold_in_force",)]  # the tractor's limiter decides (R9)
    assert nav.blade_permit() is None

    nav._mission_driving = True  # a mission leg loop is running
    assert nav.autonomy_active()
    await nav.hold_for_obstacle(guard.assess())
    assert tractor.calls[1:3] == [("blade", False), ("levers", 0.0, 0.0)]
    assert nav.blade_permit().startswith("obstacle stop holds")


def test_without_an_attached_guard_nothing_changes():
    nav = NavigationService()
    gate = nav.obstacle_gate()
    assert not gate.hold and gate.cap_mps is None and nav.blade_permit() is None


# ------------------------------------------------- R9: a command already in force


async def _manual_drive_into_an_obstacle(monkeypatch, *, apply_to_manual: bool):
    """The operator drives by hand (blade on, levers forward, a 10 s hold); someone steps in
    front of the left ToF; one monitor cycle with the real guard, nav handler and tractor."""
    from _tractor_fakes import mowing_tractor

    from backend.src.services import tractor_service as tractor_module

    tractor, chip = mowing_tractor()
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    guard = real_guard(apply_to_manual=apply_to_manual)
    tractor.attach_motion_limiter(guard)
    nav = NavigationService()
    nav.attach_obstacle_guard(guard)
    manager = fake_manager()
    monitor = ObstacleStopMonitor(
        guard,
        lambda: manager,
        hold_handlers=(nav.hold_for_obstacle,),
        triggers=SafetyTriggerManager(),
        autonomy_active=nav.autonomy_active,
    )
    assert not (await monitor.step()).hold  # a clear path
    assert (await tractor.engage_blade(True, source="operator"))["status"] == "ok"
    moved = await tractor.set_levers(0.6, 0.6, source="operator", duration_ms=10_000)
    assert moved["status"] == "ok" and tractor.state.moving
    manager.tof.left_reading.distance = 150
    manager.tof.left_reading.timestamp = datetime.now(UTC)
    assert (await monitor.step()).hold
    return tractor, chip, manager, monitor


async def test_with_apply_to_manual_a_hold_stands_down_the_operator_command_in_force(
    monkeypatch,
):
    """R9: the command in force used to run on until its deadman (10 s here); now the levers
    go neutral and the blade off at once, the state names the hold, and nothing latches."""
    tractor, chip, manager, monitor = await _manual_drive_into_an_obstacle(
        monkeypatch, apply_to_manual=True
    )
    st = tractor.state
    assert (st.left_lever, st.right_lever) == (0.0, 0.0) and not st.blade_engaged
    assert chip.regs[0] == 1500 and chip.regs[2] == 1500, "neutral reached the servo board"
    assert st.interlock_reason.startswith("motion held: ")
    assert not st.emergency_stop_active and st.authorized, "a hold, not an E-stop"

    again = await tractor.set_levers(0.6, 0.6, source="operator")  # the hold still holds
    assert again["limited"] is True and tractor.state.left_lever == 0.0
    assert tractor.state.interlock_reason.startswith("motion held: ")

    manager.tof.left_reading.distance = 2000  # the person steps away
    manager.tof.left_reading.timestamp = datetime.now(UTC)
    assert not (await monitor.step()).hold
    resumed = await tractor.set_levers(0.6, 0.6, source="operator")
    assert resumed["status"] == "ok" and tractor.state.left_lever > 0.0
    assert tractor.state.interlock_reason is None


async def test_without_apply_to_manual_the_operator_command_in_force_runs_on(monkeypatch):
    """The shipped default is unchanged: a person's command is not limited, so it runs on."""
    tractor, _chip, _manager, _monitor = await _manual_drive_into_an_obstacle(
        monkeypatch, apply_to_manual=False
    )
    st = tractor.state
    assert st.left_lever == pytest.approx(0.6) and st.blade_engaged
    assert st.interlock_reason is None and not st.emergency_stop_active
