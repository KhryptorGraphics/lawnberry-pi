"""Actuation-path watchdog (finish F08; audit N-04, N-05, WP-P1-08).

The heartbeat the watchdog needs from the actuation path is not "a loop is turning": it is the
tractor's own self-check (``supervise_once``) coming back clean -- the PCA9685 reads back as
running with every channel holding the pulse last written to it, no write fault is outstanding,
an armed command hold has a running deadman, and every stop is confirmed safe. Faults are
injected where they happen: a chip that resets, a bus that fails, a writer that sticks, a loop
that dies, a deadman that hangs. ``FakeChip`` keeps register semantics (a pulse persists until
written again or the chip resets), so a write-only keepalive could not have seen the reset.

SIM_MODE: nothing here touches hardware (the real driver runs on a fake ``smbus2``).
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import time
import types
from types import SimpleNamespace

import pytest
from _tractor_fakes import alta_heard

import backend.src.safety.tractor_safety_monitor as tsm
from backend.src.drivers.actuators.pca9685_driver import (
    PCA9685Driver,
    PCA9685ReadbackError,
    PCA9685UnavailableError,
)
from backend.src.models.tractor_control import EngineState
from backend.src.safety.estop_handler import EstopHandler, estop_active, latch_estop
from backend.src.safety.safety_triggers import SafetyTriggerManager
from backend.src.safety.tractor_safety_monitor import (
    TractorSafetyMonitor,
    start_tractor_safety,
    stop_tractor_safety,
)
from backend.src.safety.watchdog import ACTUATION_SOURCE, SAFETY_MONITOR_SOURCE, Watchdog
from backend.src.services.tractor_service import TractorControlService
from backend.src.services.tractor_supervision import NOT_RUNNING

LEFT, THROTTLE, RIGHT = 0, 1, 2  # default PCA9685 channels


class FakeChip:
    """A PCA9685 stand-in with the trunk driver's read-back contract.

    A pulse persists until it is written again or the chip resets; ``verify_outputs`` compares
    the registers with the last pulse written to each channel. ``stuck`` models the writer
    thread hung in a bus write: the write never lands, and the read-back queued behind it never
    answers.
    """

    def __init__(self) -> None:
        self.regs: dict[int, int] = {}
        self.written: dict[int, int] = {}
        self.write_faults: dict[int, str] = {}
        self.fail_writes = False
        self.fail_reads = False
        self.hang_reads = False
        self.stuck = False
        self.verify_calls = 0

    async def initialize(self) -> None:
        pass

    async def set_pwm_us(self, channel: int, us: int) -> int:
        if self.stuck:
            await asyncio.sleep(3600)
        if self.fail_writes:
            self.write_faults[channel] = "OSError: simulated I2C bus fault"
            raise OSError("simulated I2C bus fault")
        self.regs[channel] = self.written[channel] = us
        self.write_faults.pop(channel, None)
        return us

    async def verify_outputs(self) -> None:
        self.verify_calls += 1
        if self.stuck or self.hang_reads:
            await asyncio.sleep(3600)
        if self.fail_reads:
            raise OSError("simulated I2C read failure")
        for channel, us in self.written.items():
            if self.regs.get(channel) != us:
                raise PCA9685ReadbackError(
                    f"PCA9685 channel {channel} holds {self.regs.get(channel)} but {us} us was "
                    "written"
                )

    def reset(self) -> None:
        """Every channel register lost while MODE1 and PRESCALE still read configured.

        Not the power-on state of a real brown-out (that is R11's set-up again, on the datasheet
        register file below): the generic read-back fault, which the watchdog's stop repairs."""
        self.regs.clear()


async def _tractor(*, interval_ms: int = 20, mowing: bool = False):
    svc = alta_heard(
        TractorControlService(
            config={"enabled": True, "actuation_supervision": {"interval_ms": interval_ms}}
        )
    )
    chip = FakeChip()
    svc._pca9685 = chip
    svc.safing_write_timeout_s = 0.1
    svc.stop_retry_interval_s = 0.05
    await svc.initialize()  # parks levers/throttle: the chip now holds the neutral pulses
    svc.authorize()
    svc.state.engine = EngineState.RUNNING  # skip the crank
    if mowing:
        assert (await svc.engage_blade(True))["status"] == "ok"
        assert (await svc.set_levers(0.6, 0.6, duration_ms=2000))["status"] == "ok"
    return svc, chip


async def _flat_imu():
    return (0.0, 0.0)


def _gate(svc, gid: str):
    return next(item for item in svc.get_state().interlocks if item.id == gid)


@contextlib.asynccontextmanager
async def running(*, timeout_ms: int = 200, retrip_s: float = 0.05):
    """The production wiring on small windows: two-source watchdog + self-check + tilt monitor."""
    svc, chip = await _tractor(mowing=True)
    events: list[tuple[str, str]] = []
    svc.on_change = lambda kind, values, source: events.append((kind, source))

    async def watchdog_stop():
        return await svc.emergency_stop("watchdog")

    wd = Watchdog(
        EstopHandler(svc),
        timeout_ms=timeout_ms,
        on_timeout=watchdog_stop,
        required_sources=(ACTUATION_SOURCE, SAFETY_MONITOR_SOURCE),
        retrip_interval_s=retrip_s,
        poll_interval_s=0.005,
    )
    svc.attach_heartbeat(lambda: wd.heartbeat(ACTUATION_SOURCE))
    monitor = TractorSafetyMonitor(
        svc,
        wd,
        tilt_threshold_degrees=30.0,
        trigger_manager=SafetyTriggerManager(),
        imu_reader=_flat_imu,
        poll_interval_s=0.01,
    )
    await wd.start()
    await svc.start_supervision()
    await monitor.start()
    try:
        yield SimpleNamespace(svc=svc, chip=chip, wd=wd, monitor=monitor, events=events)
    finally:
        await stop_tractor_safety(svc, tsm.TractorSafety(wd, monitor))


# ------------------------------------------------------------ a healthy machine


async def test_a_healthy_machine_is_never_tripped_and_the_self_check_really_ran():
    async with running() as r:
        await asyncio.sleep(0.6)  # three windows
        assert r.wd.trips == 0 and not r.wd.tripped
        assert r.chip.verify_calls >= 15, "the outputs were read back, not assumed"
        state = r.svc.get_state()
        assert state.blade_engaged and state.left_lever == 0.6
        assert r.svc.actuation_fault is None and _gate(r.svc, "actuation_verified").met
        assert not estop_active()


# ----------------------------------------- the faults a loop-liveness beat missed


async def test_a_chip_reset_trips_the_dog_the_stop_rewrites_neutral_and_it_rearms():
    """The channel registers are lost while the loops keep turning: only a read-back sees it."""
    async with running() as r:
        await asyncio.sleep(0.15)
        assert r.wd.trips == 0
        r.chip.reset()
        await asyncio.sleep(0.8)

        assert r.wd.trips >= 1
        s = r.svc.state
        assert s.emergency_stop_active and not s.blade_engaged
        assert s.left_lever == 0.0 and s.right_lever == 0.0
        assert r.chip.regs[LEFT] == 1500 and r.chip.regs[RIGHT] == 1500, "neutral was rewritten"
        assert ("emergency_stop", "watchdog") in r.events, "the stop is labelled the watchdog's"
        assert not r.wd.tripped, "re-armed: the outputs read back correctly again"
        trips = r.wd.trips
        await asyncio.sleep(0.3)
        assert r.wd.trips == trips, "no further stops once verified"
        assert estop_active(), "the latch stays until an operator clears it"


async def test_a_stuck_actuator_writer_trips_the_dog_while_the_event_loop_keeps_beating():
    """The writer thread hangs in a bus write: the event loop and the tilt monitor are fine,
    but the read-back queued behind the write never answers, so the actuation source starves."""
    async with running(timeout_ms=150) as r:
        await asyncio.sleep(0.1)
        assert r.wd.trips == 0
        r.chip.stuck = True
        await asyncio.sleep(0.6)

        assert r.wd.trips >= 1 and r.wd.tripped
        reason = r.wd.snapshot()["last_trip_reason"]
        assert ACTUATION_SOURCE in reason and SAFETY_MONITOR_SOURCE not in reason
        # First the read-back that never answered, then the stop it drove (still queued).
        assert r.svc.actuation_fault is not None
        assert estop_active() and not r.svc.state.blade_engaged, "the PTO relay is GPIO"
        assert _gate(r.svc, "actuation_verified").state == "unmet"


async def test_a_dead_bus_is_stopped_again_and_again_until_the_neutral_lands():
    """A stop whose neutral write fails is repeated (bounded), not tried once."""
    async with running(timeout_ms=150) as r:
        await asyncio.sleep(0.1)
        r.chip.fail_writes = True
        r.chip.fail_reads = True
        await asyncio.sleep(0.8)

        assert r.wd.trips >= 3, "bounded repeats, not a single attempt"
        s = r.svc.state
        assert s.emergency_stop_active and r.wd.tripped
        assert s.left_lever == 0.6, "state follows the outputs: the neutral never landed"
        assert not s.blade_engaged, "the blade relay is GPIO: it does not need the I2C bus"

        r.chip.fail_writes = False
        r.chip.fail_reads = False  # the bus comes back
        await asyncio.sleep(0.5)
        assert r.chip.regs[LEFT] == 1500 and r.chip.regs[RIGHT] == 1500
        assert r.svc.state.left_lever == 0.0
        assert not r.wd.tripped


async def test_an_operator_stop_that_failed_is_finished_by_the_watchdog():
    """Reads work but writes do not: the stop is latched with the levers still forward."""
    async with running(timeout_ms=150) as r:
        r.chip.fail_writes = True
        result = await r.svc.emergency_stop("operator")
        assert result["status"] == "partial"
        assert r.svc.state.left_lever == 0.6
        await asyncio.sleep(0.6)

        assert r.wd.trips >= 2, "an unconfirmed stop is not a heartbeat"
        assert _gate(r.svc, "actuation_verified").state == "unmet"
        r.chip.fail_writes = False
        await asyncio.sleep(0.5)
        assert r.svc.state.left_lever == 0.0 and r.chip.regs[LEFT] == 1500
        assert not r.wd.tripped


async def test_a_dead_actuation_loop_trips_even_while_the_tilt_monitor_keeps_beating():
    async with running(timeout_ms=150) as r:
        await asyncio.sleep(0.1)
        assert r.wd.trips == 0
        await r.svc.stop_supervision()  # the actuation control loop dies
        await asyncio.sleep(0.5)

        assert r.wd.trips >= 1
        reason = r.wd.snapshot()["last_trip_reason"]
        assert ACTUATION_SOURCE in reason and SAFETY_MONITOR_SOURCE not in reason
        assert estop_active() and not r.svc.state.blade_engaged
        assert r.svc.actuation_fault == NOT_RUNNING


# ----------------------------------------------- what withholds the heartbeat


async def test_a_latched_stop_that_has_not_reached_the_safe_state_is_not_a_heartbeat():
    svc, _chip = await _tractor(mowing=True)
    latch_estop("test")  # what every stop sets first, before any output moved
    reason = await svc.supervise_once()
    assert reason is not None and "E-stop is latched but" in reason
    assert "left_lever" in reason and "blade" in reason

    await svc.emergency_stop("operator")  # the outputs reach the safe state
    assert await svc.supervise_once() is None, "verified neutral under a latched stop is healthy"


async def test_a_hold_nobody_will_expire_withholds_the_heartbeat():
    svc, _chip = await _tractor()
    await svc.set_levers(0.5, 0.5, duration_ms=2000)
    assert await svc.supervise_once() is None

    svc._deadman_task.cancel()  # the deadman dies and the hold stays armed
    await asyncio.sleep(0.01)
    reason = await svc.supervise_once()
    assert reason is not None and "deadman task is not running" in reason


async def test_a_deadman_that_hangs_past_its_grace_withholds_the_heartbeat():
    svc, _chip = await _tractor()
    svc.safing_write_timeout_s = 0.05
    svc.supervise_interval_s = 0.02  # grace 0.07 s

    async def stuck():
        await asyncio.sleep(3600)

    svc._expire_due = stuck  # when the hold runs out the deadman hangs
    await svc.set_levers(0.5, 0.5, duration_ms=30)
    await asyncio.sleep(0.2)
    reason = await svc.supervise_once()
    assert reason is not None and "overdue" in reason
    svc._deadman_task.cancel()


async def test_an_outstanding_write_fault_withholds_the_heartbeat_until_a_write_succeeds():
    svc, chip = await _tractor()
    chip.fail_writes = True
    with pytest.raises(OSError):
        await svc.set_levers(0.3, 0.3)
    reason = await svc.supervise_once()
    assert reason is not None and "PCA9685 write failed" in reason

    chip.fail_writes = False
    assert (await svc.set_levers(0.0, 0.0))["status"] == "ok"
    assert await svc.supervise_once() is None


async def test_a_pca9685_that_never_answered_is_not_a_heartbeat_off_sim(monkeypatch):
    """Off SIM a chip that did not come up used to be a silent no-op: never verified now."""
    svc, _chip = await _tractor()
    driver = PCA9685Driver({"address": 0x41})
    monkeypatch.setattr(
        "backend.src.drivers.actuators.pca9685_driver.is_simulation_mode", lambda: False
    )
    svc._pca9685 = driver  # initialize() never confirmed it
    reason = await svc.supervise_once()
    assert reason is not None and "not initialised" in reason
    with pytest.raises(PCA9685UnavailableError):
        await driver.verify_outputs()


async def test_a_hung_readback_times_out_and_the_next_clean_check_clears_it():
    svc, chip = await _tractor()
    svc.safing_write_timeout_s = 0.05
    chip.hang_reads = True
    started = time.monotonic()
    reason = await svc.supervise_once()
    assert reason is not None and "did not answer" in reason
    assert time.monotonic() - started < 1.0

    assert (await svc.set_levers(0.0, 0.0))["status"] == "ok", "neutral is never blocked"
    chip.hang_reads = False
    assert await svc.supervise_once() is None
    assert (await svc.set_levers(0.1, 0.1))["status"] == "ok", "the fault cleared with the check"


async def test_a_crashing_self_check_has_not_passed_and_the_loop_survives():
    svc, _chip = await _tractor()
    calls = 0

    def exploding_beat():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise KeyError("misconfigured watchdog source")

    svc.attach_heartbeat(exploding_beat)
    reason = await svc.supervise_once()
    assert reason is not None and "crashed" in reason and "KeyError" in reason
    assert await svc.supervise_once() is None, "the next cycle recovers"

    await svc.start_supervision()
    await asyncio.sleep(0.1)
    assert svc.supervising
    await svc.stop_supervision()
    assert svc._supervise_task is None


async def test_the_read_back_never_races_a_write_on_the_real_driver(monkeypatch):
    """The read-back runs on the driver's writer thread. A torn 4-byte write (bytes land one
    by one) read from another thread would be a false fault; ordered with the writes it never
    is."""
    monkeypatch.setattr(
        "backend.src.drivers.actuators.pca9685_driver.is_simulation_mode", lambda: False
    )
    regs = bytearray(256)

    class Bus:
        def __init__(self, bus):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def write_byte_data(self, addr, reg, value):
            regs[reg] = value & 0x7F if reg == 0 else value

        def write_i2c_block_data(self, addr, reg, data):
            for i, byte in enumerate(data):
                regs[reg + i] = byte
                time.sleep(0.0005)  # a slow bus: the register is torn meanwhile

        def read_i2c_block_data(self, addr, reg, length):
            return list(regs[reg : reg + length])

    module = types.ModuleType("smbus2")
    module.SMBus = Bus
    monkeypatch.setitem(sys.modules, "smbus2", module)

    svc = alta_heard(TractorControlService(config={"enabled": True}))
    await svc.initialize()
    svc.authorize()

    async def commander():
        for i in range(40):
            level = 0.2 if i % 2 else 0.9
            await svc.set_levers(level, level, duration_ms=2000)

    async def checker():
        out = []
        for _ in range(60):
            out.append(await svc.supervise_once())
            await asyncio.sleep(0.001)
        return out

    _, verdicts = await asyncio.gather(commander(), checker())
    assert all(v is None for v in verdicts), [v for v in verdicts if v]


# --------------------------------------------------------------- the gate


async def test_an_actuation_fault_refuses_motion_but_never_the_safe_direction():
    svc, chip = await _tractor()
    await svc.start_supervision()
    try:
        assert _gate(svc, "actuation_verified").met
        chip.reset()
        await asyncio.sleep(0.1)
        gate = _gate(svc, "actuation_verified")
        assert gate.state == "unmet" and "channel" in gate.detail
        for refused in (
            await svc.set_levers(0.3, 0.3),
            await svc.set_throttle(0.5),
            await svc.engage_blade(True),
            svc.authorize(),
        ):
            assert refused["status"] == "rejected" and "actuation fault" in refused["reason"]
        assert (await svc.set_levers(0.0, 0.0))["status"] == "ok", "neutral is always accepted"
        assert (await svc.engage_blade(False))["status"] == "ok"
    finally:
        await svc.stop_supervision()


async def test_the_gate_is_inactive_until_the_self_check_is_started():
    svc, _chip = await _tractor()
    assert _gate(svc, "actuation_verified").state == "inactive"
    assert (await svc.set_levers(0.3, 0.3))["status"] == "ok"


# ------------------------------------------------- the lifespan wiring (start/stop)


def _flat_monitor(monkeypatch):
    real = tsm.TractorSafetyMonitor
    monkeypatch.setattr(
        tsm, "TractorSafetyMonitor", lambda *a, **k: real(*a, imu_reader=_flat_imu, **k)
    )


async def test_start_tractor_safety_runs_a_two_source_watchdog_fed_by_the_self_check(
    monkeypatch,
):
    svc, chip = await _tractor()
    events: list[tuple[str, str]] = []
    svc.on_change = lambda kind, values, source: events.append((kind, source))
    _flat_monitor(monkeypatch)
    real_watchdog = tsm.Watchdog
    monkeypatch.setattr(
        tsm, "Watchdog", lambda *a, **k: real_watchdog(*a, **{**k, "retrip_interval_s": 0.05})
    )

    safety = await start_tractor_safety(svc, watchdog_timeout_ms=150, tilt_threshold_degrees=30)
    try:
        wd = safety.watchdog
        assert wd.required_sources == (ACTUATION_SOURCE, SAFETY_MONITOR_SOURCE)
        await asyncio.sleep(0.4)
        assert wd.running and wd.trips == 0, wd.snapshot()
        assert svc.supervising and safety.monitor is not None

        chip.reset()  # the channel registers are lost
        await asyncio.sleep(0.8)
        assert wd.trips >= 1 and estop_active()
        assert ("emergency_stop", "watchdog") in events
        assert chip.regs[LEFT] == 1500
    finally:
        await stop_tractor_safety(svc, safety)
    assert not wd.running and not svc.supervising, "teardown stops the watchdog and the loop"


async def test_start_tractor_safety_fails_closed_when_the_wiring_cannot_start(monkeypatch):
    svc, chip = await _tractor(mowing=True)

    class Broken:
        def __init__(self, *a, **k):
            raise RuntimeError("tilt monitor wiring broke")

    monkeypatch.setattr(tsm, "TractorSafetyMonitor", Broken)

    safety = await start_tractor_safety(svc, watchdog_timeout_ms=150, tilt_threshold_degrees=30)

    # N-05: the actuation API used to stay live with no watchdog and no tilt monitor.
    assert safety.watchdog is None and safety.monitor is None and not svc.supervising
    assert estop_active() and not svc.state.authorized
    assert chip.regs[LEFT] == 1500 and not svc.state.blade_engaged
    assert svc.actuation_fault == NOT_RUNNING
    cleared = await svc.clear_emergency()  # the latch may be cleared ...
    assert cleared["status"] == "ok"
    refused = svc.authorize()  # ... but nothing moves again until the backend restarts
    assert refused["status"] == "rejected" and NOT_RUNNING in refused["reason"]


async def test_a_watchdog_window_shorter_than_three_self_check_periods_fails_closed():
    """It would trip a healthy machine on every cycle: refuse to run, fail closed."""
    svc, _chip = await _tractor(interval_ms=1000)
    safety = await start_tractor_safety(svc, watchdog_timeout_ms=1000, tilt_threshold_degrees=30)
    assert safety.watchdog is None and estop_active() and not svc.supervising
    assert _gate(svc, "actuation_verified").state == "unmet"


@pytest.mark.parametrize("yields", range(0, 8))
async def test_stopping_supervision_always_terminates_whatever_it_is_awaiting(yields):
    """Cancelling the loop at any early await must end it (py3.11 ``wait_for`` absorbs a cancel).

    The loop is stopped after ``yields`` event-loop turns, which lands the cancel inside the
    read-back and the sleep in turn.
    """
    tractor = alta_heard(TractorControlService(config={"enabled": True}))
    await tractor.start_supervision()
    for _ in range(yields):
        await asyncio.sleep(0)
    started = time.monotonic()
    await asyncio.wait_for(tractor.stop_supervision(), timeout=10)
    assert time.monotonic() - started < 3.0
    assert tractor._supervise_task is None


# ------------------------------------------------------- R11: a brown-out of the servo board


async def test_a_brown_out_is_set_up_again_and_the_estop_stays_latched_until_the_operator(
    monkeypatch,
):
    """R11: the board loses power while mowing. The self-check reads the power-on registers,
    latches the E-stop, sets the chip up again and writes it safe. Nothing moves again until an
    operator clears the stop and authorises, and no backend restart is needed (before: the chip
    stayed asleep, every read-back failed, and authorise was refused until a restart)."""
    from pca9685_chip import Chip, install

    from backend.src.safety.estop_handler import latch_reason
    from backend.src.services.tractor_supervision import BROWNOUT_SOURCE

    monkeypatch.setattr(
        "backend.src.drivers.actuators.pca9685_driver.is_simulation_mode", lambda: False
    )
    chip = Chip()
    install(monkeypatch, chip)
    svc = alta_heard(TractorControlService(config={"enabled": True}))
    await svc.initialize()  # the real driver sets the chip up and parks every servo
    beats: list[int] = []
    svc.attach_heartbeat(lambda: beats.append(1))
    svc.authorize()
    svc.state.engine = EngineState.RUNNING
    assert (await svc.engage_blade(True))["status"] == "ok"
    assert (await svc.set_levers(0.6, 0.6, duration_ms=2000))["status"] == "ok"
    assert await svc.supervise_once() is None and beats == [1]

    chip.power_on()  # the brown-out
    reason = await svc.supervise_once()
    assert reason is not None and "brown-out" in reason and beats == [1], "no heartbeat"
    assert estop_active() and latch_reason() == BROWNOUT_SOURCE
    st = svc.state
    assert (st.left_lever, st.right_lever, st.throttle) == (0.0, 0.0, 0.0)
    assert not st.blade_engaged and not st.authorized
    assert chip.running() and chip.regs[0xFE] == 0x79, "the chip was set up again"
    assert chip.pulse_ticks(LEFT) == 307 and chip.pulse_ticks(RIGHT) == 307, "levers neutral"
    assert chip.pulse_ticks(THROTTLE) == 205, "throttle idle"

    assert await svc.supervise_once() is None and beats == [1, 1], "verified on the next cycle"
    assert estop_active(), "a power dip never resumes motion by itself"
    assert (await svc.set_levers(0.3, 0.3))["status"] == "rejected"
    assert (await svc.clear_emergency())["status"] == "ok"
    assert (await svc.set_levers(0.3, 0.3))["status"] == "rejected", "a clear never authorises"
    assert svc.authorize()["status"] == "ok"
    assert (await svc.set_levers(0.3, 0.3))["status"] == "ok"
    assert await svc.supervise_once() is None, "driving again without a backend restart"
