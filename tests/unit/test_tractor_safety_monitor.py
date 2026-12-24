"""Unit tests (Constitution Principle VI follow-up): IMU tilt-cutoff + the monitor's
watchdog heartbeat for the tractor platform.

Covers the gap the constitution's v3.0.0 Sync Impact Report named explicitly:
"IMU tilt-cutoff (200ms) and motor-watchdog requirements... are not yet
wired to backend/src/services/tractor_service.py." The tilt-cutoff is
``TractorSafetyMonitor`` (safety/tractor_safety_monitor.py). The monitor feeds only the
watchdog's ``safety_monitor`` source, and only after a completed tilt cycle: its loop turning
no longer vouches for the actuation path (audit N-04; the actuation heartbeat is tested in
test_tractor_actuation_watchdog.py).
"""

from __future__ import annotations

import asyncio
import os

import pytest

os.environ.setdefault("SIM_MODE", "1")

from _tractor_fakes import alta_heard

from backend.src.safety import safety_triggers  # noqa: E402
from backend.src.safety.estop_handler import EstopHandler  # noqa: E402
from backend.src.safety.motor_authorization import MotorAuthorization  # noqa: E402
from backend.src.safety.safety_triggers import SafetyTriggerManager  # noqa: E402
from backend.src.safety.tractor_safety_monitor import TractorSafetyMonitor  # noqa: E402
from backend.src.safety.watchdog import (  # noqa: E402
    ACTUATION_SOURCE,
    SAFETY_MONITOR_SOURCE,
    Watchdog,
)
from backend.src.services.tractor_service import TractorControlService  # noqa: E402


@pytest.fixture(autouse=True)
async def _the_stop_ends_with_the_test():
    """A tilt starts the E-stop in a task of its own, on the process-wide tractor. A test that
    returned first took the event loop from under it: that tractor then had a stop running for
    ever, and every later test that clears an E-stop was refused."""
    yield
    if safety_triggers._safing_tasks:
        await asyncio.wait(set(safety_triggers._safing_tasks), timeout=5)


def _tractor() -> TractorControlService:
    # enabled=False keeps PCA9685/GPIO access in its SIM-safe no-op path.
    return TractorControlService(config={"enabled": False})


def _watchdog(
    on_timeout=None, timeout_ms: int = 1000, sources=(SAFETY_MONITOR_SOURCE,)
) -> Watchdog:
    return Watchdog(
        EstopHandler(MotorAuthorization()),
        timeout_ms=timeout_ms,
        on_timeout=on_timeout,
        required_sources=sources,
    )


class TestWatchdogOnTimeoutCallback:
    """The on_timeout extension to the (contract-tested) single-source Watchdog."""

    @pytest.mark.asyncio
    async def test_on_timeout_callback_invoked_alongside_estop(self):
        called = asyncio.Event()

        async def on_timeout():
            called.set()

        auth = MotorAuthorization()
        auth.authorize()
        estop = EstopHandler(auth)
        wd = Watchdog(estop, timeout_ms=50, on_timeout=on_timeout)

        await wd.start()
        await asyncio.sleep(0.15)
        await wd.stop()

        assert called.is_set(), "on_timeout callback must fire alongside estop.trigger_estop"
        assert not auth.is_enabled(), "existing estop.trigger_estop behavior must be unchanged"

    @pytest.mark.asyncio
    async def test_on_timeout_exception_does_not_crash_the_loop(self):
        async def on_timeout():
            raise RuntimeError("boom")

        auth = MotorAuthorization()
        auth.authorize()
        estop = EstopHandler(auth)
        wd = Watchdog(estop, timeout_ms=50, on_timeout=on_timeout)

        await wd.start()
        await asyncio.sleep(0.15)
        await wd.stop()  # must not raise / hang

        assert not auth.is_enabled()

    @pytest.mark.asyncio
    async def test_heartbeat_prevents_timeout(self):
        called = asyncio.Event()

        async def on_timeout():
            called.set()

        wd = _watchdog(on_timeout=on_timeout, timeout_ms=50)
        await wd.start()
        for _ in range(5):
            await asyncio.sleep(0.02)
            wd.heartbeat(SAFETY_MONITOR_SOURCE)
        await wd.stop()

        assert not called.is_set(), "steady heartbeats must suppress the timeout entirely"


class TestTractorSafetyMonitorTilt:
    @pytest.mark.asyncio
    async def test_tilt_over_threshold_disengages_engaged_blade(self):
        tractor = _tractor()
        tractor.state.blade_engaged = True
        wd = _watchdog()
        triggers = SafetyTriggerManager()

        async def imu_reader():
            return (35.0, 0.0)  # exceeds a 30 deg threshold

        monitor = TractorSafetyMonitor(
            tractor,
            wd,
            tilt_threshold_degrees=30.0,
            trigger_manager=triggers,
            imu_reader=imu_reader,
            poll_interval_s=0.01,
        )

        await monitor.start()
        await asyncio.sleep(0.05)
        await monitor.stop()

        assert tractor.state.blade_engaged is False

    @pytest.mark.asyncio
    async def test_tilt_under_threshold_leaves_blade_alone(self):
        tractor = _tractor()
        tractor.state.blade_engaged = True
        wd = _watchdog()
        triggers = SafetyTriggerManager()

        async def imu_reader():
            return (5.0, 5.0)  # well under a 30 deg threshold

        monitor = TractorSafetyMonitor(
            tractor,
            wd,
            tilt_threshold_degrees=30.0,
            trigger_manager=triggers,
            imu_reader=imu_reader,
            poll_interval_s=0.01,
        )

        await monitor.start()
        await asyncio.sleep(0.05)
        await monitor.stop()

        assert tractor.state.blade_engaged is True

    @pytest.mark.asyncio
    async def test_the_cutoff_is_labelled_a_safety_source_not_the_operator_and_never_gated(self):
        """The capture log must not attribute the tilt cutoff to a person, and the blade-off
        goes through whatever the motion limiter says (a broken one included)."""
        from backend.src.safety.obstacle_stop import MANUAL_SOURCES
        from backend.src.safety.tractor_safety_monitor import TILT_CUTOFF_SOURCE

        class BrokenLimiter:
            def applies_to(self, _source):
                raise RuntimeError("limiter bug")

            def assess(self):
                raise RuntimeError("limiter bug")

        tractor = _tractor()
        tractor.state.blade_engaged = True
        tractor.attach_motion_limiter(BrokenLimiter())
        changes: list[tuple[str, dict, str]] = []
        tractor.on_change = lambda kind, values, source: changes.append((kind, values, source))

        async def imu_reader():
            return (35.0, 0.0)

        monitor = TractorSafetyMonitor(
            tractor,
            None,
            tilt_threshold_degrees=30.0,
            trigger_manager=SafetyTriggerManager(),
            imu_reader=imu_reader,
        )
        await monitor._check_tilt()

        assert tractor.state.blade_engaged is False
        assert changes == [("blade", {"blade": False}, TILT_CUTOFF_SOURCE)]
        assert TILT_CUTOFF_SOURCE == "tilt_cutoff" and TILT_CUTOFF_SOURCE not in MANUAL_SOURCES

    @pytest.mark.asyncio
    async def test_tilt_does_not_reengage_a_blade_the_operator_turned_off(self):
        """Tilt-cutoff only ever turns the blade OFF; recovery must stay manual."""
        tractor = _tractor()
        tractor.state.blade_engaged = False
        wd = _watchdog()
        triggers = SafetyTriggerManager()

        async def imu_reader():
            return (35.0, 0.0)

        monitor = TractorSafetyMonitor(
            tractor,
            wd,
            tilt_threshold_degrees=30.0,
            trigger_manager=triggers,
            imu_reader=imu_reader,
            poll_interval_s=0.01,
        )

        await monitor.start()
        await asyncio.sleep(0.05)
        await monitor.stop()

        assert tractor.state.blade_engaged is False

    @pytest.mark.asyncio
    async def test_missing_imu_reading_does_not_raise_or_trip(self):
        tractor = _tractor()
        tractor.state.blade_engaged = True
        wd = _watchdog()
        triggers = SafetyTriggerManager()

        async def imu_reader():
            return None  # sensor unavailable this tick

        monitor = TractorSafetyMonitor(
            tractor,
            wd,
            tilt_threshold_degrees=30.0,
            trigger_manager=triggers,
            imu_reader=imu_reader,
            poll_interval_s=0.01,
        )

        await monitor.start()
        await asyncio.sleep(0.05)
        await monitor.stop()  # must not raise / hang

        assert tractor.state.blade_engaged is True


class TestTractorSafetyMonitorHeartbeat:
    @pytest.mark.asyncio
    async def test_monitor_running_suppresses_watchdog_timeout(self):
        """The monitor's own tick loop is the heartbeat source: while it runs,
        a watchdog timeout must never fire on its own."""
        timed_out = asyncio.Event()

        async def on_timeout():
            timed_out.set()

        wd = _watchdog(on_timeout=on_timeout, timeout_ms=100)
        tractor = _tractor()
        triggers = SafetyTriggerManager()

        async def imu_reader():
            return (0.0, 0.0)

        monitor = TractorSafetyMonitor(
            tractor,
            wd,
            tilt_threshold_degrees=30.0,
            trigger_manager=triggers,
            imu_reader=imu_reader,
            poll_interval_s=0.01,  # well under the 100ms watchdog timeout
        )

        await wd.start()
        await monitor.start()
        await asyncio.sleep(0.3)
        await wd.stop()  # the watchdog first, as in production: then its feeder
        await monitor.stop()

        assert not timed_out.is_set(), "monitor ticking at 10ms must keep a 100ms watchdog fed"

    @pytest.mark.asyncio
    async def test_monitor_stopped_lets_watchdog_time_out(self):
        """If the monitor task itself dies, nothing feeds the watchdog and it
        must still fire -- this is the actual failure mode being guarded against."""
        timed_out = asyncio.Event()

        async def on_timeout():
            timed_out.set()

        wd = _watchdog(on_timeout=on_timeout, timeout_ms=30)
        await wd.start()
        # No monitor started at all: nothing ever calls wd.heartbeat().
        await asyncio.sleep(0.1)
        await wd.stop()

        assert timed_out.is_set()

    @pytest.mark.asyncio
    async def test_a_failing_tilt_check_is_not_a_heartbeat(self):
        """The tilt check raising every cycle is a dead blade protection. The old monitor
        fed the watchdog regardless (its loop kept turning), so this was silent."""
        timed_out = asyncio.Event()

        async def on_timeout():
            timed_out.set()

        async def broken_imu():
            raise RuntimeError("imu bus error")

        wd = _watchdog(on_timeout=on_timeout, timeout_ms=40)
        monitor = TractorSafetyMonitor(
            _tractor(),
            wd,
            tilt_threshold_degrees=30.0,
            trigger_manager=SafetyTriggerManager(),
            imu_reader=broken_imu,
            poll_interval_s=0.01,
        )
        await wd.start()
        await monitor.start()
        await asyncio.sleep(0.2)
        await monitor.stop()
        await wd.stop()

        assert timed_out.is_set(), "a tilt check that never completes must not keep the dog fed"

    @pytest.mark.asyncio
    async def test_a_hung_tilt_check_trips_and_does_not_hang_shutdown(self):
        timed_out = asyncio.Event()

        async def on_timeout():
            timed_out.set()

        async def hung_imu():
            await asyncio.sleep(3600)

        wd = _watchdog(on_timeout=on_timeout, timeout_ms=40)
        monitor = TractorSafetyMonitor(
            _tractor(),
            wd,
            tilt_threshold_degrees=30.0,
            trigger_manager=SafetyTriggerManager(),
            imu_reader=hung_imu,
            poll_interval_s=0.01,
        )
        await wd.start()
        await monitor.start()
        await asyncio.sleep(0.2)
        assert timed_out.is_set()
        await asyncio.wait_for(monitor.stop(), timeout=3.0)  # cancels the stuck read
        await wd.stop()

    @pytest.mark.asyncio
    async def test_a_ticking_monitor_cannot_vouch_for_the_actuation_path(self):
        """The defect: the monitor loop was the only heartbeat, so a dead command path
        (nobody feeding the actuation source) went unnoticed while the loop turned."""
        timed_out = asyncio.Event()

        async def on_timeout():
            timed_out.set()

        async def imu_reader():
            return (0.0, 0.0)

        wd = _watchdog(
            on_timeout=on_timeout, timeout_ms=60, sources=(ACTUATION_SOURCE, SAFETY_MONITOR_SOURCE)
        )
        monitor = TractorSafetyMonitor(
            _tractor(),
            wd,
            tilt_threshold_degrees=30.0,
            trigger_manager=SafetyTriggerManager(),
            imu_reader=imu_reader,
            poll_interval_s=0.01,
        )
        await wd.start()
        await monitor.start()
        await asyncio.sleep(0.25)
        await monitor.stop()
        await wd.stop()

        assert timed_out.is_set()
        reason = wd.snapshot()["last_trip_reason"]
        assert ACTUATION_SOURCE in reason and SAFETY_MONITOR_SOURCE not in reason

    def test_a_watchdog_that_does_not_require_the_monitor_source_is_refused(self):
        with pytest.raises(ValueError, match=SAFETY_MONITOR_SOURCE):
            TractorSafetyMonitor(
                _tractor(),
                Watchdog(EstopHandler(MotorAuthorization()), timeout_ms=1000),
                tilt_threshold_degrees=30.0,
            )


class TestImuLossIsASafeState:
    """An IMU that stops reading: revoke and stop, no E-stop latch (owner ruling R29).

    The blade must be dropped and motion revoked, but the machine is not latched: an
    absent reading is not evidence of a rollover, and the operator can recover and
    re-authorise once the IMU reads again.
    """

    @staticmethod
    def _enabled_tractor():
        return alta_heard(TractorControlService(config={"enabled": True}))

    @pytest.mark.asyncio
    async def test_a_lost_reading_revokes_and_stops_without_an_estop(self):
        from backend.src.safety.estop_handler import estop_active

        svc = self._enabled_tractor()
        svc.authorize()
        svc.state.blade_engaged = True  # a running PTO, without going through the blade gate

        reading = {"value": (1.0, 0.5)}

        async def imu_reader():
            return reading["value"]

        monitor = TractorSafetyMonitor(
            svc,
            _watchdog(),
            tilt_threshold_degrees=30.0,
            trigger_manager=SafetyTriggerManager(),
            imu_reader=imu_reader,
        )
        await monitor._check_tilt()
        assert svc.state.authorized is True

        reading["value"] = None  # the stream stopped
        await monitor._check_tilt()

        assert svc.state.authorized is False, "authorisation must be revoked on IMU loss"
        assert svc.state.blade_engaged is False, "the blade must be dropped on IMU loss"
        assert svc.state.left_lever == 0.0 and svc.state.right_lever == 0.0
        assert svc.state.throttle == 0.0
        assert estop_active() is False, "IMU loss must not latch the E-stop"

    @pytest.mark.asyncio
    async def test_authorise_is_refused_until_a_reading_returns(self):
        svc = self._enabled_tractor()
        reading = {"value": (0.0, 0.0)}

        async def imu_reader():
            return reading["value"]

        monitor = TractorSafetyMonitor(
            svc,
            _watchdog(),
            tilt_threshold_degrees=30.0,
            trigger_manager=SafetyTriggerManager(),
            imu_reader=imu_reader,
        )
        await monitor._check_tilt()
        reading["value"] = None
        await monitor._check_tilt()

        gates = {item.id: item for item in svc.get_state().interlocks}
        assert gates["imu_reading"].state == "unmet"
        assert "blade_on" in gates["imu_reading"].blocks
        assert "authorize" in gates["imu_reading"].blocks

        refused = svc.authorize()
        assert refused["status"] == "rejected"
        assert "imu" in (refused.get("reason") or "").lower()

        reading["value"] = (0.5, -0.5)  # the stream came back
        await monitor._check_tilt()
        gates = {item.id: item for item in svc.get_state().interlocks}
        assert gates["imu_reading"].state == "met"
        assert svc.authorize()["status"] == "ok"

    @pytest.mark.asyncio
    async def test_silence_before_any_reading_does_not_revoke(self):
        """A monitor that starts with no reading has nothing to revoke; it warns instead."""
        svc = self._enabled_tractor()
        svc.authorize()

        async def imu_reader():
            return None

        monitor = TractorSafetyMonitor(
            svc,
            _watchdog(),
            tilt_threshold_degrees=30.0,
            trigger_manager=SafetyTriggerManager(),
            imu_reader=imu_reader,
        )
        await monitor._check_tilt()
        assert svc.state.authorized is True

    @pytest.mark.asyncio
    async def test_a_disabled_platform_is_not_touched(self):
        """Nothing can be driving on a disabled platform, so there is nothing to stop."""
        svc = TractorControlService(config={"enabled": False})
        reading = {"value": (0.0, 0.0)}

        async def imu_reader():
            return reading["value"]

        monitor = TractorSafetyMonitor(
            svc,
            _watchdog(),
            tilt_threshold_degrees=30.0,
            trigger_manager=SafetyTriggerManager(),
            imu_reader=imu_reader,
        )
        await monitor._check_tilt()
        reading["value"] = None
        await monitor._check_tilt()
        assert svc.enabled is False
