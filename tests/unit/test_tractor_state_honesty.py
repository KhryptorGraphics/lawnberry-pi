"""TractorState reports what the service enforces and what it cannot know.

Interlocks come from the code that refuses the commands; tilt is never a
made-up 0.0; a tap on the starter does not mark the engine running; and every
state change moves ``last_updated``.
"""

from __future__ import annotations

import logging
import os

import pytest

os.environ.setdefault("SIM_MODE", "1")

from backend.src.models.tractor_control import EngineState, TiltStatus  # noqa: E402
from backend.src.safety.estop_handler import EstopHandler  # noqa: E402
from backend.src.safety.motor_authorization import MotorAuthorization  # noqa: E402
from backend.src.safety.safety_triggers import SafetyTriggerManager  # noqa: E402
from backend.src.safety.tractor_safety_monitor import TractorSafetyMonitor  # noqa: E402
from backend.src.safety.watchdog import SAFETY_MONITOR_SOURCE, Watchdog  # noqa: E402
from backend.src.services.tractor_service import TractorControlService  # noqa: E402


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _svc(**cfg) -> tuple[TractorControlService, FakeClock]:
    svc = TractorControlService(config={"enabled": True, **cfg})
    clock = FakeClock()
    svc._clock = clock
    return svc, clock


def _by_id(svc: TractorControlService) -> dict:
    return {i.id: i for i in svc.get_state().interlocks}


def _blocked(svc: TractorControlService, command: str) -> bool:
    return any(command in i.blocks and i.state == "unmet" for i in svc.get_state().interlocks)


# ------------------------------- interlocks -------------------------------


def test_interlock_list_names_what_the_service_enforces():
    svc, _ = _svc()
    items = _by_id(svc)
    assert set(items) == {
        "platform_enabled",
        "estop_clear",
        "authorized",
        "blade_off",
        "obstacle",
        "interlock_state",
        "levers_neutral",
        "crank_rest",
        "engine_running",
        "not_reversing",
        "tilt",
        "imu_reading",
        "tilt_verified",
        "stop_confirmed",
        "relay_pins",
        "servo_bus",
        "actuation_verified",
        "blade_permit",
        "attested",
    }
    for item in items.values():
        assert item.label and item.detail
        assert item.met is (item.state == "met")
    # Authorisation gates motion too (a lever off neutral, throttle above idle).
    assert items["authorized"].blocks == ["levers", "throttle", "blade_on", "starter"]
    assert "levers" in items["estop_clear"].blocks and "throttle" in items["estop_clear"].blocks


async def _arrange_fresh(svc, clock):
    pass


async def _arrange_authorized(svc, clock):
    svc.authorize()


async def _arrange_engine_marked(svc, clock):
    svc.authorize()
    svc.state.engine = EngineState.RUNNING


async def _arrange_reversing(svc, clock):
    await _arrange_engine_marked(svc, clock)
    await svc.set_levers(-0.5, -0.5)


async def _arrange_blade_on(svc, clock):
    await _arrange_engine_marked(svc, clock)
    await svc.engage_blade(True)


async def _arrange_resting(svc, clock):
    svc.authorize()
    await svc.start_crank()
    clock.t += 1.0
    svc.stop_crank()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arrange",
    [
        _arrange_fresh,
        _arrange_authorized,
        _arrange_engine_marked,
        _arrange_reversing,
        _arrange_blade_on,
        _arrange_resting,
    ],
)
@pytest.mark.parametrize("command", ["blade_on", "starter"])
async def test_a_command_is_refused_exactly_when_the_list_says_so(arrange, command):
    svc, clock = _svc()
    await arrange(svc, clock)
    predicted = _blocked(svc, command)
    if command == "blade_on":
        result = await svc.engage_blade(True)
    else:
        result = await svc.start_crank()
        svc.stop_crank()
    assert (result["status"] == "rejected") is predicted, result


@pytest.mark.asyncio
async def test_refusal_strings_are_unchanged():
    svc, _ = _svc()
    assert (await svc.engage_blade(True))["reason"] == "motors not authorized"
    svc.authorize()
    assert (await svc.engage_blade(True))["reason"] == "engine must be running to engage blade"
    await svc.set_levers(0.4, 0.0)
    assert (await svc.start_crank())["reason"] == "drive levers must be neutral to start"


def test_an_interlock_switched_off_in_config_blocks_nothing():
    svc, _ = _svc(interlocks={"require_engine_running_for_blade": False})
    item = _by_id(svc)["engine_running"]
    assert item.state == "inactive" and item.met is False and item.blocks == []


def test_platform_disabled_is_an_unmet_interlock():
    svc = TractorControlService(config={"enabled": False})
    item = _by_id(svc)["platform_enabled"]
    assert item.state == "unmet" and "starter" in item.blocks and "levers" in item.blocks


# ---------------------------------- tilt ----------------------------------


def test_tilt_without_a_monitor_is_unavailable_never_zero(monkeypatch):
    from backend.src.services.websocket_hub import websocket_hub

    monkeypatch.setattr(websocket_hub, "_sensor_manager", None)  # no IMU reading anywhere
    svc, _ = _svc()
    svc.tilt_limit_deg = 30.0
    st = svc.get_state()
    assert st.tilt.source == "unavailable"
    assert st.tilt.roll_deg is None and st.tilt.pitch_deg is None
    assert st.tilt.limit_deg == 30.0
    assert st.tilt_protection_active is False
    item = _by_id(svc)["tilt"]
    assert item.state == "inactive" and item.met is False and item.blocks == []
    assert "tilt sensor not reading" in item.detail and "tilt protection inactive" in item.detail


def _monitor(svc, reader) -> TractorSafetyMonitor:
    watchdog = Watchdog(
        EstopHandler(MotorAuthorization()),
        timeout_ms=1000,
        required_sources=(SAFETY_MONITOR_SOURCE,),
    )
    return TractorSafetyMonitor(
        svc,
        watchdog,
        tilt_threshold_degrees=30.0,
        trigger_manager=SafetyTriggerManager(),
        imu_reader=reader,
    )


@pytest.mark.asyncio
async def test_tilt_with_a_reading_is_reported_with_its_source():
    svc, _ = _svc()

    async def reader():
        return 4.0, -2.5

    monitor = _monitor(svc, reader)
    await monitor._check_tilt()
    st = svc.get_state()
    assert st.tilt.source == "simulated"  # SIM_MODE=1
    assert (st.tilt.roll_deg, st.tilt.pitch_deg, st.tilt.limit_deg) == (4.0, -2.5, 30.0)
    assert st.tilt_protection_active is True
    assert _by_id(svc)["tilt"].state == "met"


@pytest.mark.asyncio
async def test_missing_tilt_is_warned_once_and_reported_inactive(caplog):
    svc, _ = _svc()

    async def reader():
        return None

    monitor = _monitor(svc, reader)
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            await monitor._check_tilt()
    warnings = [r for r in caplog.records if "tilt protection" in r.getMessage().lower()]
    assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING
    st = svc.get_state()
    assert st.tilt.source == "unavailable" and st.tilt.roll_deg is None
    assert st.tilt.limit_deg == 30.0 and st.tilt_protection_active is False


@pytest.mark.asyncio
async def test_a_tilt_reading_that_stops_arriving_goes_stale():
    svc, _ = _svc()
    readings = [(1.0, 1.0)]

    async def reader():
        return readings[0]

    monitor = _monitor(svc, reader)
    now = [100.0]
    monitor._clock = lambda: now[0]
    await monitor._check_tilt()
    assert svc.get_state().tilt_protection_active is True
    readings[0] = None
    await monitor._check_tilt()
    now[0] += 5.0
    st = svc.get_state()
    assert st.tilt_protection_active is False and st.tilt.roll_deg is None


@pytest.mark.asyncio
async def test_bno085_off_sim_returns_no_reading(monkeypatch):
    from backend.src.drivers.sensors import bno085_driver

    monkeypatch.setenv("SIM_MODE", "0")
    monkeypatch.setattr(bno085_driver, "is_simulation_mode", lambda: False)
    driver = bno085_driver.BNO085Driver({})
    await driver.initialize()
    assert await driver.read_orientation() is None


# --------------------------------- starter ---------------------------------


@pytest.mark.asyncio
async def test_a_tap_does_not_mark_the_engine_running():
    svc, clock = _svc()
    svc.authorize()
    await svc.start_crank()
    assert svc.get_state().engine_state == "cranking"
    clock.t += 0.2
    out = svc.stop_crank()
    st = svc.get_state()
    assert out["crank_end_reason"] == "too_short" and st.crank_end_reason == "too_short"
    assert st.engine == EngineState.OFF and st.engine_running is False
    assert st.engine_state == "off"


@pytest.mark.asyncio
async def test_a_real_crank_released_is_assumed_running_not_known():
    svc, clock = _svc()
    svc.authorize()
    await svc.start_crank()
    clock.t += 0.5
    svc.stop_crank()
    st = svc.get_state()
    assert st.crank_end_reason == "released"
    assert st.engine_state == "assumed_running" and st.engine_running is True
    assert st.engine_run_sensor is False and st.engine_kill_output is False


@pytest.mark.asyncio
async def test_min_crank_time_comes_from_config():
    svc, clock = _svc(relays={"starter": {"min_crank_s": 2.0}})
    svc.authorize()
    await svc.start_crank()
    clock.t += 1.5
    svc.stop_crank()
    assert svc.get_state().crank_end_reason == "too_short"
    assert svc.get_state().min_crank_s == 2.0


@pytest.mark.asyncio
async def test_revoke_and_shutdown_have_their_own_end_reasons():
    svc, clock = _svc()
    svc.authorize()
    await svc.start_crank()
    clock.t += 1.0
    svc.revoke()
    assert svc.get_state().crank_end_reason == "revoked"
    assert svc.get_state().engine == EngineState.OFF

    clock.t += 60.0
    svc.authorize()
    await svc.start_crank()
    clock.t += 1.0
    await svc.park()
    assert svc.get_state().crank_end_reason == "shutdown"
    assert svc.get_state().engine == EngineState.OFF


@pytest.mark.asyncio
async def test_starter_limits_and_rest_are_in_state():
    svc, clock = _svc()
    svc.authorize()
    st = svc.get_state()
    assert (st.max_crank_s, st.keepalive_timeout_s, st.rest_s) == (5.0, 0.6, 10.0)
    assert st.min_crank_s == 0.5 and st.rest_remaining_s == 0.0
    await svc.start_crank()
    clock.t += 1.0
    svc.stop_crank()
    clock.t += 4.0
    assert svc.get_state().rest_remaining_s == 6.0
    assert _by_id(svc)["crank_rest"].state == "unmet"
    clock.t += 6.0
    assert svc.get_state().rest_remaining_s == 0.0


@pytest.mark.asyncio
async def test_stop_engine_says_only_the_mark_changed():
    svc, _ = _svc()
    svc.state.engine = EngineState.RUNNING
    out = await svc.stop_engine()
    assert out["status"] == "ok" and out["engine"] == "off"
    assert out["engine_kill_output"] is False
    assert "only the software" in out["detail"].lower()


# ------------------------------- last_updated -------------------------------


@pytest.mark.asyncio
async def test_last_updated_moves_on_every_state_change():
    svc, clock = _svc()
    seen = svc.get_state().last_updated

    def moved() -> bool:
        nonlocal seen
        now = svc.get_state().last_updated
        changed = now > seen
        seen = now
        return changed

    assert not moved()  # a read alone changes nothing
    svc.authorize()
    assert moved()
    svc.revoke()
    assert moved()
    svc.authorize()
    await svc.start_crank()
    assert moved()
    clock.t += 0.3  # crank_elapsed_s changed
    assert moved()
    svc.stop_crank()
    assert moved()
    clock.t += 60.0  # rested: rest_remaining_s reached 0
    assert moved()
    assert not moved()

    # The levers reach neutral after the relays: the stamp must follow the last write.
    svc.authorize()
    await svc.set_levers(0.5, 0.5)
    stamps: list = []
    original = svc._apply_servo

    async def spy(actuator, value, field):
        await original(actuator, value, field)
        stamps.append(svc._state.last_updated)

    svc._apply_servo = spy
    await svc.park()
    assert svc.get_state().last_updated > stamps[-1]
    svc._apply_servo = original
    moved()

    # A change that no tractor call made: the tilt view and its interlock.
    svc.tilt_provider = lambda: TiltStatus(
        source="simulated", roll_deg=1.0, pitch_deg=0.0, limit_deg=30.0, tilt_protection_active=True
    )
    assert moved()
    assert not moved()
    svc.tilt_provider = None  # the reading went away
    assert moved()


# ------------------- review 2, item 9: read-outs that agree -------------------


async def test_the_default_imu_reader_reads_the_sim_imu():
    """It imported the hub MODULE, which has no sensor manager, and always returned None."""
    from backend.src.safety.tractor_safety_monitor import _default_imu_reader

    reading = await _default_imu_reader()
    assert reading is not None and all(isinstance(v, float) for v in reading)


def test_tilt_agrees_with_telemetry_when_no_monitor_runs(monkeypatch):
    from types import SimpleNamespace

    from backend.src.services.websocket_hub import websocket_hub

    imu = SimpleNamespace(last_reading=SimpleNamespace(roll=3.5, pitch=-2.0, yaw=10.0))
    monkeypatch.setattr(websocket_hub, "_sensor_manager", SimpleNamespace(imu=imu))
    svc, _ = _svc()
    tilt = svc.get_state().tilt
    assert (tilt.source, tilt.roll_deg, tilt.pitch_deg) == ("simulated", 3.5, -2.0)
    assert tilt.tilt_protection_active is False and "inactive" in tilt.detail

    monkeypatch.setenv("SIM_MODE", "0")  # off SIM, unmonitored: unavailable, never a value
    tilt = svc.get_state().tilt
    assert tilt.source == "unavailable" and tilt.roll_deg is None
    # ... and it says the IMU reads but nothing acts on it, not that the sensor is silent
    assert "IMU reads" in tilt.detail and "tilt protection inactive" in tilt.detail
    assert "not reading" not in tilt.detail
    item = next(i for i in svc.get_state().interlocks if i.id == "tilt")
    assert item.state == "inactive" and item.detail == tilt.detail  # the same reason, in both


async def test_stream_metadata_status_stamp_and_camera_state_are_honest(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    import httpx

    from backend.src.main import app
    from backend.src.services import camera_ipc_client
    from backend.src.services.websocket_hub import websocket_hub

    monkeypatch.setattr(camera_ipc_client, "SOCKET_PATH", "/nonexistent/lawnberry-camera.sock")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        monkeypatch.setattr(websocket_hub, "_sensor_manager", None)
        meta = (await client.get("/api/v2/telemetry/stream")).json()["items"][0]["metadata"]
        assert meta["rtk_fix"] is None and meta["rtk_status_message"] is None
        assert meta["orientation"] == {"type": "euler", "roll": None, "pitch": None, "yaw": None}

        manager = SimpleNamespace(
            gps=SimpleNamespace(last_reading=SimpleNamespace(rtk_status="RTK_FIXED")),
            imu=SimpleNamespace(last_reading=SimpleNamespace(roll=1.0, pitch=2.0, yaw=3.0)),
        )
        monkeypatch.setattr(websocket_hub, "_sensor_manager", manager)
        meta = (await client.get("/api/v2/telemetry/stream")).json()["items"][0]["metadata"]
        assert meta["rtk_fix"] == "fixed" and meta["rtk_fallback_reason"] is None
        assert meta["orientation"] == {"type": "euler", "roll": 1.0, "pitch": 2.0, "yaw": 3.0}

        first = (await client.get("/api/v2/dashboard/status")).json()["last_updated"]
        await asyncio.sleep(0.01)
        assert (await client.get("/api/v2/dashboard/status")).json()["last_updated"] > first

        camera = await client.get("/api/v2/camera/status")
        assert camera.status_code == 200
        assert camera.json() == {
            "status": "unavailable",
            "available": False,
            "detail": "The camera service is not running or cannot be reached.",
        }
        assert "Errno" not in camera.text
