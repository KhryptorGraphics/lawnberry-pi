"""The Thor link inside the real ``lifespan`` (``main.py``): off by default, on with the flag.

``main.py`` calls two hooks, ``start_thor_link_for_app`` after the tractor safety and the obstacle
monitor and ``stop_thor_link_for_app`` before the park. With the flag off nothing is built; with
it on (SIM, the published key unless one is set) the link talks to a Thor over loopback UDP and is
stopped before the actuators are parked. Skipped until ``main.py`` carries the two hook calls
(the integrator's hunk in the WP3 report).
"""

from __future__ import annotations

import asyncio
import textwrap
from pathlib import Path

import pytest
from _tractor_fakes import alta_heard

import backend.src.main as main
from backend.src.models.thor_link import Downlink, Waypoint, decode_uplink, encode
from backend.src.models.tractor_control import EngineState
from backend.src.services import thor_link_wiring as wiring
from backend.src.services import tractor_service as tractor_module
from backend.src.services.thor_link_wiring import CONFIG_FILE
from backend.src.services.tractor_service import TractorControlService

pytestmark = pytest.mark.skipif(
    not hasattr(main, "start_thor_link_for_app"),
    reason="main.py does not call the Thor link lifespan hooks yet (WP3 main.py hunk)",
)

GOOD_KEY = "cd62c6945fb3dcd8326edb3191758be847b21af784c90a8aa6b789ec6a1bd25b8d6696770ddf6b0c"


class _Stub:
    def __init__(self, *_a, **_k) -> None:
        pass

    async def _noop(self, *_a, **_k):
        return None

    start = stop = initialize = start_streaming = shutdown = startup = _noop

    def set_provider(self, *_a, **_k):
        pass


async def _noop(*_a, **_k):
    return None


def _stub_the_rest_of_the_backend(monkeypatch, tractor, order: list[str]) -> None:
    """Everything but the tractor, its safety wiring, the obstacle monitor and the Thor link."""
    from backend.src.safety import tractor_safety_monitor

    real_monitor = tractor_safety_monitor.TractorSafetyMonitor

    async def no_imu():  # the SIM IMU spikes past the tilt limit now and then
        return None

    async def park():
        order.append("park")

    for name in ("thor_link", "thor_link_error"):
        main.app.state._state.pop(name, None)
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    monkeypatch.setattr(
        tractor_safety_monitor,
        "TractorSafetyMonitor",
        lambda *a, **k: real_monitor(*a, imu_reader=no_imu, **k),
    )
    monkeypatch.setattr(main, "_park_tractor_for_shutdown", park)
    monkeypatch.setattr(main, "GPSDegradationMonitor", _Stub)
    monkeypatch.setattr(main, "HaLowLinkService", _Stub)
    monkeypatch.setattr(main, "camera_service", _Stub())
    monkeypatch.setattr(main, "get_controller_link_service", _Stub)
    monkeypatch.setattr(main, "get_schedule_runner", _Stub)
    monkeypatch.setattr(main, "get_history_recorder", _Stub)
    monkeypatch.setattr(main, "get_teach_service", _Stub)
    monkeypatch.setattr(main.websocket_hub, "start_telemetry_loop", _noop)
    monkeypatch.setattr(main.websocket_hub, "stop_telemetry_loop", _noop)


def _config_dir(tmp_path: Path, body: str | None) -> Path:
    if body is not None:
        (tmp_path / CONFIG_FILE).write_text(textwrap.dedent(body))
    return tmp_path


def _tractor() -> TractorControlService:
    tractor = alta_heard(TractorControlService(config={"enabled": True}))
    tractor.state.engine = EngineState.RUNNING
    return tractor


async def test_lifespan_without_the_flag_has_no_link_and_builds_nothing(monkeypatch, tmp_path):
    def must_not_run(*_a, **_k):
        raise AssertionError("built or looked up with the flag off")

    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(_config_dir(tmp_path, None)))
    monkeypatch.setattr(wiring, "resolve_link_key", must_not_run)
    monkeypatch.setattr(wiring, "ThorLinkService", must_not_run)
    monkeypatch.setattr(wiring, "ThorPlanFollower", must_not_run)
    tractor = _tractor()
    order: list[str] = []
    _stub_the_rest_of_the_backend(monkeypatch, tractor, order)
    async with main.lifespan(main.app):
        assert main.app.state.thor_link is None and main.app.state.thor_link_error is None
        assert main.app.state.tractor_safety.watchdog is not None, "the safety wiring came up"
    assert order == ["park"]


async def test_lifespan_with_the_flag_runs_the_link_and_stops_it_before_the_park(
    monkeypatch, tmp_path
):
    key = bytes.fromhex(GOOD_KEY)
    monkeypatch.setenv("SIM_MODE", "1")
    monkeypatch.setenv("THOR_LINK_KEY", GOOD_KEY)
    monkeypatch.setenv("LAWN_SECRETS_PATH", str(tmp_path / "no-secrets.json"))
    heard: list = []

    class Thor(asyncio.DatagramProtocol):
        def connection_made(self, transport):
            self.transport = transport

        def datagram_received(self, data, addr):
            up = decode_uplink(data, key)
            heard.append(up)
            plan = Downlink(
                sid=up.sid, ack=up.seq, plan_id="life", waypoints=[Waypoint(lat=45.0, lon=-93.0)]
            )
            self.transport.sendto(encode(plan, key), addr)

    loop = asyncio.get_running_loop()
    thor, _ = await loop.create_datagram_endpoint(Thor, local_addr=("127.0.0.1", 0))
    cfg_dir = _config_dir(
        tmp_path,
        f"""
        enabled: true
        thor_host: 127.0.0.1
        thor_port: {thor.get_extra_info("sockname")[1]}
        bind_host: 127.0.0.1
        bind_port: 0
        timeout_s: 0.3
        uplink_hz: 40
        """,
    )
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(cfg_dir))
    tractor = _tractor()
    order: list[str] = []
    _stub_the_rest_of_the_backend(monkeypatch, tractor, order)
    real_stop = wiring.stop_thor_link

    async def recording_stop(runtime):
        order.append("thor_link_stop")
        await real_stop(runtime)

    monkeypatch.setattr(wiring, "stop_thor_link", recording_stop)
    try:
        async with main.lifespan(main.app):
            runtime = main.app.state.thor_link
            assert runtime is not None and main.app.state.thor_link_error is None
            for _ in range(150):
                await asyncio.sleep(0.02)
                if not runtime.link.safe_hold:
                    break
            assert heard and not runtime.link.safe_hold, "Thor and Pi talk through lifespan"
            transport = runtime.link._transport
        assert order == ["thor_link_stop", "park"], "the link stops before the park"
        assert transport.is_closing() and runtime.follower._task.done()
        assert main.app.state.thor_link is None
    finally:
        thor.close()


async def test_lifespan_survives_a_refused_link_and_records_why(monkeypatch, tmp_path):
    monkeypatch.setenv("SIM_MODE", "1")
    cfg_dir = _config_dir(tmp_path, "enabled: true\nthor_host: 127.0.0.1\nbind_port: 0\n")
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(cfg_dir))
    tractor = TractorControlService(config={"enabled": False})  # the platform is off
    _stub_the_rest_of_the_backend(monkeypatch, tractor, [])
    async with main.lifespan(main.app):
        assert main.app.state.thor_link is None
        assert "tractor.enabled" in main.app.state.thor_link_error


async def test_no_safety_monitor_means_no_link_even_with_everything_else_in_place(
    monkeypatch, tmp_path
):
    """If the tractor safety wiring fails there is no tilt/watchdog monitor, and so no link."""
    monkeypatch.setenv("SIM_MODE", "1")
    monkeypatch.setenv("THOR_LINK_KEY", GOOD_KEY)
    monkeypatch.setenv("LAWN_SECRETS_PATH", str(tmp_path / "no-secrets.json"))
    cfg_dir = _config_dir(tmp_path, "enabled: true\nthor_host: 127.0.0.1\nbind_port: 0\n")
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(cfg_dir))
    tractor = _tractor()
    _stub_the_rest_of_the_backend(monkeypatch, tractor, [])

    async def broken_initialize():
        raise RuntimeError("PCA9685 on fire")

    tractor.initialize = broken_initialize
    async with main.lifespan(main.app):
        assert main.app.state.thor_link is None
        assert "safety monitor" in main.app.state.thor_link_error
