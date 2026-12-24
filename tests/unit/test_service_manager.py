"""The backend tells systemd that it started and that its event loop turns; the unit acts on it."""

from __future__ import annotations

import asyncio
import re
import socket
import time
from pathlib import Path

import pytest
import yaml
from _tractor_fakes import alta_heard

from backend.src.core import service_manager
from backend.src.services import tractor_service as tractor_module
from backend.src.services.tractor_service import TractorControlService

ROOT = Path(__file__).resolve().parents[2]
UNIT_LIMIT = "600000"
IDLE_LIMIT = "60000000"


class Manager:
    """The socket systemd listens on."""

    def __init__(self, path: Path) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.bind(str(path))
        self.sock.setblocking(False)

    def heard(self) -> list[str]:
        out = []
        while True:
            try:
                out.append(self.sock.recv(4096).decode())
            except BlockingIOError:
                return out


@pytest.fixture
def manager(tmp_path, monkeypatch):
    made = Manager(tmp_path / "notify")
    monkeypatch.setenv("NOTIFY_SOCKET", str(tmp_path / "notify"))
    monkeypatch.setenv("WATCHDOG_USEC", UNIT_LIMIT)
    yield made
    made.sock.close()


@pytest.fixture
def tractor(monkeypatch) -> TractorControlService:
    made = alta_heard(TractorControlService(config={"enabled": True}))
    monkeypatch.setattr(tractor_module, "_tractor_service", made)
    return made


@pytest.fixture
def app(monkeypatch):
    """The real app without its telemetry loop, which these tests do not need: its stop waits for
    ever when its one cancel is lost, as happens in a run this short."""
    from backend.src import main

    async def not_started() -> None:
        pass

    monkeypatch.setattr(main.websocket_hub, "start_telemetry_loop", not_started)
    return main.app


async def beats(manager: Manager, enough) -> list[str]:
    """What systemd hears from now on, until ``enough`` of it; a loaded host may take seconds."""
    manager.heard()
    got: list[str] = []
    deadline = time.monotonic() + 10
    while not enough(got):
        assert time.monotonic() < deadline, got
        await asyncio.sleep(0.02)
        got += manager.heard()
    assert all(message.startswith("WATCHDOG=1") for message in got)
    return got


async def asks_for(manager: Manager, limit: str) -> None:
    got = await beats(manager, lambda got: any("USEC" in message for message in got))
    assert re.findall(r"WATCHDOG_USEC=(\d+)", "\n".join(got)) == [limit]


async def asks_for_nothing_new(manager: Manager) -> None:
    assert set(await beats(manager, lambda got: len(got) >= 2)) == {"WATCHDOG=1"}


async def test_ready_comes_after_the_start_up_and_beats_follow_until_the_end(app, manager, tractor):
    async with app.router.lifespan_context(app):
        assert tractor.initialized
        assert manager.heard()[0] == "READY=1"
        await beats(manager, lambda got: len(got) >= 3)
    await asyncio.sleep(0.25)
    manager.heard()
    await asyncio.sleep(0.25)
    assert manager.heard() == [], "no beat after the shutdown"


async def test_loading_the_sensor_drivers_from_a_cold_disk_does_not_latch_the_stop(
    monkeypatch, tractor
):
    """After a boot that takes longer than the software watchdog's window, on the event loop."""
    from backend.src import main
    from backend.src.safety.estop_handler import estop_active, latch_reason
    from backend.src.services.sensor_manager import SensorManager

    monkeypatch.setattr(main.websocket_hub, "_sensor_manager", None)
    initialize = SensorManager.initialize

    async def from_a_cold_disk(self):
        time.sleep(0.9)
        return await initialize(self)

    monkeypatch.setattr(SensorManager, "initialize", from_a_cold_disk)
    async with main.app.router.lifespan_context(main.app):
        async with asyncio.timeout(20):
            while main.websocket_hub._sensor_manager is None or tractor.actuation_fault:
                await asyncio.sleep(0.02)
        await asyncio.sleep(1.0)
        assert not estop_active(), latch_reason()


async def test_a_blocked_event_loop_sends_no_beat(manager):
    beat = asyncio.create_task(service_manager.beat(lambda: True))
    await asyncio.sleep(0.15)
    manager.heard()
    time.sleep(0.5)  # noqa: ASYNC251 - the fault itself
    assert manager.heard() == []
    beat.cancel()


async def test_the_short_limit_holds_exactly_while_an_output_may_be_off_its_safe_state(
    manager, tractor
):
    from backend.src.main import _outputs_in_use

    beat = asyncio.create_task(service_manager.beat(_outputs_in_use))
    await asks_for(manager, IDLE_LIMIT)
    tractor.state.authorized = True
    await asks_for(manager, UNIT_LIMIT)
    tractor.state.authorized = False
    tractor.blade_pto.set(True)
    await asks_for_nothing_new(manager)
    tractor.blade_pto.set(False)
    await asks_for(manager, IDLE_LIMIT)
    for name in ("left_lever", "right_lever", "throttle"):
        setattr(tractor.state, name, 0.1)
        await asks_for(manager, UNIT_LIMIT)
        setattr(tractor.state, name, 0.0)
        await asks_for(manager, IDLE_LIMIT)
    tractor.enabled = False
    tractor.state.authorized = True
    await asks_for_nothing_new(manager)  # a disabled platform drives nothing
    beat.cancel()


async def test_the_outputs_are_not_driven_without_the_record(app, monkeypatch, tmp_path, tractor):
    from backend.src.safety.estop_handler import estop_active

    monkeypatch.setenv("RUNTIME_DIRECTORY", str(tmp_path / "gone"))
    async with app.router.lifespan_context(app):
        assert not tractor.initialized and estop_active()


def test_outside_systemd_nothing_is_sent(monkeypatch):
    monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
    assert service_manager.notify("READY=1") is False


def test_the_units_limit_never_ends_a_backend_that_the_guard_leaves_alone():
    unit = (ROOT / "systemd" / "lawnberry-backend.service").read_text()
    limit_ms = int(re.search(r"^WatchdogSec=(\d+)ms$", unit, re.MULTILINE).group(1))
    limits = yaml.safe_load((ROOT / "config" / "limits.yaml").read_text())
    assert limits["outputs_guard_timeout_ms"] + 1000 * service_manager.BEAT_S <= limit_ms <= 700


# ---- the outputs guard ---------------------------------------------------------------------------


class Link:
    """A ``GuardLink`` whose guard can be lost."""

    def __init__(self) -> None:
        self.sent: list[bool] = []
        self.lost: str | None = None

    def beat(self, in_use: bool) -> None:
        self.sent.append(in_use)

    def refusal(self) -> str | None:
        return self.lost


async def test_a_guard_lost_while_the_mower_may_move_stops_it_and_authorise_is_refused(
    monkeypatch, tractor
):
    from backend.src.main import _outputs_in_use, _stop_without_guard

    monkeypatch.delenv("WATCHDOG_USEC", raising=False)
    link = Link()
    tractor.attach_outputs_guard(link.refusal)
    beating = asyncio.create_task(service_manager.beat(_outputs_in_use, link, _stop_without_guard))
    link.lost = "the outputs guard does not answer"
    assert tractor.authorize()["status"] == "rejected"
    await asyncio.sleep(0.25)
    assert not tractor.state.emergency_stop_active, "nothing moves: no stop, only a refusal"
    link.lost = None
    assert tractor.authorize()["status"] == "ok"
    assert (await tractor.set_levers(0.5, 0.5, source="operator"))["status"] == "ok"
    await asyncio.sleep(0.15)
    link.lost = "the outputs guard does not answer"
    async with asyncio.timeout(5):
        while tractor.state.left_lever or tractor.state.authorized:
            await asyncio.sleep(0.02)
    assert tractor.state.emergency_stop_active and True in link.sent
    beating.cancel()


async def test_a_simulated_mower_needs_no_guard(app, tractor):
    async with app.router.lifespan_context(app):
        async with asyncio.timeout(5):
            while tractor.actuation_fault is not None:
                await asyncio.sleep(0.02)
