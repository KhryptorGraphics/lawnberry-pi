"""Losing the Alta stops the mower, and a person brings it back (owner ruling R36).

The heartbeat runs through the real link service; its clock and sleep are virtual where the time
is what is tested.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest
from _tractor_fakes import (
    NEUTRAL,
    alta_configured,
    alta_heard,
    mowing_tractor,
    start_mowing,
    wait_until,
)
from fastapi import FastAPI

from backend.src.api.routers import controllers as controllers_router
from backend.src.core.persistence import PersistenceLayer
from backend.src.models.controller_link import ControllerRole, FailoverState
from backend.src.models.mission import MissionWaypoint
from backend.src.safety.estop_handler import estop_active
from backend.src.services import controller_link_service as link_module
from backend.src.services import tractor_service as tractor_module
from backend.src.services.autonomy_service import AutonomyService
from backend.src.services.controller_link_config import (
    DETECTION_LIMIT_MS,
    KEY_ENV,
    link_settings,
    load_controllers_config,
)
from backend.src.services.controller_link_service import ControllerLinkService
from backend.src.services.controller_peer import PeerSupervisor, pack, unpack
from backend.src.services.mission_service import MissionRefused
from backend.src.services.tractor_config import (
    TractorConfigError,
    load_tractor_config,
    validate_tractor_config,
)
from backend.src.services.tractor_service import TractorControlService

KEY = b"k" * 32
FAR = MissionWaypoint(lat=40.01, lon=-75.0, blade_on=True)
IDENTITY = {"hostname": "h", "board_model": None, "version": None, "commit": None}
REAL = {
    "local": {"role": "primary", "address": "127.0.0.1"},
    "peer": {"address": "127.0.0.2"},
    "heartbeat": {"transport": "ethernet", "port": 47000},
}


@pytest.fixture(autouse=True)
def _latch_store(tmp_path, monkeypatch):
    monkeypatch.setattr(link_module, "_latch_store", PersistenceLayer(str(tmp_path / "l.db")))


class Rig:
    """A mower, the Pi's link service and the Alta's side of the heartbeat, on a clock ``ms``."""

    def __init__(
        self, monkeypatch, *, tractor_config: dict | None = None, heartbeat: dict | None = None
    ) -> None:
        self.ms = 0
        self.monkeypatch = monkeypatch
        self.tractor_config = tractor_config
        self.config = {**REAL, "heartbeat": {**REAL["heartbeat"], **(heartbeat or {})}}
        self.alta = PeerSupervisor(ControllerRole.BACKUP, 0xB2, 0)
        self.start_backend()

    def start_backend(self) -> None:
        """A new backend process: a new tractor and a new link session on the same database."""
        self.tractor, self.board = mowing_tractor(config=self.tractor_config)
        self.monkeypatch.setattr(tractor_module, "_tractor_service", self.tractor)
        self.link = ControllerLinkService(
            config=self.config, sim=False, clock_ms=lambda: self.ms, key=KEY, identity=IDENTITY
        )
        self.monkeypatch.setattr(link_module, "_controller_link_service", self.link)
        self.link.attach_transport(self._to_the_alta)
        self.link._task = asyncio.get_running_loop().create_future()  # "running"
        self.link.attach_tractor(self.tractor)

    def _to_the_alta(self, data: bytes) -> None:
        self.alta.receive(unpack(data, KEY), self.ms)

    def hear(self) -> None:
        """One heartbeat each way, the Pi's first."""
        self.link.send_heartbeat()
        self.link.handle_datagram(pack(self.alta.next_heartbeat(self.ms), KEY), "127.0.0.2")

    def restart_the_alta(self) -> None:
        self.alta = PeerSupervisor(ControllerRole.BACKUP, self.alta.boot_id + 1, self.ms)

    async def rearm_on_the_page(self) -> httpx.Response:
        app = FastAPI()
        app.include_router(controllers_router.router, prefix="/api/v2")
        app.dependency_overrides[controllers_router.require_operator_auth] = lambda: None
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as page:
            return await page.post("/api/v2/controllers/rearm", json={"operator_confirmed": True})

    def gate(self):
        return {i.id: i for i in self.tractor.get_state().interlocks}["peer_link"]


async def _mowing(monkeypatch, **kw) -> Rig:
    rig = Rig(monkeypatch, **kw)
    rig.hear()
    assert rig.tractor.authorize()["status"] == "ok"
    await start_mowing(rig.tractor)
    await rig.tractor.set_throttle(0.8)
    return rig


# --------------------------------- the key ---------------------------------


async def test_a_lost_alta_stops_the_mower_and_a_person_must_bring_it_back(monkeypatch):
    rig = await _mowing(monkeypatch)
    rig.tractor.engine_kill.set(True)
    assert rig.gate().state == "met" and rig.link.status().authority == "stop"

    rig.ms += 600
    rig.link.send_heartbeat()  # one cycle of the link's own loop
    await wait_until(lambda: rig.link.status().failover.action_taken == "stopped")

    tractor = rig.tractor
    assert rig.board.regs == NEUTRAL
    assert tractor.blade_pto.state is False and tractor.engine_kill.state is False
    assert tractor.state.authorized is False
    assert not estop_active(), "its own latch holds it, not the E-stop"

    # Lost, then back: authorise stays refused until somebody re-arms the link.
    assert "re-arm" in tractor.authorize()["reason"]
    assert rig.link.rearm(operator_confirmed=True) is False, "still lost"
    rig.ms += 200
    rig.hear()
    assert tractor.authorize()["status"] == "rejected"
    gate = rig.gate()
    assert gate.state == "unmet" and set(gate.blocks) == {
        "levers",
        "throttle",
        "blade_on",
        "authorize",
    }
    assert rig.link.rearm(operator_confirmed=True) is True
    assert tractor.state.authorized is False, "a re-arm authorises nothing by itself"
    assert rig.link.status().failover.action_taken == "none"
    assert tractor.authorize()["status"] == "ok"

    # It acts on the next loss as well.
    rig.ms += 600
    rig.link.send_heartbeat()
    await wait_until(lambda: tractor.state.authorized is False)


async def test_switched_off_it_reports_and_stops_nothing(monkeypatch):
    off = {"interlocks": {"stop_on_peer_loss": False}}
    rig = await _mowing(monkeypatch, tractor_config=off)
    rig.ms += 5000
    rig.link.send_heartbeat()
    await asyncio.sleep(0.05)

    status = rig.link.status()
    assert status.failover.state is FailoverState.FAULT_LATCHED
    assert (status.authority, status.failover.action_taken) == ("observe", "none")
    assert "stop_on_peer_loss" in status.failover.needed_to_act[0]
    state = rig.tractor.state
    assert state.authorized and state.blade_engaged and state.left_lever == 0.6
    gate = rig.gate()
    assert gate.state == "inactive" and gate.blocks == []
    assert "stop_on_peer_loss: false" in gate.detail and "does NOT stop" in gate.detail


@pytest.mark.parametrize("config", [None, {}, {"interlocks": None}, {"interlocks": {}}])
def test_it_is_on_as_shipped_and_when_the_key_is_missing(config):
    config = load_tractor_config() if config is None else config
    assert validate_tractor_config(config).stop_on_peer_loss is True


def test_an_empty_key_is_refused_not_read_as_off():
    with pytest.raises(TractorConfigError, match="stop_on_peer_loss"):
        validate_tractor_config({"interlocks": {"stop_on_peer_loss": None}})


async def test_a_stop_that_does_not_land_is_said_to_be_unconfirmed(monkeypatch):
    rig = await _mowing(monkeypatch)
    rig.board.fail_channels = {0}
    rig.ms += 600
    rig.link.send_heartbeat()
    await wait_until(lambda: rig.tractor.stop_unconfirmed)
    await rig.link._stop_task
    assert rig.link.status().failover.action_taken == "stop_not_confirmed"
    assert rig.tractor.blade_pto.state is False
    rig.tractor._retry_task.cancel()


# ----------------------- no link, no motion (switched on) -----------------------


async def test_authorise_waits_for_a_two_way_heartbeat(monkeypatch):
    rig = Rig(monkeypatch)
    rig.tractor.revoke()
    assert "not heard since this backend started" in rig.tractor.authorize()["reason"]
    rig.link.handle_datagram(pack(rig.alta.next_heartbeat(0), KEY), "127.0.0.2")  # deaf so far
    assert "does not hear this controller yet" in rig.tractor.authorize()["reason"]
    rig.hear()
    assert rig.tractor.authorize()["status"] == "ok"


async def test_a_link_that_does_not_run_refuses_motion(monkeypatch):
    rig = Rig(monkeypatch)
    rig.hear()
    rig.link._task.set_result(None)  # its loop ended
    assert "not running" in rig.tractor.authorize()["reason"]

    rig.tractor._peer_refusal = None  # the backend never started a link
    assert "has not been started" in rig.tractor.authorize()["reason"]


async def test_starting_an_unconfigured_link_still_joins_it_to_the_tractor(monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    rig = Rig(monkeypatch)
    await ControllerLinkService(config={}, sim=False, identity=IDENTITY).start()
    assert "not configured" in rig.tractor.authorize()["reason"]


async def test_a_timing_that_cannot_meet_the_ruling_refuses_motion(monkeypatch):
    rig = Rig(monkeypatch, heartbeat={"period_ms": 250})
    rig.hear()
    assert "R25" in rig.tractor.authorize()["reason"]


async def test_a_latch_from_before_a_restart_refuses_but_does_not_stop_again(monkeypatch):
    link_module._latch_store.save_estop_latch(True, "peer_timeout", row_id=link_module.LATCH_ROW_ID)
    rig = Rig(monkeypatch)
    rig.hear()
    assert "re-arm" in rig.tractor.authorize()["reason"]
    assert rig.link._stop_task is None
    assert rig.link.status().failover.action_taken == "none"


# --------------- each restart ends in the stop and needs a person ---------------


async def test_a_restart_of_the_altas_agent_stops_the_mower_however_quick(monkeypatch):
    """A restart that is over before the 600 ms left the mower running."""
    rig = await _mowing(monkeypatch)
    rig.ms += 100
    rig.restart_the_alta()
    rig.hear()
    await wait_until(lambda: rig.link.status().failover.action_taken == "stopped")
    assert rig.link.status().failover.reason == "peer_session_changed"
    assert rig.board.regs == NEUTRAL and rig.tractor.blade_pto.state is False
    assert "re-arm" in rig.tractor.authorize()["reason"]

    rig.ms += 100
    rig.hear()
    assert (await rig.rearm_on_the_page()).status_code == 200
    assert rig.tractor.authorize()["status"] == "ok"


@pytest.mark.parametrize("down_ms", [100, 12_000])
async def test_a_restart_of_the_pis_backend_needs_a_person_to_rearm(monkeypatch, down_ms):
    rig = await _mowing(monkeypatch)
    rig.hear()
    rig.ms += down_ms
    rig.alta.tick(rig.ms)
    rig.start_backend()
    assert rig.tractor.state.authorized is True, "the rig's own shortcut, not what is tested"
    rig.tractor.revoke()
    assert "not heard since" in rig.tractor.authorize()["reason"]

    rig.hear()
    assert rig.link.status().failover.reason == "peer_reported_fault"
    assert "re-arm" in rig.tractor.authorize()["reason"]
    assert (await rig.rearm_on_the_page()).status_code == 200
    assert rig.tractor.authorize()["status"] == "ok"


@pytest.mark.parametrize("enabled", [False, True])
async def test_the_latch_that_stands_on_the_real_pi_can_be_cleared_from_the_page(
    monkeypatch, enabled
):
    """As on 2026-12-23: ``peer_reported_fault`` in the database, the Alta still latched itself."""
    link_module._latch_store.save_estop_latch(
        True, "peer_reported_fault", row_id=link_module.LATCH_ROW_ID
    )
    rig = Rig(monkeypatch, tractor_config={"enabled": enabled})
    rig.alta.latch("peer_timeout", 0)
    refused = await rig.rearm_on_the_page()
    assert refused.status_code == 409, "not while the Alta is silent"

    rig.hear()
    cleared = await rig.rearm_on_the_page()
    assert cleared.status_code == 200
    assert cleared.json()["failover"]["state"] == "peer_validated"
    rig.ms += 200
    rig.hear()  # the Alta still reports its own latch: that does not latch the Pi again
    assert rig.link.status().failover.state is FailoverState.PEER_VALIDATED
    await rig.link._persist_future
    saved = link_module._latch_store.load_estop_latch(row_id=link_module.LATCH_ROW_ID)
    assert saved["active"] is False, "and a restart stays clear"


async def test_a_mission_ends_in_the_safe_stop(drive_rig, monkeypatch):
    link = ControllerLinkService(config={}, sim=True, identity=IDENTITY)
    link.attach_tractor(drive_rig.tractor)
    await wait_until(lambda: link.motion_refusal() is None)
    mission = await drive_rig.missions.create_mission("m", [FAR])
    await drive_rig.missions.start_mission(mission.id)
    await drive_rig.driving()

    link.sim_peer_silent = True
    await wait_until(lambda: link.status().failover.action_taken == "stopped")
    await drive_rig.bus.assert_safe(0.05)
    status = drive_rig.missions.mission_statuses[mission.id]
    assert status.status == "paused" and drive_rig.tractor.state.authorized is False
    with pytest.raises(MissionRefused, match="not authorised"):
        await drive_rig.missions.resume_mission(mission.id)


# ------------------ every way of starting, while nobody hears the Alta ------------------


async def _refusal(start) -> str | None:
    try:
        await start
    except MissionRefused as exc:
        return str(exc)
    return None


async def _mission(rig) -> str | None:
    mission = await rig.missions.create_mission("m", [FAR])
    return await _refusal(rig.missions.start_mission(mission.id))


async def _autonomy(rig) -> str | None:
    reply = await AutonomyService().start()
    return None if reply["status"] == "started" else reply["detail"]


async def _ai_loop(rig) -> str | None:
    return None if await rig.nav.start_ai_navigation() else rig.nav.ai_start_refusal


async def _return_home(rig) -> str | None:
    return await _refusal(rig.nav.return_home())


async def _caller_leg(rig) -> str | None:  # a Thor plan and the way home drive with these
    near = MissionWaypoint(lat=40.0002, lon=-75.0, speed=50)
    return await rig.nav.drive_caller_leg(near, lambda: False)


@pytest.mark.parametrize("start", [_mission, _autonomy, _ai_loop, _return_home, _caller_leg])
async def test_no_run_starts_without_the_second_controller(drive_rig, monkeypatch, start):
    monkeypatch.setattr(
        "backend.src.services.autonomy_service.mission_plan", lambda zones=None: ([FAR], None)
    )
    tractor = drive_rig.tractor
    link = ControllerLinkService(config=REAL, sim=False, key=KEY, identity=IDENTITY)
    link.attach_transport(lambda data: None)
    link._task = asyncio.get_running_loop().create_future()  # "running", and nobody answers
    link.attach_tractor(tractor)
    tractor.revoke()
    assert "second controller: not heard" in tractor.authorize()["reason"]
    writes = len(drive_rig.bus.writes)
    assert "not authorised" in await start(drive_rig)
    assert len(drive_rig.bus.writes) == writes and tractor.blade_pto.state is False

    alta_heard(tractor)  # the same start, with the Alta there
    assert tractor.authorize()["status"] == "ok"
    assert "authorised" not in (await start(drive_rig) or "")


@pytest.mark.parametrize(
    "command",
    [
        lambda t: t.set_levers(0.5, 0.5),
        lambda t: t.set_throttle(0.5),
        lambda t: t.engage_blade(True),
    ],
    ids=["levers", "throttle", "blade"],
)
async def test_no_command_by_hand_moves_anything_without_it(command):
    """Also not on an authorisation that is still standing."""
    tractor, board = mowing_tractor()
    tractor.attach_peer_link(lambda: "not heard")
    assert tractor.state.authorized is True
    assert (await command(tractor))["reason"] == "second controller: not heard"
    assert board.log == [] and tractor.blade_pto.state is False
    assert (await tractor.set_levers(0.0, 0.0))["status"] == "ok", "neutral is always accepted"


# ------------------- simulation, and a mower without a second controller -------------------


async def test_simulation_has_a_second_controller_of_its_own(monkeypatch):
    """``SIM_MODE=1`` is the setting; a tractor nobody joined to a link refuses there too."""
    tractor = TractorControlService(config={"enabled": True})
    assert tractor.enabled is True and "has not been started" in tractor.authorize()["reason"]
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    link = ControllerLinkService(config={}, identity=IDENTITY)
    await link.start()
    assert link.simulated is True and link.status().authority == "stop"
    await wait_until(lambda: tractor.authorize()["status"] == "ok")

    link.sim_peer_silent = True
    await wait_until(lambda: tractor.get_state().authorized is False)
    link.sim_peer_silent = False
    await wait_until(lambda: link.rearm(operator_confirmed=True))
    assert tractor.authorize()["status"] == "ok"


def _on_the_mower(monkeypatch, interlocks: dict | None = None) -> TractorControlService:
    monkeypatch.setenv("SIM_MODE", "0")
    measured = {"measured_at": "2026-12-23", "measured_by": "test"}
    return TractorControlService(
        config={
            "enabled": True,
            "relays": {"blade_pto": {"gpio": 26}, "engine_kill": {"gpio": 20}},
            "actuators": {n: measured for n in ("left_lever", "right_lever", "throttle")},
            "interlocks": interlocks or {},
        }
    )


def test_without_a_configured_link_the_platform_does_not_enable(monkeypatch):
    for name in ("ROLE", "ADDRESS", "PEER_ADDRESS", "LINK_TRANSPORT", "LINK_PORT", "LINK_KEY"):
        monkeypatch.delenv(f"LAWNBERRY_CONTROLLER_{name}", raising=False)
    tractor = _on_the_mower(monkeypatch)
    assert tractor.configured_enabled is True and tractor.enabled is False
    why = tractor.platform_blocker()
    assert "second controller" in why and "controllers.peer.address" in why and KEY_ENV in why

    alta_configured(monkeypatch)
    assert _on_the_mower(monkeypatch).enabled is True
    monkeypatch.setenv("LAWNBERRY_CONTROLLER_LINK_PERIOD_MS", "250")
    slow = _on_the_mower(monkeypatch)
    assert slow.enabled is False and "R25" in slow.platform_blocker()
    assert _on_the_mower(monkeypatch, {"stop_on_peer_loss": False}).enabled is True


def test_the_shared_key_is_not_in_the_printed_settings(monkeypatch):
    alta_configured(monkeypatch)
    assert "test-key" not in repr(link_settings(load_controllers_config()))


# --------------------------------- detection time ---------------------------------


@pytest.mark.parametrize("since_send_ms", range(0, 200, 10))
async def test_a_loss_is_detected_within_r25_whenever_it_happens(monkeypatch, since_send_ms):
    """The peer was looked at only when a heartbeat was sent, every 200 ms, so a loss right after
    a heartbeat took up to 800 ms. ``since_send_ms`` is the Alta's phase against the Pi's sends."""
    rig = Rig(monkeypatch)
    died_at, detected_at = 1000 + since_send_ms, None
    heartbeats = [t + since_send_ms for t in range(0, 1001, 200)]

    async def sleep(seconds: float) -> None:
        nonlocal detected_at
        until = rig.ms + max(1, round(seconds * 1000))
        while heartbeats and heartbeats[0] <= until:
            rig.ms = heartbeats.pop(0)
            rig.hear()
        rig.ms = until
        if rig.link._sup.state is FailoverState.FAULT_LATCHED:
            raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(link_module.asyncio, "sleep", sleep)
        with pytest.raises(asyncio.CancelledError):
            await rig.link._send_loop()
    detected_at = rig.link._sup.state_since_ms
    assert 600 <= detected_at - died_at < DETECTION_LIMIT_MS


def test_the_recorders_view_does_not_supervise(monkeypatch):
    clock = [0]
    link = ControllerLinkService(
        config=REAL, sim=False, clock_ms=lambda: clock[0], key=KEY, identity=IDENTITY
    )
    assert link.peer_view() == ("lost", None)
    alta = PeerSupervisor(ControllerRole.BACKUP, 0xB2, 0)
    link.handle_datagram(pack(alta.next_heartbeat(0), KEY), "127.0.0.2")
    clock[0] = 5000
    assert link.peer_view() == ("lost", 5000)
    assert link._sup.state is FailoverState.BOOT_DISARMED, "only the link's own loop latches"
    unconfigured = ControllerLinkService(config={}, sim=False, key=b"", identity=IDENTITY)
    assert unconfigured.peer_view() == ("not_configured", None)
