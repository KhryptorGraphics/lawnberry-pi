"""Controller link: heartbeat protocol, peer classification, failover state machine, service."""

import asyncio
import socket

import pytest

from backend.src.core.persistence import PersistenceLayer
from backend.src.models.controller_link import (
    ControllerRole,
    FailoverState,
    HeartbeatState,
    MuxSource,
    PeerStatus,
)
from backend.src.services import controller_link_service as link_module
from backend.src.services import controller_peer as cp
from backend.src.services.controller_link_config import KEY_ENV, load_controllers_config
from backend.src.services.controller_link_service import ControllerLinkService
from backend.src.services.controller_peer import Heartbeat, PeerSupervisor, pack, unpack
from hardware.control import dual_controller_sim as model

KEY = b"test-key"
PRIMARY, BACKUP = ControllerRole.PRIMARY, ControllerRole.BACKUP


@pytest.fixture(autouse=True)
def _latch_store(tmp_path, monkeypatch):
    """Each test gets its own fault-latch store; the real one is never touched."""
    monkeypatch.setattr(link_module, "_latch_store", PersistenceLayer(str(tmp_path / "l.db")))


def _pair(now: int = 0) -> tuple[PeerSupervisor, PeerSupervisor]:
    return PeerSupervisor(PRIMARY, 0xA1, now), PeerSupervisor(BACKUP, 0xB2, now)


def _exchange(a: PeerSupervisor, b: PeerSupervisor, now: int) -> None:
    a.receive(b.next_heartbeat(now), now)
    b.receive(a.next_heartbeat(now), now)


def _validated() -> tuple[PeerSupervisor, PeerSupervisor]:
    pi, alta = _pair()
    for now in (0, 200):
        _exchange(pi, alta, now)
    assert pi.state is alta.state is FailoverState.PEER_VALIDATED
    return pi, alta


# ------------------------------ documented numbers ------------------------------


def test_timing_matches_the_documents_and_the_offline_model():
    assert cp.HEARTBEAT_PERIOD_MS == model.HEARTBEAT_PERIOD_MS == 200
    assert cp.LOST_AFTER_MISSED == model.MISSING_LIMIT == 3
    pi, _ = _pair()
    assert (pi.late_after_ms, pi.lost_after_ms) == (400, model.PEER_TIMEOUT_MS)


@pytest.mark.parametrize(
    ("age", "status"),
    [
        (0, PeerStatus.OK),
        (399, PeerStatus.OK),
        (400, PeerStatus.LATE),
        (599, PeerStatus.LATE),
        (600, PeerStatus.LOST),
        (60_000, PeerStatus.LOST),
    ],
)
def test_peer_status_boundaries(age, status):
    pi, alta = _validated()
    assert pi.peer_status(200 + age) is status


def test_peer_never_heard_is_lost_without_an_age_and_does_not_latch():
    pi, _ = _pair()
    pi.tick(10_000)
    assert pi.peer_status(10_000) is PeerStatus.LOST
    assert pi.age_ms(10_000) is None
    assert pi.state is FailoverState.BOOT_DISARMED


# -------------------------------- state machine ---------------------------------


def test_validation_needs_the_peer_to_echo_this_session():
    pi, alta = _pair()
    pi.receive(alta.next_heartbeat(0), 0)  # alta has not heard pi yet
    assert pi.state is FailoverState.BOOT_DISARMED
    alta.receive(pi.next_heartbeat(0), 0)
    pi.receive(alta.next_heartbeat(200), 200)
    assert pi.state is FailoverState.PEER_VALIDATED
    assert pi.state_since_ms == 200


def test_timeout_latches_at_600_ms_not_before():
    pi, _ = _validated()
    pi.tick(200 + 599)
    assert pi.state is FailoverState.PEER_VALIDATED
    pi.tick(200 + 600)
    assert (pi.state, pi.fault_reason, pi.state_since_ms) == (
        FailoverState.FAULT_LATCHED,
        "peer_timeout",
        800,
    )


def test_peer_return_does_not_clear_the_latch_and_rearm_is_deliberate():
    pi, alta = _validated()
    pi.tick(1000)
    _exchange(pi, alta, 1200)
    assert pi.peer_status(1200) is PeerStatus.OK
    assert pi.state is FailoverState.FAULT_LATCHED
    assert pi.rearm(operator_confirmed=False, now_ms=1200) is False
    assert pi.rearm(operator_confirmed=True, now_ms=1200) is True
    assert (pi.state, pi.fault_reason) == (FailoverState.PEER_VALIDATED, None)


def test_rearm_refused_while_the_peer_is_still_lost():
    pi, _ = _validated()
    pi.tick(1000)
    assert pi.rearm(operator_confirmed=True, now_ms=1000) is False
    assert pi.state is FailoverState.FAULT_LATCHED


def test_peer_reported_fault_latches_once_per_report():
    pi, alta = _validated()
    alta.latch("peer_timeout", 400)
    pi.receive(alta.next_heartbeat(400), 400)
    assert (pi.state, pi.fault_reason) == (FailoverState.FAULT_LATCHED, "peer_reported_fault")
    assert pi.rearm(operator_confirmed=True, now_ms=400) is True
    pi.receive(alta.next_heartbeat(600), 600)  # peer still latched: no re-latch
    assert pi.state is FailoverState.PEER_VALIDATED
    assert pi.peer.reported_state is FailoverState.FAULT_LATCHED


# ---------------------------------- protocol -----------------------------------


def test_wire_format_round_trip_and_authentication():
    hb = Heartbeat(BACKUP, 0xDEADBEEF, 7, 0x1234, FailoverState.FAULT_LATCHED, fault_bits=3)
    data = pack(hb, KEY)
    assert len(data) == cp.PACKET_LEN
    assert unpack(data, KEY) == hb
    assert unpack(data, b"other-key") is None
    assert unpack(data[:-1], KEY) is None
    assert unpack(bytes([data[0] ^ 1]) + data[1:], KEY) is None


def test_stale_repeated_and_misaddressed_heartbeats_are_rejected():
    pi, alta = _validated()
    old = alta.next_heartbeat(400)
    assert pi.receive(old, 400) is True
    assert pi.receive(old, 500) is False  # repeated
    assert pi.age_ms(500) == 100  # a rejected packet does not refresh freshness
    assert pi.receive(Heartbeat(PRIMARY, 1, 99, 0, FailoverState.BOOT_DISARMED), 500) is False
    assert pi.receive(Heartbeat(BACKUP, 0xB2, 99, 0x999, FailoverState.BOOT_DISARMED), 500) is False
    assert (
        pi.receive(Heartbeat(BACKUP, 0xB2, 99, 0, FailoverState.BOOT_DISARMED, version=2), 500)
        is False
    )
    assert pi.peer.rejected == 4


def test_peer_restart_retires_the_old_session():
    pi, alta = _validated()
    rebooted = PeerSupervisor(BACKUP, 0xC3, 400)
    assert pi.receive(rebooted.next_heartbeat(400), 400) is True
    assert pi.peer.hears_us is False
    assert pi.receive(alta.next_heartbeat(600), 600) is False  # replay of the ended session


# ----------------------------------- service -----------------------------------


class Clock:
    def __init__(self) -> None:
        self.ms = 0

    def __call__(self) -> int:
        return self.ms


IDENTITY = {"hostname": "h", "board_model": None, "version": None, "commit": None}


def _sim_service(clock: Clock, **kw) -> ControllerLinkService:
    return ControllerLinkService(config={}, sim=True, clock_ms=clock, identity=IDENTITY, **kw)


def test_sim_peer_runs_ok_late_lost_recovered_and_is_flagged_simulated():
    clock = Clock()
    svc = _sim_service(clock)
    clock.ms = 1000
    st = svc.status()
    assert st.simulated is True and st.source == "simulated"
    assert st.heartbeat.state is HeartbeatState.SIMULATED
    assert (st.peer.status, st.failover.state) == (PeerStatus.OK, FailoverState.PEER_VALIDATED)
    assert st.mux.source is MuxSource.PI and st.mux.simulated is True

    svc.sim_peer_silent = True
    clock.ms = 1400
    assert svc.status().peer.status is PeerStatus.LATE
    assert svc.status().failover.state is FailoverState.PEER_VALIDATED
    clock.ms = 1600
    st = svc.status()
    assert (st.peer.status, st.peer.last_seen_age_ms, st.peer.missed_heartbeats) == (
        PeerStatus.LOST,
        600,
        3,
    )
    assert (st.failover.state, st.failover.reason) == (FailoverState.FAULT_LATCHED, "peer_timeout")
    assert st.failover.rearm_required is True and st.failover.action_taken == "none"

    svc.sim_peer_silent = False
    clock.ms = 3000
    st = svc.status()
    assert st.peer.status is PeerStatus.OK
    assert st.failover.state is FailoverState.FAULT_LATCHED  # recovery never re-arms
    assert st.failover.since_age_s == 1.4
    assert svc.rearm(operator_confirmed=False) is False
    assert svc.rearm(operator_confirmed=True) is True
    assert svc.status().failover.state is FailoverState.PEER_VALIDATED


def test_sim_is_deterministic_for_a_seed_and_survives_a_polling_gap():
    a, b = _sim_service(Clock(), seed=7), _sim_service(Clock(), seed=7)
    assert a.status().local.boot_id == b.status().local.boot_id
    assert a.status().local.boot_id != _sim_service(Clock(), seed=8).status().local.boot_id
    clock = Clock()
    svc = _sim_service(clock)
    svc.status()
    clock.ms = 3_600_000  # nobody polled for an hour
    st = svc.status()
    assert (st.peer.status, st.failover.state) == (PeerStatus.OK, FailoverState.PEER_VALIDATED)


def test_default_config_reports_not_configured_with_no_numbers(monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    svc = ControllerLinkService(config=load_controllers_config(), sim=False, identity=IDENTITY)
    st = svc.status()
    assert st.simulated is False and st.authority == "observe"
    assert st.local.role is None and st.local.boot_id is None and st.local.detail
    assert st.heartbeat.state is HeartbeatState.NOT_CONFIGURED
    assert len(st.heartbeat.missing) == 6
    assert "controllers.heartbeat.transport (halow | ethernet | wifi-bench)" in st.heartbeat.missing
    assert (st.heartbeat.transport, st.heartbeat.port, st.heartbeat.peer_address) == (None,) * 3
    assert st.heartbeat.designed_transport is None  # nothing chosen, so neither designed nor bench
    assert (st.heartbeat.period_ms, st.heartbeat.lost_after_ms) == (200, 600)  # documented
    assert st.peer.status is PeerStatus.NOT_CONFIGURED
    assert (st.peer.last_seen_age_ms, st.peer.missed_heartbeats, st.peer.sequence) == (None,) * 3
    assert st.failover.state is FailoverState.NOT_CONFIGURED and st.failover.since is None
    assert st.mux.source is MuxSource.NOT_WIRED and st.mux.detail
    assert st.relays.local.pto.commanded == "not_configured"  # config/tractor.yaml enabled: false
    assert st.relays.local.pto.contact == st.relays.peer.pto.contact == "no_readback"
    assert st.relays.local.engine_stop.commanded == "not_wired"
    assert st.halow.state == st.halow.links.local.state == "unavailable"
    assert st.halow.links.peer.rtt_ms is None
    assert svc.rearm(operator_confirmed=True) is False


@pytest.mark.asyncio
async def test_default_config_and_sim_open_no_socket(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("network I/O attempted")

    monkeypatch.delenv(KEY_ENV, raising=False)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(asyncio.get_running_loop().__class__, "create_datagram_endpoint", forbidden)
    full = {
        "local": {"role": "primary", "address": "127.0.0.1"},
        "peer": {"address": "127.0.0.1"},
        "heartbeat": {"transport": "ethernet", "port": 1},
    }
    for svc in (
        ControllerLinkService(config=load_controllers_config(), sim=False, identity=IDENTITY),
        ControllerLinkService(config=full, sim=False, identity=IDENTITY),  # no key
        ControllerLinkService(config=full, sim=True, key=KEY, identity=IDENTITY),
    ):
        await svc.start()
        svc.status()
        assert svc._udp is None and svc._task is None
        await svc.stop()


REAL = {
    "local": {"role": "primary", "name": "pi5", "address": "10.0.0.1"},
    "peer": {"name": "alta", "address": "10.0.0.2"},
    "heartbeat": {"transport": "ethernet", "port": 47000},
}


def test_configured_receive_path_without_a_socket():
    clock, sent = Clock(), []
    svc = ControllerLinkService(config=REAL, sim=False, clock_ms=clock, key=KEY, identity=IDENTITY)
    assert svc.status().heartbeat.state is HeartbeatState.ERROR  # configured, not started
    svc.attach_transport(sent.append)
    alta = PeerSupervisor(BACKUP, 0xB2, 0)
    for clock.ms in (0, 200, 400):
        svc.send_heartbeat()
        alta.receive(unpack(sent[-1], KEY), clock.ms)
        assert svc.handle_datagram(pack(alta.next_heartbeat(clock.ms), KEY), "10.0.0.2") is True
    st = svc.status()
    assert st.simulated is False and st.heartbeat.state is HeartbeatState.RUNNING
    assert (st.peer.status, st.peer.hears_us, st.peer.received) == (PeerStatus.OK, True, 3)
    assert st.failover.state is FailoverState.PEER_VALIDATED
    assert st.heartbeat.sent == 3 and st.mux.source is MuxSource.NOT_WIRED

    forged = pack(alta.next_heartbeat(400), b"wrong")
    assert svc.handle_datagram(forged, "10.0.0.2") is False
    assert svc.handle_datagram(pack(alta.next_heartbeat(400), KEY), "10.0.0.9") is False
    assert svc.status().peer.rejected == 2

    clock.ms = 1000
    st = svc.status()
    assert (st.peer.status, st.failover.state) == (PeerStatus.LOST, FailoverState.FAULT_LATCHED)
    assert unpack(sent[-1], KEY).state is FailoverState.PEER_VALIDATED
    svc.send_heartbeat()
    assert unpack(sent[-1], KEY).state is FailoverState.FAULT_LATCHED  # the fault is announced


def test_status_reads_the_estop_latch_and_never_writes_it(monkeypatch):
    from backend.src.core.globals import _safety_state

    svc = _sim_service(Clock())
    monkeypatch.setitem(_safety_state, "emergency_stop_active", True)
    assert svc.status().estop_latched is True
    monkeypatch.setitem(_safety_state, "emergency_stop_active", False)
    svc.sim_peer_silent = True
    svc._clock_ms.ms = 5000
    assert svc.status().failover.state is FailoverState.FAULT_LATCHED
    assert _safety_state["emergency_stop_active"] is False  # a peer fault does not act


@pytest.mark.parametrize(
    ("heartbeat", "named"),
    [
        ({"period_ms": 0}, "period_ms"),
        ({"period_ms": None}, "period_ms"),
        ({"period_ms": "fast"}, "period_ms"),
        ({"lost_after_missed": -1}, "lost_after_missed"),
        ({"late_after_missed": True}, "late_after_missed"),
        ({"port": "47000"}, "port"),
        ({"port": 70000}, "port"),
    ],
)
def test_invalid_numbers_keep_the_link_not_configured(heartbeat, named):
    config = {**REAL, "heartbeat": {**REAL["heartbeat"], **heartbeat}}
    svc = ControllerLinkService(config=config, sim=False, key=KEY, identity=IDENTITY)
    st = svc.status()
    assert svc.configured is False
    assert st.heartbeat.state is HeartbeatState.NOT_CONFIGURED
    assert any(named in item for item in st.heartbeat.missing)
    assert (st.heartbeat.period_ms, st.heartbeat.lost_after_ms) == (200, 600) or named == "port"
    sim = ControllerLinkService(config=config, sim=True, clock_ms=Clock(), identity=IDENTITY)
    assert sim.status().peer.status is PeerStatus.OK  # SIM falls back to the documented timing


@pytest.mark.parametrize(
    ("transport", "designed"),
    [("halow", True), ("ethernet", True), ("wifi-bench", False)],
)
def test_transport_is_reported_with_whether_it_is_the_designed_link(transport, designed):
    clock, sent = Clock(), []
    config = {**REAL, "heartbeat": {**REAL["heartbeat"], "transport": transport}}
    svc = ControllerLinkService(
        config=config, sim=False, clock_ms=clock, key=KEY, identity=IDENTITY
    )
    assert svc.configured is True
    svc.attach_transport(sent.append)
    svc.send_heartbeat()
    st = svc.status()
    assert st.heartbeat.state is HeartbeatState.RUNNING and st.heartbeat.missing == []
    assert (st.heartbeat.transport, st.heartbeat.designed_transport) == (transport, designed)
    assert ("bench" in st.heartbeat.detail) is (not designed)
    body = st.model_dump(mode="json")["heartbeat"]
    assert (body["transport"], body["designed_transport"]) == (transport, designed)


@pytest.mark.parametrize("transport", ["wifi", "WiFi-bench", "bench", "", 5])
def test_an_unknown_transport_keeps_the_link_not_configured(transport):
    config = {**REAL, "heartbeat": {**REAL["heartbeat"], "transport": transport}}
    st = ControllerLinkService(config=config, sim=False, key=KEY, identity=IDENTITY).status()
    assert st.heartbeat.state is HeartbeatState.NOT_CONFIGURED
    assert (st.heartbeat.transport, st.heartbeat.designed_transport) == (None, None)
    assert any("wifi-bench" in item for item in st.heartbeat.missing)


@pytest.mark.parametrize("config", [{"local": 5, "peer": [], "heartbeat": "x"}, {"local": None}])
def test_malformed_sections_do_not_raise(config):
    st = ControllerLinkService(config=config, sim=False, key=b"", identity=IDENTITY).status()
    assert st.heartbeat.state is HeartbeatState.NOT_CONFIGURED and st.local.role is None


# --- Pi-side configuration without editing the tracked file ---------------------------------


def test_environment_variables_configure_the_link_over_the_shipped_file(monkeypatch):
    """The shipped config/controllers.yaml is all nulls; the Pi sets these in its .env."""
    env = {
        "LAWNBERRY_CONTROLLER_ROLE": "primary",
        "LAWNBERRY_CONTROLLER_NAME": "Pi 5",
        "LAWNBERRY_CONTROLLER_ADDRESS": "127.0.0.1",
        "LAWNBERRY_CONTROLLER_PEER_NAME": "Libre Alta",
        "LAWNBERRY_CONTROLLER_PEER_ADDRESS": "127.0.0.2",
        "LAWNBERRY_CONTROLLER_LINK_TRANSPORT": "wifi-bench",
        "LAWNBERRY_CONTROLLER_LINK_PORT": "47800",
        "LAWNBERRY_CONTROLLER_LINK_PERIOD_MS": "250",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("LAWNBERRY_CONTROLLER_LINK_KEY", KEY.decode())
    svc = ControllerLinkService(sim=False, identity=IDENTITY)
    assert svc.link.missing == () and svc.configured is True
    assert (svc.role.value, svc.link.transport, svc.link.port, svc.link.period_ms) == (
        "primary",
        "wifi-bench",
        47800,
        250,
    )
    assert (svc.link.local_address, svc.link.peer_address) == ("127.0.0.1", "127.0.0.2")


def test_a_bad_environment_value_keeps_the_link_not_configured(monkeypatch):
    from backend.src.services.controller_link_config import apply_env_overrides

    env = {"LAWNBERRY_CONTROLLER_LINK_PORT": "lots", "LAWNBERRY_CONTROLLER_ROLE": "  "}
    out = apply_env_overrides(REAL, env)
    assert out["heartbeat"]["port"] == "lots"  # never the file's port
    assert out["local"]["role"] == REAL["local"]["role"]  # blank: not set
    assert REAL["heartbeat"]["port"] != "lots"  # the input is not changed
    svc = ControllerLinkService(config=out, sim=False, key=KEY, identity=IDENTITY)
    assert svc.configured is False and "controllers.heartbeat.port" in svc.link.missing
