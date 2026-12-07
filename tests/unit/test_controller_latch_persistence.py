"""The controller fault latch survives a restart: Pi service (system_config row 3), Alta agent file.

Rules on both sides, the same as the E-stop latch (safety/estop_handler.py): the
in-memory latch comes first and a storage error never prevents it; no stored
latch means clear; an unreadable or malformed one means come up LATCHED; an
operator re-arm writes the cleared state.
"""

import io
import json
import sqlite3
import threading
from datetime import UTC, datetime

import pytest

from backend.src.core.persistence import PersistenceLayer
from backend.src.models.controller_link import ControllerRole, FailoverState
from backend.src.services import controller_link_service as link_module
from backend.src.services.controller_link_service import ControllerLinkService
from backend.src.services.controller_peer import PeerSupervisor, pack, unpack
from controller_agent import agent as agent_mod
from controller_agent import outputs
from controller_agent.agent import Agent
from controller_agent.config import parse_config
from controller_agent.protocol import Heartbeat, Role, State
from controller_agent.protocol import pack as agent_pack

KEY = b"latch-key"
IDENTITY = {"hostname": "h", "board_model": None, "version": None, "commit": None}
REAL = {
    "local": {"role": "primary", "address": "10.0.0.1"},
    "peer": {"address": "10.0.0.2"},
    "heartbeat": {"transport": "ethernet", "port": 47000},
}
UNREADABLE = "persisted latch unreadable"


class Clock:
    def __init__(self) -> None:
        self.ms = 0

    def __call__(self) -> int:
        return self.ms


class FakeStore:
    """The two persistence calls the service uses, with injectable failures."""

    def __init__(self, row=None, load_error=None, save_error=None, hold=None) -> None:
        self.row, self.load_error, self.save_error, self.hold = row, load_error, save_error, hold
        self.saved: list[tuple[bool, str | None]] = []
        self.calls = 0
        self.threads: list[int] = []

    def load_estop_latch(self, row_id: int = 2):
        assert row_id == 3  # row 2 is the E-stop
        self.calls += 1
        if self.load_error is not None:
            raise self.load_error
        return self.row

    def save_estop_latch(self, active: bool, reason=None, row_id: int = 2) -> None:
        assert row_id == 3
        self.calls += 1
        self.threads.append(threading.get_ident())
        if self.hold is not None:
            self.hold.wait(5)
        if self.save_error is not None:
            raise self.save_error
        self.saved.append((active, reason))
        self.row = {"active": active, "reason": reason}


@pytest.fixture
def db(tmp_path, monkeypatch) -> PersistenceLayer:
    layer = PersistenceLayer(str(tmp_path / "latch.db"))
    monkeypatch.setattr(link_module, "_latch_store", layer)
    return layer


def _pi(clock: Clock) -> ControllerLinkService:
    return ControllerLinkService(config=REAL, sim=False, clock_ms=clock, key=KEY, identity=IDENTITY)


def _exchange(svc: ControllerLinkService, alta: PeerSupervisor, clock: Clock) -> None:
    """One heartbeat each way between the Pi service and a scripted backup."""
    sent: list[bytes] = []
    svc.attach_transport(sent.append)
    svc.send_heartbeat()
    alta.receive(unpack(sent[-1], KEY), clock.ms)
    svc.handle_datagram(pack(alta.next_heartbeat(clock.ms), KEY), "10.0.0.2")


def _latched_by_timeout(svc: ControllerLinkService, clock: Clock) -> PeerSupervisor:
    alta = PeerSupervisor(ControllerRole.BACKUP, 0xB2, clock.ms)
    _exchange(svc, alta, clock)
    assert svc.status().failover.state is FailoverState.PEER_VALIDATED
    clock.ms += 600
    assert svc.status().failover.state is FailoverState.FAULT_LATCHED
    return alta


# ------------------------------------- Pi side -------------------------------------


def test_pi_latch_survives_a_restart_and_only_a_rearm_clears_it(db):
    clock = Clock()
    alta = _latched_by_timeout(_pi(clock), clock)
    assert db.load_estop_latch(row_id=3) == {"active": True, "reason": "peer_timeout"}
    assert db.load_estop_latch() is None  # row 2, the E-stop latch, is not touched

    restarted = _pi(clock)
    st = restarted.status()
    assert (st.failover.state, st.failover.reason) == (FailoverState.FAULT_LATCHED, "peer_timeout")
    assert st.failover.rearm_required is True and st.estop_latched is False
    assert restarted.rearm(operator_confirmed=True) is False  # the peer is not heard yet
    clock.ms += 200
    _exchange(restarted, alta, clock)
    assert restarted.status().failover.state is FailoverState.FAULT_LATCHED  # never by itself
    assert restarted.rearm(operator_confirmed=True) is True
    assert db.load_estop_latch(row_id=3) == {"active": False, "reason": None}

    again = _pi(clock).status()
    assert (again.failover.state, again.failover.reason) == (FailoverState.BOOT_DISARMED, None)


@pytest.mark.parametrize(
    "store",
    [
        FakeStore(row={"active": "yes"}),
        FakeStore(row={"reason": "peer_timeout"}),
        FakeStore(row=["active"]),
        FakeStore(row="latched"),
        FakeStore(load_error=sqlite3.DatabaseError("database disk image is malformed")),
        FakeStore(load_error=json.JSONDecodeError("Expecting value", "x", 0)),
    ],
    ids=["active_not_bool", "no_active", "list", "text", "db_error", "bad_json"],
)
def test_pi_unreadable_store_comes_up_latched(store, monkeypatch):
    monkeypatch.setattr(link_module, "_latch_store", store)
    st = _pi(Clock()).status()
    assert (st.failover.state, st.failover.reason) == (FailoverState.FAULT_LATCHED, UNREADABLE)
    assert store.saved == [(True, UNREADABLE)]  # the bad row is replaced by a readable latch


def test_pi_corrupt_row_in_a_real_database_comes_up_latched_and_is_rewritten(db):
    with db.get_connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO system_config (id, config_json, updated_at) VALUES (3, ?, ?)",
            ("{not json", datetime.now(UTC).isoformat()),
        )
        conn.commit()
    st = _pi(Clock()).status()
    assert (st.failover.state, st.failover.reason) == (FailoverState.FAULT_LATCHED, UNREADABLE)
    assert db.load_estop_latch(row_id=3) == {"active": True, "reason": UNREADABLE}


@pytest.mark.parametrize(
    ("row", "state", "reason"),
    [
        (None, FailoverState.BOOT_DISARMED, None),
        ({"active": False, "reason": None}, FailoverState.BOOT_DISARMED, None),
        ({"active": True, "reason": None}, FailoverState.FAULT_LATCHED, "unknown"),
        ({"active": True, "reason": "peer_reported_fault"}, FailoverState.FAULT_LATCHED, None),
    ],
)
def test_pi_readable_rows_restore_as_stored_and_are_not_rewritten(row, state, reason, monkeypatch):
    store = FakeStore(row=row)
    monkeypatch.setattr(link_module, "_latch_store", store)
    st = _pi(Clock()).status()
    assert st.failover.state is state
    assert st.failover.reason == (reason or (row or {}).get("reason"))
    assert store.saved == []


def test_pi_storage_that_raises_does_not_prevent_latching_or_clearing(monkeypatch, caplog):
    store = FakeStore(save_error=sqlite3.OperationalError("database is locked"))
    monkeypatch.setattr(link_module, "_latch_store", store)
    clock, sent = Clock(), []
    svc = _pi(clock)
    alta = _latched_by_timeout(svc, clock)
    svc.attach_transport(sent.append)
    svc.send_heartbeat()
    assert unpack(sent[-1], KEY).state is FailoverState.FAULT_LATCHED  # the fault is announced
    clock.ms += 200
    _exchange(svc, alta, clock)
    assert svc.rearm(operator_confirmed=True) is True
    assert svc.status().failover.state is FailoverState.PEER_VALIDATED
    assert len(store.threads) == 2 and store.saved == []  # latch and clear were both attempted
    assert "could not persist" in caplog.text


def test_pi_sim_never_reads_or_writes_the_store(monkeypatch):
    store = FakeStore(row={"active": True, "reason": "peer_timeout"})
    monkeypatch.setattr(link_module, "_latch_store", store)
    clock = Clock()
    svc = ControllerLinkService(config={}, sim=True, clock_ms=clock, identity=IDENTITY)
    clock.ms = 1000
    assert svc.status().failover.state is FailoverState.PEER_VALIDATED  # the row is not restored
    svc.sim_peer_silent = True
    clock.ms = 2000
    assert svc.status().failover.state is FailoverState.FAULT_LATCHED
    assert store.calls == 0


@pytest.mark.asyncio
async def test_pi_write_runs_off_the_event_loop_and_stop_waits_for_it(monkeypatch):
    hold = threading.Event()
    store = FakeStore(hold=hold)
    monkeypatch.setattr(link_module, "_latch_store", store)
    clock = Clock()
    svc = _pi(clock)
    alta = _latched_by_timeout(svc, clock)  # returns while the write is still held
    assert store.saved == []
    # Clear and latch again while the first write is still blocked: memory moves on.
    clock.ms += 200
    _exchange(svc, alta, clock)
    assert svc.rearm(operator_confirmed=True) is True
    clock.ms += 600
    assert svc.status().failover.state is FailoverState.FAULT_LATCHED
    assert store.saved == []  # every write is still held behind the first
    hold.set()
    await svc.stop()
    assert threading.get_ident() not in store.threads
    assert store.saved[-1] == (True, "peer_timeout")  # disk ends where memory ends
    assert _pi(clock).status().failover.state is FailoverState.FAULT_LATCHED


# ----------------------------------- agent side -----------------------------------


class AgentClock:
    def __init__(self) -> None:
        self.now = 1_000_000

    def __call__(self) -> int:
        return self.now


class FakeSocket:
    def sendto(self, data: bytes, addr: tuple[str, int]) -> None:
        pass

    def close(self) -> None:
        pass


def _agent(tmp_path, monkeypatch, clock: AgentClock, boot_id: int, log=None) -> Agent:
    cfg = parse_config(
        {
            "local": {"role": "backup", "address": "127.0.0.2"},
            "peer": {"address": "127.0.0.1"},
            "heartbeat": {"transport": "ethernet", "port": 47010},
            "status_dir": str(tmp_path),
            "state_dir": str(tmp_path),  # the latch file; one directory keeps these tests short
        }
    )
    agent = Agent(cfg, KEY, clock_ms=clock, boot_id=boot_id, log_stream=log or io.StringIO())
    monkeypatch.setattr(agent, "open_socket", FakeSocket)
    return agent


def _primary(agent: Agent, clock: AgentClock, seq: int) -> bool:
    hb = Heartbeat(Role.PRIMARY, 0xA1, seq, agent.sup.boot_id, State.PEER_VALIDATED)
    return agent.handle_datagram(agent_pack(hb, KEY), "127.0.0.1", clock.now)


def _events(log: io.StringIO) -> list[str]:
    return [json.loads(line)["event"] for line in log.getvalue().splitlines()]


def _latch_file(tmp_path):
    return tmp_path / agent_mod.LATCH_FILE


def test_agent_latch_survives_a_restart_and_only_a_rearm_clears_it(tmp_path, monkeypatch):
    clock = AgentClock()
    first = _agent(tmp_path, monkeypatch, clock, 0xB2)
    first.cycle(clock.now)
    assert _primary(first, clock, 1) and first.sup.state is State.PEER_VALIDATED
    assert not _latch_file(tmp_path).exists()  # nothing written before a latch edge
    clock.now += 600
    first.cycle(clock.now)
    assert first.sup.state is State.FAULT_LATCHED
    saved = json.loads(_latch_file(tmp_path).read_text())
    assert saved == {"active": True, "reason": "peer_timeout"}

    log = io.StringIO()
    second = _agent(tmp_path, monkeypatch, clock, 0xB3, log)
    assert (second.sup.state, second.sup.fault_reason) == (State.FAULT_LATCHED, "peer_timeout")
    second.cycle(clock.now)
    status = json.loads((tmp_path / agent_mod.STATUS_FILE).read_text())["failover"]
    assert (status["state"], status["reason"]) == ("fault_latched", "peer_timeout")
    assert status["would_do"] == outputs.fault_response("peer_timeout")  # reported like a new one
    assert "latch_restored" in _events(log) and _events(log).count("would_do") == 5
    assert second.rearm(clock.now, operator_confirmed=True)[0] == "refused"  # peer not heard

    clock.now += 10
    assert _primary(second, clock, 2)
    agent_mod.write_json_atomic(
        str(tmp_path / agent_mod.REARM_REQUEST_FILE), {"nonce": "n", "operator_confirmed": True}
    )
    second.cycle(clock.now)
    assert second.last_rearm["outcome"] == "rearmed"
    assert json.loads(_latch_file(tmp_path).read_text()) == {"active": False, "reason": None}

    third_log = io.StringIO()
    third = _agent(tmp_path, monkeypatch, clock, 0xB4, third_log)
    assert third.sup.state is State.BOOT_DISARMED and "latch_restored" not in _events(third_log)


@pytest.mark.parametrize(
    "content",
    ["{broken", "[]", '"latched"', "{}", '{"active": "yes"}', '{"active": 1}', None],
    ids=["bad_json", "list", "text", "empty", "active_text", "active_int", "directory"],
)
def test_agent_unreadable_latch_file_comes_up_latched(tmp_path, monkeypatch, content):
    path = _latch_file(tmp_path)
    if content is None:
        path.mkdir()  # cannot be read as a file, and cannot be replaced by one
    else:
        path.write_text(content)
    log = io.StringIO()
    clock = AgentClock()
    agent = _agent(tmp_path, monkeypatch, clock, 0xB2, log)
    assert (agent.sup.state, agent.sup.fault_reason) == (State.FAULT_LATCHED, UNREADABLE)
    agent.cycle(clock.now)
    assert "latch_unreadable" in _events(log)
    if content is None:
        assert "latch_write_failed" in _events(log) and agent.sup.state is State.FAULT_LATCHED
    else:
        assert json.loads(path.read_text()) == {"active": True, "reason": UNREADABLE}


def test_agent_storage_that_raises_does_not_prevent_latching_or_clearing(tmp_path, monkeypatch):
    real_write = agent_mod.write_json_atomic

    def failing(path: str, payload: dict) -> None:
        if path.endswith(agent_mod.LATCH_FILE):
            raise OSError(28, "No space left on device")
        real_write(path, payload)

    monkeypatch.setattr(agent_mod, "write_json_atomic", failing)
    log = io.StringIO()
    clock = AgentClock()
    agent = _agent(tmp_path, monkeypatch, clock, 0xB2, log)
    agent.cycle(clock.now)
    assert _primary(agent, clock, 1)
    clock.now += 600
    agent.cycle(clock.now)
    assert agent.sup.state is State.FAULT_LATCHED and len(agent.would_do) == 5
    clock.now += 10
    assert _primary(agent, clock, 2)
    assert agent.rearm(clock.now, operator_confirmed=True)[0] == "rearmed"
    agent.cycle(clock.now)
    assert agent.sup.state is State.PEER_VALIDATED
    assert _events(log).count("latch_write_failed") == 2  # the latch and the clear
    assert not _latch_file(tmp_path).exists()
