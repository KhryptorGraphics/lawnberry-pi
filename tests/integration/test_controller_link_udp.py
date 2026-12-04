"""Two controller link services exchanging the real UDP heartbeat over loopback."""

import asyncio
import socket

import pytest

from backend.src.core.persistence import PersistenceLayer
from backend.src.models.controller_link import FailoverState, HeartbeatState, PeerStatus
from backend.src.services import controller_link_service as link_module
from backend.src.services.controller_link_service import ControllerLinkService

IDENTITY = {"hostname": "h", "board_model": None, "version": None, "commit": None}


@pytest.fixture(autouse=True)
def _latch_store(tmp_path, monkeypatch):
    """These services latch and persist it: never into the real database or another test's."""
    monkeypatch.setattr(link_module, "_latch_store", PersistenceLayer(str(tmp_path / "l.db")))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _service(role: str, local: str, peer: str, port: int) -> ControllerLinkService:
    config = {
        "local": {"role": role, "address": local},
        "peer": {"address": peer},
        "heartbeat": {"transport": "ethernet", "port": port, "period_ms": 100},
    }
    return ControllerLinkService(config=config, sim=False, key=b"shared", identity=IDENTITY)


async def _until(predicate, timeout_s: float = 5.0) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return predicate()


def _validated(svc: ControllerLinkService) -> bool:
    st = svc.status()
    return st.peer.hears_us is True and st.failover.state is FailoverState.PEER_VALIDATED


@pytest.mark.asyncio
async def test_heartbeat_over_loopback_validates_then_latches_on_peer_stop():
    port = _free_port()
    pi = _service("primary", "127.0.0.1", "127.0.0.2", port)
    alta = _service("backup", "127.0.0.2", "127.0.0.1", port)
    await pi.start()
    await alta.start()
    try:
        assert await _until(lambda: _validated(pi) and _validated(alta))
        st = pi.status()
        assert st.simulated is False and st.heartbeat.state is HeartbeatState.RUNNING
        assert st.peer.status is PeerStatus.OK and st.peer.rejected == 0
        await alta.stop()
        assert await _until(lambda: pi.status().peer.status is PeerStatus.LOST)
        st = pi.status()
        assert (st.failover.state, st.failover.reason) == (
            FailoverState.FAULT_LATCHED,
            "peer_timeout",
        )
    finally:
        await pi.stop()
        await alta.stop()
