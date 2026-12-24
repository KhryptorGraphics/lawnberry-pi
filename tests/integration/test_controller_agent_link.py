"""The real Pi-side service against the real backup agent, in a subprocess, over loopback UDP.

Primary: ``ControllerLinkService`` (not SIM, real socket on 127.0.0.1).
Backup: ``python3 -m controller_agent`` bound to 127.0.0.2, same port and key.
Documented timing (200 ms, lost at 600 ms). Nothing here touches hardware.
"""

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from backend.src.core.persistence import PersistenceLayer
from backend.src.models.controller_link import FailoverState, HeartbeatState, PeerStatus
from backend.src.services import controller_link_service as link_module
from backend.src.services import tractor_service as tractor_module
from backend.src.services.controller_link_config import KEY_ENV
from backend.src.services.controller_link_service import ControllerLinkService
from backend.src.services.tractor_service import TractorControlService

ROOT = Path(__file__).resolve().parents[2]
KEY = "0f1e2d3c4b5a69788796a5b4c3d2e1f0"
IDENTITY = {"hostname": "h", "board_model": None, "version": None, "commit": None}
WAIT_S = 30.0  # generous: the suite may share the host with other work


@pytest.fixture(autouse=True)
def _latch_store(tmp_path, monkeypatch):
    """The Pi side latches and persists it: never into the real database or another test's."""
    monkeypatch.setattr(link_module, "_latch_store", PersistenceLayer(str(tmp_path / "l.db")))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class AgentProcess:
    """The backup agent as a child process, with its stderr kept for failure messages."""

    def __init__(self, tmp_path: Path, port: int) -> None:
        self.dir = tmp_path / "run"  # as the unit's RuntimeDirectory: emptied on a stop
        self.state_dir = tmp_path / "state"  # as its StateDirectory: kept; the agent creates it
        self.config = tmp_path / "controller-agent.json"
        self.config.write_text(
            json.dumps(
                {
                    "local": {"role": "backup", "name": "alta", "address": "127.0.0.2"},
                    "peer": {"name": "pi", "address": "127.0.0.1"},
                    "heartbeat": {"transport": "ethernet", "port": port},
                    "status_dir": str(self.dir),
                    "state_dir": str(self.state_dir),
                }
            )
        )
        self.log_path = tmp_path / "agent.log"
        self.proc: subprocess.Popen | None = None
        # No PYTHONPATH and no site-packages: the agent must run from the package alone.
        self.env = {"PATH": os.environ.get("PATH", ""), KEY_ENV: KEY}
        self.cmd = [sys.executable, "-S", "-m", "controller_agent", "--config", str(self.config)]

    def start(self) -> None:
        with open(self.log_path, "ab") as log:
            self.proc = subprocess.Popen(self.cmd, cwd=ROOT, env=self.env, stderr=log)

    def kill(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=10)

    def status(self) -> dict:
        try:
            return json.loads((self.dir / "status.json").read_text())
        except (OSError, ValueError):
            return {}

    def state(self) -> tuple:
        st = self.status()
        return (
            st.get("local", {}).get("boot_id"),
            st.get("failover", {}).get("state"),
            st.get("failover", {}).get("reason"),
            st.get("peer", {}).get("status"),
        )

    async def cli(self, flag: str) -> subprocess.CompletedProcess:
        """Run a one-shot agent command without blocking the primary's event loop."""
        return await asyncio.to_thread(
            subprocess.run,
            [*self.cmd, flag],
            cwd=ROOT,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def log(self) -> str:
        return self.log_path.read_text() if self.log_path.exists() else ""


async def _until(predicate, what: str, agent: AgentProcess) -> None:
    deadline = asyncio.get_running_loop().time() + WAIT_S
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"timed out waiting for: {what}\nagent: {agent.state()}\n{agent.log()}")


@pytest.mark.asyncio
async def test_pi_service_and_backup_agent_full_fault_and_rearm_cycle(tmp_path):
    port = _free_port()
    pi = ControllerLinkService(
        config={
            "local": {"role": "primary", "address": "127.0.0.1"},
            "peer": {"address": "127.0.0.2"},
            "heartbeat": {"transport": "ethernet", "port": port},
        },
        sim=False,
        key=KEY.encode(),
        identity=IDENTITY,
    )
    agent = AgentProcess(tmp_path, port)
    check = await agent.cli("--check")
    assert check.returncode == 0, check.stderr
    await pi.start()
    agent.start()
    try:
        # 1. Two-way heartbeat: the Pi reports the backup ok and both sides validate.
        def pi_ok_validated() -> bool:
            st = pi.status()
            return (
                st.peer.status is PeerStatus.OK
                and st.peer.hears_us is True
                and st.failover.state is FailoverState.PEER_VALIDATED
            )

        await _until(pi_ok_validated, "Pi: peer ok, peer_validated", agent)
        await _until(lambda: agent.state()[1:] == ("peer_validated", None, "ok"), "agent ok", agent)
        st = pi.status()
        assert st.simulated is False and st.heartbeat.state is HeartbeatState.RUNNING
        assert st.peer.rejected == 0 and st.peer.reported_fault_bits == 0
        first_boot = agent.state()[0]
        assert st.peer.boot_id == first_boot  # the Pi shows the agent's own session id
        assert st.peer.reported_state is FailoverState.PEER_VALIDATED
        shown = await agent.cli("--status")
        assert shown.returncode == 0 and json.loads(shown.stdout)["authority"] == "observe"

        # 2. The agent dies (SIGKILL: no goodbye). The Pi sees it lost and latches.
        agent.kill()
        await _until(lambda: pi.status().peer.status is PeerStatus.LOST, "Pi: peer lost", agent)
        st = pi.status()
        assert (st.failover.state, st.failover.reason) == (
            FailoverState.FAULT_LATCHED,
            "peer_timeout",
        )
        assert pi.rearm(operator_confirmed=True) is False  # refused while the peer is lost

        # 3. The agent restarts: ok again on the wire, but nothing re-authorizes by itself.
        agent.start()
        await _until(
            lambda: pi.status().peer.status is PeerStatus.OK and pi.status().peer.hears_us is True,
            "Pi: restarted peer ok",
            agent,
        )
        await _until(
            lambda: agent.state()[1:] == ("fault_latched", "peer_reported_fault", "ok"),
            "agent: latched by the Pi's reported fault",
            agent,
        )
        assert agent.state()[0] != first_boot  # a new session
        await asyncio.sleep(1.0)  # five more heartbeats each way
        st = pi.status()
        assert st.peer.status is PeerStatus.OK
        assert st.failover.state is FailoverState.FAULT_LATCHED and st.failover.rearm_required
        assert st.peer.reported_state is FailoverState.FAULT_LATCHED
        assert agent.state()[1] == "fault_latched"
        would = agent.status()["failover"]["would_do"]
        assert len(would) == 5 and not any(action["performed"] for action in would)

        # 4. A deliberate re-arm on each side clears each side's own latch.
        assert pi.rearm(operator_confirmed=True) is True
        assert pi.status().failover.state is FailoverState.PEER_VALIDATED
        await asyncio.sleep(0.5)
        assert agent.state()[1] == "fault_latched"  # the Pi's re-arm does not re-arm the agent
        rearm = await agent.cli("--rearm")
        assert rearm.returncode == 0 and rearm.stdout.startswith("rearmed:"), rearm
        await _until(
            lambda: pi.status().peer.reported_state is FailoverState.PEER_VALIDATED,
            "Pi: sees the agent re-armed",
            agent,
        )
        st = pi.status()
        assert st.peer.status is PeerStatus.OK
        assert (st.failover.state, st.failover.reason) == (FailoverState.PEER_VALIDATED, None)
        assert agent.state()[1:] == ("peer_validated", None, "ok")

        # 5. The primary goes away: the agent latches, and its re-arm is refused.
        await pi.stop()
        await _until(
            lambda: agent.state()[1:] == ("fault_latched", "peer_timeout", "lost"),
            "agent: latched on primary loss",
            agent,
        )
        refused = await agent.cli("--rearm")
        assert refused.returncode == 1 and "still lost" in refused.stdout, refused
        assert agent.state()[1] == "fault_latched"

        # 6. SIGTERM is a clean stop.
        agent.proc.send_signal(signal.SIGTERM)
        assert agent.proc.wait(timeout=10) == 0
        assert agent.status()["running"] is False
        events = [json.loads(line)["event"] for line in agent.log().splitlines()]
        assert events[-1] == "agent_stopped" and events.count("would_do") == 10  # two latches

        # 7. The latch survives the agent's own restart, also when the run directory is emptied
        # as systemd empties RuntimeDirectory= on a stop: it is kept in the state directory.
        stopped_boot = agent.state()[0]
        shutil.rmtree(agent.dir)
        agent.start()
        await _until(
            lambda: (
                agent.state()[0] not in (None, stopped_boot)
                and agent.state()[1:3] == ("fault_latched", "peer_timeout")
            ),
            "agent: restarted latched",
            agent,
        )
        assert "latch_restored" in agent.log()
    finally:
        agent.kill()
        await pi.stop()


@pytest.mark.asyncio
async def test_a_restart_of_either_program_stops_the_mower_until_a_person_rearms(
    tmp_path, monkeypatch
):
    """The servo board and the relays are simulated; the heartbeat and both programs are real."""
    port = _free_port()

    def backend() -> tuple[TractorControlService, ControllerLinkService]:
        """A new backend process, as far as these two services see it."""
        tractor = TractorControlService(config={"enabled": True})
        monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
        return tractor, ControllerLinkService(
            config={
                "local": {"role": "primary", "address": "127.0.0.1"},
                "peer": {"address": "127.0.0.2"},
                "heartbeat": {"transport": "ethernet", "port": port},
            },
            sim=False,
            key=KEY.encode(),
            identity=IDENTITY,
        )

    tractor, pi = backend()
    agent = AgentProcess(tmp_path, port)
    await pi.start()
    agent.start()
    try:
        assert tractor.authorize()["status"] == "rejected"  # the Alta has not been heard yet
        await _until(lambda: tractor.authorize()["status"] == "ok", "authorised", agent)
        tractor.state.engine = tractor_module.EngineState.RUNNING
        assert (await tractor.engage_blade(True))["status"] == "ok"
        assert (await tractor.set_levers(0.5, 0.5, duration_ms=2000))["status"] == "ok"

        agent.kill()
        await _until(lambda: not tractor.state.authorized, "revoked", agent)
        await _until(lambda: pi.status().failover.action_taken == "stopped", "stopped", agent)
        assert tractor.blade_pto.state is False and tractor.state.left_lever == 0.0

        agent.start()
        await _until(lambda: pi.status().peer.status is PeerStatus.OK, "agent back", agent)
        assert tractor.authorize()["status"] == "rejected"  # back is not enough
        await _until(lambda: pi.rearm(operator_confirmed=True), "re-armed", agent)
        assert tractor.authorize()["status"] == "ok"

        # The backend restarts: the agent notices and says so, and only a person clears it.
        await pi.stop()
        tractor, pi = backend()
        await pi.start()
        assert tractor.authorize()["status"] == "rejected"
        await _until(
            lambda: pi.status().failover.reason == "peer_reported_fault", "Pi: latched", agent
        )
        assert "re-arm" in tractor.authorize()["reason"]
        await _until(lambda: pi.rearm(operator_confirmed=True), "re-armed", agent)
        assert tractor.authorize()["status"] == "ok"
    finally:
        agent.kill()
        await pi.stop()
