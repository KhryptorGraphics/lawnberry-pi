"""Controller-status layer for the two controllers (Pi 5 primary, Libre Alta backup).

OBSERVE-ONLY. This service exchanges the peer heartbeat, classifies the peer,
runs the documented failover state machine and reports all of it. It never
commands the servo multiplexer, a relay or the E-stop: the outputs a surviving
controller would need are undecided (docs/tractor-platform.md "Open
decisions"), so a latched fault here changes the reported state and nothing
else. The only safety coupling is a read of the shared E-stop latch.

Nothing runs by default. The heartbeat needs ``config/controllers.yaml`` to
name the local role, the transport, both addresses and the port, plus a shared
key in the ``LAWNBERRY_CONTROLLER_LINK_KEY`` environment variable; until then
the payload says ``not_configured`` and lists what is missing, and no socket is
opened. Under SIM_MODE a deterministic in-process peer stands in and the
payload carries ``simulated: true``; SIM never opens a socket either.

The fault latch of the real heartbeat survives a backend restart: it is kept
in ``system_config`` row 3 by the persistence calls the E-stop latch uses
(row 2), with the E-stop's rules (``safety/estop_handler.py``). The in-memory
latch comes first; a storage error is logged and never prevents it. No row
means clear; an unreadable or malformed row means come up LATCHED. SIM never
reads or writes it: its peer is not real.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import secrets
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from ..core.simulation import is_simulation_mode
from ..core.system_metrics import uptime_seconds
from ..models.controller_link import (
    ControllerRole,
    ControllersStatus,
    Failover,
    FailoverState,
    HeartbeatLink,
    HeartbeatState,
    LocalController,
    PeerController,
    PeerStatus,
)
from ..safety.estop_handler import estop_active
from . import controller_link_report as report
from .controller_link_config import (
    DESIGNED_TRANSPORTS,
    TRANSPORTS,
    load_controllers_config,
    text,
    valid_int,
)
from .controller_peer import (
    HEARTBEAT_PERIOD_MS,
    LATE_AFTER_MISSED,
    LOST_AFTER_MISSED,
    PROTOCOL_VERSION,
    PeerSupervisor,
    other_role,
    pack,
    unpack,
)

logger = logging.getLogger(__name__)

KEY_ENV = "LAWNBERRY_CONTROLLER_LINK_KEY"
_SIM_MAX_CATCHUP = 50  # heartbeat periods replayed after a gap in polling

LATCH_ROW_ID = 3  # system_config row of this latch; row 2 is the E-stop latch
UNREADABLE_LATCH_REASON = "persisted latch unreadable"  # the E-stop's wording
# Store for the latch. None = the process-wide ``core.persistence`` layer
# (resolved at call time); tests point this at a temporary database.
_latch_store: Any = None


def _store() -> Any:
    if _latch_store is not None:
        return _latch_store
    from ..core.persistence import persistence

    return persistence


def _monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


class ControllerLinkService:
    """Heartbeat exchange, peer classification and failover state (observe-only)."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        sim: bool | None = None,
        clock_ms: Callable[[], int] = _monotonic_ms,
        wall_clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        identity: dict[str, Any] | None = None,
        uptime: Callable[[], float] = uptime_seconds,
        key: bytes | None = None,
        seed: int = 0,
    ) -> None:
        cfg = config if config is not None else load_controllers_config()
        local, peer, hb = (
            cfg[k] if isinstance(cfg.get(k), dict) else {} for k in ("local", "peer", "heartbeat")
        )
        self.simulated = is_simulation_mode() if sim is None else sim
        self._clock_ms = clock_ms
        self._wall_clock = wall_clock
        self._identity = identity if identity is not None else report.measure_identity()
        self._uptime = uptime

        self.local_name = text(local.get("name"))
        self.peer_name = text(peer.get("name"))
        self.local_address = text(local.get("address"))
        self.peer_address = text(peer.get("address"))
        self.port = valid_int(hb.get("port"), 1, 65535)
        self.transport: str | None = hb.get("transport")
        self._key = key if key is not None else os.environ.get(KEY_ENV, "").encode()

        self.missing: list[str] = []
        # A bad timing value never reaches the heartbeat: the documented value is
        # shown and the link stays not_configured until the config is corrected.
        timing: dict[str, int] = {}
        for name, default, high in (
            ("period_ms", HEARTBEAT_PERIOD_MS, 60_000),
            ("lost_after_missed", LOST_AFTER_MISSED, 1000),
            ("late_after_missed", LATE_AFTER_MISSED, 1000),
        ):
            value = valid_int(hb.get(name, default), 1, high)
            if value is None:
                self.missing.append(f"controllers.heartbeat.{name} (a whole number from 1)")
            timing[name] = value or default
        self.period_ms = timing["period_ms"]
        self._lost_missed = timing["lost_after_missed"]
        self._late_missed = timing["late_after_missed"]

        role = local.get("role")
        self.role: ControllerRole | None = None
        if role in ("primary", "backup"):
            self.role = ControllerRole(role)
        else:
            self.missing.append("controllers.local.role (primary | backup)")
        if self.transport not in TRANSPORTS:
            self.transport = None
            self.missing.append("controllers.heartbeat.transport (halow | ethernet | wifi-bench)")
        for value, name in (
            (self.local_address, "controllers.local.address"),
            (self.peer_address, "controllers.peer.address"),
            (self.port, "controllers.heartbeat.port"),
            (self._key, f"environment variable {KEY_ENV}"),
        ):
            if not value:
                self.missing.append(name)

        now = self._clock_ms()
        self._send: Callable[[bytes], None] | None = None
        self._udp: asyncio.DatagramTransport | None = None
        self._task: asyncio.Task | None = None
        self._error: str | None = None
        # First wait before a failed socket bind is tried again (doubles, capped).
        self.bind_retry_s = 1.0
        self._sup: PeerSupervisor | None = None
        self._sim_peer: PeerSupervisor | None = None
        self.sim_peer_silent = False  # tests: stop the simulated peer's heartbeats
        self._sim_next_ms = now
        # The persisted latch: (latched, reason) as last handed to the store, None = unknown.
        self._latch_view: tuple[bool, str | None] | None = None
        self._persist_lock = threading.Lock()
        self._persist_future: asyncio.Future | None = None
        if self.simulated:
            # SIM: seeded session ids and an in-process peer; the configured role is
            # kept if there is one, else the documented default host (Pi 5, primary).
            rng = random.Random(seed)
            self.role = self.role or ControllerRole.PRIMARY
            self._sup = self._supervisor(self.role, rng.getrandbits(32) or 1, now)
            self._sim_peer = self._supervisor(other_role(self.role), rng.getrandbits(32) or 2, now)
        elif not self.missing and self.role is not None:
            self._sup = self._supervisor(self.role, secrets.randbits(32) or 1, now)
            self._restore_latch(now)

    def _supervisor(self, role: ControllerRole, boot_id: int, now_ms: int) -> PeerSupervisor:
        return PeerSupervisor(
            role, boot_id, now_ms, self.period_ms, self._lost_missed, self._late_missed
        )

    # -- persisted fault latch (real heartbeat only) ------------------------------------
    def _restore_latch(self, now_ms: int) -> None:
        """Come up latched if the previous process ended latched. Never raises.

        Fails SAFE, as ``estop_handler.restore_latch``: no row means clear; a row
        that cannot be read or is not a well-formed ``{"active": bool}`` means
        latched, and the bad row is replaced by a readable latched one.
        """
        sup = self._sup
        if sup is None:
            return
        try:
            saved = _store().load_estop_latch(row_id=LATCH_ROW_ID)
            if saved is None:
                self._latch_view = (False, None)
                return
            active = saved["active"]
            if not isinstance(active, bool):
                raise ValueError(f"latch row has a non-boolean 'active': {active!r}")
            reason = saved.get("reason")
        except Exception:
            logger.exception("Controller link: persisted fault latch unreadable; starting LATCHED")
            sup.latch(UNREADABLE_LATCH_REASON, now_ms)
            self._note_latch()
            return
        if active:
            sup.latch(reason if isinstance(reason, str) and reason else "unknown", now_ms)
            logger.warning("Controller fault latch restored after restart (%s)", sup.fault_reason)
        # Same state as before the restart: the stored row is left as it is.
        self._latch_view = (active, sup.fault_reason)

    def _note_latch(self) -> None:
        """Persist the latch if it was set or cleared since the last write. Never raises.

        Called after anything that can move the state machine. The in-memory
        latch is already set; on a running event loop the SQLite write goes to a
        worker thread (it can take seconds), else it is written before returning.
        """
        sup = self._sup
        if sup is None or self.simulated:
            return
        view = (sup.state is FailoverState.FAULT_LATCHED, sup.fault_reason)
        if view == self._latch_view:
            return
        self._latch_view = view
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._persist_latch()
            return
        try:
            self._persist_future = loop.run_in_executor(None, self._persist_latch)
        except RuntimeError:  # the loop's executor is already shut down
            self._persist_latch()

    def _persist_latch(self) -> None:
        """Write the latest noted latch state, so a late worker never writes an older one."""
        with self._persist_lock:
            view = self._latch_view
            if view is None:
                return
            active, reason = view
            try:
                _store().save_estop_latch(active, reason if active else None, row_id=LATCH_ROW_ID)
            except Exception:
                logger.exception("Controller link: could not persist the fault latch (%s)", view)

    # -- real transport --------------------------------------------------------------
    @property
    def configured(self) -> bool:
        """True when a real heartbeat can run (never under SIM)."""
        return not self.simulated and self._sup is not None

    def attach_transport(self, send: Callable[[bytes], None]) -> None:
        """Use ``send`` to emit heartbeat datagrams (the UDP socket, or a test double)."""
        self._send = send

    async def start(self) -> None:
        """Open the UDP socket and start sending. Does nothing unless fully configured.

        A bind that fails (typically the interface is not up yet at boot) is
        retried in the background with backoff instead of giving up for the
        life of the process.
        """
        if not self.configured or self._task is not None:
            return
        self._task = asyncio.create_task(self._run(await self._bind()))

    async def _run(self, bound: bool) -> None:
        delay = self.bind_retry_s
        while not bound:
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)
            bound = await self._bind()
        await self._send_loop()

    async def _bind(self) -> bool:
        """One attempt to open the heartbeat socket. False (with ``_error`` set) on failure."""
        service = self

        class _Receiver(asyncio.DatagramProtocol):
            def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
                service.handle_datagram(data, addr[0])

        try:
            loop = asyncio.get_running_loop()
            self._udp, _ = await loop.create_datagram_endpoint(
                _Receiver, local_addr=(self.local_address, self.port)
            )
        except OSError as exc:
            self._error = f"cannot bind {self.local_address}:{self.port}: {exc}"
            logger.error("Controller link: %s (will retry)", self._error)
            return False
        udp, peer = self._udp, (self.peer_address, self.port)
        self.attach_transport(lambda data: udp.sendto(data, peer))
        self._error = None
        logger.info("Controller link heartbeat started (%s, peer %s:%s)", self.transport, *peer)
        return True

    async def stop(self) -> None:
        """Stop sending, close the socket and wait for the last fault-latch write."""
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        if self._udp is not None:
            self._udp.close()
            self._udp = None
        self._send = None
        fut = self._persist_future
        if fut is not None and fut.get_loop() is asyncio.get_running_loop():
            await asyncio.gather(fut, return_exceptions=True)

    async def _send_loop(self) -> None:
        while True:
            self.send_heartbeat()
            await asyncio.sleep(self.period_ms / 1000)

    def send_heartbeat(self) -> None:
        """One cycle: supervise the peer, then send this controller's heartbeat."""
        if self._sup is None or self._send is None:
            return
        now = self._clock_ms()
        self._sup.tick(now)
        self._note_latch()
        try:
            self._send(pack(self._sup.next_heartbeat(now), self._key))
            self._error = None
        except OSError as exc:
            self._error = f"send failed: {exc}"

    def handle_datagram(self, data: bytes, source_ip: str) -> bool:
        """Feed one received datagram to the supervisor. False if it was rejected."""
        if not self.configured or self._sup is None:
            return False
        message = unpack(data, self._key) if source_ip == self.peer_address else None
        if message is None:
            self._sup.reject()
            return False
        accepted = self._sup.receive(message, self._clock_ms())
        self._note_latch()
        return accepted

    # -- supervision -----------------------------------------------------------------
    def _advance(self, now: int) -> None:
        """Bring the state machine up to ``now`` (and run the simulated peer in SIM)."""
        sup = self._sup
        if sup is None:
            return
        peer = self._sim_peer
        if peer is None:
            sup.tick(now)
            self._note_latch()
            return
        # Nobody polled for a while: skip the gap instead of replaying it.
        behind = (now - self._sim_next_ms) // self.period_ms
        if behind > _SIM_MAX_CATCHUP:
            self._sim_next_ms += (behind - _SIM_MAX_CATCHUP) * self.period_ms
        while self._sim_next_ms <= now:
            t = self._sim_next_ms
            if not self.sim_peer_silent:
                sup.receive(peer.next_heartbeat(t), t)
            peer.receive(sup.next_heartbeat(t), t)
            sup.tick(t)
            peer.tick(t)
            self._sim_next_ms += self.period_ms

    def rearm(self, *, operator_confirmed: bool) -> bool:
        """Deliberate human re-arm of a latched fault (clears the reported latch only).

        A successful re-arm also writes the cleared state, so a restart stays clear.
        """
        if self._sup is None:
            return False
        now = self._clock_ms()
        self._advance(now)
        if self._sim_peer is not None:
            self._sim_peer.rearm(operator_confirmed=operator_confirmed, now_ms=now)
        rearmed = self._sup.rearm(operator_confirmed=operator_confirmed, now_ms=now)
        self._note_latch()
        return rearmed

    # -- status ----------------------------------------------------------------------
    def status(self) -> ControllersStatus:
        """The full controller-status payload."""
        now = self._clock_ms()
        self._advance(now)
        sup = self._sup
        return ControllersStatus(
            timestamp=self._wall_clock(),
            source="simulated" if self.simulated else "hardware",
            simulated=self.simulated,
            authority="observe",
            estop_latched=estop_active(),
            local=LocalController(
                role=self.role,
                name=self.local_name,
                detail=None if self.role else "Set controllers.local.role in config.",
                boot_id=f"{sup.boot_id:08x}" if sup else None,
                uptime_s=self._uptime(),
                **self._identity,
            ),
            peer=self._peer(sup, now),
            heartbeat=self._heartbeat(sup, now),
            failover=self._failover(sup, now),
            mux=report.mux_status(self.simulated),
            relays=report.relay_chain(),
            halow=report.halow_status(),
        )

    def _peer(self, sup: PeerSupervisor | None, now: int) -> PeerController:
        role = other_role(self.role) if self.role else None
        if sup is None:
            return PeerController(
                role=role,
                name=self.peer_name,
                status=PeerStatus.NOT_CONFIGURED,
                detail="The heartbeat is not configured; see heartbeat.missing.",
                last_seen_age_ms=None,
                missed_heartbeats=None,
                received=0,
                rejected=0,
                sequence=None,
                boot_id=None,
                reported_state=None,
                reported_fault_bits=None,
                hears_us=None,
            )
        age, peer, status = sup.age_ms(now), sup.peer, sup.peer_status(now)
        if age is None:
            detail = "No heartbeat received from the peer since this process started."
        elif status is PeerStatus.OK:
            detail = None
        else:
            detail = (
                f"Last heartbeat {age} ms ago "
                f"(late at {sup.late_after_ms} ms, lost at {sup.lost_after_ms} ms)."
            )
        return PeerController(
            role=role,
            name=self.peer_name,
            status=status,
            detail=detail,
            last_seen_age_ms=age,
            missed_heartbeats=None if age is None else age // sup.period_ms,
            received=peer.received,
            rejected=peer.rejected,
            sequence=peer.last_sequence if peer.received else None,
            boot_id=None if peer.boot_id is None else f"{peer.boot_id:08x}",
            reported_state=peer.reported_state,
            reported_fault_bits=peer.reported_fault_bits,
            hears_us=peer.hears_us if peer.received else None,
        )

    def _heartbeat(self, sup: PeerSupervisor | None, now: int) -> HeartbeatLink:
        if self.simulated:
            state, detail = HeartbeatState.SIMULATED, "SIM_MODE: in-process simulated peer."
        elif sup is None:
            state = HeartbeatState.NOT_CONFIGURED
            detail = "Not configured; no socket is opened. Missing: " + "; ".join(self.missing)
        elif self._error or self._send is None:
            state = HeartbeatState.ERROR
            detail = self._error or "Configured, but the heartbeat transport is not started."
        else:
            state, detail = HeartbeatState.RUNNING, f"UDP heartbeat over {self.transport}."
        designed = None if self.transport is None else self.transport in DESIGNED_TRANSPORTS
        if designed is False:
            detail += " WiFi bench test: this is not the designed controller link."
        return HeartbeatLink(
            state=state,
            detail=detail,
            missing=[] if self.simulated else list(self.missing),
            transport=self.transport,
            designed_transport=designed,
            local_address=self.local_address,
            peer_address=self.peer_address,
            port=self.port,
            protocol_version=PROTOCOL_VERSION,
            period_ms=self.period_ms,
            late_after_ms=min(self._late_missed, self._lost_missed) * self.period_ms,
            lost_after_ms=self._lost_missed * self.period_ms,
            sent=sup.sequence if sup else 0,
            last_sent_age_ms=(
                None if sup is None or sup.last_tx_ms is None else max(0, now - sup.last_tx_ms)
            ),
            error=self._error,
        )

    def _failover(self, sup: PeerSupervisor | None, now: int) -> Failover:
        if sup is None:
            state, since, age_s, reason = FailoverState.NOT_CONFIGURED, None, None, None
            detail = "No heartbeat is configured, so the failover state machine is not running."
        else:
            state, reason = sup.state, sup.fault_reason
            age_ms = max(0, now - sup.state_since_ms)
            since, age_s = self._wall_clock() - timedelta(milliseconds=age_ms), age_ms / 1000
            detail = report.FAILOVER_DETAIL[state]
        return Failover(
            state=state,
            since=since,
            since_age_s=age_s,
            reason=reason,
            rearm_required=state is FailoverState.FAULT_LATCHED,
            action_taken="none",
            detail=detail,
            documented_response=list(report.DOCUMENTED_RESPONSE),
            needed_to_act=list(report.NEEDED_TO_ACT),
        )


_controller_link_service: ControllerLinkService | None = None


def get_controller_link_service() -> ControllerLinkService:
    """The process-wide controller link service."""
    global _controller_link_service
    if _controller_link_service is None:
        _controller_link_service = ControllerLinkService()
    return _controller_link_service


__all__ = [
    "KEY_ENV",
    "LATCH_ROW_ID",
    "UNREADABLE_LATCH_REASON",
    "ControllerLinkService",
    "get_controller_link_service",
]
