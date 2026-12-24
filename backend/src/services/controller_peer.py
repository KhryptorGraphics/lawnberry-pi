"""Peer-heartbeat protocol and supervision for the dual-controller link.

Pure logic: no clock, socket or hardware access. Every method takes the time
as integer milliseconds of a monotonic clock, so tests drive it with a fake
clock and the service drives it from ``time.monotonic_ns``.

Documented (docs/2026-10-30-software-only-dual-controller-failover-design.md):

- heartbeat every 200 ms, peer failed at three missed (600 ms): section 4,
  lines 98-100, and the pseudocode at lines 133-135;
- content: protocol version, sender, boot/session id, rising sequence, state,
  fault flags; authenticated; stale, repeated or replayed packets rejected;
  freshness by the local monotonic receive time: line 99;
- states BOOT_DISARMED, PEER_VALIDATED, RUN_AUTHORIZED, FAULT_LATCHED, the
  latch held across peer reconnect until a deliberate human re-arm: lines
  105-112.

Not documented, defined here (wire format version 1): the byte layout and the
MAC. The documents give the fields and "authenticate", not the framing, the
port or the algorithm. See ``pack`` / ``unpack``.

Sequence (same rule in controller_agent/protocol.py): the wire value is the send
count mod 2^32, so it wraps from 0xFFFFFFFF to 0. Within one session (boot id)
a frame is accepted only if it is newer than the last accepted one by RFC 1982
serial-number arithmetic, ``0 < (seq - last) mod 2^32 < 2^31``. The first frame
of a session is accepted at any value. A peer restart is recognised by its new
boot id, never by a low sequence; the ended session's boot id is retired, so its
frames stay rejected whatever their sequence.
"""

from __future__ import annotations

import hashlib
import hmac
import struct
from dataclasses import dataclass, field

from ..models.controller_link import ControllerRole, FailoverState, PeerStatus

HEARTBEAT_PERIOD_MS = 200  # failover design line 98
LOST_AFTER_MISSED = 3  # failover design line 100 (three missed, ~600 ms)
# The documents define no "late" state. Display-only choice: two whole periods
# with nothing received, so one period of jitter on a healthy link stays "ok".
LATE_AFTER_MISSED = 2

PROTOCOL_VERSION = 1
_MAGIC = b"LBHB"
# magic, version, sender, state, fault bits, boot id, sequence, peer boot id
_BODY = struct.Struct("!4sBBBBIII")
_MAC_LEN = hashlib.sha256().digest_size
PACKET_LEN = _BODY.size + _MAC_LEN
SEQUENCE_MODULUS = 2**32

_ROLE_CODE = {ControllerRole.PRIMARY: 1, ControllerRole.BACKUP: 2}
_CODE_ROLE = {code: role for role, code in _ROLE_CODE.items()}
_WIRE_STATES = (
    FailoverState.BOOT_DISARMED,
    FailoverState.PEER_VALIDATED,
    FailoverState.RUN_AUTHORIZED,
    FailoverState.FAULT_LATCHED,
)


def other_role(role: ControllerRole) -> ControllerRole:
    """The peer of ``role``."""
    return ControllerRole.BACKUP if role is ControllerRole.PRIMARY else ControllerRole.PRIMARY


def sequence_newer(seq: int, last: int) -> bool:
    """RFC 1982: ``seq`` follows ``last`` iff 0 < (seq - last) mod 2^32 < 2^31."""
    return 0 < (seq - last) % SEQUENCE_MODULUS < SEQUENCE_MODULUS // 2


@dataclass(frozen=True, slots=True)
class Heartbeat:
    """One peer-health message. ``peer_boot_id`` 0 means "no peer seen yet"."""

    sender: ControllerRole
    boot_id: int
    sequence: int
    peer_boot_id: int
    state: FailoverState
    fault_bits: int = 0
    version: int = PROTOCOL_VERSION


def pack(message: Heartbeat, key: bytes) -> bytes:
    """Serialize a heartbeat and append its HMAC-SHA256."""
    body = _BODY.pack(
        _MAGIC,
        message.version,
        _ROLE_CODE[message.sender],
        _WIRE_STATES.index(message.state),
        message.fault_bits & 0xFF,
        message.boot_id,
        message.sequence,
        message.peer_boot_id,
    )
    return body + hmac.new(key, body, hashlib.sha256).digest()


def unpack(data: bytes, key: bytes) -> Heartbeat | None:
    """Parse and authenticate a datagram. None for anything malformed or unauthenticated."""
    if len(data) != PACKET_LEN:
        return None
    body, mac = data[: _BODY.size], data[_BODY.size :]
    if not hmac.compare_digest(mac, hmac.new(key, body, hashlib.sha256).digest()):
        return None
    magic, version, sender, state, fault_bits, boot_id, sequence, peer_boot_id = _BODY.unpack(body)
    if magic != _MAGIC or sender not in _CODE_ROLE or state >= len(_WIRE_STATES):
        return None
    return Heartbeat(
        sender=_CODE_ROLE[sender],
        boot_id=boot_id,
        sequence=sequence,
        peer_boot_id=peer_boot_id,
        state=_WIRE_STATES[state],
        fault_bits=fault_bits,
        version=version,
    )


@dataclass
class PeerRecord:
    """What the local controller knows about its peer."""

    boot_id: int | None = None
    last_sequence: int = -1
    last_rx_ms: int | None = None
    retired_boot_ids: set[int] = field(default_factory=set)
    hears_us: bool = False
    reported_state: FailoverState | None = None
    reported_fault_bits: int | None = None
    received: int = 0
    rejected: int = 0


class PeerSupervisor:
    """One controller's heartbeat bookkeeping and failover state machine.

    A latched fault changes the reported state and nothing else; ControllerLinkService acts on it.
    """

    def __init__(
        self,
        role: ControllerRole,
        boot_id: int,
        now_ms: int,
        period_ms: int = HEARTBEAT_PERIOD_MS,
        lost_after_missed: int = LOST_AFTER_MISSED,
        late_after_missed: int = LATE_AFTER_MISSED,
    ) -> None:
        self.role = role
        self.peer_role = other_role(role)
        self.boot_id = boot_id
        self.period_ms = period_ms
        self.lost_after_ms = period_ms * lost_after_missed
        self.late_after_ms = min(period_ms * late_after_missed, self.lost_after_ms)
        self.peer = PeerRecord()
        self.state = FailoverState.BOOT_DISARMED
        self.state_since_ms = now_ms
        self.fault_reason: str | None = None
        self.sequence = 0
        self.last_tx_ms: int | None = None

    # -- transmit ------------------------------------------------------------------
    def next_heartbeat(self, now_ms: int) -> Heartbeat:
        """The next heartbeat to send. ``sequence`` counts sends; the wire value wraps at 2^32."""
        self.sequence += 1
        self.last_tx_ms = now_ms
        return Heartbeat(
            sender=self.role,
            boot_id=self.boot_id,
            sequence=self.sequence % SEQUENCE_MODULUS,
            peer_boot_id=self.peer.boot_id or 0,
            state=self.state,
        )

    # -- receive -------------------------------------------------------------------
    def reject(self) -> None:
        """Count a datagram dropped before it became a ``Heartbeat`` (bad MAC, wrong source)."""
        self.peer.rejected += 1

    def receive(self, message: Heartbeat, now_ms: int) -> bool:
        """Accept a peer heartbeat. False means it did not refresh freshness."""
        peer = self.peer
        if (
            message.version != PROTOCOL_VERSION
            or message.sender is not self.peer_role
            or message.peer_boot_id not in (0, self.boot_id)  # addressed to another session
            or message.boot_id in peer.retired_boot_ids  # replay of an ended session
        ):
            peer.rejected += 1
            return False
        if message.boot_id != peer.boot_id:
            if peer.boot_id is not None:
                peer.retired_boot_ids.add(peer.boot_id)
                if self.state is not FailoverState.BOOT_DISARMED:
                    # A restart can be over before the timeout; the peer that was trusted is gone.
                    self.latch("peer_session_changed", now_ms)
            peer.boot_id = message.boot_id
            peer.last_sequence = -1
            peer.hears_us = False
            peer.reported_state = None
        # The first frame of a session (last_sequence -1) is never compared.
        if peer.last_sequence >= 0 and not sequence_newer(message.sequence, peer.last_sequence):
            peer.rejected += 1  # duplicate, replayed or out of order, also across the wrap
            return False
        peer.last_sequence = message.sequence
        peer.last_rx_ms = now_ms
        peer.received += 1
        if message.peer_boot_id == self.boot_id:
            peer.hears_us = True
        if self.state is FailoverState.BOOT_DISARMED and peer.hears_us:
            self._enter(FailoverState.PEER_VALIDATED, now_ms)
        # Edge-triggered, so a re-armed controller is not re-latched by every
        # further heartbeat of a peer that is still latched.
        newly_faulted = (
            message.state is FailoverState.FAULT_LATCHED
            and peer.reported_state is not FailoverState.FAULT_LATCHED
        )
        peer.reported_state = message.state
        peer.reported_fault_bits = message.fault_bits
        if newly_faulted:
            self.latch("peer_reported_fault", now_ms)
        return True

    # -- supervision ---------------------------------------------------------------
    def age_ms(self, now_ms: int) -> int | None:
        """Milliseconds since the last accepted heartbeat, None if there was none."""
        if self.peer.last_rx_ms is None:
            return None
        return max(0, now_ms - self.peer.last_rx_ms)

    def peer_status(self, now_ms: int) -> PeerStatus:
        """Classify the peer by heartbeat age. Lost at ``age >= lost_after_ms``."""
        age = self.age_ms(now_ms)
        if age is None or age >= self.lost_after_ms:
            return PeerStatus.LOST
        if age >= self.late_after_ms:
            return PeerStatus.LATE
        return PeerStatus.OK

    def tick(self, now_ms: int) -> None:
        """Latch ``peer_timeout`` once a peer that was heard goes quiet for the timeout.

        A peer never heard does not latch (the controller stays BOOT_DISARMED),
        as in hardware/control/dual_controller_sim.py ``DualControllerHost.tick``.
        """
        if self.state is FailoverState.FAULT_LATCHED:
            return
        age = self.age_ms(now_ms)
        if age is not None and age >= self.lost_after_ms:
            self.latch("peer_timeout", now_ms)

    def latch(self, reason: str, now_ms: int) -> None:
        """Enter FAULT_LATCHED. Idempotent: the first reason and time are kept."""
        if self.state is FailoverState.FAULT_LATCHED:
            return
        self.fault_reason = reason
        self._enter(FailoverState.FAULT_LATCHED, now_ms)

    def rearm(self, *, operator_confirmed: bool, now_ms: int) -> bool:
        """Deliberate human re-arm: FAULT_LATCHED to PEER_VALIDATED, only with a fresh peer."""
        if not operator_confirmed or self.state is not FailoverState.FAULT_LATCHED:
            return False
        age = self.age_ms(now_ms)
        if age is None or age >= self.lost_after_ms or not self.peer.hears_us:
            return False
        self.fault_reason = None
        self._enter(FailoverState.PEER_VALIDATED, now_ms)
        return True

    def _enter(self, state: FailoverState, now_ms: int) -> None:
        self.state = state
        self.state_since_ms = now_ms


__all__ = [
    "HEARTBEAT_PERIOD_MS",
    "LATE_AFTER_MISSED",
    "LOST_AFTER_MISSED",
    "PACKET_LEN",
    "PROTOCOL_VERSION",
    "SEQUENCE_MODULUS",
    "Heartbeat",
    "PeerRecord",
    "PeerSupervisor",
    "other_role",
    "pack",
    "sequence_newer",
    "unpack",
]
