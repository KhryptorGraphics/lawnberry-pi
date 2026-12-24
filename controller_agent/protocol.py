"""Peer-heartbeat wire format and supervision, standalone copy for the backup controller.

This is a reimplementation of ``backend/src/services/controller_peer.py`` with
no import from the repository, because the Libre Alta has no checkout. The two
must stay byte-for-byte and decision-for-decision identical;
``tests/unit/test_controller_agent_protocol.py`` runs both and compares them.

Wire format version 1, 52 bytes, network byte order::

    4s  magic "LBHB"
    B   protocol version (1)
    B   sender (1 primary, 2 backup)
    B   state (0 boot_disarmed, 1 peer_validated, 2 run_authorized, 3 fault_latched)
    B   fault bits (no bit is assigned a meaning yet; always sent as 0)
    I   boot id of the sender (random per process start, never 0)
    I   sequence: the send count mod 2^32 (first frame 1; after 0xFFFFFFFF comes 0)
    I   boot id of the peer as last heard (0 = no peer heard yet)
    32s HMAC-SHA256 of the 20 bytes above

There is no timestamp in the packet. Freshness is judged only by the receiver's
own monotonic clock at the moment of reception, so the clocks of the two
machines are never compared.

Within one session (boot id) a frame is accepted only if it is newer than the
last accepted one by RFC 1982 serial-number arithmetic,
``0 < (seq - last) mod 2^32 < 2^31``; the first frame of a session is accepted
at any value. A peer restart is recognised by its new boot id, never by a low
sequence, and the ended session's boot id is retired so its frames stay rejected.

Rules and their sources. "Design" is
docs/2026-10-30-software-only-dual-controller-failover-design.md:

- heartbeat every 200 ms: design line 98;
- content (version, sender, session id, rising sequence, state, fault flags),
  authenticated, stale / repeated / replayed packets rejected, freshness by the
  local monotonic receive time: design line 99;
- peer failed at three missed heartbeats (600 ms): design line 100;
- states BOOT_DISARMED, PEER_VALIDATED, RUN_AUTHORIZED, FAULT_LATCHED: design
  lines 105-110; the latch is held across peer reconnect or reboot until a
  deliberate human re-arm: design lines 110 and 112;
- the backup monitors and shuts down, it never takes over driving:
  docs/2026-10-30-primary-backup-software-control.md line 13 and
  docs/2026-10-30-dual-controller-electrical-model.md line 25.

Not design rules, taken from the Pi side so both ends agree:

- "late" at two missed heartbeats (400 ms) is a display state only
  (controller_peer.py lines 34-36; plan/2026-11-22-alignment/05-controller-api.md
  lines 187-188);
- a peer that was never heard does not latch (controller_peer.py lines 229-230);
  the design pseudocode at line 139 would latch there;
- RUN_AUTHORIZED is never entered in this phase (05-controller-api.md line 208).

Pure logic: no clock, socket or hardware access.
"""

from __future__ import annotations

import enum
import hashlib
import hmac
import struct
from dataclasses import dataclass, field

HEARTBEAT_PERIOD_MS = 200
LOST_AFTER_MISSED = 3
LATE_AFTER_MISSED = 2  # display only, not in the design documents

PROTOCOL_VERSION = 1
_MAGIC = b"LBHB"
_BODY = struct.Struct("!4sBBBBIII")
_MAC_LEN = hashlib.sha256().digest_size
PACKET_LEN = _BODY.size + _MAC_LEN
SEQUENCE_MODULUS = 2**32


class Role(enum.Enum):
    PRIMARY = "primary"  # Raspberry Pi 5
    BACKUP = "backup"  # Libre Alta


class State(enum.Enum):
    BOOT_DISARMED = "boot_disarmed"
    PEER_VALIDATED = "peer_validated"
    RUN_AUTHORIZED = "run_authorized"  # decodable, never entered in the observe-only phase
    FAULT_LATCHED = "fault_latched"


class PeerStatus(enum.Enum):
    OK = "ok"
    LATE = "late"
    LOST = "lost"


_ROLE_CODE = {Role.PRIMARY: 1, Role.BACKUP: 2}
_CODE_ROLE = {code: role for role, code in _ROLE_CODE.items()}
_WIRE_STATES = (
    State.BOOT_DISARMED,
    State.PEER_VALIDATED,
    State.RUN_AUTHORIZED,
    State.FAULT_LATCHED,
)


def other_role(role: Role) -> Role:
    """The peer of ``role``."""
    return Role.BACKUP if role is Role.PRIMARY else Role.PRIMARY


def sequence_newer(seq: int, last: int) -> bool:
    """RFC 1982: ``seq`` follows ``last`` iff 0 < (seq - last) mod 2^32 < 2^31."""
    return 0 < (seq - last) % SEQUENCE_MODULUS < SEQUENCE_MODULUS // 2


@dataclass(frozen=True)
class Heartbeat:
    """One peer-health message. ``peer_boot_id`` 0 means "no peer seen yet"."""

    sender: Role
    boot_id: int
    sequence: int
    peer_boot_id: int
    state: State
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
    reported_state: State | None = None
    reported_fault_bits: int | None = None
    received: int = 0
    rejected: int = 0


class PeerSupervisor:
    """One controller's heartbeat bookkeeping and failover state machine.

    Every method takes the time as integer milliseconds of a monotonic clock.
    A latched fault changes the reported state and nothing else.
    """

    def __init__(
        self,
        role: Role,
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
        self.state = State.BOOT_DISARMED
        self.state_since_ms = now_ms
        self.fault_reason: str | None = None
        self.sequence = 0
        self.last_tx_ms: int | None = None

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
                if self.state is not State.BOOT_DISARMED:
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
        if self.state is State.BOOT_DISARMED and peer.hears_us:
            self._enter(State.PEER_VALIDATED, now_ms)
        # Edge-triggered, so a re-armed controller is not re-latched by every
        # further heartbeat of a peer that is still latched.
        newly_faulted = (
            message.state is State.FAULT_LATCHED and peer.reported_state is not State.FAULT_LATCHED
        )
        peer.reported_state = message.state
        peer.reported_fault_bits = message.fault_bits
        if newly_faulted:
            self.latch("peer_reported_fault", now_ms)
        return True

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

        A peer never heard does not latch (the controller stays BOOT_DISARMED).
        """
        if self.state is State.FAULT_LATCHED:
            return
        age = self.age_ms(now_ms)
        if age is not None and age >= self.lost_after_ms:
            self.latch("peer_timeout", now_ms)

    def latch(self, reason: str, now_ms: int) -> None:
        """Enter FAULT_LATCHED. Idempotent: the first reason and time are kept."""
        if self.state is State.FAULT_LATCHED:
            return
        self.fault_reason = reason
        self._enter(State.FAULT_LATCHED, now_ms)

    def rearm(self, *, operator_confirmed: bool, now_ms: int) -> bool:
        """Deliberate human re-arm: FAULT_LATCHED to PEER_VALIDATED, only with a fresh peer."""
        if not operator_confirmed or self.state is not State.FAULT_LATCHED:
            return False
        age = self.age_ms(now_ms)
        if age is None or age >= self.lost_after_ms or not self.peer.hears_us:
            return False
        self.fault_reason = None
        self._enter(State.PEER_VALIDATED, now_ms)
        return True

    def _enter(self, state: State, now_ms: int) -> None:
        self.state = state
        self.state_since_ms = now_ms
