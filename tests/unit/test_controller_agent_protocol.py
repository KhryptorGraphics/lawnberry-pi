"""Backup-controller agent: its codec and state machine against the Pi side's, run together.

``controller_agent.protocol`` is a standalone copy of
``backend/src/services/controller_peer.py`` (the Alta has no repository). These
tests are what keeps the two identical: same bytes, same accept/reject
decisions, same state machine, for the same inputs.
"""

import itertools
import random
import struct

import pytest

from backend.src.models.controller_link import ControllerRole, FailoverState
from backend.src.services import controller_peer as pi
from controller_agent import protocol as agent

KEY = b"cross-test-key"
PI_ROLE = {agent.Role.PRIMARY: ControllerRole.PRIMARY, agent.Role.BACKUP: ControllerRole.BACKUP}
PI_STATE = {state: FailoverState(state.value) for state in agent.State}
EDGE_INTS = (0, 1, 0x7FFFFFFF, 0x80000000, 0xDEADBEEF, 0xFFFFFFFF)


def _both(sender, state, boot_id, sequence, peer_boot_id, fault_bits=0, version=1):
    """The same heartbeat as an agent object and as a Pi object."""
    return (
        agent.Heartbeat(sender, boot_id, sequence, peer_boot_id, state, fault_bits, version),
        pi.Heartbeat(
            PI_ROLE[sender], boot_id, sequence, peer_boot_id, PI_STATE[state], fault_bits, version
        ),
    )


def _fields(message) -> tuple:
    return (
        message.sender.value,
        message.boot_id,
        message.sequence,
        message.peer_boot_id,
        message.state.value,
        message.fault_bits,
        message.version,
    )


# ------------------------------------ constants ------------------------------------


def test_constants_match_the_pi_side():
    assert agent.PACKET_LEN == pi.PACKET_LEN == 52
    assert agent.PROTOCOL_VERSION == pi.PROTOCOL_VERSION == 1
    assert agent.HEARTBEAT_PERIOD_MS == pi.HEARTBEAT_PERIOD_MS == 200
    assert agent.LOST_AFTER_MISSED == pi.LOST_AFTER_MISSED == 3
    assert agent.LATE_AFTER_MISSED == pi.LATE_AFTER_MISSED == 2
    assert agent._BODY.format == pi._BODY.format == "!4sBBBBIII"  # network byte order
    assert agent._MAGIC == pi._MAGIC
    assert [s.value for s in agent._WIRE_STATES] == [s.value for s in pi._WIRE_STATES]
    assert {r.value: c for r, c in agent._ROLE_CODE.items()} == {
        r.value: c for r, c in pi._ROLE_CODE.items()
    }
    # Every state and role the Pi can put on the wire exists here, by the same name.
    assert {s.value for s in agent.State} == {s.value for s in FailoverState} - {"not_configured"}
    assert {r.value for r in agent.Role} == {r.value for r in ControllerRole}


# -------------------------------------- codec --------------------------------------


@pytest.mark.parametrize("sender", list(agent.Role))
@pytest.mark.parametrize("state", list(agent.State))
def test_every_field_encodes_to_the_same_bytes_and_decodes_across(sender, state):
    for boot_id, sequence, peer_boot_id in itertools.product(EDGE_INTS, repeat=3):
        for fault_bits in (0, 1, 0x80, 0xFF):
            ours, theirs = _both(sender, state, boot_id, sequence, peer_boot_id, fault_bits)
            packet = agent.pack(ours, KEY)
            assert packet == pi.pack(theirs, KEY)
            assert len(packet) == 52
            # HMAC made by one implementation verifies in the other, both directions.
            assert _fields(pi.unpack(packet, KEY)) == _fields(ours)
            assert _fields(agent.unpack(pi.pack(theirs, KEY), KEY)) == _fields(theirs)


def test_byte_layout_is_big_endian_and_as_documented():
    ours, _ = _both(
        agent.Role.BACKUP, agent.State.FAULT_LATCHED, 0x01020304, 0x0A0B0C0D, 0x11223344
    )
    packet = agent.pack(ours, KEY)
    assert packet[:20] == (
        b"LBHB" + bytes([1, 2, 3, 0]) + bytes.fromhex("010203040a0b0c0d11223344")
    )


def test_fault_bits_are_masked_to_one_byte_on_both_sides():
    ours, theirs = _both(agent.Role.BACKUP, agent.State.BOOT_DISARMED, 1, 1, 0, fault_bits=0x1FF)
    assert agent.pack(ours, KEY) == pi.pack(theirs, KEY)
    assert agent.unpack(agent.pack(ours, KEY), KEY).fault_bits == 0xFF


def _signed(body: bytes) -> bytes:
    import hashlib
    import hmac

    return body + hmac.new(KEY, body, hashlib.sha256).digest()


def _body(magic=b"LBHB", version=1, sender=2, state=1, bits=0, boot=5, seq=6, peer=7) -> bytes:
    return struct.pack("!4sBBBBIII", magic, version, sender, state, bits, boot, seq, peer)


GOOD = _signed(_body())
BAD_PACKETS = {
    "empty": b"",
    "truncated_body": GOOD[:19],
    "truncated_mac": GOOD[:-1],
    "one_byte_extra": GOOD + b"\x00",
    "mac_only": GOOD[20:],
    "body_bit_flipped": bytes([GOOD[0] ^ 1]) + GOOD[1:],
    "sequence_bit_flipped": GOOD[:15] + bytes([GOOD[15] ^ 1]) + GOOD[16:],
    "mac_bit_flipped": GOOD[:-1] + bytes([GOOD[-1] ^ 1]),
    "bad_magic_valid_mac": _signed(_body(magic=b"LBHX")),
    "sender_0_valid_mac": _signed(_body(sender=0)),
    "sender_3_valid_mac": _signed(_body(sender=3)),
    "state_4_valid_mac": _signed(_body(state=4)),
    "state_255_valid_mac": _signed(_body(state=255)),
    "little_endian_body": _signed(struct.pack("<4sBBBBIII", b"LBHB", 1, 2, 1, 0, 5, 6, 7))[:20]
    + GOOD[20:],
}


def test_the_reference_packet_is_accepted_by_both():
    assert _fields(agent.unpack(GOOD, KEY)) == _fields(pi.unpack(GOOD, KEY))
    assert _fields(agent.unpack(GOOD, KEY)) == ("backup", 5, 6, 7, "peer_validated", 0, 1)


@pytest.mark.parametrize("name", list(BAD_PACKETS))
def test_malformed_packets_are_rejected_by_both(name):
    assert agent.unpack(BAD_PACKETS[name], KEY) is None
    assert pi.unpack(BAD_PACKETS[name], KEY) is None


@pytest.mark.parametrize("wrong", [b"", b"cross-test-kex", KEY + b"\n", KEY.upper()])
def test_wrong_key_is_rejected_across_implementations(wrong):
    ours, theirs = _both(agent.Role.PRIMARY, agent.State.PEER_VALIDATED, 9, 9, 9)
    assert pi.unpack(agent.pack(ours, KEY), wrong) is None
    assert agent.unpack(pi.pack(theirs, KEY), wrong) is None
    assert agent.unpack(agent.pack(ours, wrong), KEY) is None


def test_wrong_version_decodes_but_is_refused_by_both_supervisors():
    """Both sides authenticate any version in ``unpack`` and refuse it in ``receive``."""
    packet = _signed(_body(version=2, sender=1, peer=0))
    ours, theirs = agent.unpack(packet, KEY), pi.unpack(packet, KEY)
    assert ours.version == theirs.version == 2
    a = agent.PeerSupervisor(agent.Role.BACKUP, 0xB2, 0)
    p = pi.PeerSupervisor(ControllerRole.BACKUP, 0xB2, 0)
    assert a.receive(ours, 0) is False and p.receive(theirs, 0) is False
    assert a.peer.rejected == p.peer.rejected == 1 and a.peer.last_rx_ms is None


def test_sequence_at_the_32_bit_limit():
    """0xFFFFFFFF is the last sequence either side can send; one more cannot be encoded.

    At 5 Hz that is 27 years of one process, and a restart begins a new session at 1.
    """
    ours, theirs = _both(agent.Role.BACKUP, agent.State.PEER_VALIDATED, 1, 0xFFFFFFFF, 1)
    assert agent.pack(ours, KEY) == pi.pack(theirs, KEY)
    ours, theirs = _both(agent.Role.BACKUP, agent.State.PEER_VALIDATED, 1, 2**32, 1)
    with pytest.raises(struct.error):
        agent.pack(ours, KEY)
    with pytest.raises(struct.error):
        pi.pack(theirs, KEY)
    # A wrapped (smaller) sequence in the same session is a replay to both receivers.
    a = agent.PeerSupervisor(agent.Role.BACKUP, 7, 0)
    p = pi.PeerSupervisor(ControllerRole.BACKUP, 7, 0)
    for seq, expected in ((0xFFFFFFFF, True), (0, False), (1, False)):
        ours, theirs = _both(agent.Role.PRIMARY, agent.State.BOOT_DISARMED, 3, seq, 7)
        assert a.receive(ours, 10) is expected and p.receive(theirs, 10) is expected


def test_there_is_no_timestamp_on_the_wire():
    """Freshness is the receiver's own monotonic receive time; nothing is compared across hosts."""
    ours, _ = _both(agent.Role.PRIMARY, agent.State.BOOT_DISARMED, 3, 1, 0)
    packet = agent.pack(ours, KEY)
    for sender_clock in (0, 10**12):  # the sender's clock is not an input to pack at all
        backup = agent.PeerSupervisor(agent.Role.BACKUP, 7, sender_clock)
        assert backup.receive(agent.unpack(packet, KEY), sender_clock + 5)
        assert backup.age_ms(sender_clock + 5) == 0


# ------------------------- the two state machines, side by side -------------------------


def _snapshot(sup, now: int) -> tuple:
    peer = sup.peer
    return (
        sup.state.value,
        sup.fault_reason,
        sup.state_since_ms,
        sup.sequence,
        sup.peer_status(now).value,
        sup.age_ms(now),
        peer.boot_id,
        peer.last_sequence,
        peer.hears_us,
        peer.reported_state.value if peer.reported_state else None,
        peer.reported_fault_bits,
        peer.received,
        peer.rejected,
        sorted(peer.retired_boot_ids),
    )


@pytest.mark.parametrize("seed", range(40))
def test_agent_and_pi_supervisors_make_identical_decisions(seed):
    """Random traffic (fresh, replayed, stale-session, misaddressed, faulted) and long gaps."""
    rng = random.Random(seed)
    a = agent.PeerSupervisor(agent.Role.BACKUP, 0xB2, 0)
    p = pi.PeerSupervisor(ControllerRole.BACKUP, 0xB2, 0)
    now, seq, peer_boot = 0, 0, 0xA1
    states = list(agent.State)
    seen_states = set()
    for _ in range(400):
        now += rng.choice((0, 1, 50, 199, 200, 201, 399, 400, 599, 600, 601, 5000))
        op = rng.random()
        if op < 0.55:
            kind = rng.random()
            if kind < 0.70:
                seq += 1
                send_seq = seq
            elif kind < 0.85:
                send_seq = rng.randint(0, max(seq, 1))  # replay or duplicate
            else:
                peer_boot, seq = rng.choice((0xA1, 0xA2, 0xA3)), rng.randint(1, 5)
                send_seq = seq
            ours, theirs = _both(
                rng.choice((agent.Role.PRIMARY,) * 9 + (agent.Role.BACKUP,)),
                rng.choice(states[:2] * 4 + states),
                peer_boot,
                send_seq,
                rng.choice((0xB2,) * 6 + (0, 0xBAD)),
                rng.choice((0, 0, 3)),
                rng.choice((1,) * 9 + (2,)),
            )
            packet = agent.pack(ours, KEY)
            assert packet == pi.pack(theirs, KEY)
            assert a.receive(agent.unpack(packet, KEY), now) == p.receive(
                pi.unpack(packet, KEY), now
            )
        elif op < 0.80:
            a.tick(now)
            p.tick(now)
        elif op < 0.90:
            confirmed = rng.random() < 0.8
            assert a.rearm(operator_confirmed=confirmed, now_ms=now) == p.rearm(
                operator_confirmed=confirmed, now_ms=now
            )
        else:
            assert agent.pack(a.next_heartbeat(now), KEY) == pi.pack(p.next_heartbeat(now), KEY)
        assert _snapshot(a, now) == _snapshot(p, now)
        seen_states.add(a.state)
    assert agent.State.RUN_AUTHORIZED not in seen_states  # never produced in this phase
    assert agent.State.FAULT_LATCHED in seen_states


# ------------------------------ backup role, fake clock ------------------------------


def _hb(seq: int, *, state=agent.State.PEER_VALIDATED, boot=0xA1, hears=0xB2) -> agent.Heartbeat:
    return agent.Heartbeat(agent.Role.PRIMARY, boot, seq, hears, state)


def _validated_backup() -> agent.PeerSupervisor:
    backup = agent.PeerSupervisor(agent.Role.BACKUP, 0xB2, 0)
    assert backup.state is agent.State.BOOT_DISARMED
    assert backup.receive(_hb(1, hears=0), 0)  # the primary has not heard us yet
    assert backup.state is agent.State.BOOT_DISARMED
    assert backup.receive(_hb(2), 200)  # now it echoes our session: two-way
    assert backup.state is agent.State.PEER_VALIDATED
    return backup


@pytest.mark.parametrize(
    ("age", "status", "latched"),
    [
        (0, "ok", False),
        (399, "ok", False),
        (400, "late", False),  # two whole periods with nothing received
        (599, "late", False),
        (600, "lost", True),  # three missed
        (601, "lost", True),
        (60_000, "lost", True),
    ],
)
def test_peer_classification_and_latch_at_each_threshold(age, status, latched):
    backup = _validated_backup()
    now = 200 + age
    backup.tick(now)
    assert backup.peer_status(now).value == status
    assert (backup.state is agent.State.FAULT_LATCHED) is latched
    assert backup.fault_reason == ("peer_timeout" if latched else None)


def test_a_primary_never_heard_is_lost_but_does_not_latch():
    backup = agent.PeerSupervisor(agent.Role.BACKUP, 0xB2, 0)
    backup.tick(10_000_000)
    assert backup.peer_status(10_000_000) is agent.PeerStatus.LOST
    assert backup.state is agent.State.BOOT_DISARMED


def test_latch_survives_primary_reconnect_and_reboot_until_rearm():
    backup = _validated_backup()
    backup.tick(800)
    assert backup.state is agent.State.FAULT_LATCHED
    assert backup.receive(_hb(3), 5000)  # same session returns
    assert backup.peer_status(5000) is agent.PeerStatus.OK
    assert backup.state is agent.State.FAULT_LATCHED
    assert backup.receive(_hb(1, boot=0xA9, hears=0), 5200)  # the primary rebooted
    backup.tick(5200)
    assert backup.state is agent.State.FAULT_LATCHED
    assert backup.next_heartbeat(5200).state is agent.State.FAULT_LATCHED  # keeps publishing it


def test_rearm_is_refused_while_the_primary_is_lost_or_does_not_hear_us():
    backup = _validated_backup()
    backup.tick(800)
    assert backup.rearm(operator_confirmed=True, now_ms=800) is False  # still lost
    assert backup.receive(_hb(1, boot=0xA9, hears=0), 900)
    assert backup.rearm(operator_confirmed=True, now_ms=900) is False  # heard, not two-way
    assert backup.receive(_hb(2, boot=0xA9), 1100)
    assert backup.rearm(operator_confirmed=False, now_ms=1100) is False  # not a human decision
    assert backup.rearm(operator_confirmed=True, now_ms=1100 + 600) is False  # went stale again
    assert backup.receive(_hb(3, boot=0xA9), 1800)
    assert backup.rearm(operator_confirmed=True, now_ms=1800) is True
    assert (backup.state, backup.fault_reason) == (agent.State.PEER_VALIDATED, None)


def test_primary_reporting_a_fault_latches_the_backup_once():
    backup = _validated_backup()
    assert backup.receive(_hb(3, state=agent.State.FAULT_LATCHED), 400)
    assert (backup.state, backup.fault_reason) == (agent.State.FAULT_LATCHED, "peer_reported_fault")
    assert backup.rearm(operator_confirmed=True, now_ms=400) is True
    # The primary is still latched: that must not re-latch a re-armed backup.
    assert backup.receive(_hb(4, state=agent.State.FAULT_LATCHED), 600)
    assert backup.state is agent.State.PEER_VALIDATED


def test_backup_never_reaches_run_authorized_even_when_the_primary_claims_it():
    backup = _validated_backup()
    for i in range(3, 50):
        assert backup.receive(_hb(i, state=agent.State.RUN_AUTHORIZED), i * 200)
        backup.tick(i * 200)
        assert backup.state is agent.State.PEER_VALIDATED


def test_replayed_and_stale_session_packets_do_not_refresh_freshness():
    backup = _validated_backup()
    assert backup.receive(_hb(2), 300) is False  # duplicate
    assert backup.receive(_hb(1), 300) is False  # out of order
    assert backup.age_ms(300) == 100
    assert backup.receive(_hb(1, boot=0xA9), 400)  # new primary session retires 0xA1
    assert backup.receive(_hb(99), 500) is False  # recorded traffic of the ended session
    assert (
        backup.receive(_hb(5, boot=0xA9, hears=0xBAD), 500) is False
    )  # addressed to another session
    assert backup.receive(agent.Heartbeat(agent.Role.BACKUP, 0xA9, 9, 0xB2, backup.state), 500) is (
        False
    )  # our own role: a reflection
    assert backup.peer.rejected == 5 and backup.age_ms(500) == 100
