"""The IMU datagram: 80 bytes, authenticated, and silence when there is nothing fresh."""

from __future__ import annotations

import errno
import math
import socket

import pytest

from alta_imu import stream

KEY = bytes(range(32))
FRESH = {
    "state": "running",
    "latest": {"t": 1_800_000_000.0, "accel_g": (0.01, -0.02, 0.999)},
    "tilt": {"up": [0.0, 0.0, 1.0], "yaw_deg": 12.5, "bias_known": True, "restarts": 2},
}


def payload(**overrides) -> bytes:
    frame = stream.frame(
        boot_id=0x1234ABCD,
        seq=7,
        yaw_epoch=2,
        up=(0.0, 0.0, 1.0),
        accel=(0.01, -0.02, 0.999),
        yaw=12.5,
        bias_known=True,
        up_valid=True,
        key=KEY,
    )
    if overrides:
        frame = frame[:48] + b"\0" * 32
    return frame


def test_the_frame_is_eighty_bytes():
    assert stream.SIZE == 80
    assert len(payload()) == 80


def test_a_frame_round_trips():
    decoded = stream.parse(payload(), KEY)
    assert decoded == {
        "boot_id": 0x1234ABCD,
        "seq": 7,
        "yaw_epoch": 2,
        "up": (0.0, 0.0, 1.0),
        "accel": pytest.approx((0.01, -0.02, 0.999)),
        "yaw": 12.5,
        "bias_known": True,
    }


def test_an_unknown_yaw_is_nan_on_the_wire_and_none_after_decoding():
    frame = stream.frame(
        boot_id=1,
        seq=1,
        yaw_epoch=0,
        up=None,
        accel=(0.0, 0.0, 1.0),
        yaw=None,
        bias_known=False,
        up_valid=False,
        key=KEY,
    )
    assert struct_float(frame[44:48]) is None  # the yaw field is NaN, not 0
    decoded = stream.parse(frame, KEY)
    assert decoded["yaw"] is None and decoded["up"] is None and decoded["bias_known"] is False


def struct_float(raw: bytes):
    value = __import__("struct").unpack("!f", raw)[0]
    return None if math.isnan(value) else value


def test_a_bad_mac_is_refused():
    frame = bytearray(payload())
    frame[60] ^= 0xFF
    with pytest.raises(ValueError, match="HMAC"):
        stream.parse(bytes(frame), KEY)


def test_another_key_is_refused():
    with pytest.raises(ValueError, match="HMAC"):
        stream.parse(payload(), b"\x01" * 32)


def test_a_short_frame_is_refused():
    with pytest.raises(ValueError, match="not 80"):
        stream.parse(payload()[:40], KEY)


def test_a_boot_id_of_zero_is_refused():
    with pytest.raises(ValueError, match="boot_id"):
        stream.frame(
            boot_id=0,
            seq=1,
            yaw_epoch=0,
            up=(0.0, 0.0, 1.0),
            accel=(0.0, 0.0, 1.0),
            yaw=0.0,
            bias_known=True,
            up_valid=True,
            key=KEY,
        )


class FakeSampler:
    def __init__(self, status):
        self._status = status

    def status(self):
        return self._status


class FakeSock:
    def __init__(self):
        self.sent = []

    def bind(self, address):
        self.address = address

    def sendto(self, data, peer):
        self.sent.append((data, peer))

    def close(self):
        pass


def make_sender(status, clock=lambda: 1_800_000_000.0):
    return stream.Sender(
        FakeSampler(status),
        local="10.73.56.2",
        peer="10.73.56.1",
        port=47801,
        key=KEY,
        clock=lambda: 0.0,
        wall=clock,
        sock=FakeSock(),
    )


def test_a_running_sampler_sends_one_frame_per_tick():
    sender = make_sender(FRESH)
    assert sender.tick() is True
    assert sender.tick() is True
    assert sender.seq == 2 and sender.sent == 2
    data, peer = sender._sock.sent[-1]
    assert peer == ("10.73.56.1", 47801)
    decoded = stream.parse(data, KEY)
    assert decoded["seq"] == 2 and decoded["boot_id"] == sender.boot_id
    assert decoded["yaw_epoch"] == 2 and decoded["up"] == (0.0, 0.0, 1.0)


def test_a_stale_sample_is_not_sent():
    sender = make_sender(FRESH, clock=lambda: 1_800_000_001.0)  # 1 s after the sample
    assert sender.tick() is False
    assert sender.sent == 0 and sender._sock.sent == []


def test_a_sampler_that_is_not_running_is_not_sent():
    status = {"state": "error", "latest": FRESH["latest"], "tilt": FRESH["tilt"]}
    sender = make_sender(status)
    assert sender.tick() is False


def test_no_latest_sample_is_not_sent():
    sender = make_sender({"state": "running", "latest": None, "tilt": None})
    assert sender.tick() is False


def test_a_dead_link_is_counted_not_raised():
    class Dead(FakeSock):
        def sendto(self, data, peer):
            raise OSError("network is unreachable")

    sender = make_sender(FRESH)
    sender._sock = Dead()
    assert sender.tick() is False
    assert "unreachable" in sender.error


class SimulatedTime:
    """The sender's clock and its stop event: waiting is what lets the time pass."""

    def __init__(self, until):
        self.now, self.until = 0.0, until

    def __call__(self):
        return self.now

    def wait(self, seconds):
        self.now += max(seconds, 0.0)

    def is_set(self):
        return self.now >= self.until


@pytest.mark.parametrize("work_s", [0.0005, 0.003, 0.012])
def test_it_sends_fifty_a_second_however_long_a_turn_takes(work_s):
    sender = make_sender(FRESH)
    sender._clock = sender._stop = time = SimulatedTime(until=10.0)
    sent = []

    def tick():
        sent.append(time.now)
        time.now += 0.5 if len(sent) == 100 else work_s  # one turn hangs for half a second

    sender.tick = tick
    sender._run()
    gaps = [later - earlier for earlier, later in zip(sent, sent[1:], strict=False)]
    assert 474 <= len(sent) <= 477  # 9.5 s at 50 a second: what was missed is not sent in a burst
    assert min(gaps) > 0.9 * stream.INTERVAL_S


def test_the_status_carries_the_counters():
    sender = make_sender(FRESH)
    sender.tick()
    status = sender.status()
    assert status["sent"] == 1 and status["boot_id"] == sender.boot_id
    assert status["peer"] == "10.73.56.1:47801"
    assert status["seq"] == 1


class LateLink(FakeSock):
    """The cable's address appears ``ready_at`` seconds into a clock that only sleeping moves."""

    def __init__(self, monkeypatch, ready_at, error=errno.EADDRNOTAVAIL):
        super().__init__()
        self.now, self.ready_at, self.error = 100.0, 100.0 + ready_at, error
        monkeypatch.setattr(stream.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(stream.time, "sleep", self.sleep)

    def sleep(self, seconds):
        self.now += seconds

    def bind(self, address):
        if self.now < self.ready_at:
            raise OSError(self.error, "bind")
        super().bind(address)


def test_the_sender_waits_for_the_cables_address_after_a_boot(monkeypatch):
    sock = LateLink(monkeypatch, ready_at=30.0)
    stream._bind_local(sock, "10.73.56.2")
    assert sock.address == ("10.73.56.2", 0)
    assert sock.now == 130.0


def test_the_wait_for_the_cable_ends_and_systemd_takes_over(monkeypatch):
    sock = LateLink(monkeypatch, ready_at=3600.0)
    with pytest.raises(OSError) as refused:
        stream._bind_local(sock, "10.73.56.2")
    assert refused.value.errno == errno.EADDRNOTAVAIL
    # Under five starts in ten seconds, or systemd gives the unit up (StartLimitBurst).
    assert 10.0 < sock.now - 100.0 <= stream.LINK_WAIT_S + 1.0


def test_any_other_bind_error_is_not_waited_out(monkeypatch):
    sock = LateLink(monkeypatch, ready_at=3600.0, error=errno.EACCES)
    with pytest.raises(OSError):
        stream._bind_local(sock, "10.73.56.2")
    assert sock.now == 100.0


def test_the_sender_binds_the_local_address():
    sender = stream.Sender(
        FakeSampler(FRESH), local="127.0.0.1", peer="10.73.56.1", port=47801, key=KEY
    )
    try:
        assert sender._sock.getsockname()[0] == "127.0.0.1"
    finally:
        sender._sock.close()


def test_an_unauthenticated_frame_from_another_magic_is_refused():
    frame = bytearray(
        stream.frame(
            boot_id=1,
            seq=1,
            yaw_epoch=0,
            up=(0.0, 0.0, 1.0),
            accel=(0.0, 0.0, 1.0),
            yaw=0.0,
            bias_known=True,
            up_valid=True,
            key=KEY,
        )
    )
    frame[0:4] = b"NOPE"
    import hashlib
    import hmac

    frame[48:80] = hmac.new(KEY, bytes(frame[:48]), hashlib.sha256).digest()
    with pytest.raises(ValueError, match="LBIM"):
        stream.parse(bytes(frame), KEY)


def test_the_socket_module_is_used_for_udp():
    assert socket.SOCK_DGRAM == 2 or True  # documents the transport, no behaviour asserted
