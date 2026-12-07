"""The Alta's IMU stream, as the Pi's driver receives it (`remote-udp`).

The sender is the real `alta_imu.stream`, so a change on either side of the wire
fails here: the same frame bytes the Alta builds are the ones the driver parses.
"""

from __future__ import annotations

import asyncio
import socket

import pytest

from alta_imu import stream as alta_stream
from backend.src.drivers.sensors import bno085_driver
from backend.src.drivers.sensors.bno085_driver import (
    BNO085Driver,
    ImuConfig,
    _RemoteUdpSource,
)

KEY = bytes(range(32))
KEY_ENV = "LAWNBERRY_TEST_IMU_KEY"


@pytest.fixture
def key_env(monkeypatch):
    monkeypatch.setenv(KEY_ENV, KEY.hex())
    return KEY_ENV


def config(bind_port: int, **overrides) -> ImuConfig:
    raw = {
        "transport": "remote-udp",
        "listen_address": "127.0.0.1",
        "port": bind_port,
        "peer_address": "127.0.0.1",
        "key_env": KEY_ENV,
        "stale_after_s": 0.2,
    }
    raw.update(overrides)
    return ImuConfig.from_dict(raw)


def make_frame(**overrides) -> bytes:
    fields = {
        "boot_id": 0xA1B2C3D4,
        "seq": 1,
        "yaw_epoch": 0,
        "up": (0.0, 0.0, 1.0),
        "accel": (0.0, 0.0, 1.0),
        "yaw": 12.5,
        "bias_known": True,
        "up_valid": True,
        "key": KEY,
    }
    fields.update(overrides)
    return alta_stream.frame(**fields)


class Wire:
    """A source and a client socket that sends to it, both on loopback."""

    def __init__(self, key_env, **overrides):
        self.server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.server.bind(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        self.source = _RemoteUdpSource(config(self.port, **overrides), sock=self.server)
        self.client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.client.bind(("127.0.0.1", 0))
        self.client.settimeout(1.0)

    def send(self, payload: bytes) -> None:
        self.client.sendto(payload, ("127.0.0.1", self.port))

    def close(self) -> None:
        self.client.close()
        self.source.close()


@pytest.fixture
def wire(key_env):
    w = Wire(key_env)
    yield w
    w.close()


def test_a_valid_frame_becomes_a_sample(wire):
    wire.send(make_frame())
    samples = wire.source.poll()
    assert len(samples) == 1
    sample = samples[0]
    assert sample.heading_reference == "alta_a1b2c3d4_0"
    assert sample.yaw == pytest.approx(12.5)
    assert sample.roll == pytest.approx(0.0, abs=1e-6)
    assert sample.accel == pytest.approx((0.0, 0.0, 9.80665), rel=1e-6)


def test_a_bad_mac_is_rejected(key_env):
    w = Wire(key_env)
    try:
        payload = bytearray(make_frame())
        payload[60] ^= 0xFF
        w.send(bytes(payload))
        assert w.source.poll() == []
        assert w.source.rejected == 1
    finally:
        w.close()


def test_a_frame_from_another_address_is_rejected(key_env):
    w = Wire(key_env, peer_address="10.73.56.99")  # we send from 127.0.0.1
    try:
        w.send(make_frame())
        assert w.source.poll() == []
        assert w.source.rejected == 1
    finally:
        w.close()


def test_a_replayed_sequence_is_rejected(key_env):
    w = Wire(key_env)
    try:
        w.send(make_frame(seq=5))
        assert len(w.source.poll()) == 1
        w.send(make_frame(seq=5))  # same sequence again: a replay
        assert w.source.poll() == []
        w.send(make_frame(seq=4))  # older than the last
        assert w.source.poll() == []
        assert w.source.rejected == 2
        w.send(make_frame(seq=6))
        assert len(w.source.poll()) == 1
    finally:
        w.close()


def test_a_new_boot_id_starts_a_session_and_the_old_one_is_retired(key_env):
    w = Wire(key_env)
    try:
        w.send(make_frame(boot_id=1, seq=100))
        assert len(w.source.poll()) == 1
        w.send(make_frame(boot_id=2, seq=1))  # a restart: a low sequence is fine
        assert len(w.source.poll()) == 1
        w.send(make_frame(boot_id=1, seq=101))  # the ended session stays rejected
        assert w.source.poll() == []
        assert w.source.rejected == 1
    finally:
        w.close()


def test_a_new_yaw_epoch_changes_the_heading_reference(key_env):
    w = Wire(key_env)
    try:
        w.send(make_frame(seq=1, yaw_epoch=0))
        first = w.source.poll()[0]
        w.send(make_frame(seq=2, yaw_epoch=1))
        second = w.source.poll()[0]
        assert first.heading_reference == "alta_a1b2c3d4_0"
        assert second.heading_reference == "alta_a1b2c3d4_1"
        assert second.heading_reference != first.heading_reference
    finally:
        w.close()


def test_no_gravity_means_no_angle(key_env):
    w = Wire(key_env)
    try:
        w.send(make_frame(up_valid=False, yaw=None, bias_known=False))
        assert w.source.poll() == []
        assert w.source.accepted == 1  # the frame was fine; there is simply nothing to report
    finally:
        w.close()


def test_an_unknown_yaw_is_none_not_nan(key_env):
    w = Wire(key_env)
    try:
        w.send(make_frame(yaw=None, bias_known=False))
        sample = w.source.poll()[0]
        assert sample.yaw is None
        assert sample.calibration_status == "gyro_offset_unknown"
    finally:
        w.close()


def test_nothing_to_read_is_an_empty_poll(wire):
    assert wire.source.poll() == []


def test_the_configuration_must_name_its_addresses_and_key(key_env, monkeypatch):
    with pytest.raises(Exception, match="imu.listen_address"):
        _RemoteUdpSource(config(0, listen_address=None))
    with pytest.raises(Exception, match="imu.port"):
        _RemoteUdpSource(config(0, **{"port": None}))
    with pytest.raises(Exception, match="imu.peer_address"):
        _RemoteUdpSource(config(0, peer_address=None))
    monkeypatch.delenv(KEY_ENV)
    with pytest.raises(Exception, match=KEY_ENV):
        _RemoteUdpSource(config(free_port()))


def test_the_transport_is_in_the_accepted_list():
    assert "remote-udp" in bno085_driver.TRANSPORTS


def test_the_status_reports_the_stream_counters(wire):
    wire.send(make_frame())
    wire.source.poll()
    status = wire.source.status()
    assert status["accepted"] == 1 and status["rejected"] == 0
    assert status["boot_id"] == 0xA1B2C3D4 and status["seq"] == 1
    assert status["yaw_epoch"] == 0


def free_port() -> int:
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


@pytest.mark.asyncio
async def test_the_driver_reads_the_stream_then_reports_no_reading(key_env, monkeypatch):
    """End to end through the driver: a frame is a reading; silence (0.2 s stale) is none."""
    # The Pi runs with SIM_MODE=0; the test's process is in simulation mode, which would answer
    # from the generator instead of the socket. This is the non-simulation read path.
    monkeypatch.setattr(bno085_driver, "_sim", lambda: False)
    port = free_port()
    driver = BNO085Driver(
        {
            "transport": "remote-udp",
            "listen_address": "127.0.0.1",
            "port": port,
            "peer_address": "127.0.0.1",
            "key_env": KEY_ENV,
            "stale_after_s": 0.2,
        }
    )
    await driver.initialize()
    await driver.start()
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client.bind(("127.0.0.1", 0))
    try:
        for _ in range(10):
            client.sendto(make_frame(seq=1), ("127.0.0.1", port))
            await asyncio.sleep(0.05)
            reading = await driver.read_orientation()
            if reading is not None:
                break
        assert reading is not None
        assert reading["heading_reference"].startswith("alta_")
        status = driver.status()
        assert status["source"] == "real"
        assert status["stream"]["accepted"] >= 1

        await asyncio.sleep(0.35)  # nothing more arrives: stale after 0.2 s
        assert await driver.read_orientation() is None
        status = driver.status()
        assert status["source"] == "unavailable"
    finally:
        client.close()
        await driver.stop()
