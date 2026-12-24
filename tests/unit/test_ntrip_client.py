"""The backend's own correction client: it never bothers a caster it cannot use."""

import asyncio
import logging

import pytest

from backend.src.models.sensor_data import GpsMode
from backend.src.services import ntrip_client
from backend.src.services.ntrip_client import NtripForwarder, NtripSettings


class FakePort:
    """The receiver's serial port."""

    def __init__(self):
        self.written = b""

    def write(self, data: bytes) -> None:
        self.written += data

    def close(self) -> None:
        pass


class Caster:
    """A local caster that greets each client and then does what ``after`` says."""

    def __init__(self, after):
        self.after, self.clients = after, 0

    async def __aenter__(self) -> "Caster":
        self.server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_exc) -> None:
        self.server.close()

    async def _serve(self, reader, writer) -> None:
        self.clients += 1
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"ICY 200 OK\r\n\r\n")
        await self.after(writer)
        writer.close()


def forwarder(port: int) -> NtripForwarder:
    return NtripForwarder(NtripSettings("127.0.0.1", port, "MOUNT", "/dev/ttyTEST", 115200))


async def run_for(client: NtripForwarder, seconds: float) -> None:
    await client.start()
    await asyncio.sleep(seconds)
    await client.stop()


@pytest.fixture
def serial_port(monkeypatch):
    port = FakePort()

    class Serial:
        @staticmethod
        def Serial(*_args, **_kwargs):
            return port

    monkeypatch.setattr(ntrip_client, "serial", Serial)
    return port


@pytest.fixture
def ntrip_env(monkeypatch):
    for name in ("NTRIP_SERIAL_DEVICE", "GPS_DEVICE", "NTRIP_STATIC_GGA", "NTRIP_GGA_LAT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NTRIP_HOST", "caster.example")
    monkeypatch.setenv("NTRIP_MOUNTPOINT", "MOUNT")
    return monkeypatch


def test_a_receiver_behind_the_bridge_gets_its_corrections_from_the_service(ntrip_env, caplog):
    """On the Pi 5 the backend reads the receiver through ``socket://127.0.0.1:5015``. That is no
    port to write corrections to: the client would log in at the caster and fail, for ever."""
    ntrip_env.setenv("GPS_DEVICE", "socket://127.0.0.1:5015")
    with caplog.at_level(logging.INFO, logger=ntrip_client.__name__):
        assert NtripForwarder.from_environment(GpsMode.LC29H_UART) is None
    assert "rtk-corrections" in caplog.text
    assert "set NTRIP_" not in caplog.text, "no advice that would lead into the same trap"

    ntrip_env.setenv("GPS_DEVICE", "/dev/ttyAMA0")
    assert NtripForwarder.from_environment(GpsMode.LC29H_UART) is not None


async def test_the_caster_is_left_alone_while_the_port_cannot_be_opened(monkeypatch):
    class Serial:
        @staticmethod
        def Serial(*_args, **_kwargs):
            raise OSError("could not open port")

    async def hold(_writer):
        await asyncio.sleep(1)

    monkeypatch.setattr(ntrip_client, "serial", Serial)
    monkeypatch.setattr(ntrip_client, "RECONNECT_S", 0.02, raising=False)
    async with Caster(hold) as caster:
        await run_for(forwarder(caster.port), 0.2)
    assert caster.clients == 0


async def test_it_waits_before_it_connects_again_after_the_caster_closed(serial_port, monkeypatch):
    """RTK2go blocks a client that reconnects quickly."""

    async def close(writer):
        writer.write(b"\xd3rtcm")

    monkeypatch.setattr(ntrip_client, "RECONNECT_S", 0.2, raising=False)
    async with Caster(close) as caster:
        await run_for(forwarder(caster.port), 0.5)
    assert 2 <= caster.clients <= 3
    assert serial_port.written == b"\xd3rtcm" * caster.clients


async def test_a_caster_that_falls_silent_is_given_up(serial_port, monkeypatch):
    """The corrections service once stood 15 minutes at 0 bit/s on a connection that was open."""

    async def silent(_writer):
        await asyncio.sleep(1)

    monkeypatch.setattr(ntrip_client, "RECONNECT_S", 0.05, raising=False)
    monkeypatch.setattr(ntrip_client, "SILENT_S", 0.1, raising=False)
    async with Caster(silent) as caster:
        await run_for(forwarder(caster.port), 0.5)
    assert caster.clients >= 2
