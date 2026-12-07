"""Tests for the read-only RTK base status route.

A real TCP server on loopback stands in for ``str2str`` on the Orange Pi. The frames are
hard-coded byte strings (CRC-24Q included) rather than built with the router's own CRC helper,
so a broken CRC in the router cannot make the parser tests pass: the 1005 frame is the
canonical RTCM3 example frame from the RTKLIB documentation, and the rest were verified against
it. The route validates CRCs, so an unvalidated frame is deliberately covered too.
"""

from __future__ import annotations

import socket
import threading
from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.api.routers import rtk_base as rtk_base_router_module

# Valid RTCM3 frames: 1005 (canonical example) and 1074 (MSM4 GPS).
FRAME_1005 = bytes.fromhex("D300123ED0EDF4FB020910171E252C333A41484F56332BD8")
FRAME_1074 = bytes.fromhex("D3000C4320323940474E555C636A711F193D")
# The same 1005 frame with one CRC byte flipped: sync and length look right, the CRC does not.
CORRUPT_1005 = FRAME_1005[:-1] + bytes([FRAME_1005[-1] ^ 0xFF])


class _TcpServer:
    """Accepts connections on loopback, sends ``payload`` to each, and counts them."""

    def __init__(self, payload: bytes = b"") -> None:
        self.payload = payload
        self.accepted = 0
        self._closing = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.05)
        self.port = self._sock.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> _TcpServer:
        self._thread.start()
        return self

    def _serve(self) -> None:
        while not self._closing.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            self.accepted += 1
            with conn:
                conn.settimeout(0.5)
                if self.payload:
                    try:
                        conn.sendall(self.payload)
                    except OSError:
                        pass
                # Drain whatever the client sends (nothing) until it closes, so the test client
                # sees a clean end of stream rather than a reset.
                try:
                    conn.recv(64)
                except OSError:
                    pass

    def __exit__(self, *exc: object) -> None:
        self._closing.set()
        self._sock.close()
        self._thread.join(timeout=2)


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(rtk_base_router_module.router, prefix="/api/v2")
    return app


@pytest.fixture(autouse=True)
def _fresh_cache() -> Iterator[None]:
    rtk_base_router_module._cache = None
    yield
    rtk_base_router_module._cache = None


def _closed_port() -> int:
    """A port nothing listens on: bind, note it, close. Used for the refused case."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def test_unconfigured_reports_the_empty_shape(monkeypatch):
    monkeypatch.delenv("RTK_BASE_ADDR", raising=False)
    monkeypatch.delenv("RTK_BASE_PORT", raising=False)
    response = TestClient(_app()).get("/api/v2/rtk/base")
    assert response.status_code == 200
    assert response.json() == {
        "configured": False,
        "address": None,
        "port": None,
        "reachable": False,
        "rtcm_age_s": None,
        "message_types": [],
    }


def test_reachable_stream_reports_both_message_types(monkeypatch):
    with _TcpServer(FRAME_1005 + FRAME_1074) as server:
        monkeypatch.setenv("RTK_BASE_ADDR", "127.0.0.1")
        monkeypatch.setenv("RTK_BASE_PORT", str(server.port))
        body = TestClient(_app()).get("/api/v2/rtk/base").json()
    assert body == {
        "configured": True,
        "address": "127.0.0.1",
        "port": server.port,
        "reachable": True,
        "rtcm_age_s": 0.0,
        "message_types": [1005, 1074],
    }


def test_corrupt_crc_is_not_reported_as_a_frame(monkeypatch):
    """A frame whose header parses but whose CRC fails is not reachable, and no type leaks."""
    with _TcpServer(CORRUPT_1005) as server:
        monkeypatch.setenv("RTK_BASE_ADDR", "127.0.0.1")
        monkeypatch.setenv("RTK_BASE_PORT", str(server.port))
        body = TestClient(_app()).get("/api/v2/rtk/base").json()
    assert body["reachable"] is False
    assert body["rtcm_age_s"] is None
    assert body["message_types"] == []


def test_a_corrupt_frame_does_not_hide_the_next_one(monkeypatch):
    """A bad CRC is skipped and scanning resumes, so the valid frame after it is still seen."""
    with _TcpServer(CORRUPT_1005 + FRAME_1074) as server:
        monkeypatch.setenv("RTK_BASE_ADDR", "127.0.0.1")
        monkeypatch.setenv("RTK_BASE_PORT", str(server.port))
        body = TestClient(_app()).get("/api/v2/rtk/base").json()
    assert body["reachable"] is True
    assert body["message_types"] == [1074]


def test_refused_connection_is_a_report_not_an_error(monkeypatch):
    monkeypatch.setenv("RTK_BASE_ADDR", "127.0.0.1")
    monkeypatch.setenv("RTK_BASE_PORT", str(_closed_port()))
    response = TestClient(_app()).get("/api/v2/rtk/base")
    assert response.status_code == 200
    body = response.json()
    assert body["configured"] is True
    assert body["reachable"] is False
    assert body["rtcm_age_s"] is None
    assert body["message_types"] == []


def test_second_call_within_the_ttl_does_not_open_a_new_connection(monkeypatch):
    with _TcpServer(FRAME_1005 + FRAME_1074) as server:
        monkeypatch.setenv("RTK_BASE_ADDR", "127.0.0.1")
        monkeypatch.setenv("RTK_BASE_PORT", str(server.port))
        client = TestClient(_app())
        first = client.get("/api/v2/rtk/base").json()
        second = client.get("/api/v2/rtk/base").json()
        accepted_after_two_calls = server.accepted
    assert first == second
    assert accepted_after_two_calls == 1
