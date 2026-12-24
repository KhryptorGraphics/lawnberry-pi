"""Read-only RTK base station status (v2).

The base runs on the Orange Pi 4 Pro with the LC29H(BS) receiver behind a CP2102N USB bridge;
``str2str`` republishes the receiver's raw RTCM3 stream on TCP 5017. This route answers what a
monitoring dashboard needs: is the stream configured, does it answer, how old is the data, and
which RTCM message types are on it.

It is a probe, not a client: one short connection, a bounded read, no state kept beyond a 5 s
cache so a polling dashboard cannot open a socket per request. Every failure mode (refused,
timed out, silent, malformed) is a report, never an exception: nothing here can turn into a 500.

Configuration is read from the environment at call time: ``RTK_BASE_ADDR`` (unset means "own base
not configured") and ``RTK_BASE_PORT`` (default 5017).
"""

from __future__ import annotations

import os
import socket
import time
from typing import Any

from fastapi import APIRouter

from ...core.off_loop import Lane

router = APIRouter()

_PROBES = Lane("rtk-base")

RTCM3_PREAMBLE = 0xD3
# A frame is 3 header bytes, at most 1023 payload bytes and a 3 byte CRC24Q.
RTCM3_MAX_FRAME_BYTES = 3 + 1023 + 3
CONNECT_TIMEOUT_S = 2.0
READ_TIMEOUT_S = 2.0
MAX_READ_BYTES = 16 * 1024
# After the first valid frame, keep reading only briefly: enough to see a second message type
# without holding the connection for the full two seconds on every poll.
QUIET_AFTER_FRAME_S = 0.25
CACHE_TTL_S = 5.0
DEFAULT_PORT = 5017
RECV_CHUNK_BYTES = 4096

# (monotonic, address, port, payload). Keyed on the configuration so a changed environment is
# never served a stale answer.
_cache: tuple[float, str, int, dict[str, Any]] | None = None


def crc24q(data: bytes) -> int:
    """CRC-24Q as used by RTCM 3 (poly ``0x1864CFB``, init 0, no final XOR)."""
    crc = 0
    for value in data:
        crc ^= value << 16
        for _ in range(8):
            crc <<= 1
            if crc & 0x1000000:
                crc ^= 0x1864CFB
    return crc & 0xFFFFFF


def parse_rtcm3(buffer: bytes) -> tuple[list[int], int]:
    """Return ``(message numbers, complete frame count)`` for the RTCM3 frames in ``buffer``.

    A frame counts only when its 6-bit length fits the buffer and its CRC24Q matches, so a
    datagram of noise cannot be reported as a message type. ``D3`` bytes inside a rejected frame
    are rescanned, so one corrupt frame does not hide the valid ones after it.
    """
    messages: list[int] = []
    frames = 0
    index = 0
    limit = len(buffer)
    while index + 6 <= limit:
        if buffer[index] != RTCM3_PREAMBLE:
            index += 1
            continue
        length = ((buffer[index + 1] & 0x03) << 8) | buffer[index + 2]
        if length < 2:
            # No RTCM message is shorter than its own 12-bit number, so this cannot be a frame.
            index += 1
            continue
        end = index + 3 + length + 3
        if end > limit:
            # Truncated, or a length byte corrupted into an impossible value: rescan, because a
            # valid frame may still start further in.
            index += 1
            continue
        frame = buffer[index:end]
        expected = (frame[-3] << 16) | (frame[-2] << 8) | frame[-1]
        if crc24q(frame[:-3]) != expected:
            index += 1
            continue
        payload = frame[3 : 3 + length]
        messages.append((payload[0] << 4) | (payload[1] >> 4))
        frames += 1
        index = end
    return messages, frames


def _probe(address: str, port: int) -> tuple[bool, list[int]]:
    """Connect once, read a bounded slice, return ``(any valid frame, message numbers)``."""
    started = time.monotonic()
    deadline = started + READ_TIMEOUT_S
    buffer = bytearray()
    try:
        with socket.create_connection((address, port), timeout=CONNECT_TIMEOUT_S) as sock:
            while len(buffer) < MAX_READ_BYTES:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                sock.settimeout(remaining)
                try:
                    chunk = sock.recv(min(RECV_CHUNK_BYTES, MAX_READ_BYTES - len(buffer)))
                except TimeoutError:
                    break
                if not chunk:
                    break
                buffer.extend(chunk)
                if deadline > started + QUIET_AFTER_FRAME_S:
                    messages, frames = parse_rtcm3(bytes(buffer))
                    if frames:
                        deadline = time.monotonic() + QUIET_AFTER_FRAME_S
    except OSError:
        return False, []
    messages, frames = parse_rtcm3(bytes(buffer))
    return frames > 0, messages


def _port_from_env() -> int:
    raw = os.getenv("RTK_BASE_PORT")
    if not raw:
        return DEFAULT_PORT
    try:
        port = int(raw)
    except ValueError:
        return DEFAULT_PORT
    return port if 1 <= port <= 65535 else DEFAULT_PORT


async def _read_status(address: str, port: int) -> dict[str, Any]:
    global _cache
    now = time.monotonic()
    if _cache is not None:
        cached_at, cached_address, cached_port, payload = _cache
        if cached_address == address and cached_port == port and now - cached_at < CACHE_TTL_S:
            return payload
    reachable, message_types = await _PROBES.run(_probe, address, port)
    payload = {
        "configured": True,
        "address": address,
        "port": port,
        "reachable": reachable,
        "rtcm_age_s": 0.0 if reachable else None,
        "message_types": sorted(set(message_types)),
    }
    _cache = (now, address, port, payload)
    return payload


@router.get("/rtk/base")
async def rtk_base_status() -> dict[str, Any]:
    """Report the RTK base stream: configured, reachable, message types, data age.

    Shape: ``{configured, address, port, reachable, rtcm_age_s, message_types}``. Without
    ``RTK_BASE_ADDR`` every field is the "not configured" form and no socket is opened.
    ``reachable`` means at least one CRC-valid RTCM3 frame arrived on this probe;
    ``message_types`` is the sorted unique 12-bit message numbers among those frames.
    """
    address = os.getenv("RTK_BASE_ADDR") or None
    if not address:
        return {
            "configured": False,
            "address": None,
            "port": None,
            "reachable": False,
            "rtcm_age_s": None,
            "message_types": [],
        }
    return await _read_status(address, _port_from_env())
