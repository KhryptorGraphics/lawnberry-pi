"""The Alta NPU's detection datagram (LBDT v1), built from the wire contract for the tests.

Written with ``struct`` and ``hmac`` straight from the contract (docs/alta-npu-detections.md), so
the receiver's decoder is checked against an independent encoder, never against itself.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import socket
import struct

from backend.src.services.peer_detector_service import (
    KEY_ENV,
    LISTEN_ENV,
    PEER_ENV,
    PORT_ENV,
    PeerDetectorService,
    monotonic_ms,
)

# A key derived at run time: the link key is 32 bytes, configured as 64 hex characters.
KEY = hashlib.sha256(b"placeholder_value").digest()
OTHER_KEY = hashlib.sha256(b"another_placeholder").digest()
PERSON = (0, 75, 0, 16384, 32768, 65535)  # class_id, score %, ymin, xmin, ymax, xmax


def datagram(
    *,
    key: bytes = KEY,
    boot_id: int = 0x0A0B0C0D,
    seq: int = 1,
    frame_mono_ms: int | None = None,
    detections: tuple[tuple[int, ...], ...] = (PERSON,),
    count: int | None = None,
    flags: int = 0x01,
    magic: bytes = b"LBDT",
    version: int = 1,
    infer_ms: int = 42,
    model_id: int = 0,  # 0 with flags bits 1-3 clear: a detector that says neither
) -> bytes:
    """A datagram as the contract lays it out: 28-byte header, 10 bytes each, HMAC-SHA256."""
    if frame_mono_ms is None:
        frame_mono_ms = monotonic_ms()
    body = struct.pack(
        "!4sBBHIIQHH",
        magic,
        version,
        flags,
        len(detections) if count is None else count,
        boot_id,
        seq,
        frame_mono_ms,
        infer_ms,
        model_id,
    )
    for detection in detections:
        body += struct.pack("!BB4H", *detection)
    return body + hmac.new(key, body, hashlib.sha256).digest()


def free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def loopback_environ(port: int) -> dict[str, str]:
    """The receiver's configuration with the loopback in the place of the cable's addresses."""
    return {
        LISTEN_ENV: "127.0.0.1",
        PORT_ENV: str(port),
        PEER_ENV: "127.0.0.1",
        KEY_ENV: KEY.hex(),
    }


async def send(
    receiver: tuple[PeerDetectorService, int], data: bytes, source: str = "127.0.0.1"
) -> None:
    """Send ``data`` from ``source`` to a running receiver and wait until it has counted it."""
    service, port = receiver
    before = service.accepted + service.rejected
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        sender.bind((source, 0))
        sender.sendto(data, ("127.0.0.1", port))
    for _ in range(400):
        if service.accepted + service.rejected > before:
            return
        await asyncio.sleep(0.005)
    raise AssertionError("the datagram never reached the receiver")
