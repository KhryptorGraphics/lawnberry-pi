"""LBDT version 1: one authenticated UDP datagram per inferred frame, Alta to Pi.

Network byte order; 28 + 10 x count + 32 bytes::

    4s  magic          b"LBDT"
    B   version        1
    B   flags          bit 0: the frame ran on the NPU (Teflon delegate); bits 1-3: the name list
                       the class ids index (LIST_*); the other bits are 0
    H   count          detections that follow, 0 to 16
    I   boot_id        random per process start, never 0
    I   seq            datagrams sent this session mod 2**32; the first one is 1
    Q   frame_mono_ms  the X-Frame-Mono-Ms header of the frame, echoed unchanged
    H   infer_ms       inference time in milliseconds, capped at 65535
    H   model_id       the first two bytes of the model file's SHA-256, big-endian
    then, count times:
      B   class_id     index into the model's name list
      B   score        percent, 0 to 100
      4H  ymin, xmin, ymax, xmax   0 to 65535 of the frame side
    32s HMAC-SHA256 of every byte before it, key bytes.fromhex(LAWNBERRY_CONTROLLER_LINK_KEY)

Bits 1-3 and model_id were once always 0, and a receiver may still ignore them: the datagram's
length and every other field are unchanged. List 0 means the sender says neither.

The receiver is backend/src/services/peer_detector_service.py on the Pi. It judges freshness on
its own clock from the echoed frame time, so no clock of this machine is in the datagram.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import socket
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

MAGIC = b"LBDT"
VERSION = 1
FLAG_NPU = 0x01
LIST_SHIFT = 1
LIST_UNSAID = 0
LIST_YARD = 1  # yard_perception.classes.NAMES
LIST_COCO = 2  # yard_perception.classes.COCO_NAMES
LIST_OTHER = 7  # a list the receiver does not know, or none that fits the model; also the mask
MAX_DETECTIONS = 16
BOX_SCALE = 65535
DETECT_PORT = 47802
KEY_ENV = "LAWNBERRY_CONTROLLER_LINK_KEY"

# magic, version, flags, count, boot_id, seq, frame_mono_ms, infer_ms, model_id
HEADER = struct.Struct("!4sBBHIIQHH")
# class_id, score, ymin, xmin, ymax, xmax
DETECTION = struct.Struct("!BB4H")
MAC_LEN = 32


class WireError(ValueError):
    """A datagram that cannot be packed, or one that fails a check when read back."""


@dataclass(frozen=True)
class WireDetection:
    class_id: int
    score_pct: int
    box: tuple[int, int, int, int]  # ymin, xmin, ymax, xmax; 0..65535 of the frame side


@dataclass(frozen=True)
class Datagram:
    npu: bool
    boot_id: int
    seq: int
    frame_mono_ms: int
    infer_ms: int
    detections: tuple[WireDetection, ...]
    name_list: int = LIST_UNSAID
    model_id: int = 0


def datagram_length(count: int) -> int:
    return HEADER.size + DETECTION.size * count + MAC_LEN


def _check(name: str, value: int, top: int, bottom: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not bottom <= value <= top:
        raise WireError(f"{name} {value!r} is outside {bottom}..{top}")


def pack(
    key: bytes,
    *,
    boot_id: int,
    seq: int,
    frame_mono_ms: int,
    infer_ms: int,
    npu: bool,
    detections: Sequence[WireDetection],
    name_list: int = LIST_UNSAID,
    model_id: int = 0,
) -> bytes:
    """The datagram for one frame. Raises WireError for a value the format cannot carry."""
    if len(detections) > MAX_DETECTIONS:
        raise WireError(f"{len(detections)} detections, more than {MAX_DETECTIONS}")
    _check("boot_id", boot_id, 0xFFFFFFFF, 1)
    _check("seq", seq, 0xFFFFFFFF)
    _check("frame_mono_ms", frame_mono_ms, 0xFFFFFFFFFFFFFFFF, 1)
    _check("infer_ms", infer_ms, 0xFFFF)
    _check("name_list", name_list, LIST_OTHER)
    _check("model_id", model_id, 0xFFFF)
    body = bytearray(
        HEADER.pack(
            MAGIC,
            VERSION,
            (FLAG_NPU if npu else 0) | name_list << LIST_SHIFT,
            len(detections),
            boot_id,
            seq,
            frame_mono_ms,
            infer_ms,
            model_id,
        )
    )
    for det in detections:
        _check("class_id", det.class_id, 255)
        _check("score", det.score_pct, 100)
        if len(det.box) != 4:
            raise WireError(f"a box has {len(det.box)} sides, not 4")
        for side in det.box:
            _check("box side", side, BOX_SCALE)
        body += DETECTION.pack(det.class_id, det.score_pct, *det.box)
    return bytes(body) + hmac.new(key, bytes(body), hashlib.sha256).digest()


def unpack(data: bytes, key: bytes) -> Datagram:
    """Read a datagram back, checking everything the Pi checks except the session rules."""
    if len(data) < HEADER.size + MAC_LEN:
        raise WireError(f"{len(data)} bytes, shorter than an empty datagram")
    magic, version, flags, count, boot_id, seq, frame_mono_ms, infer_ms, model_id = (
        HEADER.unpack_from(data)
    )
    if magic != MAGIC or version != VERSION:
        raise WireError(f"not an LBDT v{VERSION} datagram")
    if count > MAX_DETECTIONS:
        raise WireError(f"{count} detections, more than {MAX_DETECTIONS}")
    if len(data) != datagram_length(count):
        raise WireError(f"{len(data)} bytes for {count} detections")
    signed, mac = data[:-MAC_LEN], data[-MAC_LEN:]
    if not hmac.compare_digest(mac, hmac.new(key, signed, hashlib.sha256).digest()):
        raise WireError("the MAC does not match")
    if flags & ~(FLAG_NPU | LIST_OTHER << LIST_SHIFT):
        raise WireError("reserved bits are set")
    detections = tuple(
        WireDetection(class_id, score, (ymin, xmin, ymax, xmax))
        for class_id, score, ymin, xmin, ymax, xmax in DETECTION.iter_unpack(signed[HEADER.size :])
    )
    return Datagram(
        bool(flags & FLAG_NPU),
        boot_id,
        seq,
        frame_mono_ms,
        infer_ms,
        detections,
        name_list=flags >> LIST_SHIFT & LIST_OTHER,
        model_id=model_id,
    )


def new_boot_id() -> int:
    """A random session id, never 0 (0 is what the receiver refuses)."""
    while True:
        value = secrets.randbits(32)
        if value:
            return value


def load_key(environ: Mapping[str, str]) -> tuple[bytes | None, str | None]:
    """The link key, or None and the sentence that says why there is none."""
    raw = str(environ.get(KEY_ENV, "")).strip()
    if not raw:
        return None, f"{KEY_ENV} is not set"
    if len(raw) != 64:
        return None, f"{KEY_ENV} is {len(raw)} characters, not 64 hex digits"
    try:
        return bytes.fromhex(raw), None
    except ValueError:
        return None, f"{KEY_ENV} is not hexadecimal"


class Sender:
    """One UDP socket bound to this end of the link, sending to the Pi.

    The socket is bound to the link address so the datagram leaves through the cable with the
    source the Pi expects. A failed send closes it; the next send binds again, which covers the
    address going away while the cable is out.
    """

    def __init__(self, local: str, peer: str, port: int) -> None:
        self.local = local
        self.peer = peer
        self.port = port
        self._sock: socket.socket | None = None

    def send(self, datagram: bytes) -> None:
        if self._sock is None:
            family = socket.AF_INET6 if ":" in self.local else socket.AF_INET
            sock = socket.socket(family, socket.SOCK_DGRAM)
            try:
                sock.bind((self.local, 0))
            except OSError:
                sock.close()
                raise
            self._sock = sock
        try:
            self._sock.sendto(datagram, (self.peer, self.port))
        except OSError:
            self.close()
            raise

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None
