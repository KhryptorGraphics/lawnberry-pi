"""Advisory object detections from the Alta's NPU, received over the controller link (WP4).

ADVISORY ONLY. The detections are shown to the operator (``GET /api/v2/ai/detectors`` and the
``telemetry.detections`` topic) and used for nothing else: no stop source, gate, planner or
navigation code reads this module. Making a detector a stop source is an owner ruling that has
not been given.

The Alta fetches the camera's latest frame from ``GET /api/v2/camera/npu-frame`` (a JPEG stamped
with this host's monotonic clock in ``X-Frame-Mono-Ms``, see :func:`monotonic_ms`), runs its
detector on it, and sends one UDP datagram per frame from ``LAWNBERRY_DETECT_PEER`` (default
10.73.56.2) to ``LAWNBERRY_DETECT_LISTEN``:``LAWNBERRY_DETECT_PORT`` (default 10.73.56.1:47802).

Wire format v1, network byte order (docs/alta-npu-detections.md)::

    header, 28 bytes
      4s  magic          b"LBDT"
      B   version        1
      B   flags          bit0 set: inferred on the NPU; clear: on the CPU. Bits 1-3: the name
                         list the class ids index (NAME_LISTS; 0 from a detector that does not
                         say). Other bits not read.
      H   count          detections that follow, 0-16
      I   boot_id        random per detector process start, never 0
      I   seq            send count mod 2^32, the first datagram 1
      Q   frame_mono_ms  the X-Frame-Mono-Ms of the frame the detections were computed from
      H   infer_ms       inference time
      H   model_id       the first two bytes of the model file's SHA-256 (not read with list 0)
    count x 10 bytes
      B   class_id
      B   score          percent, 0-100
      4H  ymin, xmin, ymax, xmax   0-65535 of the frame side
    32s   HMAC-SHA256 of every byte before it, key bytes.fromhex(LAWNBERRY_CONTROLLER_LINK_KEY)

Acceptance follows the controller heartbeat and the IMU stream: a datagram counts only when it
comes from the configured peer address, is exactly as long as its count says, carries the magic
and version, has a valid MAC (``hmac.compare_digest``), a non-zero boot id, scores of at most 100,
box corners in order and a frame time that is not ahead of this host's clock. A new boot id
starts a session and retires the old one, whose late datagrams stay rejected; within a session
the sequence must be newer by RFC 1982 (``controller_peer.sequence_newer``). Anything else is
counted as rejected, with its reason; nothing raises out of the receive loop.

Freshness is measured on this host's own clock: a set's age is ``now - frame_mono_ms``, which
covers the frame's fetch, the Alta's inference, the datagram's flight and the time since it
arrived. A set older than ``STALE_AFTER_MS`` is reported offline, with no detections.

A box is named only from the list its datagram says. Without one (an older detector, or a list
this host does not know) it keeps its bare class id: a name from another model's list would be
a lie, a COCO "car" shown as the yard's "wildlife".

The receiver is a no-op, with a status that says why, under SIM_MODE and while the key, the
listen address, the port or the peer address is not configured.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import logging
import os
import struct
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from yard_perception.classes import COCO_NAMES, NAMES

from ..core.simulation import is_simulation_mode
from .controller_link_config import load_controllers_config, text
from .controller_peer import sequence_newer

logger = logging.getLogger(__name__)

MAGIC = b"LBDT"
VERSION = 1
FLAG_NPU = 0x01
# Flags bits 1-3 name the list (alta_npu/stream.py, LIST_*): 0 is "not said".
LIST_SHIFT = 1
LIST_MASK = 0x07
NAME_LISTS: dict[int, tuple[str, tuple[str, ...]]] = {1: ("yard", NAMES), 2: ("coco", COCO_NAMES)}
MAX_DETECTIONS = 16
# magic, version, flags, count, boot_id, seq, frame_mono_ms, infer_ms, model_id
HEADER = struct.Struct("!4sBBHIIQHH")
# class_id, score, ymin, xmin, ymax, xmax
DETECTION = struct.Struct("!BB4H")
MAC_LEN = hashlib.sha256().digest_size
BOX_SCALE = 65535
STALE_AFTER_MS = 2000

KEY_ENV = "LAWNBERRY_CONTROLLER_LINK_KEY"
LISTEN_ENV = "LAWNBERRY_DETECT_LISTEN"
PORT_ENV = "LAWNBERRY_DETECT_PORT"
PEER_ENV = "LAWNBERRY_DETECT_PEER"
DEFAULT_LISTEN = "10.73.56.1"
DEFAULT_PORT = 47802
DEFAULT_PEER = "10.73.56.2"

_BIND_RETRY_MAX_S = 10.0
# Ended sessions remembered so their datagrams stay rejected; the oldest is forgotten first.
_MAX_RETIRED = 1024

IpAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


def monotonic_ms() -> int:
    """This host's monotonic clock in whole ms: the clock of ``X-Frame-Mono-Ms`` and of ages."""
    return time.monotonic_ns() // 1_000_000


def datagram_length(count: int) -> int:
    """Bytes of a v1 datagram that carries ``count`` detections."""
    return HEADER.size + DETECTION.size * count + MAC_LEN


def parse_ip(value: str | None) -> IpAddress | None:
    """``value`` as an IP address (an IPv4-mapped IPv6 address as IPv4), None if it is not one."""
    try:
        address = ipaddress.ip_address((value or "").strip())
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def class_name(name_list: int, class_id: int) -> str | None:
    """What ``class_id`` is called in the list ``name_list`` names; None when it has no name."""
    _, names = NAME_LISTS.get(name_list, (None, ()))
    if class_id >= len(names) or names[class_id] == "n/a":
        return None
    return names[class_id]


class DatagramRejected(ValueError):
    """Not an authentic, well-formed v1 detection set; the message says why."""


@dataclass(frozen=True, slots=True)
class Detection:
    class_id: int
    score: int  # percent
    box: tuple[int, int, int, int]  # ymin, xmin, ymax, xmax; 0..65535 of the frame side

    def as_dict(self) -> dict[str, Any]:
        """The API form: the score in percent, the box as fractions of the frame side."""
        return {
            "class_id": self.class_id,
            "score": self.score,
            "box": [round(value / BOX_SCALE, 5) for value in self.box],
        }


@dataclass(frozen=True, slots=True)
class DetectionSet:
    npu: bool
    boot_id: int
    seq: int
    frame_mono_ms: int
    infer_ms: int
    detections: tuple[Detection, ...]
    name_list: int = 0  # NAME_LISTS key; 0: the detector does not say
    model_id: int = 0  # meaningful only with a name_list


def decode(data: bytes, key: bytes) -> DetectionSet:
    """Parse and authenticate one v1 datagram. Raises ``DatagramRejected`` saying why not."""
    if len(data) < datagram_length(0):
        raise DatagramRejected(f"{len(data)} bytes, shorter than an empty set")
    magic, version, flags, count, boot_id, seq, frame_mono_ms, infer_ms, model_id = (
        HEADER.unpack_from(data)
    )
    if magic != MAGIC:
        raise DatagramRejected(f"magic {magic!r}, not {MAGIC!r}")
    if version != VERSION:
        raise DatagramRejected(f"version {version}, not {VERSION}")
    if count > MAX_DETECTIONS:
        raise DatagramRejected(f"{count} detections, more than {MAX_DETECTIONS}")
    expected = datagram_length(count)
    if len(data) != expected:
        raise DatagramRejected(f"{len(data)} bytes for {count} detections, not {expected}")
    body, mac = data[:-MAC_LEN], data[-MAC_LEN:]
    if not hmac.compare_digest(mac, hmac.new(key, body, hashlib.sha256).digest()):
        raise DatagramRejected("MAC does not match (a different key, or altered in transit)")
    if boot_id == 0:
        raise DatagramRejected("boot id 0")
    detections = []
    for offset in range(HEADER.size, len(body), DETECTION.size):
        class_id, score, ymin, xmin, ymax, xmax = DETECTION.unpack_from(body, offset)
        if score > 100:
            raise DatagramRejected(f"score {score} is over 100")
        if ymin > ymax or xmin > xmax:
            raise DatagramRejected(f"box {(ymin, xmin, ymax, xmax)} has its corners reversed")
        detections.append(Detection(class_id, score, (ymin, xmin, ymax, xmax)))
    return DetectionSet(
        npu=bool(flags & FLAG_NPU),
        boot_id=boot_id,
        seq=seq,
        frame_mono_ms=frame_mono_ms,
        infer_ms=infer_ms,
        detections=tuple(detections),
        name_list=flags >> LIST_SHIFT & LIST_MASK,
        model_id=model_id,
    )


class PeerDetectorService:
    """Receiver of the Alta NPU's detection datagrams (advisory; see the module docstring)."""

    def __init__(self, environ: Mapping[str, str] | None = None, *, sim: bool | None = None):
        env = os.environ if environ is None else environ
        self.simulated = is_simulation_mode() if sim is None else sim
        self.missing: list[str] = []
        self.listen_address = self._address(env, LISTEN_ENV, DEFAULT_LISTEN, "this host's address")
        self.peer_address = self._address(env, PEER_ENV, DEFAULT_PEER, "the Alta's address")
        raw_port = str(env.get(PORT_ENV, DEFAULT_PORT)).strip()
        self.port: int | None = int(raw_port) if raw_port.isdigit() else None
        if self.port is None or not 1 <= self.port <= 65535:
            self.port = None
            self.missing.append(f"{PORT_ENV} (a port number, 1-65535)")
        self._key = b""
        try:
            self._key = bytes.fromhex(str(env.get(KEY_ENV, "")).strip())
        except ValueError:
            pass
        if len(self._key) != 32:
            self._key = b""
            self.missing.append(f"{KEY_ENV} (64 hex characters)")
        self._peer = parse_ip(self.peer_address)
        # The controller link's own peer (config/controllers.yaml and its environment overrides)
        # may fetch frames as well: it is the same Alta, on the same cable.
        controller_peer = load_controllers_config().get("peer")
        self._controller_peer = parse_ip(
            text(controller_peer.get("address")) if isinstance(controller_peer, dict) else None
        )

        self.accepted = 0
        self.rejected = 0
        self.last_rejection: str | None = None
        self._internal_errors = 0
        self._boot_id: int | None = None
        self._last_seq = 0  # of the session ``_boot_id``; unused until there is one
        self._retired: dict[int, None] = {}  # insertion-ordered set of ended sessions
        self._latest: DetectionSet | None = None
        self._udp: asyncio.DatagramTransport | None = None
        self._task: asyncio.Task | None = None
        self._error: str | None = None
        # First wait before a failed bind is tried again (doubles, capped).
        self.bind_retry_s = 1.0

    def _address(self, env: Mapping[str, str], name: str, default: str, what: str) -> str | None:
        address = parse_ip(str(env.get(name, default)))
        if address is None:
            self.missing.append(f"{name} ({what}, an IP address)")
            return None
        return str(address)

    # -- who may talk to it --------------------------------------------------------------
    def is_peer(self, host: str | None) -> bool:
        """True when ``host`` is the configured peer: this link's, or the controller link's."""
        address = parse_ip(host)
        return address is not None and address in (self._peer, self._controller_peer)

    # -- the socket ----------------------------------------------------------------------
    @property
    def configured(self) -> bool:
        """True when the receiver may open its socket (never under SIM)."""
        return not self.simulated and not self.missing

    async def start(self) -> None:
        """Listen for detection datagrams. Does nothing unless configured.

        A bind that fails (the link's address is not up yet at boot, the cable is out) is
        retried in the background with backoff instead of giving up for the life of the process.
        """
        if not self.configured or self._task is not None or self._udp is not None:
            return
        if not await self._bind():
            self._task = asyncio.create_task(self._rebind())

    async def _rebind(self) -> None:
        delay = self.bind_retry_s
        while True:
            await asyncio.sleep(delay)
            if await self._bind():
                return
            delay = min(delay * 2, _BIND_RETRY_MAX_S)

    async def _bind(self) -> bool:
        """One attempt to open the socket. False (with ``_error`` set) on failure."""
        service = self

        class _Receiver(asyncio.DatagramProtocol):
            def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
                service.handle_datagram(data, addr[0])

        try:
            self._udp, _ = await asyncio.get_running_loop().create_datagram_endpoint(
                _Receiver, local_addr=(self.listen_address, self.port)
            )
        except OSError as exc:
            error = f"Cannot listen on {self.listen_address}:{self.port}: {exc} (retrying)."
            if error != self._error:
                logger.warning("Alta NPU detections: %s", error)
            self._error = error
            return False
        self._error = None
        logger.info(
            "Alta NPU detections: listening on %s:%s for %s",
            self.listen_address,
            self.port,
            self.peer_address,
        )
        return True

    async def stop(self) -> None:
        """Stop a pending bind retry and close the socket."""
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        if self._udp is not None:
            self._udp.close()
            self._udp = None

    # -- receive -------------------------------------------------------------------------
    def handle_datagram(self, data: bytes, source_ip: str) -> bool:
        """Account one received datagram. True if it became the latest set. Never raises."""
        try:
            if self._peer is None or parse_ip(source_ip) != self._peer:
                raise DatagramRejected(f"from {source_ip}, not the peer {self.peer_address}")
            message = decode(data, self._key)
            if message.boot_id in self._retired:
                raise DatagramRejected(f"boot id {message.boot_id:#010x} is an ended session")
            if message.boot_id == self._boot_id and not sequence_newer(message.seq, self._last_seq):
                raise DatagramRejected(
                    f"sequence {message.seq} is not newer than {self._last_seq} "
                    "(repeated, replayed or out of order)"
                )
            now = monotonic_ms()
            if message.frame_mono_ms > now:
                raise DatagramRejected(
                    f"frame time {message.frame_mono_ms} ms is ahead of this host's clock "
                    f"({now} ms): not a frame this host served since it booted"
                )
        except DatagramRejected as exc:
            self.rejected += 1
            self.last_rejection = str(exc)
            return False
        except Exception as exc:
            # A defect here must not stop the receiver: count it, say so, log it rate-limited.
            self.rejected += 1
            self._internal_errors += 1
            self.last_rejection = f"internal error: {exc!r}"
            if self._internal_errors == 1 or self._internal_errors % 100 == 0:
                logger.exception("Alta NPU detections: datagram handling failed")
            return False
        if message.boot_id != self._boot_id:
            if self._boot_id is not None:
                self._retired[self._boot_id] = None
                if len(self._retired) > _MAX_RETIRED:
                    del self._retired[next(iter(self._retired))]
            self._boot_id = message.boot_id
        self._last_seq = message.seq
        self._latest = message
        self.accepted += 1
        return True

    # -- report --------------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        """The ``alta_npu`` block of ``GET /api/v2/ai/detectors`` and ``telemetry.detections``."""
        latest = self._latest
        age = None if latest is None else monotonic_ms() - latest.frame_mono_ms
        online = age is not None and age <= STALE_AFTER_MS
        name_list = 0 if latest is None else latest.name_list
        detections = latest.detections if online and latest else ()
        return {
            "id": "alta_npu",
            "online": online,
            "delegate": None if latest is None else ("npu" if latest.npu else "cpu"),
            "age_ms": age,
            # Which model made the boxes and which list names them; None: it does not say.
            "model_id": f"{latest.model_id:04x}" if latest and name_list else None,
            "class_list": NAME_LISTS.get(name_list, (None,))[0],
            "detections": [
                {**d.as_dict(), "class": class_name(name_list, d.class_id)} for d in detections
            ],
            "accepted": self.accepted,
            "rejected": self.rejected,
            "boot_id": None if latest is None else latest.boot_id,
            "infer_ms": None if latest is None else latest.infer_ms,
            "last_rejection": self.last_rejection,
            "detail": self._detail(latest, age, online),
        }

    def _detail(self, latest: DetectionSet | None, age: int | None, online: bool) -> str:
        if self.simulated:
            return "SIM_MODE: the link to the Alta NPU is not opened in simulation."
        if self.missing:
            return "Not configured: " + "; ".join(self.missing) + "."
        if self._error is not None:
            return self._error
        if self._udp is None:
            return "Not listening: the receiver is not started."
        if latest is None or age is None:
            return (
                f"Listening on {self.listen_address}:{self.port}; "
                f"no detection set from {self.peer_address} yet."
            )
        delegate = "NPU" if latest.npu else "CPU"
        if not online:
            return f"The last set ({delegate}) is {age} ms old: offline after {STALE_AFTER_MS} ms."
        count = len(latest.detections)
        return (
            f"{count} detection{'' if count == 1 else 's'} on the {delegate}, frame {age} ms old."
        )


_peer_detector_service: PeerDetectorService | None = None


def get_peer_detector_service() -> PeerDetectorService:
    """The process-wide Alta NPU detection receiver."""
    global _peer_detector_service
    if _peer_detector_service is None:
        _peer_detector_service = PeerDetectorService()
    return _peer_detector_service


__all__ = [
    "DEFAULT_LISTEN",
    "DEFAULT_PEER",
    "DEFAULT_PORT",
    "DETECTION",
    "FLAG_NPU",
    "HEADER",
    "KEY_ENV",
    "LISTEN_ENV",
    "MAC_LEN",
    "MAGIC",
    "MAX_DETECTIONS",
    "NAME_LISTS",
    "PEER_ENV",
    "PORT_ENV",
    "STALE_AFTER_MS",
    "VERSION",
    "DatagramRejected",
    "Detection",
    "DetectionSet",
    "PeerDetectorService",
    "class_name",
    "datagram_length",
    "decode",
    "get_peer_detector_service",
    "monotonic_ms",
    "parse_ip",
]
