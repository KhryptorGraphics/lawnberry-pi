"""The IMU datagram: one frame per 20 ms to the Pi over the direct Ethernet link.

Wire format v1, network byte order, 80 bytes:

| Field | Type | Meaning |
|---|---|---|
| magic | `4s` | `LBIM` |
| version | `B` | 1 |
| flags | `B` | bit0 the gyroscope's offset is known; bit1 `up` is valid |
| reserved | `H` | 0 |
| boot_id | `I` | random per process start, never 0 |
| seq | `I` | frames sent this process, mod 2^32; the first frame is 1 |
| yaw_epoch | `I` | the backend filter's restarts: a new epoch is a new yaw zero |
| up | `3f` | direction of gravity in sensor axes (zeros when bit1 is clear) |
| accel | `3f` | specific force in g, sensor axes |
| yaw | `f` | yaw in degrees relative to its last start; NaN when unknown |
| mac | `32s` | HMAC-SHA256 of the 48 bytes above, key = the link key |

No timestamp is sent: the receiver stamps arrival on its own clock, and the frame
carries no time that could disagree with it. Nothing is sent while the sampler is
not `running`, or while its newest sample is older than `STALE_S`: a frozen value
must not look like a fresh one.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import math
import secrets
import socket
import struct
import threading
import time

MAGIC = b"LBIM"
VERSION = 1
HEADER = struct.Struct("!4sBBHIII3f3ff32s")
BODY_LEN = 80 - 32
SIZE = HEADER.size
INTERVAL_S = 0.02  # 50 Hz
STALE_S = 0.1  # a sample older than this is not sent
FLAG_BIAS_KNOWN = 0x01
FLAG_UP_VALID = 0x02


def frame(
    *,
    boot_id: int,
    seq: int,
    yaw_epoch: int,
    up,
    accel,
    yaw,
    bias_known: bool,
    up_valid: bool,
    key: bytes,
) -> bytes:
    """One wire frame. `up` is None when unknown; `accel` is in g."""
    if not 0 < boot_id < 2**32:
        raise ValueError("boot_id must be 1..2^32-1")
    flags = (FLAG_BIAS_KNOWN if bias_known else 0) | (FLAG_UP_VALID if up_valid else 0)
    gravity = (0.0, 0.0, 0.0) if not up_valid or up is None else tuple(float(v) for v in up)
    yaw_value = math.nan if yaw is None else float(yaw)
    body = struct.pack(
        "!4sBBHIII3f3ff",
        MAGIC,
        VERSION,
        flags,
        0,
        boot_id,
        seq & 0xFFFFFFFF,
        yaw_epoch & 0xFFFFFFFF,
        *gravity,
        *(float(v) for v in accel),
        yaw_value,
    )
    assert len(body) == BODY_LEN
    return body + hmac.new(key, body, hashlib.sha256).digest()


def parse(payload: bytes, key: bytes) -> dict:
    """Decode and authenticate a frame; raises ValueError when it is not one."""
    if len(payload) != SIZE:
        raise ValueError(f"frame is {len(payload)} bytes, not {SIZE}")
    body, mac = payload[:BODY_LEN], payload[BODY_LEN:]
    if not hmac.compare_digest(hmac.new(key, body, hashlib.sha256).digest(), mac):
        raise ValueError("HMAC does not match")
    (
        magic,
        version,
        flags,
        reserved,
        boot_id,
        seq,
        yaw_epoch,
        up_x,
        up_y,
        up_z,
        ax,
        ay,
        az,
        yaw,
    ) = struct.unpack("!4sBBHIII3f3ff", body)
    if magic != MAGIC or version != VERSION or reserved != 0:
        raise ValueError("not an LBIM v1 frame")
    return {
        "boot_id": boot_id,
        "seq": seq,
        "yaw_epoch": yaw_epoch,
        "up": (up_x, up_y, up_z) if flags & FLAG_UP_VALID else None,
        "accel": (ax, ay, az),
        "yaw": None if math.isnan(yaw) else yaw,
        "bias_known": bool(flags & FLAG_BIAS_KNOWN),
    }


#: The direct link (10.73.56.0/30) can be configured after this unit starts; a
#: bind to 10.73.56.2 fails with EADDRNOTAVAIL until eth0 carries the address.
LINK_WAIT_S = 60.0


def _bind_local(sock: socket.socket, local: str) -> None:
    """Bind the sender's source address, waiting for the direct link to come up."""
    deadline = time.monotonic() + LINK_WAIT_S
    while True:
        try:
            sock.bind((local, 0))
            return
        except OSError as exc:
            if exc.errno != errno.EADDRNOTAVAIL or time.monotonic() >= deadline:
                raise
            time.sleep(1.0)


class Sender:
    """Sends the sampler's newest reading at 50 Hz until stopped."""

    def __init__(
        self,
        sampler,
        *,
        local: str,
        peer: str,
        port: int,
        key: bytes,
        clock=time.monotonic,
        wall=time.time,
        sock=None,
    ) -> None:
        self.sampler = sampler
        self.peer = (peer, port)
        self.key = key
        self._clock = clock
        self._wall = wall
        self.boot_id = secrets.randbelow(2**32 - 1) + 1
        self.seq = 0
        self.sent = 0
        self.dropped = 0
        self.error = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if sock is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            _bind_local(sock, local)
        self._sock = sock

    # ---- lifecycle

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="imu-stream", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(2)
        self._sock.close()

    def _run(self) -> None:
        due = self._clock()
        while not self._stop.is_set():
            self.tick()
            # Counted from when this turn was due; after a stall from now, or a burst would follow.
            due = max(due + INTERVAL_S, self._clock())
            self._stop.wait(max(0.001, due - self._clock()))

    # ---- one frame

    def payload(self, status: dict) -> bytes | None:
        """The next frame, or None when there is nothing fresh to send."""
        latest = status.get("latest")
        if status.get("state") != "running" or not latest:
            return None
        tilt = status.get("tilt") or {}
        if self._wall() - float(latest["t"]) > STALE_S:
            return None
        self.seq += 1
        return frame(
            boot_id=self.boot_id,
            seq=self.seq,
            yaw_epoch=int(tilt.get("restarts") or 0),
            up=tilt.get("up"),
            accel=latest["accel_g"],
            yaw=tilt.get("yaw_deg"),
            bias_known=bool(tilt.get("bias_known")),
            up_valid=tilt.get("up") is not None,
            key=self.key,
        )

    def tick(self) -> bool:
        payload = self.payload(self.sampler.status())
        if payload is None:
            self.dropped += 1
            return False
        try:
            self._sock.sendto(payload, self.peer)
        except OSError as exc:  # a link that is down is not a reason to stop sampling
            self.error = str(exc)
            return False
        self.sent += 1
        self.error = ""
        return True

    def status(self) -> dict:
        return {
            "sent": self.sent,
            "dropped": self.dropped,
            "boot_id": self.boot_id,
            "seq": self.seq,
            "peer": f"{self.peer[0]}:{self.peer[1]}",
            "error": self.error,
        }
