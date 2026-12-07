"""IMU driver (T046): the BNO085, or the LSM9DS1 of a Raspberry Pi Sense HAT.

Transports, chosen by the ``imu:`` section of config/hardware.yaml:

- ``uart-rvc``  the BNO085's UART-RVC mode: 115200 8N1, 100 Hz, parsed here
  (``bno085_rvc``). Roll, pitch, a yaw relative to power-up, acceleration.
- ``uart-shtp`` SH-2 over UART (3 Mbaud) and ``i2c`` SH-2 over I2C 0x4A/0x4B,
  through ``adafruit_bno08x`` (imported lazily; not installed -> unavailable).
- ``lsm9ds1-i2c`` the Sense HAT's accelerometer and gyroscope at I2C 0x6A, read with
  ``smbus2`` and fused here (``lsm9ds1.TiltFilter``). Roll, pitch, acceleration, and a
  yaw relative to start-up once the gyroscope's offset has been learned at rest. Each
  restart of that yaw (a gap in the samples, a reopened bus) has its own
  ``heading_reference``.

Which UART mode a BNO085 speaks is decided by its PS0/PS1 pins, not by this
file. Nothing here falls back from one transport to another.

A reading is a sample younger than ``stale_after_s``. Anything else - no
transport configured, the device node absent, the library missing, a silent or
stale sensor - is no reading (``read_orientation`` returns None) and
``status()`` says why. There is never a made-up level 0.0: the tilt cutoff
would trust it.

A thread reads the sensor; ``read_orientation`` only takes its latest sample,
so the event loop never waits on the port. After a read error the port is
closed and opened again.

SIM_MODE yields a smooth synthetic orientation, with an opt-in tilt spike
(``SIM_IMU_TILT_SPIKE=1``) for the safety tests.

Safety Requirement (FR-022): Tilt >30° must trigger blade stop within 200ms.
This driver only supplies data; enforcement is in the safety monitor.
"""

from __future__ import annotations

import hashlib
import hmac
import itertools
import logging
import math
import os
import random
import socket
import struct
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from ...core.simulation import is_simulation_mode
from ...services.controller_peer import sequence_newer
from ..base import HardwareDriver
from . import lsm9ds1
from .bno085_rvc import (
    Matrix,
    RvcParser,
    euler_to_matrix,
    mower_orientation,
    parse_mounting,
    quaternion_to_matrix,
    rotate,
)

logger = logging.getLogger(__name__)

TRANSPORTS = ("uart-rvc", "uart-shtp", "i2c", "lsm9ds1-i2c", "remote-udp")
RVC_BAUD = 115200
SHTP_BAUD = 3000000
RETRY_S = 2.0  # between attempts to reach a sensor that is not answering
SILENCE_REOPEN_S = 2.0  # an open port with no valid sample this long is reopened
BNO085_SILENCE_HINT = "check the PS0/PS1 strapping, wiring and baud"


class ImuUnavailable(Exception):
    """The sensor cannot be read; the message is the ``detail`` shown to the operator."""


@dataclass(frozen=True)
class ImuSample:
    roll: float  # degrees, mower axes
    pitch: float
    yaw: float | None  # degrees; see ``heading_reference`` - not a compass heading
    accel: tuple[float, float, float] | None  # m/s^2, mower axes
    heading_reference: str
    calibration_status: str | None = None


def _sim() -> bool:
    return is_simulation_mode()


class _RvcSource:
    """UART-RVC: the sensor talks unprompted; we only listen."""

    heading_reference = "power_on"

    def __init__(self, device: str, baud: int, mounting: Matrix) -> None:
        try:
            import serial  # type: ignore
        except Exception as exc:
            raise ImuUnavailable(f"pyserial not installed ({exc!r})") from exc
        if not os.path.exists(device):
            raise ImuUnavailable(f"{device} not present")
        self._mounting = mounting
        self.parser = RvcParser()
        self._port = serial.Serial(device, baud, timeout=0.1)

    def poll(self) -> list[ImuSample]:
        samples = []
        for f in self.parser.feed(self._port.read(64)):
            roll, pitch, yaw = mower_orientation(
                euler_to_matrix(f.yaw, f.pitch, f.roll), self._mounting
            )
            samples.append(
                ImuSample(roll, pitch, yaw, rotate(self._mounting, f.accel), self.heading_reference)
            )
        return samples

    def close(self) -> None:
        self._port.close()


class _ShtpSource:
    """SH-2 rotation vector over UART or I2C, via adafruit_bno08x."""

    # The rotation vector is magnetometer-referenced, but neither its sign
    # convention on this mount nor its calibration has been checked.
    heading_reference = "magnetic_unverified"

    def __init__(self, cfg: ImuConfig) -> None:
        # The library first, so its absence is reported whatever the wiring.
        try:
            import adafruit_bno08x  # type: ignore
        except Exception as exc:
            raise ImuUnavailable("adafruit_bno08x not installed") from exc
        self._mounting = cfg.mounting
        self._port = None
        if cfg.transport == "uart-shtp":
            if not cfg.device or not os.path.exists(cfg.device):
                raise ImuUnavailable(f"{cfg.device} not present")
            import serial  # type: ignore
            from adafruit_bno08x.uart import BNO08X_UART  # type: ignore

            self._port = serial.Serial(cfg.device, cfg.baud, timeout=0.5)
        else:
            if not os.path.exists(f"/dev/i2c-{cfg.i2c_bus}"):
                raise ImuUnavailable(f"/dev/i2c-{cfg.i2c_bus} not present")
            from adafruit_bno08x.i2c import BNO08X_I2C  # type: ignore

            if cfg.i2c_bus == 1:
                import board  # type: ignore

                bus = board.I2C()
            else:
                from adafruit_extended_bus import ExtendedI2C  # type: ignore

                bus = ExtendedI2C(cfg.i2c_bus)
            self._bno = BNO08X_I2C(bus, address=cfg.i2c_address)
        try:
            if self._port is not None:
                self._bno = BNO08X_UART(self._port)
            self._bno.enable_feature(adafruit_bno08x.BNO_REPORT_ROTATION_VECTOR)
            self._bno.enable_feature(adafruit_bno08x.BNO_REPORT_ACCELEROMETER)
        except Exception:
            # A chip strapped for another mode fails here; do not leave the port open.
            self.close()
            raise

    def poll(self) -> list[ImuSample]:
        time.sleep(0.02)  # 50 Hz; the library returns its latest report
        quat = self._bno.quaternion  # (i, j, k, real)
        if quat is None:
            return []
        roll, pitch, yaw = mower_orientation(quaternion_to_matrix(*quat), self._mounting)
        accel = self._bno.acceleration
        return [
            ImuSample(
                roll,
                pitch,
                yaw,
                rotate(self._mounting, tuple(accel)) if accel is not None else None,
                self.heading_reference,
            )
        ]

    def close(self) -> None:
        if self._port is not None:
            self._port.close()


class _Lsm9ds1Source:
    """The Sense HAT's LSM9DS1 over I2C: raw rates and specific force, fused here."""

    @property
    def heading_reference(self) -> str:
        """What ``yaw`` is relative to: where the board pointed when its offset was learned,
        after the yaw last started. Each start (a new source, a filter restart after a gap) is a
        new reference, so the heading estimator drops its offset instead of taking the jump to
        the new zero for a turn. The first start of the driver is ``power_on``."""
        n = self._yaw_start
        return "power_on" if not n else f"filter_restart_{n}"

    silence_hint = "the chip answers but reports no new sample"

    def __init__(
        self,
        cfg: ImuConfig,
        clock: Callable[[], float] = time.monotonic,
        yaw_starts: Iterator[int] | None = None,
    ) -> None:
        try:
            from smbus2 import SMBus  # type: ignore
        except Exception as exc:
            raise ImuUnavailable("smbus2 not installed") from exc
        node = f"/dev/i2c-{cfg.i2c_bus}"
        if not os.path.exists(node):
            raise ImuUnavailable(f"{node} not present")
        self._addr = cfg.i2c_address
        self._mounting = cfg.mounting
        self._clock = clock
        self._filter = lsm9ds1.TiltFilter()
        self._last: float | None = None
        # Numbers for the yaw's starts. The driver passes its own count, shared with the sources
        # this one replaces, so a reopened bus is a new reference too.
        self._yaw_starts = yaw_starts if yaw_starts is not None else itertools.count()
        self._yaw_start: int | None = None  # taken at the first sample, so failed opens skip none
        self._restarts_seen = 0
        try:
            self._bus = SMBus(cfg.i2c_bus)
        except OSError as exc:
            raise ImuUnavailable(f"{node} cannot be opened ({exc})") from exc
        try:
            who = self._bus.read_byte_data(self._addr, lsm9ds1.WHO_AM_I)
            if who != lsm9ds1.WHO_AM_I_VALUE:
                raise ImuUnavailable(
                    f"no LSM9DS1 at 0x{self._addr:02x} on {node} "
                    f"(WHO_AM_I reads 0x{who:02x}, expected 0x{lsm9ds1.WHO_AM_I_VALUE:02x})"
                )
            for register, value in lsm9ds1.SETUP:
                self._bus.write_byte_data(self._addr, register, value)
        except ImuUnavailable:
            self.close()
            raise
        except OSError as exc:
            self.close()
            raise ImuUnavailable(
                f"the LSM9DS1 at 0x{self._addr:02x} on {node} does not answer ({exc})"
            ) from exc

    def poll(self) -> list[ImuSample]:
        status = self._bus.read_byte_data(self._addr, lsm9ds1.STATUS_REG)
        if not status & lsm9ds1.STATUS_GYRO_READY:
            time.sleep(0.002)
            return []
        gyro_raw = bytes(self._bus.read_i2c_block_data(self._addr, lsm9ds1.OUT_X_L_G, 6))
        accel_raw = bytes(self._bus.read_i2c_block_data(self._addr, lsm9ds1.OUT_X_L_XL, 6))
        now = self._clock()
        dt = 1.0 / lsm9ds1.ODR_HZ if self._last is None else now - self._last
        self._last = now
        gyro, accel = lsm9ds1.decode(gyro_raw, accel_raw)
        self._filter.update(gyro, accel, dt)
        if self._yaw_start is None or self._filter.restarts != self._restarts_seen:
            self._yaw_start, self._restarts_seen = next(self._yaw_starts), self._filter.restarts
        up = self._filter.up
        if up is None:
            return []  # gravity not seen yet (or the reading is not near 1 g): no angle to give
        roll, pitch = lsm9ds1.tilt_angles(rotate(self._mounting, up))
        return [
            ImuSample(
                roll,
                pitch,
                self._filter.yaw_deg,
                rotate(self._mounting, tuple(a * lsm9ds1.G_MS2 for a in accel)),  # type: ignore[arg-type]
                self.heading_reference,
                "gyro_offset_estimated" if self._filter.bias_known else "gyro_offset_unknown",
            )
        ]

    def close(self) -> None:
        try:
            self._bus.close()
        except Exception:
            pass


class _RemoteUdpSource:
    """The Alta's Sense HAT, streamed to the Pi over the direct Ethernet link.

    Wire format v1 (``alta_imu/stream.py`` is the sender): 80 bytes, network order, magic
    ``LBIM``, an HMAC-SHA256 over the first 48 with the link key. A datagram is accepted only
    from the configured peer, at the right length, with a valid MAC, under a boot id that was
    not retired, and with a sequence that follows the last accepted one by RFC 1982
    (``controller_peer.sequence_newer``). A new boot id starts a session: the old one is
    retired, so its late frames stay rejected.

    No timestamp crosses the wire: the frame is as fresh as its arrival, and the driver's own
    ``stale_after_s`` decides when that stops counting.
    """

    silence_hint = "no datagram from the Alta IMU node"

    def __init__(
        self,
        cfg: ImuConfig,
        clock: Callable[[], float] = time.monotonic,
        sock: Any = None,
    ) -> None:
        missing = [
            name
            for name, value in (
                ("imu.listen_address", cfg.listen_address),
                ("imu.port", cfg.port),
                ("imu.peer_address", cfg.peer_address),
            )
            if not value
        ]
        if missing:
            raise ImuUnavailable(f"remote-udp needs {' and '.join(missing)}")
        key_text = os.environ.get(cfg.key_env, "").strip()
        if not key_text:
            raise ImuUnavailable(f"remote-udp needs the link key in {cfg.key_env}")
        try:
            key = bytes.fromhex(key_text)
        except ValueError as exc:
            raise ImuUnavailable(f"{cfg.key_env} is not hexadecimal") from exc
        if len(key) != 32:
            raise ImuUnavailable(f"{cfg.key_env} must be 64 hex characters")
        self.heading_reference = "power_on"  # replaced by each accepted frame
        self._mounting = cfg.mounting
        self._key = key
        self._peer = str(cfg.peer_address)
        self._clock = clock
        self.accepted = 0
        self.rejected = 0
        self._boot_id: int | None = None
        self._retired: set[int] = set()
        self._seq: int | None = None
        self._yaw_epoch: int | None = None
        if sock is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((str(cfg.listen_address), int(cfg.port or 0)))
            except OSError as exc:
                sock.close()
                raise ImuUnavailable(
                    f"cannot bind {cfg.listen_address}:{cfg.port}: {exc.strerror or exc}"
                ) from exc
        sock.settimeout(0.1)
        self._sock = sock

    # ---- one datagram

    def poll(self) -> list[ImuSample]:
        try:
            data, address = self._sock.recvfrom(256)
        except TimeoutError:  # socket.timeout is TimeoutError since 3.10
            return []
        except OSError:
            return []
        if address[0] != self._peer or len(data) != 80:
            self.rejected += 1
            return []
        body = data[:48]
        mac = data[48:]
        if not hmac.compare_digest(hmac.new(self._key, body, hashlib.sha256).digest(), mac):
            self.rejected += 1
            return []
        (
            magic,
            version,
            flags,
            _reserved,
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
        if magic != b"LBIM" or version != 1:
            self.rejected += 1
            return []
        if boot_id in self._retired:
            self.rejected += 1
            return []
        if self._boot_id != boot_id:
            if self._boot_id is not None:
                self._retired.add(self._boot_id)  # a restart retires the ended session
            self._boot_id, self._seq = boot_id, None
        if self._seq is not None and not sequence_newer(seq, self._seq):
            self.rejected += 1
            return []
        self._seq = seq
        self._yaw_epoch = yaw_epoch
        self.accepted += 1
        # f"alta_<boot>:<epoch>": the estimator drops its offset when either changes.
        self.heading_reference = f"alta_{boot_id:08x}_{yaw_epoch}"
        if not flags & 0x02:
            return []  # gravity not seen yet: no angle to give
        up = rotate(self._mounting, (up_x, up_y, up_z))
        roll, pitch = lsm9ds1.tilt_angles(up)
        return [
            ImuSample(
                roll,
                pitch,
                None if math.isnan(yaw) else yaw,
                rotate(
                    self._mounting,
                    (ax * lsm9ds1.G_MS2, ay * lsm9ds1.G_MS2, az * lsm9ds1.G_MS2),
                ),
                self.heading_reference,
                "gyro_offset_estimated" if flags & 0x01 else "gyro_offset_unknown",
            )
        ]

    # ---- what the operator sees when nothing arrives

    def status(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "rejected": self.rejected,
            "boot_id": self._boot_id,
            "seq": self._seq,
            "yaw_epoch": self._yaw_epoch,
            "peer": self._peer,
        }

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass


@dataclass(frozen=True)
class ImuConfig:
    transport: str | None
    device: str | None
    baud: int
    i2c_bus: int
    i2c_address: int
    stale_after_s: float
    mounting: Matrix
    # ``remote-udp``: the Alta's Sense HAT streams to us over the direct Ethernet link.
    listen_address: str | None = None
    port: int | None = None
    peer_address: str | None = None
    key_env: str = "LAWNBERRY_CONTROLLER_LINK_KEY"

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> ImuConfig:
        """Raises ValueError for a transport or mounting that makes no sense."""
        transport = cfg.get("transport")
        if transport is not None:
            transport = str(transport).strip().lower()
            if transport not in TRANSPORTS:
                raise ValueError(f"imu.transport {transport!r} is not one of {TRANSPORTS}")
        default_baud = RVC_BAUD if transport == "uart-rvc" else SHTP_BAUD
        default_address = lsm9ds1.ADDRESS if transport == "lsm9ds1-i2c" else 0x4A
        return cls(
            transport=transport,
            device=cfg.get("device") or None,
            baud=int(cfg.get("baud") or default_baud),
            i2c_bus=int(cfg.get("i2c_bus", 1)),
            i2c_address=int(cfg.get("i2c_address", default_address)),
            stale_after_s=float(cfg.get("stale_after_s", 0.5)),
            mounting=parse_mounting(cfg.get("mounting")),
            listen_address=(
                str(cfg["listen_address"]).strip() if cfg.get("listen_address") else None
            ),
            port=int(cfg["port"]) if cfg.get("port") else None,
            peer_address=(str(cfg["peer_address"]).strip() if cfg.get("peer_address") else None),
            key_env=str(cfg.get("key_env") or "LAWNBERRY_CONTROLLER_LINK_KEY"),
        )


class BNO085Driver(HardwareDriver):
    def __init__(
        self,
        config: dict[str, Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        super().__init__(config=config)
        self._clock = clock
        self._cycle: int = 0  # SIM
        self._last_orientation: dict[str, Any] | None = None
        self._last_read_ts: float | None = None
        # The age of the last read is measured on the monotonic clock: a wall-clock step
        # (NTP, chrony) must not make a dead sensor look fresh (audit SAF-05).
        self._last_read_mono: float | None = None
        self._cfg: ImuConfig | None = None
        self._detail = ""  # why there is no reading; "" while there is nothing to explain
        try:
            self._cfg = ImuConfig.from_dict(config or {})
        except ValueError as exc:
            self._detail = f"invalid IMU configuration: {exc}"
            logger.error("BNO085: %s", self._detail)
        if self._cfg is not None and self._cfg.transport is None:
            self._detail = "IMU not configured (imu.transport is unset)"
        elif self._cfg is not None and self._cfg.transport == "uart-rvc" and not self._cfg.device:
            self._detail = "IMU not configured (imu.device is unset)"
        self._lock = threading.Lock()
        self._sample: ImuSample | None = None
        self._sample_at = 0.0
        self._source: Any = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._settled = threading.Event()  # the reader has a first sample, or a reason for none
        self.reopens = 0
        self.rejected_frames = 0
        self._yaw_starts = itertools.count()  # every start of the LSM9DS1's yaw, across reopens

    # ------------------------------ lifecycle ------------------------------

    async def initialize(self) -> None:  # noqa: D401
        self.initialized = True

    async def start(self) -> None:  # noqa: D401
        self.running = True
        self._ensure_reader()

    async def stop(self) -> None:  # noqa: D401
        self.running = False
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=3.0)
        self._close_source()

    def wait_settled(self, timeout: float) -> bool:
        """Block until the reader has a first sample or knows why not (call off the loop)."""
        return not self._readable() or self._settled.wait(timeout)

    def _readable(self) -> bool:
        """Is there a transport this driver may try to open at all?"""
        cfg = self._cfg
        if cfg is None or cfg.transport is None:
            return False
        return cfg.transport != "uart-rvc" or bool(cfg.device)

    def _ensure_reader(self) -> None:
        if _sim() or not self._readable():
            return  # nothing is opened in SIM, or without a configured transport
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="bno085-reader", daemon=True)
            self._thread.start()

    # ------------------------------ the reader ------------------------------

    def _open_source(self) -> Any:
        cfg = self._cfg
        assert cfg is not None
        if cfg.transport == "uart-rvc":
            return _RvcSource(str(cfg.device), cfg.baud, cfg.mounting)
        if cfg.transport == "lsm9ds1-i2c":
            return _Lsm9ds1Source(cfg, yaw_starts=self._yaw_starts)
        if cfg.transport == "remote-udp":
            return _RemoteUdpSource(cfg)
        return _ShtpSource(cfg)

    def _close_source(self) -> None:
        source, self._source = self._source, None
        if source is not None:
            try:
                source.close()
            except Exception:
                pass

    def _run(self) -> None:
        last_valid = self._clock()
        while not self._stop.is_set():
            try:
                if self._source is None:
                    self._source = self._open_source()
                    self.reopens += 1
                    last_valid = self._clock()
                samples = self._source.poll()
                parser = getattr(self._source, "parser", None)
                if parser is not None:
                    self.rejected_frames = parser.rejected
                if samples:
                    last_valid = self._clock()
                    with self._lock:
                        self._sample, self._sample_at = samples[-1], last_valid
                    self._detail = ""
                    self._settled.set()
                elif self._clock() - last_valid > SILENCE_REOPEN_S:
                    hint = getattr(self._source, "silence_hint", BNO085_SILENCE_HINT)
                    raise ImuUnavailable(
                        f"no valid {self._cfg.transport} data from the sensor ({hint})"  # type: ignore[union-attr]
                    )
            except ImuUnavailable as exc:
                self._fail(str(exc))
            except Exception as exc:  # a read error: drop the port, open it again
                self._fail(f"read error: {exc!r}")

    def _fail(self, detail: str) -> None:
        if detail != self._detail:
            logger.warning("IMU unavailable: %s", detail)
        self._detail = detail
        self._settled.set()
        self._close_source()
        self._stop.wait(RETRY_S)

    # ------------------------------ consumers ------------------------------

    def _fresh(self) -> tuple[ImuSample | None, float | None]:
        with self._lock:
            sample, at = self._sample, self._sample_at
        if sample is None:
            return None, None
        age = self._clock() - at
        return (sample if age <= self._cfg.stale_after_s else None), age  # type: ignore[union-attr]

    def status(self) -> dict[str, Any]:
        """source real / simulated / unavailable, and why when unavailable."""
        cfg = self._cfg
        base = {
            "transport": cfg.transport if cfg else None,
            "device": cfg.device if cfg else None,
            "rejected_frames": self.rejected_frames,
            "reopens": self.reopens,
        }
        if cfg is not None and cfg.transport == "remote-udp":
            remote = getattr(self._source, "status", None)
            base["stream"] = remote() if callable(remote) else None
        if _sim():
            return {**base, "source": "simulated", "detail": "simulated orientation", "age_s": 0.0}
        sample, age = self._fresh()
        if sample is not None:
            return {**base, "source": "real", "detail": "", "age_s": round(age or 0.0, 3)}
        detail = self._detail
        if age is not None and not detail:
            detail = f"last sample is {age:.2f} s old (stale after {cfg.stale_after_s} s)"  # type: ignore[union-attr]
        return {
            **base,
            "source": "unavailable",
            "detail": detail or "no sample yet",
            "age_s": round(age, 3) if age is not None else None,
        }

    async def health_check(self) -> dict[str, Any]:  # noqa: D401
        return {
            "sensor": "bno085_imu",
            "initialized": self.initialized,
            "running": self.running,
            "last_orientation": self._last_orientation,
            "last_read_age_s": (
                (time.monotonic() - self._last_read_mono)
                if self._last_read_mono is not None
                else None
            ),
            "simulation": is_simulation_mode(),
            **self.status(),
        }

    async def read_orientation(self) -> dict[str, Any] | None:
        """The latest fresh sample as a dict, or None when there is no reading."""
        if not self.initialized:
            return None
        if _sim():
            return self._read_simulated()
        self._ensure_reader()
        sample, age = self._fresh()
        if sample is None:
            return None
        self._last_orientation = {
            "roll": sample.roll,
            "pitch": sample.pitch,
            # Not a heading: relative to power-up (RVC, LSM9DS1) or unverified magnetic (SH-2).
            "yaw": None,
            "yaw_relative": sample.yaw,
            "heading_reference": sample.heading_reference,
            "accel": sample.accel,
            "calibration_status": sample.calibration_status,
            "source": "real",
            "age_s": round(age or 0.0, 3),
        }
        self._last_read_ts = time.time() - (age or 0.0)
        self._last_read_mono = time.monotonic() - (age or 0.0)
        return self._last_orientation

    def _read_simulated(self) -> dict[str, Any]:
        # Produce a smooth yaw change and periodic tilt spike
        yaw = (self._cycle * 3) % 360
        roll = math.sin(self._cycle / 20) * 5
        pitch = math.cos(self._cycle / 25) * 3
        # Opt-in: the tilt monitor reads this, so a spike latches the E-stop.
        if self._cycle % 50 == 10 and os.environ.get("SIM_IMU_TILT_SPIKE") == "1":
            roll = 35.0 + random.uniform(0, 2)  # simulate unsafe tilt
        calibration_state = "calibrating" if self._cycle < 80 else "fully_calibrated"
        self._cycle += 1
        self._last_orientation = {
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "calibration_status": calibration_state,
            "source": "simulated",
            "heading_reference": "simulated",
            "accel": (None, None, 9.8),  # gravity placeholder, as before
            "age_s": 0.0,
        }
        self._last_read_ts = time.time()
        self._last_read_mono = time.monotonic()
        return self._last_orientation


def load_imu_config(config_dir: str | None = None) -> dict[str, Any]:
    """The ``imu:`` section of hardware.yaml (with hardware.local.yaml merged over it)."""
    from ...core.config_loader import ConfigLoader

    loader = ConfigLoader(config_dir=config_dir or os.environ.get("LAWNBERRY_CONFIG_DIR") or None)
    raw = loader._read_yaml(loader.hardware_path)
    local = loader._read_yaml(loader.hardware_local_path) if loader.hardware_local_path else {}
    imu = (loader._deep_merge(raw, local) if local else raw).get("imu")
    return imu if isinstance(imu, dict) else {}


__all__ = ["BNO085Driver", "ImuConfig", "ImuSample", "ImuUnavailable", "load_imu_config"]
