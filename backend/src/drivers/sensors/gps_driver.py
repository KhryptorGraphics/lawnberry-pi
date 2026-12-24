"""GPS Driver (T058)

Supports u-blox ZED-F9P via USB or UART and Neo-8M via UART. This driver follows the
HardwareDriver lifecycle and returns GPS positions at ~1Hz when polled.

SIM_MODE notes:
- When SIM_MODE=1 (default in CI), returns deterministic positions without
  touching hardware. Accuracy reflects module class (F9P <1m, Neo-8M ~3m).

Platform notes:
- Real hardware access is guarded by lazy imports and not exercised in tests.
- UART/USB device paths are configurable via config or environment variables.
"""

from __future__ import annotations

import asyncio
import copy
import glob
import json
import logging
import os
import socket
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Any

from ...core.freshness import parse_stamp
from ...core.simulation import is_simulation_mode
from ...models.sensor_data import GpsMode, GpsReading
from ..base import HardwareDriver
from .nmea_feed import (
    _RTK_ACCURACY_M,
    MAX_LINE_BYTES,
    NmeaFeed,
    is_coordinate,
    map_fix_quality,
    parse_gga,
    parse_gst,
    parse_nmea_coord,
    parse_rmc,
    time_follows,
)

logger = logging.getLogger(__name__)

FIRST_FIX_WAIT_S = 1.5  # how long a new driver's first read waits for the feed's first fix


def is_port_url(dev: str | None) -> bool:
    """True for a pyserial URL such as ``socket://host:port`` rather than a device node."""
    return bool(dev) and "://" in dev


def open_port(serial_mod: Any, dev: str, baud: int) -> Any:
    """Open a device node, or a pyserial URL (baud does not apply to a network feed).

    A device node is opened exclusively (pyserial's ``flock``): a second GNSS reader in another
    process, which would steal bytes from this one and corrupt both streams, fails to open it
    instead (audit GPS-12). Writers that do not ask for the lock (the NTRIP forwarder writing
    RTCM to the receiver) are not affected.
    """
    if is_port_url(dev):
        return serial_mod.serial_for_url(dev, timeout=0.25)
    return serial_mod.Serial(dev, baud, timeout=0.25, exclusive=True)


@dataclass
class GPSDriverConfig:
    mode: GpsMode = GpsMode.NEO8M_UART
    # Serial/USB configuration (used when not in SIM_MODE)
    usb_device: str = "/dev/ttyACM1"  # detected on Pi: ACM1 shows NMEA in probe
    uart_device: str = "/dev/ttyAMA0"  # common UART on Pi
    baudrate: int = 9600


class GPSDriver(HardwareDriver):
    """GPS hardware driver.

    Methods:
    - read_position() -> GpsReading | None
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config=config)
        cfg = config or {}
        self.cfg = GPSDriverConfig(
            mode=GpsMode(cfg.get("mode", GpsMode.NEO8M_UART)),
            usb_device=cfg.get("usb_device", "/dev/ttyACM0"),
            uart_device=cfg.get("uart_device", "/dev/ttyAMA0"),
            baudrate=int(cfg.get("baudrate", 9600)),
        )
        self._last_read: GpsReading | None = None
        self._last_read_ts: float | None = None
        # The last gpsd fix taken: its receiver time (of the day) and when it was taken
        self._gpsd_seconds: float | None = None
        self._gpsd_at: float | None = None
        self._sim_counter: int = 0
        # The shared reader of the port (lazy; never created in SIM_MODE)
        self._feed: NmeaFeed | None = None
        self._feed_release: Any = None
        self._first_read_done = False
        # A fix older than this is not a reading (GPS_STALE_S overrides the config)
        self.stale_after_s = float(os.environ.get("GPS_STALE_S") or cfg.get("stale_after_s", 2.0))
        # Rate-limit state for hardware failure diagnostics (see _diag)
        self._diag_last_ts: float = 0.0
        self._diag_last_reason: str | None = None
        # Cached baudrates to try for different modules
        self._baud_candidates = [self.cfg.baudrate]
        if self.cfg.mode in (GpsMode.F9P_USB, GpsMode.F9P_UART):
            # F9P often uses higher baud
            for b in (115200, 38400, 9600):
                if b not in self._baud_candidates:
                    self._baud_candidates.append(b)
        elif self.cfg.mode == GpsMode.LC29H_UART:
            # LC29H defaults to 115200 baud
            for b in (115200, 460800, 9600):
                if b not in self._baud_candidates:
                    self._baud_candidates.append(b)
        else:
            for b in (9600, 38400):
                if b not in self._baud_candidates:
                    self._baud_candidates.append(b)

    async def initialize(self) -> None:  # noqa: D401
        # In SIM_MODE, we don't touch hardware
        if is_simulation_mode():
            self.initialized = True
            return
        # Lazy import serial only when needed
        try:
            import serial  # type: ignore  # noqa: F401
        except Exception:
            # If pyserial isn't available, keep initialized False to avoid runtime errors
            self.initialized = True  # allow running even without serial in CI
            return
        # Defer opening until start(); some platforms require permissions
        self.initialized = True

    async def start(self) -> None:  # noqa: D401
        if not self.initialized:
            await self.initialize()
        # In real mode, we could open serial here; keep it lazy to avoid CI issues
        self.running = True

    async def stop(self) -> None:  # noqa: D401
        self.running = False
        feed, self._feed = self._feed, None
        release, self._feed_release = self._feed_release, None
        if release is not None and release.detach() is not None:  # not already collected
            _release_feed(feed)

    async def health_check(self) -> dict[str, Any]:  # noqa: D401
        return {
            "driver": "gps",
            "mode": self.cfg.mode.value,
            "initialized": self.initialized,
            "running": self.running,
            "last_read_age_s": (time.time() - self._last_read_ts) if self._last_read_ts else None,
            "fix": self.fix_status(),
            "simulation": is_simulation_mode(),
        }

    def _diag(self, reason: str, message: str) -> None:
        """Rate-limited WARNING for hardware GPS failures (~once/30s per reason).

        read_position() runs at ~1 Hz, so unconditional logging would flood the
        journal. This surfaces *why* GPS is blank (permission / missing device /
        no NMEA) — otherwise these failures are swallowed and the dashboard just
        shows "SEARCHING" with no clue in the logs.
        """
        now = time.time()
        if reason == self._diag_last_reason and (now - self._diag_last_ts) < 30.0:
            return
        self._diag_last_reason = reason
        self._diag_last_ts = now
        logger.warning("GPS %s: %s", reason, message)

    async def read_position(self) -> GpsReading | None:
        """Read current GPS position.

        Returns a GpsReading or None if not available. In SIM_MODE this
        generates a deterministic position around a fixed coordinate suitable
        for tests and local development.
        """
        if not self.initialized:
            return None

        if is_simulation_mode():
            # Deterministic walking pattern near Googleplex-like coords
            base_lat = 37.4220
            base_lon = -122.0841
            # Small oscillation to emulate movement
            d = (self._sim_counter % 20) * 0.000001
            lat = base_lat + d
            lon = base_lon - d
            self._sim_counter += 1
            is_rtk = self.cfg.mode in (GpsMode.F9P_USB, GpsMode.F9P_UART, GpsMode.LC29H_UART)
            # RTK fixed carries the NMEA feed's assumed figure, labelled so; a non-RTK fix
            # has no estimate (HDOP is not metres): None and "unknown", never a number.
            acc = _RTK_ACCURACY_M["RTK_FIXED"] if is_rtk else None
            sats = 18 if is_rtk else 8
            rtk = "RTK_FIXED" if is_rtk else None
            hdop = 0.5 if is_rtk else 2.5
            reading = GpsReading(
                latitude=lat,
                longitude=lon,
                altitude=10.0,
                accuracy=acc,
                accuracy_source="assumed_rtk" if is_rtk else "unknown",
                satellites=sats,
                mode=self.cfg.mode,
                rtk_status=rtk,
                hdop=hdop,
            )
            self._last_read = reading
            self._last_read_ts = time.time()
            return reading

        # Real hardware: one shared feed thread owns the port; this only takes its latest fix.
        feed = self._ensure_feed()
        reading, age = feed.snapshot()
        if reading is None and not self._first_read_done:
            # First acquisition: give the feed a moment, off the event loop. Every caller
            # that arrives meanwhile waits too; once the wait has run out, nobody does.
            await asyncio.to_thread(feed.wait_first, FIRST_FIX_WAIT_S)
            self._first_read_done = True
            reading, age = feed.snapshot()
        if reading is None or age is None or age > self.stale_after_s:
            return None  # no fix, or a stale one: never handed out as current
        # The feed may be shared with a driver configured for another module type.
        reading = reading.model_copy(update={"age_s": round(age, 3), "mode": self.cfg.mode})
        self._last_read = reading
        self._last_read_ts = time.time() - age
        return reading

    def fix_status(self) -> dict[str, Any]:
        """Whether there is a current fix: fresh / stale / unavailable, with its age."""
        if is_simulation_mode():
            return {"state": "simulated", "age_s": 0.0, "stale": False}
        reading, age = self._feed.snapshot() if self._feed is not None else (None, None)
        if reading is None or age is None:
            return {"state": "unavailable", "age_s": None, "stale": False}
        stale = age > self.stale_after_s
        return {"state": "stale" if stale else "fresh", "age_s": round(age, 3), "stale": stale}

    def _ensure_feed(self) -> NmeaFeed:
        if self._feed is None:
            self._feed = _acquire_feed(self)
            # Runs if the driver is dropped without stop(); must not block (no join).
            self._feed_release = weakref.finalize(self, _release_feed, self._feed, False)
        return self._feed

    def _device_candidates(self) -> list[str]:
        candidates: list[str] = []
        env_dev = os.environ.get("GPS_DEVICE")
        # A network feed (e.g. socket://127.0.0.1:5015 from a str2str bridge) means another
        # process owns the receiver's serial port. Never fall back to the raw port then:
        # a second reader steals bytes and corrupts every reader's NMEA.
        if is_port_url(env_dev):
            return [env_dev]
        if env_dev:
            candidates.append(env_dev)
        candidates.append(
            self.cfg.usb_device if self.cfg.mode == GpsMode.F9P_USB else self.cfg.uart_device
        )
        # Common fallbacks on Raspberry Pi
        candidates.extend(
            [
                "/dev/ttyACM0",
                "/dev/ttyACM1",
                "/dev/ttyUSB0",
                "/dev/ttyUSB1",
                "/dev/ttyAMA0",
                "/dev/ttyS0",
                "/dev/serial0",
            ]
        )
        for pat in ("/dev/ttyACM*", "/dev/ttyUSB*"):
            candidates.extend(glob.glob(pat))
        return list(dict.fromkeys(candidates))

    def _open_serial(self) -> Any:
        """Open the first candidate port that streams NMEA; None (with a reason logged) if none.

        Runs in the feed thread, never on the event loop.
        """
        try:
            import serial  # type: ignore
        except Exception as exc:
            self._diag("no-pyserial", f"pyserial is not importable: {exc!r}")
            return None
        candidates = self._device_candidates()
        last_open_error: Exception | None = None
        opened_but_no_nmea = False
        for dev in candidates:
            for baud in self._baud_candidates:
                ser = None
                try:
                    ser = open_port(serial, dev, baud)
                    for _ in range(3):  # a few reads to confirm an NMEA stream
                        if ser.readline(MAX_LINE_BYTES).decode("ascii", errors="ignore")[:1] == "$":
                            self.cfg.baudrate = baud
                            return ser
                    opened_but_no_nmea = True
                    ser.close()
                except Exception as exc:  # pragma: no cover - hardware dependent
                    last_open_error = exc
                    try:
                        if ser is not None:
                            ser.close()
                    except Exception:
                        pass
        # Not opened: surface *why* (rate-limited) so blank GPS is diagnosable from the logs.
        if isinstance(last_open_error, PermissionError):
            self._diag(
                "serial-permission",
                f"cannot open GPS serial ({last_open_error!r}); add the service "
                "user to the 'dialout' group and restart the service",
            )
        elif opened_but_no_nmea:
            self._diag(
                "no-nmea",
                f"opened a serial port ({self.cfg.mode.value}) but saw no NMEA "
                "($GxGGA/$GxRMC) — check module power/wiring and baud "
                f"(tried {self._baud_candidates})",
            )
        else:
            self._diag(
                "no-device",
                f"no GPS serial device streaming NMEA (tried {candidates} at "
                f"baud {self._baud_candidates}; last error: {last_open_error!r})",
            )
        return None

    def get_last_nmea(self) -> dict[str, str]:
        """Last seen GGA/RMC/GST sentences, for diagnostics."""
        return self._feed.last_nmea() if self._feed is not None else {}

    # NMEA parsing lives in nmea_feed; these names are kept for callers and tests.
    _parse_nmea_coord = staticmethod(parse_nmea_coord)
    _parse_gga = staticmethod(parse_gga)
    _parse_rmc = staticmethod(parse_rmc)
    _parse_gst = staticmethod(parse_gst)
    _map_fix_quality = staticmethod(map_fix_quality)

    def _read_from_gpsd(self, timeout_sec: float = 0.5) -> GpsReading | None:
        """Try reading a TPV report from gpsd if available.

        Uses a raw TCP socket to 127.0.0.1:2947 to avoid external deps.
        Returns a GpsReading for the first TPV that is a new fix, else None.
        """
        host = os.environ.get("GPSD_HOST", "127.0.0.1")
        port = int(os.environ.get("GPSD_PORT", "2947"))
        try:
            with socket.create_connection((host, port), timeout=0.3) as s:
                s.settimeout(timeout_sec)
                # Issue WATCH command
                s.sendall(b'?WATCH={"enable":true,"json":true}\n')
                start = time.time()
                buf = b""
                while time.time() - start < timeout_sec:
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                    # gpsd streams JSON objects delimited by newlines
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line.decode("utf-8", errors="ignore"))
                        except Exception:
                            continue
                        if obj.get("class") == "TPV":
                            lat = obj.get("lat")
                            lon = obj.get("lon")
                            if self._take_gpsd_fix(obj):
                                alt = (
                                    obj.get("alt")
                                    if isinstance(obj.get("alt"), (int, float))
                                    else None
                                )
                                spd = (
                                    obj.get("speed")
                                    if isinstance(obj.get("speed"), (int, float))
                                    else None
                                )
                                crs = (
                                    obj.get("track")
                                    if isinstance(obj.get("track"), (int, float))
                                    else None
                                )
                                eph = (
                                    obj.get("eph")
                                    if isinstance(obj.get("eph"), (int, float))
                                    else None
                                )
                                return GpsReading(
                                    latitude=float(lat),
                                    longitude=float(lon),
                                    altitude=float(alt) if alt is not None else None,
                                    accuracy=float(eph) if eph is not None else None,
                                    speed=float(spd) if spd is not None else None,
                                    heading=float(crs) if crs is not None else None,
                                    mode=self.cfg.mode,
                                    hdop=float(eph) if eph is not None else None,
                                )
                return None
        except Exception:
            return None

    def _take_gpsd_fix(self, tpv: dict[str, Any]) -> bool:
        """The NMEA feed's rules for a gpsd report (audit GPS-11): a 2D or 3D fix, a position
        that is one, and a receiver time that goes on. True takes it as the last fix."""
        mode, lat, lon = tpv.get("mode"), tpv.get("lat"), tpv.get("lon")
        stamp = parse_stamp(tpv.get("time"))
        if not (
            isinstance(mode, int)
            and mode >= 2
            and stamp is not None
            and isinstance(lat, (int, float))
            and is_coordinate(lat, "lat")
            and isinstance(lon, (int, float))
            and is_coordinate(lon, "lon")
        ):
            return False
        seconds = stamp.hour * 3600 + stamp.minute * 60 + stamp.second + stamp.microsecond / 1e6
        now = time.monotonic()
        # The same time again is the same report, however long ago it was first seen
        if seconds == self._gpsd_seconds or not time_follows(
            self._gpsd_seconds, seconds, self._gpsd_at, now
        ):
            return False
        self._gpsd_seconds, self._gpsd_at = seconds, now
        return True


_FEEDS: dict[tuple, NmeaFeed] = {}
_FEEDS_LOCK = threading.RLock()  # re-entrant: a collected driver's release can land mid-acquire


def _acquire_feed(driver: GPSDriver) -> NmeaFeed:
    """The process-wide feed for this driver's port: one reader per device, however many
    SensorManagers exist (the hub's, and the short-lived ones health/timezone checks build).

    A network feed is keyed by its URL alone, so drivers built for different module types
    (a bare ``SensorManager()`` defaults to NEO8M) still share it. Raw serial ports are keyed
    by candidates and baud list: two drivers of different types there get two readers.
    """
    candidates = driver._device_candidates()
    if is_port_url(candidates[0]):
        key: tuple = (candidates[0],)
    else:
        key = (tuple(candidates), tuple(driver._baud_candidates))
    with _FEEDS_LOCK:
        feed = _FEEDS.get(key)
        if feed is None:
            # The feed works through a copy, so it does not keep ``driver`` alive: a driver
            # that is simply dropped (never stopped) still releases its reader.
            owner = copy.copy(driver)
            feed = _FEEDS[key] = NmeaFeed(
                owner._open_serial, driver.cfg.mode, owner._read_from_gpsd, owner._diag
            )
        feed.users += 1
        feed.start()
        return feed


def _release_feed(feed: NmeaFeed, join: bool = True) -> None:
    with _FEEDS_LOCK:
        feed.users -= 1
        if feed.users > 0:
            return
        for key in [k for k, v in _FEEDS.items() if v is feed]:
            del _FEEDS[key]
    feed.stop(join=join)


__all__ = ["GPSDriver", "GPSDriverConfig"]
