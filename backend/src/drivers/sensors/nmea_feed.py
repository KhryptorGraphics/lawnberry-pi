"""The single reader of a GPS NMEA feed, and the per-epoch fix it assembles.

Why this exists: reading "a few lines per call" let every caller stop at the
first sentence that carried a position. GGA and RMC of one epoch arrive back to
back, so alternate callers got the GGA (quality, satellites) and then the RMC
alone (position only, no fix quality) and reported the RMC as the fix.

Here one thread owns the port and reads it continuously. A fix is published
only when it is anchored on a GGA: GGA + RMC of the same UTC time, refined by a
GST of that time when the receiver sends one. A receiver that sends no RMC gets
its GGA published when the next epoch starts. Consumers take the latest
published fix with its age and never touch the port.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from functools import reduce
from typing import Any

from ...models.sensor_data import GpsMode, GpsReading

logger = logging.getLogger(__name__)

MAX_LINE_BYTES = 512  # NMEA allows 82; bounds a read of newline-free garbage
SILENCE_REOPEN_S = 5.0  # an open port with no valid sentence this long is reopened
RETRY_S = 1.0  # between attempts to open a port that is not there

_FIX_QUALITY = {
    0: "NO_FIX",
    1: "GPS_FIX",
    2: "DGPS",
    4: "RTK_FIXED",
    5: "RTK_FLOAT",
    6: "DEAD_RECKONING",
    7: "MANUAL",
    8: "SIMULATION",
}
# ASSUMED 1-sigma without a GST sentence: typical for the RTK state, not a measurement.
_RTK_ACCURACY_M = {"RTK_FIXED": 0.03, "RTK_FLOAT": 0.20}


def nmea_checksum_ok(line: str) -> bool:
    """True for ``$...*HH`` whose XOR of the bytes between ``$`` and ``*`` is HH."""
    if not line.startswith("$") or len(line) < 4 or line[-3] != "*":
        return False
    try:
        return reduce(lambda a, b: a ^ b, line[1:-3].encode("ascii"), 0) == int(line[-2:], 16)
    except ValueError:
        return False


def _num(parts: list[str], i: int) -> float | None:
    return float(parts[i]) if len(parts) > i and parts[i] else None


def parse_nmea_coord(val: str, hemi: str) -> float | None:
    """NMEA ddmm.mmmm / dddmm.mmmm plus hemisphere to decimal degrees."""
    try:
        if not val or not hemi or "." not in val:
            return None
        deg_len = val.find(".") - 2  # two digits of minutes before the dot
        dec = int(val[:deg_len]) + float(val[deg_len:]) / 60.0
        return -dec if hemi in ("S", "W") else dec
    except Exception:
        return None


def parse_gga(
    line: str,
) -> tuple[float | None, float | None, float | None, int | None, float | None, int | None] | None:
    """GGA -> (lat, lon, altitude_m, satellites, hdop, fix_quality)."""
    try:
        parts = line.split("*")[0].split(",")
        lat = parse_nmea_coord(parts[2], parts[3]) if len(parts) > 4 else None
        lon = parse_nmea_coord(parts[4], parts[5]) if len(parts) > 6 else None
        try:
            fix = int(parts[6]) if len(parts) > 6 else 0
        except ValueError:
            fix = None
        sats = int(parts[7]) if len(parts) > 7 and parts[7].isdigit() else None
        return (lat, lon, _num(parts, 9), sats, _num(parts, 8), fix)
    except Exception:
        return None


def parse_rmc(line: str) -> tuple[float | None, float | None, float | None, float | None] | None:
    """RMC -> (lat, lon, speed_knots, course_deg)."""
    try:
        parts = line.split("*")[0].split(",")
        lat = parse_nmea_coord(parts[3], parts[4]) if len(parts) > 4 else None
        lon = parse_nmea_coord(parts[5], parts[6]) if len(parts) > 6 else None
        return (lat, lon, _num(parts, 7), _num(parts, 8))
    except Exception:
        return None


def parse_gst(line: str) -> float | None:
    """GST -> horizontal 1-sigma accuracy in metres (lat/lon deviations combined)."""
    try:
        parts = line.split("*")[0].split(",")
        if len(parts) < 9:
            return None
        sd_lat, sd_lon = _num(parts, 6), _num(parts, 7)
        if sd_lat is None or sd_lon is None:
            return None
        return math.sqrt(sd_lat * sd_lat + sd_lon * sd_lon)
    except Exception:
        return None


def map_fix_quality(fix_quality: int | None) -> str | None:
    return _FIX_QUALITY.get(fix_quality) if fix_quality is not None else None


class EpochAssembler:
    """Turns a sentence stream into one GpsReading per epoch, anchored on the GGA."""

    def __init__(self, mode: GpsMode) -> None:
        self._mode = mode
        self._time: str | None = None
        self._sent: dict[str, str] = {}
        self._published = False
        self.last_nmea: dict[str, str] = {}

    def feed(self, line: str) -> GpsReading | None:
        """Take one checksum-valid sentence; return a fix when it completes or refines one."""
        kind = line[3:6]
        if not line.startswith("$G") or kind not in ("GGA", "RMC", "GST"):
            return None
        self.last_nmea[kind] = line
        utc = line.split(",", 2)[1] if "," in line else ""
        flushed = None
        if utc != self._time:
            # A new epoch. A previous one that had a GGA but never an RMC is a fix too.
            if "GGA" in self._sent and not self._published:
                flushed = self._build()
            self._time, self._sent, self._published = utc, {}, False
        self._sent[kind] = line
        if "GGA" in self._sent and "RMC" in self._sent:
            self._published = True
            return self._build()
        return flushed

    def _build(self) -> GpsReading | None:
        gga = parse_gga(self._sent["GGA"])
        if gga is None:
            return None
        lat, lon, alt, sats, hdop, quality = gga
        status = map_fix_quality(quality)
        if not quality:  # 0 or unreadable: whatever position is in the sentence is not a fix
            lat = lon = alt = None
        gst = parse_gst(self._sent["GST"]) if "GST" in self._sent else None
        # HDOP is a unitless multiplier, never metres: without a real estimate (GST) a
        # non-RTK fix has NO accuracy. Reporting max(0.2, hdop) made a single-point fix
        # look like 0.6-0.9 m and passed the mission's accuracy gate.
        accuracy: float | None = None
        source = "unknown"
        if gst is not None:
            accuracy, source = max(0.005, gst), "gst"
        elif status in _RTK_ACCURACY_M and lat is not None:
            accuracy, source = _RTK_ACCURACY_M[status], "assumed_rtk"
        rmc = parse_rmc(self._sent["RMC"]) if "RMC" in self._sent else None
        knots = rmc[2] if rmc else None
        return GpsReading(
            latitude=lat,
            longitude=lon,
            altitude=alt,
            accuracy=accuracy,
            accuracy_source=source,
            speed=knots * 0.514444 if knots is not None else None,
            satellites=sats,
            mode=self._mode,
            rtk_status=status,
            hdop=hdop,
            timestamp=datetime.now(UTC),
        )


class NmeaFeed:
    """Owns one GPS port: a daemon thread reads it and keeps the latest complete fix.

    ``open_port`` returns an open port (``readline(n)``/``close()``) or None when
    there is none; it is called again after a read error, a closed feed, or
    ``SILENCE_REOPEN_S`` without a valid sentence. ``fallback`` (gpsd) is asked
    only while no NMEA port is delivering.
    """

    def __init__(
        self,
        open_port: Callable[[], Any],
        mode: GpsMode,
        fallback: Callable[[], GpsReading | None] | None = None,
        diag: Callable[[str, str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._open = open_port
        self._fallback = fallback
        self._diag = diag or (lambda reason, msg: logger.warning("GPS %s: %s", reason, msg))
        self._clock = clock
        self._assembler = EpochAssembler(mode)
        self._lock = threading.Lock()
        self._fix: GpsReading | None = None
        self._fix_at = 0.0
        self._first = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._port: Any = None
        self._last_valid = 0.0
        self.rejected = 0  # lines dropped for a bad checksum
        self.reopens = 0
        self.users = 0  # drivers sharing this feed (see gps_driver._acquire_feed)

    # ------------------------------ consumers ------------------------------

    def snapshot(self) -> tuple[GpsReading | None, float | None]:
        """The latest complete fix and its age in seconds; (None, None) before the first."""
        with self._lock:
            if self._fix is None:
                return None, None
            return self._fix, self._clock() - self._fix_at

    def wait_first(self, timeout: float) -> bool:
        return self._first.wait(timeout)

    def last_nmea(self) -> dict[str, str]:
        return dict(self._assembler.last_nmea)

    # ------------------------------ lifecycle ------------------------------

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="gps-nmea-feed", daemon=True)
            self._thread.start()

    def stop(self, join: bool = True) -> None:
        """Stop reading. Without ``join`` (a garbage-collected driver: never block whoever
        happened to trigger the collection) the reader closes the port itself as it exits."""
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is None:
            self._drop_port()
        elif join and thread is not threading.current_thread():
            thread.join(timeout=3.0)

    # ------------------------------ the reader ------------------------------

    def _publish(self, reading: GpsReading) -> None:
        with self._lock:
            self._fix, self._fix_at = reading, self._clock()
        self._first.set()

    def _drop_port(self) -> None:
        """Close and forget the port so the next pass opens it again."""
        port, self._port = self._port, None
        if port is not None:
            try:
                port.close()
            except Exception:
                pass

    def _ask_fallback(self) -> None:
        if self._fallback is None:
            return
        try:
            reading = self._fallback()
        except Exception:
            reading = None
        if reading is not None:
            self._publish(reading)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._step()
            except Exception as exc:  # the reader must outlive any one bad pass
                self._diag("read-error", f"GPS read failed: {exc!r}")
                self._drop_port()
                self._stop.wait(RETRY_S)
        self._drop_port()

    def _step(self) -> None:
        """One pass: open the port if needed, else read and handle one line."""
        if self._port is None:
            self._port = self._open()
            if self._port is None:
                self._ask_fallback()
                self._stop.wait(RETRY_S)
                return
            self.reopens += 1
            self._last_valid = self._clock()
        raw = self._port.readline(MAX_LINE_BYTES)  # raises when the feed is gone
        line = raw.decode("ascii", errors="ignore").strip() if raw else ""
        if line and nmea_checksum_ok(line):
            self._last_valid = self._clock()
            reading = self._assembler.feed(line)
            if reading is not None:
                self._publish(reading)
            return
        if line.startswith("$"):
            self.rejected += 1
        if self._clock() - self._last_valid > SILENCE_REOPEN_S:
            # Open but mute: a half-open TCP feed reads empty forever without an error.
            self._diag("silent", f"no valid NMEA for {SILENCE_REOPEN_S:.0f} s; reopening the port")
            self._drop_port()
            self._ask_fallback()


__all__ = [
    "EpochAssembler",
    "NmeaFeed",
    "map_fix_quality",
    "nmea_checksum_ok",
    "parse_gga",
    "parse_gst",
    "parse_nmea_coord",
    "parse_rmc",
]
