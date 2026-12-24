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
# ASSUMED 1-sigma without a GST sentence: typical for the RTK state, not a measurement. It is
# used only while the GGA reports RTK corrections at most ``limits.yaml``
# ``rtk_max_correction_age_s`` old (the limit the autonomy gate uses too, ``nav/fix_limits``):
# an RTK digit with stale or no corrections behind it has no accuracy at all (audit GPS-06).
_RTK_ACCURACY_M = {"RTK_FIXED": 0.03, "RTK_FLOAT": 0.20}
# Only these GGA qualities carry a position this machine can use: single, DGPS, RTK fixed,
# RTK float. 0 is no fix; 3 (PPS), 6 (dead reckoning), 7 (manual), 8 (simulation) and any
# value outside the table are no position whatever coordinates the sentence holds (GPS-07).
_POSITION_QUALITIES = frozenset({1, 2, 4, 5})
# RMC mode indicators (NMEA 2.3+) that veto a GGA fix: the receiver says the epoch is not a
# real fix. A blank mode (NMEA < 2.3) is judged by the status field alone (GPS-09).
_RMC_VETO_MODE = {
    "N": "NO_FIX",
    "E": "DEAD_RECKONING",
    "M": "MANUAL",
    "S": "SIMULATION",
}
_RMC_FIX_MODES = frozenset({"A", "D", "F", "P", "R"})
# After a backwards UTC (a receiver reset), a new time line is believed only once no epoch has
# been accepted for this long: a stream that replays old epochs never looks like a fresh one.
TIMELINE_RESET_S = 10.0
_DAY_S = 86400.0


def is_coordinate(value: float, axis: str) -> bool:
    """True for a finite latitude (``axis`` ``"lat"``) or longitude within its range."""
    return math.isfinite(value) and abs(value) <= (90.0 if axis == "lat" else 180.0)


def time_follows(
    previous: float | None, seconds: float | None, accepted_at: float | None, now: float
) -> bool:
    """True when an epoch at receiver time ``seconds`` (of the day) may follow ``previous``.

    It moved forward (the midnight wrap included), or nothing has been accepted since
    ``accepted_at`` for ``TIMELINE_RESET_S``: the receiver really reset its clock.
    """
    if previous is None or seconds is None:
        return True
    if 0.0 < (seconds - previous) % _DAY_S < _DAY_S / 2:
        return True
    return accepted_at is not None and now - accepted_at > TIMELINE_RESET_S


def nmea_checksum_ok(line: str) -> bool:
    """True for ``$...*HH`` whose XOR of the bytes between ``$`` and ``*`` is HH."""
    if not line.startswith("$") or len(line) < 4 or line[-3] != "*":
        return False
    try:
        return reduce(lambda a, b: a ^ b, line[1:-3].encode("ascii"), 0) == int(line[-2:], 16)
    except ValueError:
        return False


def _num(parts: list[str], i: int) -> float | None:
    """A finite number from field ``i``; None when absent, garbled, NaN or infinite."""
    if len(parts) <= i or not parts[i]:
        return None
    try:
        value = float(parts[i])
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_nmea_coord(val: str, hemi: str, axis: str | None = None) -> float | None:
    """NMEA ddmm.mmmm / dddmm.mmmm plus hemisphere to decimal degrees.

    None for anything that is not a coordinate (audit GPS-10): minutes of 60 or more, a
    latitude beyond 90 or longitude beyond 180 degrees, a non-finite number, or a hemisphere
    letter of the wrong axis (``axis`` ``"lat"`` takes N/S, ``"lon"`` E/W; None takes either).
    """
    allowed = {"lat": ("N", "S"), "lon": ("E", "W")}.get(axis or "", ("N", "S", "E", "W"))
    try:
        if not val or hemi not in allowed or "." not in val:
            return None
        deg_len = val.find(".") - 2  # two digits of minutes before the dot
        if deg_len < 1 or not val[:deg_len].isdigit():
            return None
        degrees, minutes = int(val[:deg_len]), float(val[deg_len:])
        if not (math.isfinite(minutes) and 0.0 <= minutes < 60.0):
            return None
        dec = degrees + minutes / 60.0
        if not is_coordinate(dec, "lat" if axis == "lat" or hemi in ("N", "S") else "lon"):
            return None
        return -dec if hemi in ("S", "W") else dec
    except Exception:
        return None


def parse_utc_seconds(utc: str) -> float | None:
    """hhmmss(.ss) to seconds of the day; None when the field is not a time."""
    try:
        if len(utc) < 6 or not utc[:6].isdigit():
            return None
        h, m, s = int(utc[0:2]), int(utc[2:4]), float(utc[4:])
        if h > 23 or m > 59 or not (math.isfinite(s) and 0.0 <= s < 61.0):
            return None
        return h * 3600.0 + m * 60.0 + s
    except ValueError:
        return None


def parse_gga(
    line: str,
) -> tuple[float | None, float | None, float | None, int | None, float | None, int | None] | None:
    """GGA -> (lat, lon, altitude_m, satellites, hdop, fix_quality)."""
    try:
        parts = line.split("*")[0].split(",")
        lat = parse_nmea_coord(parts[2], parts[3], "lat") if len(parts) > 4 else None
        lon = parse_nmea_coord(parts[4], parts[5], "lon") if len(parts) > 6 else None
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
        lat = parse_nmea_coord(parts[3], parts[4], "lat") if len(parts) > 4 else None
        lon = parse_nmea_coord(parts[5], parts[6], "lon") if len(parts) > 6 else None
        return (lat, lon, _num(parts, 7), _num(parts, 8))
    except Exception:
        return None


def gga_correction_age(line: str) -> float | None:
    """GGA field 13: age of the differential (RTK) corrections in seconds; None when absent."""
    try:
        age = _num(line.split("*")[0].split(","), 13)
    except Exception:
        return None
    return age if age is not None and age >= 0.0 else None


def rmc_status(line: str) -> tuple[str, str | None]:
    """RMC -> (status A/V, mode indicator or None before NMEA 2.3)."""
    parts = line.split("*")[0].split(",")
    status = parts[2] if len(parts) > 2 else ""
    mode = parts[12] if len(parts) > 12 and parts[12] else None
    return status, mode


def rmc_veto(line: str) -> str | None:
    """The status an RMC forces on its epoch's fix, or None when it agrees with a GGA fix.

    Void (``V``) or a status that is not ``A`` is no fix; a mode of N/E/M/S says what the epoch
    is instead; an undefined mode letter is no fix. A lower but real mode (A/D/F/P/R) is no
    veto: the GGA is authoritative for the fix level.
    """
    try:
        status, mode = rmc_status(line)
    except Exception:
        return "NO_FIX"
    if status != "A":
        return "NO_FIX"
    if mode is None or mode in _RMC_FIX_MODES:
        return None
    return _RMC_VETO_MODE.get(mode, "NO_FIX")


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
    """Turns a sentence stream into one GpsReading per epoch, anchored on the GGA.

    An epoch is new only when its UTC moves forward (audit GPS-03). The same time again is the
    same epoch: a sentence kind it already has is a repeat and is dropped, so a receiver that
    keeps sending one frozen epoch publishes it once and the fix then ages out. An older time
    (midnight is forward) is refused until no epoch has been accepted for ``TIMELINE_RESET_S``,
    when it starts a new time line (a receiver that really reset its clock).
    """

    def __init__(
        self,
        mode: GpsMode,
        max_correction_age_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._mode = mode
        if max_correction_age_s is None:
            # The limit in config/limits.yaml, read again when it changes (no restart).
            from ...nav.fix_limits import CorrectionAgeLimit

            self._correction_age_limit: Callable[[], float] = CorrectionAgeLimit().get
        else:
            fixed = max_correction_age_s
            self._correction_age_limit = lambda: fixed
        self._clock = clock
        self._time: str | None = None
        self._seconds: float | None = None  # seconds of the day of the current epoch
        self._accepted_at: float | None = None  # clock time the current epoch started
        self._sent: dict[str, str] = {}
        self._published = False
        self.last_nmea: dict[str, str] = {}
        self.refused = 0  # sentences dropped as a repeat or an older time (frozen stream)

    def _forward(self, seconds: float | None) -> bool:
        """True when an epoch at ``seconds`` may follow the current one."""
        return time_follows(self._seconds, seconds, self._accepted_at, self._clock())

    def feed(self, line: str) -> GpsReading | None:
        """Take one checksum-valid sentence; return a fix when it completes or refines one."""
        kind = line[3:6]
        if not line.startswith("$G") or kind not in ("GGA", "RMC", "GST"):
            return None
        self.last_nmea[kind] = line
        utc = line.split(",", 2)[1] if "," in line else ""
        flushed = None
        if utc != self._time:
            seconds = parse_utc_seconds(utc)
            if not self._forward(seconds):
                self.refused += 1
                return None
            # A new epoch. A previous one that had a GGA but never an RMC is a fix too.
            if "GGA" in self._sent and not self._published:
                flushed = self._build()
            self._time, self._seconds, self._sent, self._published = utc, seconds, {}, False
            self._accepted_at = self._clock()
        elif kind in self._sent:
            self.refused += 1  # the same sentence of the same epoch again: not a new fix
            return None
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
        status = map_fix_quality(quality) or "NO_FIX"  # a quality outside the table: no fix
        veto = rmc_veto(self._sent["RMC"]) if "RMC" in self._sent else None
        if veto is not None:
            status = veto  # the RMC says this epoch is not a fix (GPS-09)
        if (
            veto is not None
            or quality not in _POSITION_QUALITIES
            or lat is None
            or lon is None
            or parse_utc_seconds(self._time or "") is None
        ):
            # No fix, a fix the receiver itself disowns, half a position (or a coordinate that
            # is not one), or no time: whatever coordinates the sentences hold are not a fix.
            if status in _RTK_ACCURACY_M or status in ("GPS_FIX", "DGPS"):
                status = "NO_FIX"
            lat = lon = alt = None
        gst = parse_gst(self._sent["GST"]) if "GST" in self._sent else None
        # HDOP is a unitless multiplier, never metres: without a real estimate (GST) a
        # non-RTK fix has NO accuracy. Reporting max(0.2, hdop) made a single-point fix
        # look like 0.6-0.9 m and passed the mission's accuracy gate.
        accuracy: float | None = None
        source = "unknown"
        if lat is None:
            pass  # no position, no accuracy of one
        elif gst is not None:
            accuracy, source = max(0.005, gst), "gst"
        elif status in _RTK_ACCURACY_M:
            age = gga_correction_age(self._sent["GGA"])
            if age is not None and age <= self._correction_age_limit():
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
            correction_age_s=gga_correction_age(self._sent["GGA"]),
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
        self._assembler = EpochAssembler(mode, clock=clock)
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
        # A binary frame or a cut line in front of a sentence must not cost it (audit GPS-13)
        line = line[max(line.rfind("$"), 0) :]
        if line and nmea_checksum_ok(line):
            self._last_valid = self._clock()
            refused = self._assembler.refused
            reading = self._assembler.feed(line)
            if reading is not None:
                self._publish(reading)
            elif self._assembler.refused > refused and self._fix_at:
                if self._clock() - self._fix_at > SILENCE_REOPEN_S:
                    # Valid sentences, but only repeats or older times: the receiver is frozen.
                    # Its last fix ages out on its own; reopening would not thaw it.
                    self._diag(
                        "frozen",
                        f"NMEA arrives but its time has not moved for {SILENCE_REOPEN_S:.0f} s",
                    )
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
    "gga_correction_age",
    "is_coordinate",
    "map_fix_quality",
    "nmea_checksum_ok",
    "parse_gga",
    "parse_gst",
    "parse_nmea_coord",
    "parse_rmc",
    "parse_utc_seconds",
    "rmc_status",
    "rmc_veto",
    "time_follows",
]
