"""NMEA 0183 framing and the receiver state built from the sentence stream.

Ported from gps-admin's nmea.py.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, deque

from . import geo

QUALITY = {
    0: "No fix",
    1: "GPS",
    2: "DGPS",
    3: "PPS",
    4: "RTK fixed",
    5: "RTK float",
    6: "Dead reckoning",
}
SYSTEMS = {1: "GPS", 2: "GLONASS", 3: "Galileo", 4: "BeiDou", 5: "QZSS", 6: "NavIC"}
TALKER_SYSTEM = {"GP": 1, "GL": 2, "GA": 3, "GB": 4, "BD": 4, "GQ": 5, "GI": 6}
# NMEA 4.11 signal IDs, reduced to the band name shown in the interface.
SIGNALS = {
    1: {1: "L1", 2: "L1", 3: "L1", 4: "L2", 5: "L2", 6: "L2", 7: "L5", 8: "L5"},
    2: {1: "G1", 2: "G1", 3: "G2", 4: "G2"},
    3: {1: "E5a", 2: "E5b", 3: "E5", 4: "E6", 5: "E6", 6: "E1", 7: "E1"},
    4: {1: "B1I", 2: "B1I", 3: "B1C", 4: "B1C", 5: "B2a", 6: "B2b", 7: "B2", 8: "B3I"},
    5: {1: "L1", 2: "L1", 3: "L1", 5: "L2", 6: "L2", 7: "L5", 8: "L5"},
    6: {1: "L5", 2: "S"},
}


def checksum(body: bytes) -> int:
    value = 0
    for byte in body:
        value ^= byte
    return value


def frame(body: str) -> bytes:
    """`$body*CS\\r\\n` for a sentence body given without `$` and checksum."""
    return f"${body}*{checksum(body.encode('ascii')):02X}\r\n".encode("ascii")


def parse(line: bytes) -> list[str] | None:
    """Fields of a checksum-valid sentence (field 0 is the address, e.g. GNGGA), else None."""
    if len(line) < 6 or line[:1] != b"$" or line[-3:-2] != b"*":
        return None
    body = line[1:-3]
    try:
        if checksum(body) != int(line[-2:], 16):
            return None
        return body.decode("ascii").split(",")
    except ValueError:
        return None


def gga(lat: float, lon: float, height: float) -> bytes:
    """A GGA sentence for an NTRIP caster that wants the rover's approximate position."""

    def dm(value: float, width: int) -> str:
        value = abs(value)
        degrees = int(value)
        return f"{degrees:0{width}d}{(value - degrees) * 60:07.4f}"

    now = time.gmtime()
    return frame(
        f"GPGGA,{now.tm_hour:02d}{now.tm_min:02d}{now.tm_sec:02d}.00,"
        f"{dm(lat, 2)},{'N' if lat >= 0 else 'S'},{dm(lon, 3)},{'E' if lon >= 0 else 'W'},"
        f"1,12,1.0,{height:.1f},M,0.0,M,,"
    )


def _float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _int(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


def _degrees(value: str, hemisphere: str) -> float | None:
    number = _float(value)
    if number is None:
        return None
    whole = math.floor(number / 100)
    result = whole + (number - whole * 100) / 60
    return -result if hemisphere in ("S", "W") else result


class ReceiverState:
    """Latest epoch, satellites in view and a one-hour history, from NMEA sentences.

    An epoch starts with GGA and ends when the receiver goes quiet or the next GGA arrives.
    """

    def __init__(self, history: int = 3600):
        self._lock = threading.Lock()
        self._history: deque[tuple] = deque(maxlen=history)  # (t, quality, lat, lon, hae, age)
        self._pending: dict | None = None
        self._sats: dict[tuple[int, int], dict] = {}
        self._used: set[tuple[int, int]] = set()
        self._extra: dict = {}
        self._epe: dict | None = None
        self._epe_time = 0.0
        self._quality_since = 0.0
        self._quality_changed = False  # False: in this quality since before we started
        self._snapshot: dict = {"fix": None, "sats": [], "stats": None}

    # --- sentence intake (reader thread only) ---

    def feed(self, f: list[str]) -> bool:
        """Take one parsed sentence; True when it completed an epoch."""
        kind = f[0][2:] if not f[0].startswith("P") else f[0]
        try:
            if kind == "GGA":
                done = self.flush()
                self._gga(f)
                return done
            if kind == "RMC":
                self._rmc(f)
            elif kind == "GSA":
                self._gsa(f)
            elif kind == "GSV":
                self._gsv(f)
            elif kind == "PQTMEPE":
                self._epe = dict(
                    zip(("north", "east", "down", "h", "v3d"), map(_float, f[2:7]), strict=False)
                )
                self._epe_time = time.time()
        except (IndexError, ValueError):
            pass
        return False

    def _gga(self, f: list[str]) -> None:
        t = f[1]
        alt, sep = _float(f[9]), _float(f[11])
        self._pending = {
            "utc": f"{t[0:2]}:{t[2:4]}:{t[4:6]}" if len(t) >= 6 else None,
            "lat": _degrees(f[2], f[3]),
            "lon": _degrees(f[4], f[5]),
            "quality": _int(f[6]) or 0,
            "sats_used": _int(f[7]),
            "hdop": _float(f[8]),
            "alt_msl": alt,
            "geoid_sep": sep,
            "alt_hae": alt + sep if alt is not None and sep is not None else alt,
            "age": _float(f[13]) if len(f) > 13 else None,
            "station": f[14] if len(f) > 14 and f[14] else None,
        }

    def _rmc(self, f: list[str]) -> None:
        knots = _float(f[7])
        d = f[9]
        self._extra["speed"] = knots * 0.514444 if knots is not None else None
        self._extra["track"] = _float(f[8])
        self._extra["date"] = f"20{d[4:6]}-{d[2:4]}-{d[0:2]}" if len(d) == 6 else None

    def _gsa(self, f: list[str]) -> None:
        system = _int(f[18]) if len(f) > 18 else TALKER_SYSTEM.get(f[0][:2])
        for prn in f[3:15]:
            if prn:
                self._used.add((system, int(prn)))
        self._extra["pdop"], self._extra["vdop"] = _float(f[15]), _float(f[17])

    def _gsv(self, f: list[str]) -> None:
        system = TALKER_SYSTEM.get(f[0][:2], 0)
        body = f[4:]
        signal = 0
        if len(body) % 4 == 1:
            signal = int(body[-1], 16) if body[-1] else 0
            body = body[:-1]
        band = SIGNALS.get(system, {}).get(signal, f"S{signal}")
        for i in range(0, len(body) - 3, 4):
            prn, el, az, snr = body[i : i + 4]
            if not prn:
                continue
            sat = self._sats.setdefault((system, int(prn)), {"el": None, "az": None, "snr": {}})
            if el:
                sat["el"] = int(el)
            if az:
                sat["az"] = int(az)
            if snr:
                sat["snr"][band] = int(snr)

    def flush(self) -> bool:
        """Close the epoch that is being collected. True when there was one."""
        fix = self._pending
        if fix is None:
            return False
        self._pending = None
        now = time.time()
        fix.update(self._extra)
        fix["quality_name"] = QUALITY.get(fix["quality"], f"Quality {fix['quality']}")
        fix["epe"] = self._epe if now - self._epe_time < 5 else None
        sats = [
            {
                "sys": "SBAS" if system == 1 and 33 <= prn <= 64 else SYSTEMS.get(system, "?"),
                "prn": prn,
                "used": (system, prn) in self._used,
                **sat,
            }
            for (system, prn), sat in sorted(self._sats.items())
        ]
        self._sats, self._used, self._extra = {}, set(), {}
        with self._lock:
            last = self._history[-1] if self._history else None
            if last is None or last[1] != fix["quality"]:
                self._quality_since = now
                self._quality_changed = last is not None
            self._history.append(
                (now, fix["quality"], fix["lat"], fix["lon"], fix["alt_hae"], fix["age"])
            )
            fix["quality_since"] = self._quality_since
            fix["quality_since_start"] = not self._quality_changed
            self._snapshot = {"fix": fix, "sats": sats, "stats": self._stats(now, 900)}
        return True

    # --- readers (any thread) ---

    def snapshot(self) -> dict:
        with self._lock:
            return self._snapshot

    def history(self, seconds: float) -> list[tuple]:
        start = time.time() - seconds
        with self._lock:
            return [point for point in self._history if point[0] >= start]

    def mean_fixed(self, seconds: float, since: float = 0.0) -> dict | None:
        """Mean and scatter of the RTK-fixed epochs of the last `seconds` that are not older
        than `since`; None without any."""
        return _scatter(
            [p for p in self.history(seconds) if p[1] == 4 and p[2] is not None and p[0] >= since]
        )

    def _stats(self, now: float, window: float) -> dict:
        points = [p for p in self._history if p[0] >= now - window]
        counts = Counter(p[1] for p in points)
        return {
            "window": window,
            "epochs": len(points),
            "by_quality": dict(counts),
            "fixed_pct": 100 * counts[4] / len(points) if points else 0.0,
            "scatter": _scatter([p for p in points if p[1] == 4 and p[2] is not None]),
        }


def _scatter(points: list[tuple]) -> dict | None:
    count = len(points)
    if not count:
        return None
    lat = math.fsum(p[2] for p in points) / count
    lon = math.fsum(p[3] for p in points) / count
    hae = math.fsum(p[4] or 0.0 for p in points) / count
    north, east = geo.metres_per_degree(lat, hae)
    offsets = [((p[3] - lon) * east, (p[2] - lat) * north, (p[4] or 0.0) - hae) for p in points]
    std = [math.sqrt(math.fsum(o[i] ** 2 for o in offsets) / count) for i in range(3)]
    return {
        "n": count,
        "lat": lat,
        "lon": lon,
        "hae": hae,
        "std_e": std[0],
        "std_n": std[1],
        "std_u": std[2],
        "drms": math.hypot(std[0], std[1]),
        "max_h": max(math.hypot(o[0], o[1]) for o in offsets),
    }
