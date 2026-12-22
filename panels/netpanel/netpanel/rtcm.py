"""RTCM 3 stream decoding for the base-station monitor.

Only what the panel shows is decoded: frame boundaries (CRC-24Q checked),
the reference-station position of 1005/1006, and from MSM messages the
satellites in view and their carrier-to-noise ratios. Everything else is
counted by message type only.
"""

from __future__ import annotations

import collections
import math

PREAMBLE = 0xD3
MAX_PAYLOAD = 1023

# Most significant constellation digit of MSM numbers 1071..1137.
CONSTELLATIONS = {107: "GPS", 108: "GLONASS", 109: "Galileo", 110: "SBAS", 111: "QZSS", 112: "BeiDou", 113: "NavIC"}


def _crc24q_table() -> list[int]:
    table = []
    for byte in range(256):
        crc = byte << 16
        for _ in range(8):
            crc <<= 1
            if crc & 0x1000000:
                crc ^= 0x1864CFB
        table.append(crc & 0xFFFFFF)
    return table


_CRC_TABLE = _crc24q_table()


def crc24q(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc = ((crc << 8) & 0xFFFFFF) ^ _CRC_TABLE[(crc >> 16) ^ byte]
    return crc


class BitReader:
    """Big-endian bit fields of one message payload."""

    def __init__(self, data: bytes):
        self._value = int.from_bytes(data, "big")
        self._bits = len(data) * 8
        self.pos = 0

    def u(self, width: int) -> int:
        if self.pos + width > self._bits:
            raise ValueError("RTCM message is shorter than its fields")
        self.pos += width
        return (self._value >> (self._bits - self.pos)) & ((1 << width) - 1)

    def s(self, width: int) -> int:
        """Two's complement signed field."""
        value = self.u(width)
        return value - (1 << width) if value >> (width - 1) else value

    def skip(self, width: int) -> None:
        if self.pos + width > self._bits:
            raise ValueError("RTCM message is shorter than its fields")
        self.pos += width


def message_type(payload: bytes) -> int:
    return (payload[0] << 4) | (payload[1] >> 4) if len(payload) >= 2 else 0


class Framer:
    """Splits a byte stream into CRC-checked RTCM 3 frames, skipping any
    other bytes (NMEA sentences, line noise) and resynchronising after a
    corrupt frame."""

    def __init__(self):
        self._buffer = bytearray()
        self.crc_errors = 0
        self.skipped_bytes = 0

    def feed(self, data: bytes) -> list[bytes]:
        """Returns the payloads (without header and CRC) completed by `data`."""
        buffer = self._buffer
        buffer.extend(data)
        payloads = []
        start = 0
        while True:
            index = buffer.find(PREAMBLE, start)
            if index < 0:
                self.skipped_bytes += len(buffer) - start
                start = len(buffer)
                break
            self.skipped_bytes += index - start
            start = index
            if len(buffer) - start < 3:
                break
            if buffer[start + 1] & 0xFC:      # the 6 reserved bits are zero
                self.skipped_bytes += 1
                start += 1
                continue
            length = ((buffer[start + 1] & 0x03) << 8) | buffer[start + 2]
            end = start + 3 + length + 3
            if len(buffer) < end:
                break
            if crc24q(buffer[start:end - 3]) != int.from_bytes(buffer[end - 3:end], "big"):
                self.crc_errors += 1
                self.skipped_bytes += 1
                start += 1
                continue
            payloads.append(bytes(buffer[start + 3:end - 3]))
            start = end
        del buffer[:start]
        return payloads


def decode_station(payload: bytes) -> dict:
    """1005 / 1006: station ID and antenna reference point (ECEF, metres)."""
    bits = BitReader(payload)
    number = bits.u(12)
    if number not in (1005, 1006):
        raise ValueError(f"not a 1005/1006 message: {number}")
    station = bits.u(12)
    itrf_year = bits.u(6)
    gps, glonass, galileo, reference = bits.u(1), bits.u(1), bits.u(1), bits.u(1)
    x = bits.s(38) * 0.0001
    bits.skip(2)                          # single receiver oscillator, reserved
    y = bits.s(38) * 0.0001
    bits.skip(2)                          # quarter cycle indicator
    z = bits.s(38) * 0.0001
    result = {
        "message": number,
        "station_id": station,
        "itrf_year": itrf_year,
        "systems": [name for name, flag in (("GPS", gps), ("GLONASS", glonass), ("Galileo", galileo)) if flag],
        "reference_station": bool(reference),
        "ecef_m": [round(x, 4), round(y, 4), round(z, 4)],
        "antenna_height_m": None,
    }
    if number == 1006:
        result["antenna_height_m"] = round(bits.u(16) * 0.0001, 4)
    return result


def msm_info(number: int) -> tuple[str, int] | None:
    """(constellation, MSM level 1..7) for an MSM message number."""
    constellation = CONSTELLATIONS.get(number // 10)
    level = number % 10
    if constellation is None or not 1 <= level <= 7:
        return None
    return constellation, level


# Bits per satellite of the satellite data block, and per cell of the signal
# data block before the CNR field / of the CNR field itself, by MSM level.
_SAT_BITS = {1: 10, 2: 10, 3: 10, 4: 18, 5: 36, 6: 18, 7: 36}
_CNR_LAYOUT = {4: (15 + 22 + 4 + 1, 6, 1.0), 5: (15 + 22 + 4 + 1, 6, 1.0),
               6: (20 + 24 + 10 + 1, 10, 0.0625), 7: (20 + 24 + 10 + 1, 10, 0.0625)}


def _mask_indices(mask: int, width: int) -> list[int]:
    """1-based positions of the set bits, most significant bit = 1."""
    return [i + 1 for i in range(width) if mask >> (width - 1 - i) & 1]


def decode_msm(payload: bytes) -> dict:
    """MSM header, satellite/signal masks and, for MSM4-7, per-satellite CNR
    (the best signal of each satellite, dB-Hz; None when not reported)."""
    bits = BitReader(payload)
    number = bits.u(12)
    info = msm_info(number)
    if info is None:
        raise ValueError(f"not an MSM message: {number}")
    constellation, level = info
    station = bits.u(12)
    epoch = bits.u(30)
    multiple = bits.u(1)
    bits.skip(3 + 7 + 2 + 2 + 1 + 3)      # IODS, reserved, clock steering, external clock, smoothing
    satellites = _mask_indices(bits.u(64), 64)
    signals = _mask_indices(bits.u(32), 32)
    if len(satellites) * len(signals) > 64:
        raise ValueError("MSM cell mask larger than 64 bits")
    cell_width = len(satellites) * len(signals)
    cell_mask = bits.u(cell_width) if cell_width else 0
    cells = []                            # (satellite, signal) in transmission order
    for index in range(cell_width):
        if cell_mask >> (cell_width - 1 - index) & 1:
            cells.append((satellites[index // len(signals)], signals[index % len(signals)]))
    cnr: dict[int, float | None] = {sat: None for sat in satellites}
    if level in _CNR_LAYOUT:
        before, width, scale = _CNR_LAYOUT[level]
        bits.skip(_SAT_BITS[level] * len(satellites) + before * len(cells))
        for satellite, _signal in cells:
            raw = bits.u(width)
            if raw:
                value = raw * scale
                best = cnr[satellite]
                cnr[satellite] = value if best is None else max(best, value)
    return {
        "message": number,
        "constellation": constellation,
        "level": level,
        "station_id": station,
        "epoch": epoch,
        "multiple": bool(multiple),
        "satellites": satellites,
        "signals": signals,
        "cells": len(cells),
        "cnr": cnr,
    }


class StreamStats:
    """Rolling statistics of a decoded stream. Not thread-safe by itself;
    the monitor serialises access."""

    WINDOW_S = 10.0
    STALE_S = 15.0                       # a constellation not seen for this long is dropped

    def __init__(self):
        self.reset()

    def reset(self, now: float | None = None) -> None:
        """Forget everything; `now` is when the stream (re)started, so rates
        are right before a whole window has passed."""
        self.framer = Framer()
        self._recent: collections.deque[tuple[float, int, int]] = collections.deque()
        self._last_by_type: dict[int, float] = {}
        self._totals: dict[int, int] = {}
        self._constellations: dict[str, dict] = {}
        self.station: dict | None = None
        self.station_at: float | None = None
        self.last_at: float | None = None
        self.started_at = now
        self.bytes_total = 0
        self.decode_errors = 0

    def feed(self, data: bytes, now: float) -> None:
        if self.started_at is None:
            self.started_at = now
        self.bytes_total += len(data)
        for payload in self.framer.feed(data):
            number = message_type(payload)
            self._recent.append((now, number, len(payload) + 6))
            self._last_by_type[number] = now
            self._totals[number] = self._totals.get(number, 0) + 1
            self.last_at = now
            try:
                if number in (1005, 1006):
                    self.station = decode_station(payload)
                    self.station_at = now
                elif msm_info(number) and msm_info(number)[1] >= 4:
                    msm = decode_msm(payload)
                    self._constellations[msm["constellation"]] = {**msm, "at": now}
            except ValueError:
                self.decode_errors += 1
        self._expire(now)

    def _expire(self, now: float) -> None:
        while self._recent and self._recent[0][0] < now - self.WINDOW_S:
            self._recent.popleft()

    def snapshot(self, now: float) -> dict:
        self._expire(now)
        elapsed = self.WINDOW_S if self.started_at is None else now - self.started_at
        span = max(1.0, min(self.WINDOW_S, elapsed))
        counts: dict[int, int] = {}
        window_bytes = 0
        for _at, number, size in self._recent:
            counts[number] = counts.get(number, 0) + 1
            window_bytes += size
        messages = [{
            "type": number,
            "rate_hz": round(counts.get(number, 0) / span, 2),
            "age_s": round(now - at, 1),
            "count": self._totals.get(number, 0),
        } for number, at in sorted(self._last_by_type.items())]
        constellations = []
        for name, msm in sorted(self._constellations.items()):
            if now - msm["at"] > self.STALE_S:
                continue
            values = [value for value in msm["cnr"].values() if value is not None]
            constellations.append({
                "name": name,
                "message": msm["message"],
                "satellites": len(msm["satellites"]),
                "signals": len(msm["signals"]),
                "mean_cnr": round(sum(values) / len(values), 1) if values else None,
                "sats": [{"prn": sat, "cnr": cnr} for sat, cnr in msm["cnr"].items()],
                "age_s": round(now - msm["at"], 1),
            })
        return {
            "data_age_s": None if self.last_at is None else round(now - self.last_at, 1),
            "bytes_per_s": round(window_bytes / span),
            "bytes_total": self.bytes_total,
            "crc_errors": self.framer.crc_errors,
            "decode_errors": self.decode_errors,
            "messages": messages,
            "constellations": constellations,
            "satellites_total": sum(item["satellites"] for item in constellations),
            "station": self.station,
            "station_age_s": None if self.station_at is None else round(now - self.station_at, 1),
        }


# ---------------------------------------------------------------- WGS 84

_A = 6378137.0
_F = 1 / 298.257223563
_E2 = _F * (2 - _F)


def geodetic_to_ecef(lat_deg: float, lon_deg: float, height_m: float) -> tuple[float, float, float]:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    n = _A / math.sqrt(1 - _E2 * math.sin(lat) ** 2)
    return ((n + height_m) * math.cos(lat) * math.cos(lon),
            (n + height_m) * math.cos(lat) * math.sin(lon),
            (n * (1 - _E2) + height_m) * math.sin(lat))


def ecef_to_geodetic(x: float, y: float, z: float) -> tuple[float, float, float]:
    """(latitude deg, longitude deg, ellipsoidal height m); iterated to well
    below a millimetre."""
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1 - _E2))
    for _ in range(10):
        n = _A / math.sqrt(1 - _E2 * math.sin(lat) ** 2)
        new = math.atan2(z + _E2 * n * math.sin(lat), p)
        converged = abs(new - lat) < 1e-14
        lat = new
        if converged:
            break
    # h = p cos(lat) + z sin(lat) - a^2/N holds at every latitude, poles included.
    height = p * math.cos(lat) + z * math.sin(lat) - _A * math.sqrt(1 - _E2 * math.sin(lat) ** 2)
    return math.degrees(lat), math.degrees(lon), height
