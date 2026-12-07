"""RTCM 3 framing and the parts of the messages needed to judge a correction stream.

Ported from gps-admin's rtcm.py.
"""

from __future__ import annotations

from . import geo


def _crc_table() -> list[int]:
    table = []
    for i in range(256):
        crc = i << 16
        for _ in range(8):
            crc <<= 1
            if crc & 0x1000000:
                crc ^= 0x1864CFB
        table.append(crc & 0xFFFFFF)
    return table


_CRC = _crc_table()


def crc24q(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc = ((crc << 8) & 0xFFFFFF) ^ _CRC[(crc >> 16) ^ byte]
    return crc


def encode(payload: bytes) -> bytes:
    """Wrap a message payload in an RTCM 3 frame."""
    head = bytes((0xD3, len(payload) >> 8, len(payload) & 0xFF)) + payload
    return head + crc24q(head).to_bytes(3, "big")


class Frames:
    """Incremental frame extractor; `feed` returns the payloads whose CRC is good."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._synced = False
        self.crc_errors = 0

    def feed(self, data: bytes) -> list[bytes]:
        buf = self._buf
        buf += data
        out = []
        i = 0
        while True:
            start = buf.find(0xD3, i)
            if start < 0:
                i = len(buf)
                break
            if start != i:
                self._synced = False
            i = start
            if len(buf) - i < 3:
                break
            if buf[i + 1] & 0xFC:
                i += 1
                continue
            end = i + 6 + (((buf[i + 1] & 3) << 8) | buf[i + 2])
            if len(buf) < end:
                break
            if crc24q(buf[i : end - 3]) == int.from_bytes(buf[end - 3 : end], "big"):
                out.append(bytes(buf[i + 3 : end - 3]))
                self._synced = True
                i = end
            else:
                # Only a frame that follows a good one directly counts as corrupted;
                # anything else is a 0xD3 byte inside data we joined mid-frame.
                self.crc_errors += self._synced
                self._synced = False
                i += 1
        del buf[:i]
        return out


class _Bits:
    def __init__(self, data: bytes):
        self._value = int.from_bytes(data, "big")
        self._left = len(data) * 8

    def u(self, n: int) -> int:
        if n > self._left:
            raise ValueError("message too short")
        self._left -= n
        return (self._value >> self._left) & ((1 << n) - 1)

    def s(self, n: int) -> int:
        value = self.u(n)
        return value - (1 << n) if value >> (n - 1) else value

    def text(self) -> str:
        return bytes(self.u(8) for _ in range(self.u(8))).decode("ascii", "replace").strip()


# MSM signal mask bit (1..32) -> RINEX observation code, per constellation.
_GPS = {
    2: "1C",
    3: "1P",
    4: "1W",
    8: "2C",
    9: "2P",
    10: "2W",
    15: "2S",
    16: "2L",
    17: "2X",
    22: "5I",
    23: "5Q",
    24: "5X",
    30: "1S",
    31: "1L",
    32: "1X",
}
MSM = {
    107: ("GPS", _GPS),
    108: ("GLONASS", {2: "1C", 3: "1P", 8: "2C", 9: "2P"}),
    109: (
        "Galileo",
        {
            2: "1C",
            3: "1A",
            4: "1B",
            5: "1X",
            6: "1Z",
            8: "6C",
            9: "6A",
            10: "6B",
            11: "6X",
            12: "6Z",
            14: "7I",
            15: "7Q",
            16: "7X",
            18: "8I",
            19: "8Q",
            20: "8X",
            22: "5I",
            23: "5Q",
            24: "5X",
        },
    ),
    110: ("SBAS", {2: "1C", 22: "5I", 23: "5Q", 24: "5X"}),
    111: (
        "QZSS",
        {
            2: "1C",
            9: "6S",
            10: "6L",
            11: "6X",
            15: "2S",
            16: "2L",
            17: "2X",
            22: "5I",
            23: "5Q",
            24: "5X",
            30: "1S",
            31: "1L",
            32: "1X",
        },
    ),
    112: (
        "BeiDou",
        {
            2: "2I",
            3: "2Q",
            4: "2X",
            8: "6I",
            9: "6Q",
            10: "6X",
            14: "7I",
            15: "7Q",
            16: "7X",
            22: "5D",
            23: "5P",
            24: "5X",
            25: "7D",
            30: "1D",
            31: "1P",
            32: "1X",
        },
    ),
    113: ("NavIC", {22: "5A"}),
}
# Carrier bands (first character of the RINEX code) a Quectel LC29H(DA) rover tracks: L1 + L5.
ROVER_BANDS = {
    "GPS": {"1", "5"},
    "GLONASS": {"1"},
    "Galileo": {"1", "5"},
    "BeiDou": {"2", "5"},
    "QZSS": {"1", "5"},
}


class Summary:
    """What a correction stream contains, built up payload by payload."""

    def __init__(self) -> None:
        self.messages: dict[int, int] = {}
        self.station: dict | None = None
        self.receiver: str | None = None
        self.antenna: str | None = None
        self.systems: dict[str, dict] = {}

    def add(self, payload: bytes) -> None:
        if len(payload) < 2:
            return
        bits = _Bits(payload)
        kind = bits.u(12)
        self.messages[kind] = self.messages.get(kind, 0) + 1
        try:
            if kind in (1005, 1006):
                self._station(kind, bits)
            elif kind in (1007, 1008, 1033):
                self._descriptor(kind, bits)
            elif kind // 10 in MSM and 1 <= kind % 10 <= 7:
                self._msm(kind, bits)
        except ValueError:
            pass

    def _station(self, kind: int, bits: _Bits) -> None:
        station_id = bits.u(12)
        bits.u(10)
        x = bits.s(38) * 1e-4
        bits.u(2)
        y = bits.s(38) * 1e-4
        bits.u(2)
        z = bits.s(38) * 1e-4
        lat, lon, height = geo.ecef_to_geodetic(x, y, z)
        self.station = {
            "id": station_id,
            "x": x,
            "y": y,
            "z": z,
            "lat": lat,
            "lon": lon,
            "height": height,
            "antenna_height": bits.u(16) * 1e-4 if kind == 1006 else None,
        }

    def _descriptor(self, kind: int, bits: _Bits) -> None:
        bits.u(12)
        self.antenna = bits.text() or self.antenna
        bits.u(8)
        if kind == 1007:
            return
        bits.text()
        if kind == 1033:
            receiver, firmware = bits.text(), bits.text()
            self.receiver = f"{receiver} {firmware}".strip() or self.receiver

    def _msm(self, kind: int, bits: _Bits) -> None:
        name, codes = MSM[kind // 10]
        bits.u(12 + 30 + 1 + 3 + 7 + 2 + 2 + 1 + 3)
        sats = bin(bits.u(64)).count("1")
        mask = bits.u(32)
        signals = [codes.get(i, f"?{i}") for i in range(1, 33) if mask >> (32 - i) & 1]
        entry = self.systems.setdefault(name, {"msm": kind % 10, "sats": 0, "signals": []})
        entry["sats"] = max(entry["sats"], sats)
        entry["signals"] = sorted(set(entry["signals"]) | set(signals))

    def result(self) -> dict:
        systems = {}
        for name, entry in self.systems.items():
            rover = ROVER_BANDS.get(name, set())
            common = sorted({code[0] for code in entry["signals"]} & rover)
            systems[name] = {**entry, "common_bands": common, "rover_bands": len(rover)}
        return {
            "messages": dict(sorted(self.messages.items())),
            "station": self.station,
            "receiver": self.receiver,
            "antenna": self.antenna,
            "systems": systems,
        }
