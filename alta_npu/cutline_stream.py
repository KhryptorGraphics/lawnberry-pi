"""LBCL version 1: one authenticated UDP datagram per segmented frame, Alta to Pi.

Network byte order; ``32 + ceil(rows * cols / 2) + 32`` bytes::

    4s  magic          b"LBCL"
    B   version        1
    B   flags          bit 0: the frame ran on the NPU (Teflon delegate); bit 1: the model is a
                       trained one (its sidecar says so; an export of untrained weights proves the
                       path only); the other bits are 0
    B   rows           grid rows, 1 to 64
    B   cols           grid columns, 1 to 64, and rows x cols at most 2048
    I   boot_id        random per process start, never 0
    I   seq            datagrams of this stream sent this session mod 2**32; the first one is 1
    Q   frame_mono_ms  the X-Frame-Mono-Ms header of the frame, echoed unchanged
    H   infer_ms       the segmenter's inference time in milliseconds, capped at 65535
    H   reserved       0
    I   model_id       the first four bytes of the model file's SHA-256, big-endian
    then the cells, row-major from the top-left, two to a byte, the first in the high nibble.
    A nibble is ``level << 2 | code``: code 0 cut, 1 uncut, 2 not grass (3 is never sent);
    level 0 to 3, the model's confidence (``alta_npu/cutline.py``, ``CONFIDENCE_EDGES``). An odd
    count leaves the last low nibble 0.
    32s HMAC-SHA256 of every byte before it, key bytes.fromhex(LAWNBERRY_CONTROLLER_LINK_KEY)

A 40 x 40 grid is 864 bytes, one Ethernet frame. The receiver is
``backend/src/services/cutline_service.py`` on the Pi, port 47803 (the detector stream's 47802
plus one), with LBDT's session and freshness rules (``docs/alta-cutline.md``).
"""

from __future__ import annotations

import hashlib
import hmac
import struct
from collections.abc import Sequence
from dataclasses import dataclass

MAGIC = b"LBCL"
VERSION = 1
FLAG_NPU = 0x01
FLAG_TRAINED = 0x02
CUTLINE_PORT = 47803
MAX_SIDE = 64
MAX_CELLS = 2048
CUT, UNCUT, NOT_GRASS = 0, 1, 2
MAX_LEVEL = 3

# magic, version, flags, rows, cols, boot_id, seq, frame_mono_ms, infer_ms, reserved, model_id
HEADER = struct.Struct("!4sBBBBIIQHHI")
MAC_LEN = 32


class WireError(ValueError):
    """A datagram that cannot be packed, or one that fails a check when read back."""


@dataclass(frozen=True)
class CutlineDatagram:
    npu: bool
    trained: bool
    boot_id: int
    seq: int
    frame_mono_ms: int
    infer_ms: int
    model_id: int
    rows: int
    cols: int
    cells: bytes  # one nibble value per cell, row-major: level << 2 | code

    def codes(self) -> list[int]:
        return [value & 0x3 for value in self.cells]

    def levels(self) -> list[int]:
        return [value >> 2 for value in self.cells]


def cells_length(rows: int, cols: int) -> int:
    return (rows * cols + 1) // 2


def datagram_length(rows: int, cols: int) -> int:
    return HEADER.size + cells_length(rows, cols) + MAC_LEN


def _check(name: str, value: int, top: int, bottom: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not bottom <= value <= top:
        raise WireError(f"{name} {value!r} is outside {bottom}..{top}")


def _check_grid(rows: int, cols: int) -> None:
    _check("rows", rows, MAX_SIDE, 1)
    _check("cols", cols, MAX_SIDE, 1)
    if rows * cols > MAX_CELLS:
        raise WireError(f"{rows} x {cols} cells, more than {MAX_CELLS}")


def pack_cells(codes: Sequence[int], levels: Sequence[int]) -> bytes:
    """The cell bytes for flat, row-major codes and levels of equal length."""
    if len(codes) != len(levels):
        raise WireError(f"{len(codes)} codes but {len(levels)} levels")
    nibbles = []
    for code, level in zip(codes, levels, strict=True):
        code, level = int(code), int(level)
        if not 0 <= code <= NOT_GRASS:
            raise WireError(f"cell code {code} is not 0, 1 or 2")
        if not 0 <= level <= MAX_LEVEL:
            raise WireError(f"cell level {level} is outside 0..{MAX_LEVEL}")
        nibbles.append(level << 2 | code)
    if len(nibbles) % 2:
        nibbles.append(0)
    return bytes(nibbles[i] << 4 | nibbles[i + 1] for i in range(0, len(nibbles), 2))


def unpack_cells(data: bytes, count: int) -> bytes:
    """``count`` nibble values from the cell bytes (high nibble first)."""
    out = bytearray()
    for byte in data:
        out.append(byte >> 4)
        out.append(byte & 0x0F)
    return bytes(out[:count])


def pack(
    key: bytes,
    *,
    boot_id: int,
    seq: int,
    frame_mono_ms: int,
    infer_ms: int,
    npu: bool,
    trained: bool,
    model_id: int,
    rows: int,
    cols: int,
    codes: Sequence[int],
    levels: Sequence[int],
) -> bytes:
    """The datagram for one frame. Raises WireError for a value the format cannot carry."""
    _check_grid(rows, cols)
    if len(codes) != rows * cols:
        raise WireError(f"{len(codes)} cells for a {rows} x {cols} grid")
    _check("boot_id", boot_id, 0xFFFFFFFF, 1)
    _check("seq", seq, 0xFFFFFFFF)
    _check("frame_mono_ms", frame_mono_ms, 0xFFFFFFFFFFFFFFFF, 1)
    _check("infer_ms", infer_ms, 0xFFFF)
    _check("model_id", model_id, 0xFFFFFFFF)
    flags = (FLAG_NPU if npu else 0) | (FLAG_TRAINED if trained else 0)
    body = HEADER.pack(
        MAGIC, VERSION, flags, rows, cols, boot_id, seq, frame_mono_ms, infer_ms, 0, model_id
    ) + pack_cells(codes, levels)
    return body + hmac.new(key, body, hashlib.sha256).digest()


def unpack(data: bytes, key: bytes) -> CutlineDatagram:
    """Read a datagram back, checking everything the Pi checks except the session rules."""
    if len(data) < HEADER.size + MAC_LEN:
        raise WireError(f"{len(data)} bytes, shorter than a header and a MAC")
    magic, version, flags, rows, cols, boot_id, seq, frame_mono_ms, infer_ms, reserved, model_id = (
        HEADER.unpack_from(data)
    )
    if magic != MAGIC or version != VERSION:
        raise WireError(f"not an LBCL v{VERSION} datagram")
    _check_grid(rows, cols)
    if len(data) != datagram_length(rows, cols):
        raise WireError(f"{len(data)} bytes for {rows} x {cols} cells")
    signed, mac = data[:-MAC_LEN], data[-MAC_LEN:]
    if not hmac.compare_digest(mac, hmac.new(key, signed, hashlib.sha256).digest()):
        raise WireError("the MAC does not match")
    if flags & ~(FLAG_NPU | FLAG_TRAINED) or reserved:
        raise WireError("reserved bits are set")
    cells = unpack_cells(signed[HEADER.size :], rows * cols)
    if any(value & 0x3 == 3 for value in cells):
        raise WireError("a cell has code 3")
    return CutlineDatagram(
        npu=bool(flags & FLAG_NPU),
        trained=bool(flags & FLAG_TRAINED),
        boot_id=boot_id,
        seq=seq,
        frame_mono_ms=frame_mono_ms,
        infer_ms=infer_ms,
        model_id=model_id,
        rows=rows,
        cols=cols,
        cells=cells,
    )


__all__ = [
    "CUT",
    "CUTLINE_PORT",
    "FLAG_NPU",
    "FLAG_TRAINED",
    "HEADER",
    "MAC_LEN",
    "MAGIC",
    "MAX_CELLS",
    "MAX_LEVEL",
    "MAX_SIDE",
    "NOT_GRASS",
    "UNCUT",
    "VERSION",
    "CutlineDatagram",
    "WireError",
    "cells_length",
    "datagram_length",
    "pack",
    "pack_cells",
    "unpack",
    "unpack_cells",
]
