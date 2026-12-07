"""The mean brightness of a baseline JPEG, without an image library.

The panel has no Pillow or OpenCV (it must run on the Pi's plain Python), and a camera
frame's brightness is the one thing the Vision tab has to say about it: a dark room reads
near 0, and that is a scene, not a camera fault. A JPEG stores each 8x8 block's mean as its
first (DC) coefficient, so the frame's mean luma is the average of the luma blocks' DC
values. Decoding the DC values still means walking the Huffman stream, because the AC
codes between them have to be skipped, but nothing is dequantised, transformed or
converted to colour, which is where an image decoder spends its time.

Baseline and extended sequential JPEG (what a camera's MJPEG encoder and `cv2.imencode`
write) are read. A progressive file reports its size and no brightness.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import NamedTuple

_BOUNDARY = re.compile(rb"\xff[\x01-\xcf\xd8-\xfe]")  # a marker that ends the entropy-coded data
_RESTART = re.compile(rb"\xff[\xd0-\xd7]")
_SOF_SEQUENTIAL = (0xC0, 0xC1)
_SOF_OTHER = (0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF)
_PAD = b"\x00" * 8


class JpegError(ValueError):
    """The bytes are not a JPEG this module can read."""


class JpegStats(NamedTuple):
    width: int
    height: int
    mean_luma: float | None  # 0-255; None when the file is progressive or not sequential


class _Component(NamedTuple):
    ident: int
    h: int
    v: int
    quant: int


@lru_cache(maxsize=16)
def _huffman(counts: bytes, symbols: bytes) -> tuple[int, ...]:
    """A 16-bit lookahead table: entry = code length << 8 | symbol, 0 for an invalid prefix."""
    table = [0] * 65536
    code = 0
    index = 0
    for length in range(1, 17):
        for _ in range(counts[length - 1]):
            if index >= len(symbols):
                raise JpegError("A Huffman table lists fewer symbols than its counts.")
            span = 1 << (16 - length)
            start = code << (16 - length)
            if start + span > 65536:
                raise JpegError("A Huffman table is over-subscribed.")
            table[start : start + span] = [(length << 8) | symbols[index]] * span
            index += 1
            code += 1
        code <<= 1
    return tuple(table)


def _ceil_div(value: int, by: int) -> int:
    return -(-value // by)


def _u16(data: bytes, at: int) -> int:
    return (data[at] << 8) | data[at + 1]


def _quant_tables(segment: bytes, tables: dict[int, int]) -> None:
    """DQT: keep each table's first (DC) value, which scales every block's mean."""
    at = 0
    while at < len(segment):
        precision, ident = segment[at] >> 4, segment[at] & 15
        if precision == 0:
            tables[ident] = segment[at + 1]
            at += 65
        else:
            tables[ident] = _u16(segment, at + 1)
            at += 129


def _huffman_tables(segment: bytes, tables: dict[tuple[int, int], tuple[int, ...]]) -> None:
    at = 0
    while at < len(segment):
        kind, ident = segment[at] >> 4, segment[at] & 15
        counts = bytes(segment[at + 1 : at + 17])
        total = sum(counts)
        symbols = bytes(segment[at + 17 : at + 17 + total])
        if len(counts) < 16 or len(symbols) < total:
            raise JpegError("A Huffman table is cut short.")
        tables[(kind, ident)] = _huffman(counts, symbols)
        at += 17 + total


def jpeg_stats(data: bytes) -> JpegStats:
    """Size and mean luma of a JPEG. Raises JpegError for anything that is not readable."""
    if not data.startswith(b"\xff\xd8"):
        raise JpegError("Not a JPEG image.")
    try:
        return _read(data)
    except IndexError:
        raise JpegError("The JPEG is cut short.") from None


def _read(data: bytes) -> JpegStats:
    quant: dict[int, int] = {}
    huffman: dict[tuple[int, int], tuple[int, ...]] = {}
    frame: tuple[int, int, list[_Component]] | None = None
    sequential = False
    restart = 0
    at = 2
    end = len(data)
    while at + 4 <= end:
        if data[at] != 0xFF:
            raise JpegError("A JPEG marker is missing.")
        marker = data[at + 1]
        if marker == 0xFF:
            at += 1
            continue
        if marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
            at += 2
            continue
        if marker == 0xD9:
            break
        length = _u16(data, at + 2)
        segment = data[at + 4 : at + 2 + length]
        after = at + 2 + length
        if marker == 0xDB:
            _quant_tables(segment, quant)
        elif marker == 0xC4:
            _huffman_tables(segment, huffman)
        elif marker == 0xDD:
            restart = _u16(segment, 0)
        elif marker in _SOF_SEQUENTIAL or marker in _SOF_OTHER:
            if segment[0] != 8:
                raise JpegError("Only 8-bit JPEG is read.")
            height, width = _u16(segment, 1), _u16(segment, 3)
            components = [
                _Component(
                    segment[6 + 3 * i],
                    segment[7 + 3 * i] >> 4,
                    segment[7 + 3 * i] & 15,
                    segment[8 + 3 * i],
                )
                for i in range(segment[5])
            ]
            if not components or width == 0 or height == 0:
                raise JpegError("The JPEG has no picture size.")
            if any(not 1 <= c.h <= 4 or not 1 <= c.v <= 4 for c in components):
                raise JpegError("The JPEG's sampling factors are out of range.")
            frame = (width, height, components)
            sequential = marker in _SOF_SEQUENTIAL
        elif marker == 0xDA:
            if frame is None:
                raise JpegError("The JPEG scan comes before its frame header.")
            width, height, _ = frame
            if not sequential:
                return JpegStats(width, height, None)
            return JpegStats(
                width, height, _mean_luma(data, after, segment, frame, quant, huffman, restart)
            )
        at = after
    if frame is None:
        raise JpegError("The JPEG has no frame header.")
    return JpegStats(frame[0], frame[1], None)


def _mean_luma(data, start, scan_header, frame, quant, huffman, restart) -> float | None:
    width, height, components = frame
    scan = []  # (frame component index, dc table, ac table)
    for i in range(scan_header[0]):
        ident, tables = scan_header[1 + 2 * i], scan_header[2 + 2 * i]
        index = next((n for n, c in enumerate(components) if c.ident == ident), None)
        if index is None:
            raise JpegError("The scan names a component the frame does not have.")
        scan.append((index, tables >> 4, tables & 15))
    if not scan or scan[0][0] != 0:
        return None  # the first scan does not carry luma (a non-interleaved file's chroma first)
    hmax = max(c.h for c in components)
    vmax = max(c.v for c in components)
    luma = components[0]
    # the luma blocks that lie inside the picture (the encoder pads the last MCU row and
    # column by repeating the edge, which would bias the mean)
    real_x = _ceil_div(_ceil_div(width * luma.h, hmax), 8)
    real_y = _ceil_div(_ceil_div(height * luma.v, vmax), 8)
    if len(scan) == 1:
        mcus_x, mcus = real_x, real_x * real_y
        layout = [(True, scan[0][1], scan[0][2], 0, 0, 0)]
        shape = (real_x, 1, 1, real_x, real_y)
    else:
        mcus_x = _ceil_div(width, 8 * hmax)
        mcus = mcus_x * _ceil_div(height, 8 * vmax)
        layout = []
        for index, dc, ac in scan:
            component = components[index]
            for j in range(component.h * component.v):
                layout.append((index == 0, dc, ac, index, j % component.h, j // component.h))
        shape = (mcus_x, luma.h, luma.v, real_x, real_y)
    q0 = quant.get(components[0].quant)
    if q0 is None:
        raise JpegError("The luma quantisation table is missing.")
    for _, dc, ac, _, _, _ in layout:
        if (0, dc) not in huffman or (1, ac) not in huffman:
            raise JpegError("A Huffman table the scan uses is missing.")

    boundary = _BOUNDARY.search(data, start)
    entropy = data[start : boundary.start() if boundary else len(data)]
    segments = _RESTART.split(entropy) if restart else [entropy]
    per_segment = restart if restart else mcus

    total = 0
    count = 0
    first = 0
    remaining = mcus
    for segment in segments:
        if remaining <= 0:
            break
        run = min(per_segment, remaining)
        remaining -= run
        stream = segment.replace(b"\xff\x00", b"\xff") + _PAD
        added, blocks = _decode_segment(stream, first, run, layout, huffman, len(components), shape)
        first += run
        total += added
        count += blocks
    if remaining > 0 or count == 0:
        raise JpegError("The JPEG's picture data is cut short.")
    return round(min(255.0, max(0.0, 128 + total * q0 / 8 / count)), 3)


def _decode_segment(stream, first, mcus, layout, huffman, component_count, shape):
    """(sum of the luma DC predictors, luma block count) over `mcus` MCUs of one segment,
    the first of which is MCU number `first` of the picture."""
    mcus_x, luma_h, luma_v, real_x, real_y = shape
    steps = [
        (huffman[(0, dc)], huffman[(1, ac)], luma, index, dx, dy)
        for luma, dc, ac, index, dx, dy in layout
    ]
    predictor = [0] * component_count
    limit = (len(stream) - len(_PAD)) * 8
    position = 0
    total = 0
    blocks = 0
    for number in range(first, first + mcus):
        row, column = divmod(number, mcus_x)
        inside = (column + 1) * luma_h <= real_x and (row + 1) * luma_v <= real_y
        for dc, ac, luma, index, dx, dy in steps:
            at = position >> 3
            entry = dc[
                (
                    ((stream[at] << 16) | (stream[at + 1] << 8) | stream[at + 2])
                    >> (8 - (position & 7))
                )
                & 0xFFFF
            ]
            if not entry:
                raise JpegError("A Huffman code is not in its table.")
            position += entry >> 8
            size = entry & 255
            if size:
                if size > 11:
                    raise JpegError("A DC difference is out of range.")
                at = position >> 3
                bits = (
                    (stream[at] << 24)
                    | (stream[at + 1] << 16)
                    | (stream[at + 2] << 8)
                    | stream[at + 3]
                ) >> (32 - size - (position & 7))
                bits &= (1 << size) - 1
                position += size
                predictor[index] += bits if bits >> (size - 1) else bits - (1 << size) + 1
            if luma and (inside or (column * luma_h + dx < real_x and row * luma_v + dy < real_y)):
                total += predictor[index]
                blocks += 1
            k = 1
            while k < 64:
                at = position >> 3
                entry = ac[
                    (
                        ((stream[at] << 16) | (stream[at + 1] << 8) | stream[at + 2])
                        >> (8 - (position & 7))
                    )
                    & 0xFFFF
                ]
                if not entry:
                    raise JpegError("A Huffman code is not in its table.")
                position += entry >> 8
                symbol = entry & 255
                length = symbol & 15
                if length:
                    position += length
                    k += (symbol >> 4) + 1
                elif symbol == 0xF0:
                    k += 16
                else:
                    break
        if position > limit:
            raise JpegError("The JPEG's picture data is cut short.")
    return total, blocks
