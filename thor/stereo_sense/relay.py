"""Read the relay's MJPEG stream: one part is one synchronized pair, stamped by the Pi.

The Pi stamps each part with ``X-Frame-Id`` (its camera service's id) and ``X-Frame-Mono-Ms``
(its monotonic clock when the pair was captured); the relay copies those headers through. The
Thor echoes both back in its result, which is how the Pi ages a result against its own clock
without any clock sync between the hosts.

A part without ``X-Frame-Mono-Ms`` (a proxy that stripped it) has no capture time on the Pi's
clock, and a stamp of this host's clock would be read as one of the Pi's: it is passed on as
None, for the caller to drop.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

import requests

#: Bytes read from the relay per iteration.
CHUNK_BYTES = 65536


class StreamError(RuntimeError):
    """The relay did not answer with an MJPEG stream."""


def monotonic_ms() -> int:
    """This host's monotonic clock in whole milliseconds."""
    return time.monotonic_ns() // 1_000_000


def _headers(block: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in block.split("\r\n")[1:]:  # the first line is the boundary
        name, _, value = line.partition(":")
        if name.strip():
            fields[name.strip().lower()] = value.strip()
    return fields


def iter_frames(url: str, *, timeout: float = 10.0) -> Iterator[tuple[str, int | None, bytes]]:
    """``(frame_id, frame_mono_ms, jpeg)`` for every part of the stream, in order;
    ``frame_mono_ms`` is None where the part does not carry the Pi's capture stamp."""
    with requests.get(url, stream=True, timeout=timeout) as response:
        if response.status_code != 200:
            raise StreamError(f"{url} answered {response.status_code}")
        content_type = response.headers.get("Content-Type", "")
        if "multipart/x-mixed-replace" not in content_type or "boundary=" not in content_type:
            raise StreamError(f"{url} is not an MJPEG stream (Content-Type {content_type!r})")
        boundary = content_type.split("boundary=", 1)[1].strip().strip('"')
        marker = f"--{boundary}".encode()
        buffer = b""
        for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
            buffer += chunk
            while True:
                start = buffer.find(marker)
                if start == -1:
                    break
                head_end = buffer.find(b"\r\n\r\n", start)
                if head_end == -1:
                    break
                head = buffer[start:head_end].decode("latin-1")
                length_text = _headers(head).get("content-length")
                if length_text is None or not length_text.isdigit():
                    buffer = buffer[head_end + 4 :]  # unframed: skip it rather than guess
                    continue
                length = int(length_text)
                body_end = head_end + 4 + length
                if len(buffer) < body_end:
                    break  # the rest of this part has not arrived yet
                fields = _headers(head)
                jpeg = buffer[head_end + 4 : body_end]
                buffer = buffer[body_end:]
                frame_id = fields.get("x-frame-id", "")
                mono_text = fields.get("x-frame-mono-ms", "")
                frame_mono_ms = int(mono_text) if mono_text.isdigit() else None
                yield frame_id, frame_mono_ms, jpeg


__all__ = ["CHUNK_BYTES", "StreamError", "iter_frames", "monotonic_ms"]
