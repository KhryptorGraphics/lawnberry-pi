"""The frame request: one JPEG of the Pi 5's camera, over the direct link.

The Pi's route (GET /api/v2/camera/npu-frame?size=320) answers ``image/jpeg`` already resized to
the model's input, with ``X-Frame-Mono-Ms``: the Pi's monotonic clock when it fetched the frame.
That number goes back unchanged in the datagram, so the Pi measures the age on its own clock.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from dataclasses import dataclass

MONO_HEADER = "X-Frame-Mono-Ms"
MAX_FRAME_BYTES = 1_000_000

# No proxy, whatever the environment says: the link is a cable between two boards.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class FeedError(RuntimeError):
    """No usable frame; the message says what the Pi answered, or that it did not."""


@dataclass(frozen=True)
class Frame:
    jpeg: bytes
    mono_ms: int


def frame_time(value: str | None) -> int:
    """The header value as an integer millisecond count; FeedError when it is not one."""
    try:
        mono_ms = int(str(value).strip())
    except ValueError:
        raise FeedError(f"the frame has no usable {MONO_HEADER} header ({value!r})") from None
    if not 0 < mono_ms < 2**64:
        raise FeedError(f"{MONO_HEADER} {mono_ms} is outside 1..2**64-1")
    return mono_ms


def fetch(url: str, timeout_s: float) -> Frame:
    request = urllib.request.Request(url, headers={"Accept": "image/jpeg"})
    try:
        with _OPENER.open(request, timeout=timeout_s) as response:
            kind = response.headers.get_content_type()
            mono_header = response.headers.get(MONO_HEADER)
            body = response.read(MAX_FRAME_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise FeedError(f"the Pi answered HTTP {exc.code} for {url}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise FeedError(f"no frame from {url}: {reason}") from None
    if kind != "image/jpeg":
        raise FeedError(f"the Pi answered {kind}, not image/jpeg")
    if not body:
        raise FeedError("the Pi answered an empty frame")
    if len(body) > MAX_FRAME_BYTES:
        raise FeedError(f"the frame is larger than {MAX_FRAME_BYTES} bytes")
    return Frame(body, frame_time(mono_header))
