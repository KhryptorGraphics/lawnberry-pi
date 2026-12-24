"""The relay's HTTP server: the Pi's stereo stream out to the Thor, the Thor's result back.

``GET /stereo.mjpeg`` opens its OWN upstream connection per downstream client (the Pi allows
four stereo streams; the Thor is one) and copies the decoded body bytes through unchanged, so
the part headers the Pi stamps -- ``X-Frame-Id``, ``X-Frame-Mono-Ms`` -- reach the Thor intact.
``GET /stream.mjpeg`` copies the Pi Camera's stream the same way, outside the stereo budget.
``GET /health`` is what an operator and the install script check. ``POST /detections`` is the
Thor's result, signed here (``forward.py``).

The Pi's side is the direct cable; the Thor's is the Alta's Wi-Fi, which video must not crowd.
A rolling 10 s average above ``max_bitrate_mbps`` reopens the upstream once at
``fallback_quality``, and the stream continues on the same response (parts are self-framing, so
a new upstream body appends cleanly).
"""

from __future__ import annotations

import http.client
import json
import logging
import threading
import time
import urllib.parse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from . import forward
from .config import RelayConfig

logger = logging.getLogger(__name__)

#: The rolling window the bitrate is averaged over.
BITRATE_WINDOW_S = 10.0
#: Bytes read from the upstream per write to a downstream client.
CHUNK_BYTES = 65536


def _quality_of(url: str, default: int) -> int:
    """The ``quality=`` value of an upstream URL, or ``default``."""
    pairs = urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query)
    for name, value in pairs:
        if name == "quality" and value.isdigit():
            return int(value)
    return default


class RelayState:
    """What the server and its handlers share: the budget, the quality, the last result."""

    def __init__(self, config: RelayConfig, key: bytes | None = None) -> None:
        self.config = config
        self.key = key
        self.lock = threading.Lock()
        self._window: deque[tuple[float, int]] = deque()
        self._quality = _quality_of(config.upstream_url, 45)
        self.downgraded = False
        self.upstream_connected = False
        self.last_result_at: str | None = None
        self.error: str | None = None

    # ------------------------------------------------------------------ bitrate

    def note_bytes(self, count: int, *, now: float | None = None) -> None:
        at = time.monotonic() if now is None else now
        with self.lock:
            self._window.append((at, count))
            self._trim(at)

    def _trim(self, now: float) -> None:
        while self._window and now - self._window[0][0] > BITRATE_WINDOW_S:
            self._window.popleft()

    def bitrate_mbps(self, *, now: float | None = None) -> float:
        """The average over the rolling window, in Mbit/s (0.0 when nothing is flowing)."""
        at = time.monotonic() if now is None else now
        with self.lock:
            self._trim(at)
            if not self._window:
                return 0.0
            span = max(1.0, min(BITRATE_WINDOW_S, at - self._window[0][0]))
            total = sum(count for _, count in self._window)
        return total * 8.0 / span / 1e6

    @property
    def quality(self) -> int:
        return self._quality

    def should_downgrade(self) -> bool:
        """True once, when the average is over budget and a lower quality exists."""
        config = self.config
        if self.downgraded or config.fallback_quality >= self._quality:
            return False
        if self.bitrate_mbps() <= config.max_bitrate_mbps:
            return False
        with self.lock:
            self.downgraded = True
            self._quality = config.fallback_quality
        logger.warning(
            "Stereo relay: over %.2f Mbit/s, reopening the upstream at quality %d",
            config.max_bitrate_mbps,
            config.fallback_quality,
        )
        return True

    # ------------------------------------------------------------------- health

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "upstream_connected": self.upstream_connected,
            "bitrate_mbps": round(self.bitrate_mbps(), 3),
            "last_result_at": self.last_result_at,
            "error": self.error,
        }


class RelayHandler(BaseHTTPRequestHandler):
    """One downstream client or one result POST."""

    protocol_version = "HTTP/1.0"
    server_version = "lawnberry-stereo-relay/1.0"

    @property
    def state(self) -> RelayState:
        return self.server.state  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("%s - %s", self.address_string(), format % args)

    # ------------------------------------------------------------------ routing

    def do_GET(self) -> None:  # noqa: N802 (the stdlib's name)
        path = urllib.parse.urlsplit(self.path).path
        if path == "/stereo.mjpeg":
            self._stream()
        elif path == "/stream.mjpeg":
            self._camera()
        elif path == "/health":
            self._json(200, self.state.health())
        else:
            self._json(404, {"ok": False, "error": f"no route {path}"})

    def do_POST(self) -> None:  # noqa: N802 (the stdlib's name)
        path = urllib.parse.urlsplit(self.path).path
        if path != "/detections":
            self._json(404, {"ok": False, "error": f"no route {path}"})
            return
        self._json(*self._detections())

    # ------------------------------------------------------------------- stream

    def _stream(self) -> None:
        state = self.state
        config = state.config
        started = False
        while True:
            try:
                connection, response = self._open_upstream(config.url_at_quality(state.quality))
            except (OSError, http.client.HTTPException) as exc:
                state.error = f"upstream: {exc}"
                if not started:
                    self._json(
                        502, {"ok": False, "error": f"the Pi's stream is not reachable: {exc}"}
                    )
                    return
                logger.info("Stereo relay: upstream reopen failed (%s); retrying in 2 s", exc)
                time.sleep(2.0)
                continue
            if not started:
                self._begin(response)
                started = True
            state.upstream_connected = True
            state.error = None
            try:
                self._copy(response)
            except (BrokenPipeError, ConnectionResetError):
                return  # the downstream client went away
            finally:
                connection.close()
                state.upstream_connected = False
            if state.downgraded:
                continue  # one reopen at the fallback quality, then let the stream run
            return

    def _camera(self) -> None:
        """The Pi Camera's stream as it is; ``/health`` stays the stereo stream's."""
        try:
            connection, response = self._open_upstream(self.state.config.camera_url)
        except (OSError, http.client.HTTPException) as exc:
            logger.info("Stereo relay: the Pi Camera's stream is not reachable: %s", exc)
            self._json(502, {"ok": False, "error": f"the Pi's camera is not reachable: {exc}"})
            return
        try:
            self._begin(response)
            while chunk := response.read1(CHUNK_BYTES):
                self.wfile.write(chunk)
        except (OSError, http.client.HTTPException) as exc:
            logger.info("Stereo relay: the Pi Camera's stream ended: %s", exc)
        finally:
            connection.close()

    def _begin(self, response: http.client.HTTPResponse) -> None:
        self.send_response(200)
        self.send_header("Content-Type", response.headers["Content-Type"])  # the Pi's boundary
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.close_connection = True

    def _copy(self, response: http.client.HTTPResponse) -> None:
        """Copy the upstream body to the client until it ends or the budget is blown."""
        state = self.state
        while True:
            # read1: hand a part on as soon as any of it has arrived, not when a full buffer has.
            chunk = response.read1(CHUNK_BYTES)
            if not chunk:
                return
            self.wfile.write(chunk)
            state.note_bytes(len(chunk))
            if state.should_downgrade():
                return

    def _open_upstream(
        self, url: str
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        """A running stream of the Pi, or an OSError that says why there is none."""
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "http" or not parts.hostname:
            raise OSError(f"{url} is not an http URL")
        connection = http.client.HTTPConnection(
            parts.hostname,
            parts.port or 80,
            timeout=self.state.config.upstream_timeout_s,
            source_address=(self.state.config.source_address, 0),
        )
        path = parts.path + (f"?{parts.query}" if parts.query else "")
        try:
            connection.request("GET", path, headers={"Accept": "multipart/x-mixed-replace"})
            response = connection.getresponse()
            content_type = response.headers.get("Content-Type", "")
            if response.status != 200 or "multipart/x-mixed-replace" not in content_type:
                raise OSError(f"the Pi answered {response.status} {content_type!r}")
            return connection, response
        except BaseException:
            connection.close()
            raise

    # ------------------------------------------------------------------- result

    def _detections(self) -> tuple[int, dict[str, Any]]:
        state = self.state
        client_ip = self.client_address[0]
        try:
            length: int | None = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = None
        reason = forward.reject_reason(state.config, client_ip, length)
        if reason is not None:
            status, detail = reason
            logger.warning("Stereo relay: refused a result from %s: %s", client_ip, detail)
            return status, {"ok": False, "error": detail}
        assert length is not None  # reject_reason refuses a missing one
        body = self.rfile.read(length)
        if state.key is None:
            return 503, {"ok": False, "error": "no link key is loaded"}
        status, payload = forward.forward_result(state.config, state.key, body, client_ip)
        if status == 200:
            # strftime/gmtime rather than datetime: `datetime.UTC` needs Python 3.11 and the
            # Alta runs 3.10, and this line runs on the first accepted result. The Z form is
            # ISO-8601 UTC, which is what /health reports.
            state.last_result_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return status, payload

    # -------------------------------------------------------------------- write

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


class RelayHTTPServer(ThreadingHTTPServer):
    """A thread per client, so the Thor's result POST never waits behind its own video stream."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, config: RelayConfig, key: bytes | None = None) -> None:
        self.state = RelayState(config, key)
        super().__init__((config.listen_host, config.listen_port), RelayHandler)


__all__ = ["BITRATE_WINDOW_S", "CHUNK_BYTES", "RelayHandler", "RelayHTTPServer", "RelayState"]
