"""The panel's client for `lawnberry-imu`, the process that owns the chip.

Before this, the panel opened `/dev/i2c-1` itself, which made the panel the chip's
owner and gave a web process direct hardware access. Now `lawnberry-imu` samples,
streams to the Pi and answers HTTP on `/run/lawnberry-imu/api.sock` (0660, group
`lawnberry`); this client is the only thing the panel needs.

A missing socket means the service is not running: `status()` and `analysis()`
return None so the tab can say "not running" instead of failing, and the calls
that change something raise `ImuNotRunning`.
"""

from __future__ import annotations

import json
import socket
from urllib.parse import urlencode

DEFAULT_SOCKET = "/run/lawnberry-imu/api.sock"
TIMEOUT_S = 10.0


class ImuNotRunning(Exception):
    """The sampler service is not reachable (HTTP 503 to the browser)."""

    status = 503


def _parse(response: bytes) -> tuple[int, bytes]:
    head, _, body = response.partition(b"\r\n\r\n")
    lines = head.split(b"\r\n")
    try:
        status = int(lines[0].split(b" ")[1])
    except (IndexError, ValueError):
        raise ImuNotRunning("the IMU service sent a malformed reply") from None
    headers = {}
    for line in lines[1:]:
        key, _, value = line.partition(b":")
        headers[key.strip().lower()] = value.strip()
    if headers.get(b"transfer-encoding", b"").lower() == b"chunked":
        body = _dechunk(body)
    return status, body


def _dechunk(body: bytes) -> bytes:
    out = b""
    while body:
        size_line, _, rest = body.partition(b"\r\n")
        try:
            size = int(size_line.split(b";")[0], 16)
        except ValueError:
            return out
        if size == 0:
            return out
        out += rest[:size]
        body = rest[size + 2 :]
    return out


class ImuClient:
    """HTTP over the Unix socket, one connection per call."""

    def __init__(self, socket_path: str = DEFAULT_SOCKET, timeout: float = TIMEOUT_S) -> None:
        self.socket_path = socket_path
        self.timeout = timeout

    # ---- transport

    def _request(self, method: str, route: str, body: dict | None = None) -> tuple[int, bytes]:
        payload = b""
        headers = [
            f"{method} {route} HTTP/1.1",
            "Host: lawnberry-imu",
            "Connection: close",
            "Accept: application/json",
        ]
        if body is not None:
            payload = json.dumps(body).encode()
            headers += ["Content-Type: application/json", f"Content-Length: {len(payload)}"]
        request = ("\r\n".join(headers) + "\r\n\r\n").encode() + payload
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.settimeout(self.timeout)
        try:
            connection.connect(self.socket_path)
            connection.sendall(request)
            chunks = []
            while True:
                chunk = connection.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
        except (FileNotFoundError, ConnectionRefusedError, ConnectionResetError) as exc:
            raise ImuNotRunning("The IMU service is not running.") from exc
        except socket.timeout as exc:
            raise ImuNotRunning("The IMU service did not answer in time.") from exc
        finally:
            connection.close()
        return _parse(b"".join(chunks))

    def _json(self, method: str, route: str, body: dict | None = None):
        status, raw = self._request(method, route, body)
        if status == 200:
            try:
                return json.loads(raw)
            except ValueError:
                raise ImuNotRunning("The IMU service sent a reply that is not JSON.") from None
        try:
            message = json.loads(raw).get("error") or f"status {status}"
        except (ValueError, AttributeError):
            message = f"status {status}"
        raise ImuNotRunning(f"The IMU service refused: {message}")

    def _maybe(self, route: str):
        """None when the service is not running; the payload otherwise."""
        try:
            return self._json("GET", route)
        except ImuNotRunning:
            return None

    # ---- what the panel uses

    def status(self) -> dict | None:
        return self._maybe("/status")

    def analysis(self) -> dict | None:
        return self._maybe("/analysis")

    def samples(self, since, rate, window) -> dict:
        query = urlencode({"since": since or "", "rate": rate or "", "window": window or ""})
        return self._json("GET", f"/samples?{query}")

    def csv(self, seconds) -> bytes:
        status, raw = self._request("GET", f"/csv?seconds={seconds}")
        if status != 200:
            raise ImuNotRunning(f"The IMU service refused the CSV (status {status}).")
        return raw

    def configure(self, values) -> dict:
        return self._json("POST", "/config", {"values": values})

    def calibrate(self, action) -> dict:
        return self._json("POST", "/calibrate", {"action": action})

    def clear_events(self) -> dict:
        return self._json("POST", "/events/clear", {})
