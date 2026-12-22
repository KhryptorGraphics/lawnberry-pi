"""The HTTP-over-Unix-socket API the panel uses: the same shapes the sampler returns.

The socket is `/run/lawnberry-imu/api.sock` (0660, group `lawnberry`), so the
panel needs no I2C access and no privileges: it reads a socket. Every response is
strict JSON (no NaN, no Infinity), so one bad sample cannot make a page
unparsable.

Routes (all JSON):

| Route | Meaning |
|---|---|
| `GET /status` | the sampler's state, rate, sensors, environment, calibration and stream counters |
| `GET /analysis` | vibration windows and the spectrum |
| `GET /samples?since&rate&window` | chart rows from a sequence number |
| `GET /csv?seconds` | every sample at the full rate, as text |
| `POST /config` `{"values": {...}}` | change ranges, ODR, thresholds, filter |
| `POST /calibrate` `{"action": ...}` | gyro/level/magnetometer calibration |
| `POST /events/clear` | empty the shock and tilt log |
"""

from __future__ import annotations

import json
import math
import os
import socket
import socketserver
import sys
import traceback
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlsplit

from .errors import ImuError

SOCKET_PATH = "/run/lawnberry-imu/api.sock"
SOCKET_GROUP = "lawnberry"
SOCKET_MODE = 0o660


def json_safe(value):
    """JSON has no NaN or Infinity; a non-finite float becomes null."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


class Handler(BaseHTTPRequestHandler):
    server_version = "lawnberry-imu/1"
    sys_version = ""

    def log_message(self, fmt: str, *args) -> None:  # the journal is the log
        pass

    # ---- dispatch

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        app = self.server.app
        try:
            url = urlsplit(self.path)
            route = app.routes.get(url.path)
            if route is None:
                raise ImuError(f"unknown route {url.path}")
            function = route.get(method)
            if function is None:
                raise ImuError(f"{url.path} does not take {method}")
            if method == "POST":
                params = self._read_json()
            else:
                params = {key: values[-1] for key, values in parse_qs(url.query).items()}
            result = function(params)
        except ImuError as exc:
            self._json(getattr(exc, "status", 500), {"error": str(exc)})
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception:
            traceback.print_exc()
            self._json(500, {"error": "internal error"})
        else:
            if isinstance(result, tuple) and len(result) == 2 and result[0] == "csv":
                self._send(
                    200,
                    "text/csv; charset=utf-8",
                    result[1],
                    {
                        "Content-Disposition": 'attachment; filename="alta-imu.csv"',
                    },
                )
            else:
                self._json(200, result)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 65536:
            raise ImuError("a small JSON body is required")
        body = json.loads(self.rfile.read(length))
        if not isinstance(body, dict):
            raise ImuError("the body must be a JSON object")
        return body

    # ---- replies

    def _json(self, status: int, payload) -> None:
        body = json.dumps(json_safe(payload), separators=(",", ":"), allow_nan=False)
        self._send(status, "application/json", body.encode(), {})

    def _send(self, status: int, content_type: str, body: bytes, headers: dict) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)


class App:
    """The handful of calls the panel makes, bound to one sampler."""

    def __init__(self, sampler, stream=None) -> None:
        self.sampler = sampler
        self.stream = stream

        def status(_params):
            payload = sampler.status()
            payload["stream"] = None if self.stream is None else self.stream.status()
            return payload

        self.routes = {
            "/status": {"GET": status},
            "/analysis": {"GET": lambda _params: sampler.analysis()},
            "/samples": {
                "GET": lambda params: sampler.samples(
                    params.get("since"), params.get("rate"), params.get("window")
                )
            },
            "/csv": {"GET": lambda params: ("csv", sampler.csv(params.get("seconds", "10")))},
            "/config": {"POST": lambda body: sampler.configure(body.get("values"))},
            "/calibrate": {"POST": lambda body: sampler.calibrate(body.get("action"))},
            "/events/clear": {"POST": lambda _body: sampler.clear_events()},
        }


class UnixHTTPServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, path: str, app: App) -> None:
        self.app = app
        super().__init__(path, Handler)

    def server_bind(self) -> None:
        # Unlink a socket left by a previous run before binding ours.
        try:
            os.unlink(self.server_address)
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise ImuError(f"cannot replace {self.server_address}: {exc}") from None
        super().server_bind()

    def server_close(self) -> None:
        super().server_close()
        try:
            os.unlink(self.server_address)
        except OSError:
            pass


def serve(
    sampler,
    stream=None,
    path: str = SOCKET_PATH,
    group: str = SOCKET_GROUP,
    mode: int = SOCKET_MODE,
) -> UnixHTTPServer:
    """Bind the socket (0660, <group>) and return the server; the caller serves it."""
    if not hasattr(socket, "AF_UNIX"):
        raise ImuError("this platform has no Unix sockets")
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), mode=0o750, exist_ok=True)
    server = UnixHTTPServer(path, App(sampler, stream))
    try:
        import grp

        os.chown(path, -1, grp.getgrnam(group).gr_gid)
    except (KeyError, PermissionError, ImportError) as exc:
        print(
            f"lawnberry-imu: socket group {group} not set ({exc}); only the owner can read it",
            file=sys.stderr,
        )
    os.chmod(path, mode)
    return server


def run(sampler, stream=None, path: str = SOCKET_PATH) -> None:
    server = serve(sampler, stream, path)
    try:
        server.serve_forever()
    finally:
        server.server_close()
