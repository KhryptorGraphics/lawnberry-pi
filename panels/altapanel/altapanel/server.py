"""HTTP server: static single-page frontend plus the JSON API under /api/."""

from __future__ import annotations

import json
import math
import os
import socket
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import NamedTuple
from urllib.parse import parse_qs, urlsplit

from . import status
from .auth import MAX_PASSWORD_LENGTH, LoginThrottle, PasswordStore, SessionTable
from .errors import ConflictError, PanelError, ValidationError
from .devices import Devices
from .halow import INTERFACE as HALOW_INTERFACE, Halow
from alta_imu.errors import ImuError

from .imu import Imu
from .imu_client import ImuNotRunning
from .network import Network
from .runner import run_command
from .services import CORE_UNITS, Services
from .system import SystemInfo

MAX_BODY_BYTES = 64 * 1024
SESSION_COOKIE = "altapanel_session"
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

_STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
}
_SECURITY_HEADERS = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Content-Security-Policy",
     "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"),
)



def http_status(exc: Exception) -> int:
    """The HTTP status an exception asks for; 500 when it names none."""
    status = getattr(exc, "status", 500)
    return status if isinstance(status, int) and 100 <= status <= 599 else 500


def _json_safe(value):
    """JSON has no NaN or Infinity. A non-finite float becomes null, so one bad
    sample cannot turn a whole response into text the browser cannot parse:
    `response.json()` then fails and the tab renders nothing."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


class HttpError(PanelError):
    def __init__(self, status: int, message: str, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status = status
        self.headers = headers


def _static_files() -> dict[str, tuple[str, str]]:
    """URL path -> (file, content type) for the packaged static files. Only
    exact matches against this table are ever served, so no request path can
    reach outside the static directory."""
    table = {}
    for entry in os.scandir(STATIC_DIR):
        content_type = _STATIC_TYPES.get(os.path.splitext(entry.name)[1])
        if content_type and entry.is_file(follow_symlinks=False):
            table["/static/" + entry.name] = (entry.path, content_type)
    table["/"] = table["/static/index.html"]
    return table


class Download(NamedTuple):
    """A non-JSON response offered as a file."""

    content_type: str
    filename: str
    body: bytes


class OwnLinkError(ConflictError):
    """The action would interrupt the link this browser is using."""

    extra = {"own_link": True}


class App:
    """Everything the request handlers share. Components can be replaced
    (tests pass ones pointed at temporary files)."""

    def __init__(self, *, state_dir: str, runner, system=None, network=None, services=None, halow=None,
                 imu=None, sensehat=None, devices=None):
        self.passwords = PasswordStore(state_dir)
        self.sessions = SessionTable()
        self.throttle = LoginThrottle()
        self.login_lock = threading.Lock()  # one password check at a time
        self.system = system or SystemInfo()
        self.network = network or Network(runner)
        self.services = services or Services(runner)
        self.halow = halow or Halow(runner, self.services)
        self.imu = imu or Imu(runner)
        self.sensehat = sensehat          # None: no sampler (the IMU tab says so)
        self.devices = devices or Devices(runner, self.network)
        self.static = _static_files()
        self.routes = {
            "/api/overview": {"GET": self._overview},
            "/api/network": {"GET": lambda q, r: self.network.state(r.local_address)},
            "/api/halow": {"GET": lambda q, r: {**self.halow.state(), "via_halow": self._via(r) == HALOW_INTERFACE}},
            "/api/halow/reconnect": {"POST": lambda b, r: self._guarded(b, r, self.halow.reconnect)},
            "/api/halow/restart": {"POST": lambda b, r: self._guarded(b, r, self.halow.restart)},
            "/api/halow/settings": {"POST": lambda b, r: self._guarded(b, r, lambda: self.halow.apply(b.get("values")))},
            "/api/devices": {"GET": lambda q, r: self.devices.state()},
            "/api/imu": {"GET": self._imu},
            "/api/imu/rescan": {"POST": lambda b, r: {"detection": self.imu.state(rescan=True)}},
            "/api/imu/samples": {"GET": lambda q, r: self._sampler().samples(q.get("since"), q.get("rate"),
                                                                                q.get("window"))},
            "/api/imu/csv": {"GET": self._imu_csv},
            "/api/imu/config": {"POST": lambda b, r: self._sampler().configure(b.get("values"))},
            "/api/imu/calibrate": {"POST": lambda b, r: self._sampler().calibrate(b.get("action"))},
            "/api/imu/events/clear": {"POST": lambda b, r: self._sampler().clear_events()},
            "/api/services": {"GET": lambda q, r: self.services.state()},
            "/api/services/log": {"GET": lambda q, r: self.services.unit_log(q.get("unit"))},
            "/api/services/restart": {"POST": self._restart_unit},
        }

    def _sampler(self):
        if self.sensehat is None:
            raise ImuNotRunning("The IMU sampler is not running.")
        return self.sensehat

    def _imu(self, query: dict, request) -> dict:
        sampler = self.sensehat
        return {"detection": self.imu.state(),
                "sampler": sampler.status() if sampler else None,
                "analysis": sampler.analysis() if sampler else None}

    def _imu_csv(self, query: dict, request) -> Download:
        body = self._sampler().csv(query.get("seconds", "10"))
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return Download("text/csv; charset=utf-8", f"alta-imu-{stamp}.csv", body)

    def _overview(self, query: dict, request) -> dict:
        interfaces = self.network.interfaces(details=False)
        overview = self.system.overview()
        routes = self.network.routes()
        units = self.services.status(CORE_UNITS)
        halow = self.halow.summary()
        imu = self.sensehat.status() if self.sensehat else None
        return {
            **overview,
            "interfaces": interfaces,
            "routes": routes,
            "via": self.network.owner_of(interfaces, request.local_address),
            "services": units,
            "halow": halow,
            "imu": None if imu is None else {"state": imu["state"], "rate": imu["rate"], "env": imu["env"],
                                             "latest": imu.get("latest"), "heading_state": imu["heading_state"]},
            "subsystems": [status.halow_verdict(halow), status.imu_verdict(imu), status.network_verdict(routes),
                           status.services_verdict(units), status.health_verdict(overview)],
            "devices": self.devices.state(),
        }

    def _via(self, request) -> str:
        return self.network.owner_of(self.network.interfaces(details=False), request.local_address)

    def _guarded(self, body: dict, request, action):
        """Run a HaLow action; if this browser reaches the panel over halow0,
        only after it confirmed that its own connection will drop."""
        if self._via(request) == HALOW_INTERFACE and body.get("confirm_own_link") is not True:
            raise OwnLinkError(
                f"You are connected to this panel through {HALOW_INTERFACE}: this action interrupts that link, "
                "and the page stays unreachable until the HaLow link is back. Use the eth0 or Wi-Fi address "
                "instead, or confirm to continue anyway.")
        return action()

    def _restart_unit(self, body: dict, request):
        unit = body.get("unit")
        if not isinstance(unit, str):
            raise ValidationError("Choose a unit.")
        if unit == "halow-client.service":
            return self._guarded(body, request, lambda: self.services.restart(unit))
        return self.services.restart(unit)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "altapanel"
    sys_version = ""
    timeout = 60  # drop idle or stalled connections

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def log_request(self, code="-", size="-") -> None:
        # The frontend polls every few seconds; only log changes and failures.
        if self.command != "GET" or not isinstance(code, int) or code >= 400:
            super().log_request(code, size)

    def log_error(self, format: str, *args) -> None:
        # An idle keep-alive connection reaching `timeout` is routine, not an error.
        if not format.startswith("Request timed out"):
            super().log_error(format, *args)

    def log_message(self, format: str, *args) -> None:
        if not self.server.quiet:
            sys.stderr.write(f"{self.address_string()} {format % args}\n")

    @property
    def local_address(self) -> str:
        """The address of this machine the request arrived on."""
        try:
            return self.connection.getsockname()[0]
        except OSError:
            return ""

    # ---- request handling ---------------------------------------------------

    def _handle(self, method: str) -> None:
        # A response sent while a request body is still unread closes the connection (see _send).
        self._body_unread = "Content-Length" in self.headers or "Transfer-Encoding" in self.headers
        try:
            try:
                # Consume the body before anything can be refused: closing a
                # socket with unread input resets it, and the browser would
                # see a network error instead of the 401/403 response.
                raw = self._read_body() if method == "POST" else b""
                self._route(method, raw)
            except (PanelError, ImuNotRunning, ImuError) as exc:
                self._send_json(http_status(exc), {"error": str(exc), **getattr(exc, "extra", {})},
                                getattr(exc, "headers", None))
            except (ConnectionError, TimeoutError):
                raise
            except Exception:
                traceback.print_exc()
                self._send_json(500, {"error": "Internal server error."})
        except (ConnectionError, TimeoutError):
            # Expected here: network changes cut clients off mid-request.
            self.close_connection = True

    def _route(self, method: str, raw: bytes) -> None:
        app: App = self.server.app
        try:
            url = urlsplit(self.path)
        except ValueError:
            raise HttpError(400, "Malformed request path.") from None
        path = url.path

        if not path.startswith("/api/"):
            entry = app.static.get(path)
            if entry is None:
                raise HttpError(404, "Not found.")
            if method != "GET":
                raise HttpError(405, "Method not allowed.", {"Allow": "GET"})
            self._send_static(*entry)
            return

        if method == "POST":
            self._check_csrf()
        if path == "/api/login":
            self._require(method, ("POST",))
            self._login(self._parse_json(raw))
            return
        token = self._session_token()
        if not app.sessions.check(token, app.passwords.generation()):
            raise HttpError(401, "Sign in required.")
        if path == "/api/logout":
            self._require(method, ("POST",))
            self._parse_json(raw)
            app.sessions.destroy(token)
            self._send_json(200, {"ok": True}, {
                "Set-Cookie": f"{SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0"})
            return
        handlers = app.routes.get(path)
        if handlers is None:
            raise HttpError(404, "Unknown API route.")
        self._require(method, handlers)
        if method == "POST":
            params = self._parse_json(raw)
        else:
            params = {key: values[-1] for key, values in parse_qs(url.query).items()}
        result = handlers[method](params, self)
        if isinstance(result, Download):
            self._send(200, result.content_type, result.body, {
                "Cache-Control": "no-store",
                "Content-Disposition": f'attachment; filename="{result.filename}"'})
            return
        code, payload = result if isinstance(result, tuple) else (200, result)
        self._send_json(code, payload)

    @staticmethod
    def _require(method: str, allowed) -> None:
        if method not in allowed:
            raise HttpError(405, "Method not allowed.", {"Allow": ", ".join(allowed)})

    def _check_csrf(self) -> None:
        """State-changing requests must be JSON POSTs from our own origin; a
        cross-site form cannot send application/json without a preflight."""
        media_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            raise HttpError(403, "Requests must be sent as application/json.")
        origin = self.headers.get("Origin")
        if origin is not None:
            host = self.headers.get("Host", "").strip().lower()
            try:
                origin_host = urlsplit(origin).netloc.lower()
            except ValueError:
                origin_host = ""
            if not host or origin_host != host:
                raise HttpError(403, "Cross-origin request refused.")

    def _read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise HttpError(411, "A Content-Length header is required.") from None
        if length < 0:
            raise HttpError(400, "Invalid Content-Length.")
        if length > MAX_BODY_BYTES:
            raise HttpError(413, "Request body too large.")
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise HttpError(400, "Incomplete request body.")
        self._body_unread = "Transfer-Encoding" in self.headers
        return raw

    @staticmethod
    def _parse_json(raw: bytes) -> dict:
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            raise HttpError(400, "The request body is not valid JSON.") from None
        if not isinstance(data, dict):
            raise HttpError(400, "The request body must be a JSON object.")
        return data

    def _session_token(self) -> str | None:
        # Parsed by hand: cookies of other services on this host arrive here
        # too, and one malformed neighbour must not hide ours.
        for part in self.headers.get("Cookie", "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == SESSION_COOKIE:
                return value
        return None

    def _login(self, body: dict) -> None:
        app: App = self.server.app
        client = self.client_address[0]
        password = body.get("password")
        if not isinstance(password, str) or not 0 < len(password) <= MAX_PASSWORD_LENGTH:
            raise HttpError(400, "A password is required.")
        with app.login_lock:
            wait = app.throttle.retry_after(client)
            if wait:
                raise HttpError(429, f"Too many failed attempts. Try again in {wait} s.",
                                {"Retry-After": str(wait)})
            correct = app.passwords.verify(password)
            if correct:
                app.throttle.success(client)
            else:
                app.throttle.failure(client)
        if not correct:
            raise HttpError(401, "Wrong password.")
        token = app.sessions.create(app.passwords.generation())
        # A session cookie (no Max-Age): the 12 h idle expiry is enforced server-side.
        self._send_json(200, {"ok": True}, {
            "Set-Cookie": f"{SESSION_COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict"})

    # ---- responses ----------------------------------------------------------

    def _send_json(self, status: int, payload, headers: dict[str, str] | None = None) -> None:
        body = json.dumps(_json_safe(payload), separators=(",", ":"), allow_nan=False).encode("utf-8")
        self._send(status, "application/json", body, {"Cache-Control": "no-store", **(headers or {})})

    def _send_static(self, file: str, content_type: str) -> None:
        with open(file, "rb") as handle:
            body = handle.read()
        self._send(200, content_type, body, {"Cache-Control": "no-cache"})

    def _send(self, status: int, content_type: str, body: bytes, headers: dict[str, str]) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (*_SECURITY_HEADERS, *headers.items()):
            self.send_header(name, value)
        if self._body_unread:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


class PanelServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], app: App, quiet: bool):
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        self.app = app
        self.quiet = quiet
        super().__init__(address, Handler)


def create_server(host: str, port: int, *, state_dir: str, runner=run_command, quiet: bool = False,
                  **components) -> PanelServer:
    """Build the server (bound, not yet serving). `runner` runs every external
    command; `components` (system, network, services, halow, imu, devices)
    replace the default backends; `sensehat` is the running IMU sampler."""
    app = App(state_dir=state_dir, runner=runner, **components)
    return PanelServer((host, port), app, quiet)
