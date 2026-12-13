"""HTTP server: the static single-page frontend plus the JSON API under /api/.

Every /api/ route needs a session except /api/login, /api/session (which says whether
the browser is signed in) and /api/setup (which works only while no admin password
exists, and only with the setup code from the state directory). Every state-changing
route is a JSON POST from the panel's own origin and passes through App._guarded: an
action that interrupts the link the browser is using is refused until the browser
confirms that its own connection will drop.
"""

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

from . import overview
from .auth import MAX_PASSWORD_LENGTH, LoginThrottle, PasswordStore, SessionTable, SetupCode
from .backend import Backend, section
from .devices import Devices
from .errors import CommandError, ConflictError, PanelError, UnavailableError, ValidationError
from .halow import Halow
from .link import AltaLink
from .network import Network
from .rtk import Rtk
from .runner import failure_text, run_command
from .sensors import HEALTH_PATH, Sensors, trim_health
from .services import Services
from .stereo import Stereo
from .system import Power, SystemInfo

MAX_BODY_BYTES = 64 * 1024
SESSION_COOKIE = "pi5panel_session"
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
PUBLIC_ROUTES = ("/api/login", "/api/session", "/api/setup")
#: The camera service's own picture report, read through the backend.
PICTURE_CONFIG_PATH = "/api/v2/camera/config"
#: One fixed argv: the bridge reads a bounded JSON patch on stdin and nothing else.
PICTURE_BRIDGE = (
    "/usr/bin/env",
    "-C",
    "/apps/lawnberry-pi",
    "/apps/lawnberry-pi/.venv/bin/python",
    "-B",
    "-m",
    "backend.src.cli.camera_picture",
)
PICTURE_TIMEOUT_S = 20.0
PICTURE_RANGES = {
    "brightness": (-1.0, 1.0),
    "exposure_ev": (-4.0, 4.0),
    "stereo_brightness": (-1.0, 1.0),
}
#: The only patch shapes the panel's sliders may send: PiCam2 tone/exposure, or the USB pair.
PICTURE_PATCHES = (
    frozenset({"brightness"}),
    frozenset({"brightness", "exposure_ev"}),
    frozenset({"exposure_ev"}),
    frozenset({"stereo_brightness"}),
)


def picture_patch(body) -> dict:
    """The one picture patch a slider request may name; anything else is refused.

    The panel exposes PiCam2 brightness and exposure compensation, and the USB pair's own
    brightness, so a payload is one of those shapes exactly: no tone or geometry field can be
    reached through this route.
    """
    if not isinstance(body, dict):
        raise ValidationError("The request body must be a JSON object.")
    fields = set(body)
    if fields not in PICTURE_PATCHES:
        raise ValidationError(
            "A picture change names PiCam2 brightness and/or exposure compensation, "
            "or stereo brightness."
        )
    patch: dict[str, float] = {}
    for name in fields:
        value = body[name]
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValidationError(f"{name} must be a number.")
        number = float(value)
        low, high = PICTURE_RANGES[name]
        if not math.isfinite(number) or not low <= number <= high:
            raise ValidationError(f"{name} must be between {low:g} and {high:g}.")
        patch[name] = number
    return patch

_STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}
_SECURITY_HEADERS = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    (
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; "
        "form-action 'self'",
    ),
)


def _json_safe(value):
    """JSON has no NaN or Infinity. A non-finite float becomes null, so one bad value
    cannot turn a whole response into text the browser cannot parse."""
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


class OwnLinkError(ConflictError):
    """The action would interrupt the link this browser is using."""

    def __init__(self, message: str, interface: str):
        super().__init__(message)
        self.extra = {"own_link": True, "interface": interface}


class Binary(NamedTuple):
    """A non-JSON response (a camera frame)."""

    content_type: str
    body: bytes
    headers: dict[str, str]


def _static_files() -> dict[str, tuple[str, str]]:
    """URL path -> (file, content type) for the packaged static files. Only exact
    matches against this table are ever served, so no request path can reach outside
    the static directory."""
    table = {}
    for directory, prefix in (
        (STATIC_DIR, "/static/"),
        (os.path.join(STATIC_DIR, "fonts"), "/static/fonts/"),
    ):
        try:
            entries = list(os.scandir(directory))
        except OSError:
            continue
        for entry in entries:
            content_type = _STATIC_TYPES.get(os.path.splitext(entry.name)[1])
            if content_type and entry.is_file(follow_symlinks=False):
                table[prefix + entry.name] = (entry.path, content_type)
    table["/"] = table["/static/index.html"]
    return table


def expected_ap_from(backend):
    """A reader of the expected HaLow access point the backend is configured with (plan
    WP10.2: `expected_ssid` in /api/v2/halow/link); None when it reports none."""

    def read() -> dict | None:
        reply = backend.get("/api/v2/halow/link", max_age=5.0)
        if not reply.ok or not isinstance(reply.data, dict) or not reply.data.get("expected_ssid"):
            return None
        return {"ssid": reply.data.get("expected_ssid"), "bssid": reply.data.get("expected_bssid")}

    return read


class App:
    """Everything the request handlers share. Components can be replaced (tests pass
    ones driven by fakes and temporary files)."""

    def __init__(
        self,
        *,
        state_dir: str,
        runner,
        backend=None,
        system=None,
        power=None,
        services=None,
        network=None,
        halow=None,
        link=None,
        rtk=None,
        sensors=None,
        stereo=None,
        devices=None,
        picture_bridge=None,
        wall=time.time,
    ):
        self.state_dir = state_dir
        self.passwords = PasswordStore(state_dir)
        self.setup_code = SetupCode(state_dir)
        self.sessions = SessionTable()
        self.throttle = LoginThrottle()
        self.login_lock = threading.Lock()  # one password check at a time
        self._wall = wall
        self.backend = backend or Backend()
        self.system = system or SystemInfo()
        self.power = power or Power(runner)
        self.services = services or Services(runner)
        self.network = network or Network(runner)
        self.halow = halow or Halow(
            runner,
            self.services,
            state_dir=state_dir,
            expected_from_backend=expected_ap_from(self.backend),
        )
        self.link = link or AltaLink(runner, self.backend)
        self.rtk = rtk or Rtk(runner, self.services, state_dir=state_dir)
        self.sensors = sensors or Sensors(self.backend)
        self.stereo = stereo or Stereo(self.backend)
        self.devices = devices or Devices()
        self.static = _static_files()
        # The one command that applies a picture patch, replaceable so the HTTP tests need no
        # deployment tree or camera.
        self.picture_bridge = picture_bridge or run_command
        self.routes = {
            "/api/overview": {"GET": self._overview},
            "/api/network": {"GET": lambda q, r: self.network.state(r.local_address)},
            "/api/wifi/scan": {"POST": self._post((), lambda b: self.network.scan())},
            "/api/wifi/join": {"POST": self._post(("wlan0",), self.network.join)},
            "/api/wifi/forget": {"POST": self._post(("wlan0",), self.network.forget)},
            "/api/halow": {"GET": lambda q, r: {**self.halow.state(), "via": self._via(r)}},
            "/api/halow/reconnect": {
                "POST": self._post(("halow0",), lambda b: self.halow.reconnect())
            },
            "/api/halow/restart": {"POST": self._post(("halow0",), lambda b: self.halow.restart())},
            "/api/halow/txpower": {"POST": self._post(("halow0",), self.halow.set_txpower)},
            "/api/halow/settings": {"POST": self._post(("halow0",), self.halow.apply_settings)},
            "/api/halow/scan": {"POST": self._post((), lambda b: self.halow.scan())},
            "/api/link": {"GET": lambda q, r: self.link.state()},
            "/api/link/rearm": {"POST": self._post((), lambda b: self.link.rearm())},
            "/api/rtk": {"GET": lambda q, r: self.rtk.state_view()},
            "/api/rtk/source": {"POST": self._post((), self.rtk.activate)},
            "/api/rtk/profile": {"POST": self._post((), self.rtk.save_profile)},
            "/api/rtk/profile/delete": {"POST": self._post((), self.rtk.delete_profile)},
            "/api/rtk/test": {"POST": self._post((), self.rtk.test)},
            "/api/imu": {"GET": lambda q, r: self.sensors.imu()},
            "/api/vision": {"GET": lambda q, r: self.sensors.vision()},
            "/api/vision/frame": {"GET": self._frame},
            "/api/vision/stereo": {"GET": lambda q, r: self.stereo.state(q.get("view") or "eyes")},
            "/api/vision/stereo/frame": {"GET": self._stereo_frame},
            "/api/vision/picture": {
                "GET": lambda q, r: self._picture_state(),
                "POST": self._post((), self._apply_picture),
            },
            "/api/mower": {"GET": lambda q, r: self.sensors.mower()},
            "/api/services": {"GET": lambda q, r: self.services.state()},
            "/api/services/log": {"GET": lambda q, r: self.services.unit_log(q.get("unit"))},
            "/api/services/restart": {"POST": self._restart_unit},
            "/api/devices": {"GET": lambda q, r: self.devices.state()},
            "/api/system": {"GET": self._system},
            "/api/system/reboot": {
                "POST": self._post((), lambda b: self.power.act("reboot", b.get("confirm_text")))
            },
            "/api/system/shutdown": {
                "POST": self._post((), lambda b: self.power.act("shutdown", b.get("confirm_text")))
            },
        }

    # ---- helpers

    def _via(self, request) -> str:
        return self.network.owner_of(self.network.interfaces(details=False), request.local_address)

    def _guarded(self, body: dict, request, interrupts, action):
        """Run an action; if this browser reaches the panel over an interface the action
        interrupts, only after it confirmed that its own connection will drop."""
        via = self._via(request) if interrupts else ""
        if via and via in interrupts and body.get("confirm_own_link") is not True:
            raise OwnLinkError(
                f"You are connected to this panel through {via}: this action interrupts that "
                "link, and the page stays unreachable until it is back. Use another address of "
                "the Pi, or confirm to continue anyway.",
                via,
            )
        return action()

    def _post(self, interrupts, action):
        return lambda body, request: self._guarded(body, request, interrupts, lambda: action(body))

    def _restart_unit(self, body: dict, request):
        unit = body.get("unit")
        if not isinstance(unit, str):
            raise ValidationError("Choose a unit.")
        interface = self.services.interrupts(unit)
        interrupts = (interface,) if interface else ()
        return self._guarded(body, request, interrupts, lambda: self.services.restart(unit))

    def _frame(self, query: dict, request) -> Binary:
        body, headers = self.sensors.frame()
        return Binary("image/jpeg", body, headers)

    def _stereo_frame(self, query: dict, request) -> Binary:
        body, headers = self.stereo.frame(query.get("eye"))
        return Binary("image/jpeg", body, headers)

    def _picture_state(self) -> dict:
        """The camera service's picture report, uncached, in the panel's own shape."""
        reply = self.backend.get(PICTURE_CONFIG_PATH, max_age=0)
        data = reply.data if isinstance(reply.data, dict) else {}
        controls = data.get("controls") if isinstance(data.get("controls"), dict) else {}
        state = data.get("picture_controls")
        if reply.status == 404:
            return {
                "status": "unavailable",
                "available": False,
                "controls": {},
                "picture_controls": {},
                "detail": "This backend predates the camera picture controls.",
            }
        if not reply.ok:
            return {
                "status": "unavailable",
                "available": False,
                "controls": {},
                "picture_controls": {},
                "detail": reply.error or "The camera service is not reachable.",
            }
        return {
            "status": data.get("status", "success"),
            "available": data.get("available") is not False,
            "controls": controls,
            # A status report without a picture_controls block is not an error: the camera
            # service may predate the report while the route exists.
            "picture_controls": state if isinstance(state, dict) else {},
            "detail": data.get("detail"),
        }

    def _apply_picture(self, body: dict) -> dict:
        """One validated patch through the fixed bridge; 503 with the device's own reason."""
        patch = picture_patch(body)
        result = self.picture_bridge(
            list(PICTURE_BRIDGE), json.dumps(patch), PICTURE_TIMEOUT_S
        )
        if result.returncode == 124:
            # A timeout is an unknown applied state, never a retry: re-read the camera once so
            # the operator sees what it holds now, and say the outcome is unknown.
            state = self._picture_state()
            detail = state.get("detail")
            raise UnavailableError(
                "The camera did not acknowledge within 20 s, so the change may or may not have "
                "been applied; the controls were re-read"
                + (f": {detail}" if detail else ".")
            )
        text = (result.stdout or "").strip()
        try:
            ack = json.loads(text.splitlines()[-1]) if text else None
        except ValueError:
            ack = None
        if not isinstance(ack, dict):
            raise CommandError(
                "The camera bridge printed no answer: "
                + failure_text(result, "the camera bridge")
            )
        if ack.get("status") != "success":
            raise UnavailableError(
                ack.get("error") or ack.get("message") or "The camera refused the change."
            )
        data = ack.get("data") if isinstance(ack.get("data"), dict) else {}
        controls = data.get("controls") if isinstance(data.get("controls"), dict) else {}
        state = data.get("picture_controls")
        return {
            "status": "success",
            "available": True,
            "controls": controls,
            "picture_controls": state if isinstance(state, dict) else {},
            "detail": None,
        }

    def _system(self, query: dict, request) -> dict:
        return {**self.system.overview(), **self.power.details()}

    def _overview(self, query: dict, request) -> dict:
        wall = self._wall()
        system = self.system.overview()
        vision = self.sensors.vision()
        imu = self.sensors.imu()
        health_reply = self.backend.get(HEALTH_PATH)
        health = section(
            health_reply, wall, data=trim_health(health_reply.data) if health_reply.ok else None
        )
        halow = self.halow.summary()
        link = self.link.summary()
        wifi = self.network.summary()
        rtk = self.rtk.summary()
        built = overview.build(
            system=system,
            halow=halow,
            link=link,
            wifi=wifi,
            rtk=rtk,
            imu=imu["imu"],
            camera=vision["camera"],
            detectors=vision["detectors"],
            health=health,
        )
        return {
            **built,
            "system": system,
            "interfaces": wifi["interfaces"],
            "via": self.network.owner_of(wifi["interfaces"], request.local_address),
            "read_at": wall,
        }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "pi5panel"
    sys_version = ""
    timeout = 60  # drop idle or stalled connections

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def log_request(self, code="-", size="-") -> None:
        # The frontend polls every few seconds; only log changes and failures.
        if self.command != "GET" or not isinstance(code, int) or code >= 400:
            super().log_request(code, size)

    def log_error(self, format: str, *args) -> None:  # noqa: A002
        # An idle keep-alive connection reaching `timeout` is routine, not an error.
        if not format.startswith("Request timed out"):
            super().log_error(format, *args)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        if not self.server.quiet:
            sys.stderr.write(f"{self.address_string()} {format % args}\n")

    @property
    def local_address(self) -> str:
        """The address of this machine the request arrived on."""
        try:
            return self.connection.getsockname()[0]
        except OSError:
            return ""

    # ---- request handling

    def _handle(self, method: str) -> None:
        # A response sent while a request body is still unread closes the connection.
        self._body_unread = "Content-Length" in self.headers or "Transfer-Encoding" in self.headers
        try:
            try:
                # Consume the body before anything can be refused: closing a socket with
                # unread input resets it, and the browser would see a network error
                # instead of the 401/403 response.
                raw = self._read_body() if method == "POST" else b""
                self._route(method, raw)
            except PanelError as exc:
                self._send_json(
                    exc.status,
                    {"error": str(exc), **getattr(exc, "extra", {})},
                    getattr(exc, "headers", None),
                )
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
        if path == "/api/setup":
            self._require(method, ("POST",))
            self._setup(self._parse_json(raw))
            return
        token = self._session_token()
        signed_in = app.sessions.check(token, app.passwords.generation())
        if path == "/api/session":
            self._require(method, ("GET",))
            self._send_json(
                200,
                {
                    "authenticated": signed_in,
                    "setup_required": not app.passwords.exists(),
                    "hostname": socket.gethostname(),
                },
            )
            return
        if not signed_in:
            raise HttpError(401, "Sign in required.")
        if path == "/api/logout":
            self._require(method, ("POST",))
            self._parse_json(raw)
            app.sessions.destroy(token)
            self._send_json(
                200,
                {"ok": True},
                {"Set-Cookie": f"{SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0"},
            )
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
        if isinstance(result, Binary):
            self._send(
                200,
                result.content_type,
                result.body,
                {"Cache-Control": "no-store", **result.headers},
            )
            return
        self._send_json(200, result)

    @staticmethod
    def _require(method: str, allowed) -> None:
        if method not in allowed:
            raise HttpError(405, "Method not allowed.", {"Allow": ", ".join(allowed)})

    def _check_csrf(self) -> None:
        """State-changing requests must be JSON POSTs from our own origin; a cross-site
        form cannot send application/json without a preflight."""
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
        # Parsed by hand: cookies of other services on this host arrive here too, and one
        # malformed neighbour must not hide ours.
        for part in self.headers.get("Cookie", "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == SESSION_COOKIE:
                return value
        return None

    def _start_session(self) -> None:
        app: App = self.server.app
        token = app.sessions.create(app.passwords.generation())
        # A session cookie (no Max-Age): the 12 h idle expiry is enforced server-side.
        self._send_json(
            200,
            {"ok": True},
            {"Set-Cookie": f"{SESSION_COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict"},
        )

    def _login(self, body: dict) -> None:
        app: App = self.server.app
        client = self.client_address[0]
        password = body.get("password")
        if not isinstance(password, str) or not 0 < len(password) <= MAX_PASSWORD_LENGTH:
            raise HttpError(400, "A password is required.")
        if not app.passwords.exists():
            raise HttpError(409, "No admin password is set yet: use the setup code first.")
        with app.login_lock:
            wait = app.throttle.retry_after(client)
            if wait:
                raise HttpError(
                    429,
                    f"Too many failed attempts. Try again in {wait} s.",
                    {"Retry-After": str(wait)},
                )
            correct = app.passwords.verify(password)
            if correct:
                app.throttle.success(client)
            else:
                app.throttle.failure(client)
        if not correct:
            raise HttpError(401, "Wrong password.")
        self._start_session()

    def _setup(self, body: dict) -> None:
        """First run: set the admin password with the setup code from the state directory."""
        app: App = self.server.app
        client = self.client_address[0]
        code, password = body.get("code"), body.get("password")
        if not isinstance(code, str) or not isinstance(password, str):
            raise HttpError(400, "The setup code and a new password are required.")
        try:
            PasswordStore.check_length(password)
        except ValueError as exc:
            raise HttpError(400, str(exc).capitalize() + ".") from None
        with app.login_lock:
            if app.passwords.exists():
                raise HttpError(409, "The admin password is already set: sign in instead.")
            wait = app.throttle.retry_after(client)
            if wait:
                raise HttpError(
                    429,
                    f"Too many failed attempts. Try again in {wait} s.",
                    {"Retry-After": str(wait)},
                )
            if not app.setup_code.verify(code):
                app.throttle.failure(client)
                raise HttpError(401, "Wrong setup code.")
            app.throttle.success(client)
            app.passwords.set(password)
            app.setup_code.discard()
        self._start_session()

    # ---- responses

    def _send_json(self, status: int, payload, headers: dict[str, str] | None = None) -> None:
        body = json.dumps(_json_safe(payload), separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
        self._send(
            status, "application/json", body, {"Cache-Control": "no-store", **(headers or {})}
        )

    def _send_static(self, file: str, content_type: str) -> None:
        with open(file, "rb") as handle:
            body = handle.read()
        cache = "public, max-age=604800, immutable" if content_type == "font/woff2" else "no-cache"
        self._send(200, content_type, body, {"Cache-Control": cache})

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


def create_server(
    host: str, port: int, *, state_dir: str, runner=run_command, quiet: bool = False, **components
) -> PanelServer:
    """Build the server (bound, not yet serving). `runner` runs every external command;
    `components` (backend, system, power, services, network, halow, link, rtk, sensors,
    stereo, devices) replace the default backends."""
    app = App(state_dir=state_dir, runner=runner, **components)
    return PanelServer((host, port), app, quiet)
