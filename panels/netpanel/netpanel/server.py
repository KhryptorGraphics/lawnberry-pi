"""HTTP server: static single-page frontend plus the JSON API under /api/."""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from . import devices, sitefile, system
from .apjobs import ApService
from .auth import MAX_PASSWORD_LENGTH, LoginThrottle, PasswordStore, SessionTable
from .errors import PanelError
from .halow import IFACE as HALOW_IFACE
from .halow import HalowMonitor
from .nm import NetworkManager
from .rtkjobs import RtkService
from .runner import run_command
from .services import Services

MAX_BODY_BYTES = 64 * 1024
SESSION_COOKIE = "netpanel_session"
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


class App:
    """Everything the request handlers share."""

    def __init__(self, *, state_dir: str, runner, ap_backend, ap_unavailable: str = "",
                 rtk_backend=None, rtk_unavailable: str = "", network_only: bool = False):
        gate = threading.RLock()  # one lock, so "is anything else changing?" checks are atomic
        self.passwords = PasswordStore(state_dir)
        self.sessions = SessionTable()
        self.throttle = LoginThrottle()
        self.login_lock = threading.Lock()  # one password check at a time
        self.nm = NetworkManager(runner, lock=gate)
        self.ap_backend = ap_backend
        self.aps = ApService(ap_backend, lock=gate, unavailable=ap_unavailable)
        self.rtk = None if network_only else RtkService(rtk_backend, unavailable=rtk_unavailable)
        # A checkpoint rollback would undo whatever an access-point apply did
        # to NetworkManager in the meantime, so the two never overlap.
        self.nm.checkpoints.blocker = self.aps.blocking_reason
        self.aps.blocker = self.nm.checkpoints.blocking_reason
        self.hostname = socket.gethostname()
        self.static = _static_files()
        self._runner = runner
        self._rtk_backend = rtk_backend
        site = sitefile.read_site()                   # this property's values; a change needs a restart
        self.expected_uplink = system.expected_uplink(site)
        self.prober = devices.Prober(runner, table=devices.machine_table(site))
        self.halow = HalowMonitor(runner, config_path=os.path.join(state_dir, "ap", f"{HALOW_IFACE}.json"),
                                  names=self.prober.names)
        self.services = Services(runner, notes=self._service_notes, wifi=site.get("LAN_SSID", ""),
                                 base=not network_only)
        self._profile_cache: tuple[float, dict | None] | None = None
        nm = self.nm
        self.routes = {
            "/api/status": {"GET": lambda q: {**nm.status(), "hostname": self.hostname}},
            "/api/wifi/saved": {"GET": lambda q: {"profiles": nm.saved_wifi()}},
            "/api/interface": {
                "GET": lambda q: nm.interface(q.get("device")),
                "POST": lambda b: self._changed(nm.set_ipv4(b.get("device"), b.get("uuid"), b)),
            },
            "/api/ap": {"GET": lambda q: self.aps.state()},
            "/api/wifi/scan": {"POST": lambda b: nm.wifi_scan(b.get("device"))},
            "/api/wifi/join": {"POST": lambda b: self._changed(nm.wifi_join(
                b.get("device"), b.get("ssid"), b.get("passphrase", ""), b.get("hidden", False)))},
            "/api/wifi/forget": {"POST": lambda b: self._changed(nm.wifi_forget(b.get("uuid")))},
            "/api/device/connect": {"POST": lambda b: self._changed(nm.device_connect(b.get("device")))},
            "/api/device/disconnect": {"POST": lambda b: self._changed(nm.device_disconnect(b.get("device")))},
            "/api/confirm": {"POST": self._confirm},
            "/api/revert": {"POST": self._revert},
            "/api/ap/apply": {"POST": lambda b: (202, {
                "ok": True, "job": self.aps.apply(b.get("radio"), b.get("values"))})},
            "/api/relay": {
                "GET": lambda q: self._relay_state(),
                "POST": lambda b: (202, self._relay_set(b))},
            "/api/ap/restart": {"POST": lambda b: (202, self._ap_restart(b))},
            "/api/ap/station": {"POST": lambda b: self._ap_station(b)},
            "/api/overview": {"GET": lambda q: self._overview()},
            "/api/halow": {"GET": lambda q: self.halow.status()},
            "/api/services": {"GET": lambda q: self.services.status()},
            "/api/services/restart": {"POST": lambda b: (202, self.services.restart(b.get("unit"), b.get("confirm")))},
        }
        if self.rtk is not None:
            rtk = self.rtk
            self.routes |= {
                "/api/rtk": {"GET": lambda q: rtk.state()},
                "/api/rtk/action": {"POST": lambda b: (202, {"ok": True, "job": rtk.start(b.get("action"), b)})},
                "/api/rtk/stream": {"POST": lambda b: (202, {"ok": True, "job": rtk.start("stream", b)})},
            }

    @staticmethod
    def _changed(pending: dict) -> dict:
        return {"ok": True, "pending": pending}

    def _confirm(self, body: dict) -> dict:
        self.nm.checkpoints.confirm()
        return {"ok": True, "pending": None}

    def _revert(self, body: dict) -> dict:
        warning = self.nm.checkpoints.revert()
        return {"ok": True, "pending": None, "warning": warning}

    def _relay_state(self) -> dict:
        if self.ap_backend is None:
            raise PanelError("No access-point backend is installed.")
        return {"status": self.ap_backend.relay_status(),
                "settings": self.ap_backend.relay_settings()}

    def _relay_set(self, body: dict) -> dict:
        if self.ap_backend is None:
            raise PanelError("No access-point backend is installed.")
        return {"ok": True, "settings": self.ap_backend.set_relay_settings(body)}

    def _ap_restart(self, body: dict) -> dict:
        if self.ap_backend is None:
            raise PanelError("No access-point backend is installed.")
        return {"ok": True, "result": self.ap_backend.restart_ap(body.get("radio"))}

    def _ap_station(self, body: dict) -> dict:
        if self.ap_backend is None:
            raise PanelError("No access-point backend is installed.")
        return {"ok": True, "result": self.ap_backend.kick_station(body.get("radio"),
                                                                    body.get("mac"))}

    # ---- overview

    @staticmethod
    def _guard(label: str, build):
        """One section's data; a failure is reported in the section instead of failing the page."""
        try:
            return build()
        except Exception as exc:  # a broken source must not take the overview down
            traceback.print_exc()
            return {"error": f"Could not read {label} ({type(exc).__name__}: {exc}).",
                    "badge": {"kind": "error", "label": "unknown", "reason": f"Could not read {label}."}}

    def _uplink_profile(self) -> dict | None:
        """The uplink's active NetworkManager profile, re-read every 30 s."""
        now = time.monotonic()
        if self._profile_cache is None or now - self._profile_cache[0] > 30:
            try:
                profiles = self.nm.interface(system.UPLINK_DEVICE)["profiles"]
                profile = next((p for p in profiles if p["active"]), None)
            except PanelError:
                profile = None
            self._profile_cache = (now, profile)
        return self._profile_cache[1]

    def _uplink(self, status: dict, gateway_probe: dict | None) -> dict:
        if "devices" not in status:
            raise RuntimeError(status.get("error", "no network status"))
        name = system.UPLINK_DEVICE
        device = next((d for d in status["devices"] if d["name"] == name), None)
        link = system.parse_iw_link(self._runner(["iw", "dev", name, "link"], timeout=5).stdout) if device else {}
        return system.uplink(device, status["routes"], self._uplink_profile() if device else None, link, gateway_probe,
                             self.expected_uplink)

    def _halow_summary(self) -> dict:
        data = self.halow.status()
        return {key: data[key] for key in ("badge", "ap", "channel", "tx_power_dbm", "radio", "error")} | {
            "stations": [{"mac": s["mac"], "ip": s["ip"], "name": s["name"], "rssi_dbm": s["rssi_dbm"],
                          "connected_s": s["connected_s"]} for s in data["stations"]],
            "relay": data["relay"]["badge"]}

    def _rtk_summary(self) -> dict:
        data = self.rtk.state()
        if not data.get("available") or "workflow" not in data:
            reason = data.get("error") or "The base-station status could not be read."
            return {"error": reason, "badge": {"kind": "error", "label": "unavailable", "reason": reason}}
        workflow, live, service = data["workflow"], data["live"], data["service"]
        receiving = bool(live.get("connected")) and live.get("data_age_s") is not None and live["data_age_s"] < 5
        names = {address: m["name"] for m in self.prober.table for address in m["lan"]} | self.prober.names()
        rovers = [{"remote": c["remote"], "output": c["output"], "name": names.get(c["remote"].rsplit(":", 1)[0], "")}
                  for c in data["clients"] if not c["local"]]
        stage = workflow["stage"]
        survey = workflow["survey"]
        if stage == "verified":
            if service["state"] == "active" and receiving:
                badge = {"kind": "ok", "label": "streaming",
                         "reason": f"Corrections flowing; {len(rovers)} rover connection(s)."}
            elif service["state"] == "active":
                badge = {"kind": "warn", "label": "no data", "reason": "The service runs but no RTCM data arrives."}
            else:
                badge = {"kind": "error", "label": "not streaming", "reason": workflow["title"] + "."}
        elif stage == "no-position":
            badge = {"kind": "error", "label": "no position", "reason": workflow["next_step"]}
        else:
            progress = f" ({survey['percent']:.1f} %)" if stage == "surveying" and survey else ""
            badge = {"kind": "warn", "label": workflow["title"].lower() + progress,
                     "reason": "Corrections start once the position is locked, power-cycled and verified. "
                               + workflow["next_step"]}
        outputs = {o.get("kind"): o for o in data.get("outputs", [])}
        stream_cfg = data.get("stream") or {}
        receiver = data.get("receiver")
        return {"stage": stage, "title": workflow["title"], "next_step": workflow["next_step"],
                "survey_percent": survey["percent"] if survey else None,
                "survey_remaining_s": survey["remaining_s"] if survey else None,
                "service": service["state"], "service_enabled": service.get("enabled"),
                "streaming": receiving, "listening": bool(live.get("listening")),
                "stream_health": {
                    "data_age_s": live.get("data_age_s"),
                    "tcp_listening": (outputs.get("tcp") or {}).get("listening"),
                    "tcp_lan": (outputs.get("tcp") or {}).get("lan"),
                    "ntrip_enabled": (outputs.get("ntrip") or {}).get("enabled"),
                    "ntrip_listening": (outputs.get("ntrip") or {}).get("listening"),
                    "access": stream_cfg.get("access"),
                },
                "receiver": ({
                    "firmware": receiver.get("firmware") if receiver else None,
                    "mode": receiver.get("mode") if receiver else None,
                    "mean_accuracy_m": survey.get("mean_accuracy_m") if survey else None,
                    "observations": survey.get("observations") if survey else None,
                } if receiver or survey else None),
                "rovers": rovers, "badge": badge, "error": data.get("error", "")}

    def _overview(self) -> dict:
        status = self._guard("the network status", self.nm.status)
        uplink = next((d for d in status.get("devices", []) if d["name"] == system.UPLINK_DEVICE), None)
        gateway = uplink["ipv4"]["gateway"] if uplink else ""
        stations = self.prober.stations()
        targets = devices.targets(self.hostname, stations, self.prober.table)
        if gateway:
            targets.append({"key": "gateway", "address": gateway, "via": None})
        probe = self.prober.results(targets)
        return {
            "health": self._guard("the system health", system.health),
            "uplink": self._guard("the uplink", lambda: self._uplink(
                status, probe["results"].get("gateway", {"pending": True}) if gateway else None)),
            "halow": self._guard("the HaLow access point", self._halow_summary),
            **({} if self.rtk is None else {"rtk": self._guard("the base station", self._rtk_summary)}),
            "devices": devices.cards(self.hostname, probe, stations, self.prober.table),
        }

    def _service_notes(self) -> dict:
        """rtk-base.service is not expected to run before the base position is verified."""
        if self._rtk_backend is None:
            return {}
        try:
            stage = self._rtk_backend.stage()
        except Exception:
            traceback.print_exc()
            return {}
        if stage["stage"] == "verified":
            return {}
        return {"rtk-base.service": {"kind": "warn", "label": "waiting",
                                     "reason": f"Not expected to run yet: {stage['title']}. It starts from the "
                                               "Base station tab once the position is verified."}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "netpanel"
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
            except PanelError as exc:
                self._send_json(exc.status, {"error": str(exc)}, getattr(exc, "headers", None))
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
        result = handlers[method](params)
        status, payload = result if isinstance(result, tuple) else (200, result)
        self._send_json(status, payload)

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
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._send(status, "application/json", body, {"Cache-Control": "no-store", **(headers or {})})

    def _send_static(self, file: str, content_type: str) -> None:
        with open(file, "rb") as handle:
            body = handle.read()
        if self.server.app.rtk is None and content_type.startswith("text/html"):
            body = body.replace(b"<body>", b"<body data-network-only>", 1)      # app.js leaves the base's tab out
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


def create_server(host: str, port: int, *, state_dir: str, runner=run_command, ap_backend=None,
                  ap_unavailable: str = "", rtk_backend=None, rtk_unavailable: str = "",
                  network_only: bool = False, quiet: bool = False) -> PanelServer:
    """Build the server (bound, not yet serving). `runner` runs every external
    command; `ap_backend` implements the netpanel.ap contract (None: the
    access-point section reports `ap_unavailable`); `rtk_backend` is a
    netpanel.rtkbase.RtkBase (None: the base-station tab reports `rtk_unavailable`); `network_only`
    is a board without a base: no base-station tab, card or service."""
    app = App(state_dir=state_dir, runner=runner, ap_backend=ap_backend, ap_unavailable=ap_unavailable,
              rtk_backend=rtk_backend, rtk_unavailable=rtk_unavailable, network_only=network_only)
    return PanelServer((host, port), app, quiet)
