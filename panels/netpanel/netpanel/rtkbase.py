"""RTK base station: the Quectel LC29H(BS) behind rtk-base.service.

The receiver itself is only ever touched through `rtk-base-configure`, which
owns the position workflow and its state files in /var/lib/rtk-base:

    survey (--survey) -> lock (--lock / --lock-arp) -> hard power cycle
    -> verify (--verify-fixed --attest-receiver-cold-cycle) -> streaming

This module reads those files to show where the workflow stands, runs the
script's actions, manages how rtk-base.service publishes the corrections
(/etc/rtk-base/stream.json -> str2str.env + lan.nft) and decodes the live
stream from the service's local TCP output.
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import socket
import tempfile
import threading
import time
from datetime import datetime, timezone

from . import rtcm, sitefile
from .runner import run_command

CONFIGURE = "/usr/local/sbin/rtk-base-configure"
UNIT = "rtk-base.service"
CONFIG_DIR = "/etc/rtk-base"
STATE_DIR = "/var/lib/rtk-base"
BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"
TAP_PORT = 5017                       # raw RTCM3 TCP output; always on, the panel reads it locally
RESERVED_PORTS = (TAP_PORT, 1337)
NFT_TABLE = "lawnberry_rtk"
HALOW_BRIDGE = "br-ap"
LAN_NETWORKS = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
SURVEY_HOURS = (1, 2, 6, 12, 24)
SURVEY_CONFIRMATION = "SURVEY"

ACCESS = {
    "lan_halow": "LAN and HaLow clients (private IPv4 addresses)",
    "halow": "HaLow clients only (bridge br-ap)",
    "local": "This board only",
}
DEFAULT_STREAM = {
    "ntrip_enabled": True,
    "ntrip_port": 2101,
    "mountpoint": "GiggaDev-BASE",
    "ntrip_user": "",
    "ntrip_password": "",
    "tcp_lan_enabled": True,
    "access": "lan_halow",
}
_TOKEN = re.compile(r"[A-Za-z0-9._-]{1,64}")
_SURVEY_TIMEOUT = 120
_SERVICE_TIMEOUT = 180                # ExecStartPre waits up to 60 s for the device and verifies twice


class RtkError(Exception):
    """A failure whose message is meant for the person using the panel."""


def default_stream(site: dict[str, str]) -> dict:
    """DEFAULT_STREAM at this property: a named one publishes its base as <SITE_NAME>-BASE."""
    mountpoint = f"{site.get('SITE_NAME', '')}-BASE"
    if "SITE_NAME" in site and _TOKEN.fullmatch(mountpoint):
        return {**DEFAULT_STREAM, "mountpoint": mountpoint}
    return DEFAULT_STREAM


# ---------------------------------------------------------------- stream configuration

def validate_stream(values, current: dict | None = None) -> dict:
    """Normalised stream settings from user input. A null `ntrip_password`
    keeps the current one (the panel never sends the stored password back)."""
    if not isinstance(values, dict):
        raise RtkError("The stream settings must be an object.")
    current = {**DEFAULT_STREAM, **(current or {})}
    result = {}
    for key in ("ntrip_enabled", "tcp_lan_enabled"):
        value = values.get(key, current[key])
        if not isinstance(value, bool):
            raise RtkError(f"{key} must be true or false.")
        result[key] = value
    port = values.get("ntrip_port", current["ntrip_port"])
    if isinstance(port, bool) or not isinstance(port, int) or not 1024 <= port <= 65535:
        raise RtkError("The NTRIP port must be a whole number from 1024 to 65535.")
    if port in RESERVED_PORTS:
        raise RtkError(f"Port {port} is already in use by the {'raw RTCM output' if port == TAP_PORT else 'panel'}.")
    result["ntrip_port"] = port
    mountpoint = values.get("mountpoint", current["mountpoint"])
    if not isinstance(mountpoint, str) or not _TOKEN.fullmatch(mountpoint):
        raise RtkError("The mountpoint must be 1-64 characters: letters, digits, '.', '_' or '-'.")
    result["mountpoint"] = mountpoint
    user = values.get("ntrip_user", current["ntrip_user"])
    password = values.get("ntrip_password", current["ntrip_password"])
    if password is None:
        password = current["ntrip_password"] if user else ""
    if not isinstance(user, str) or not isinstance(password, str):
        raise RtkError("The NTRIP user name and password must be text.")
    if bool(user) != bool(password):
        raise RtkError("Set both an NTRIP user name and a password, or leave both empty for open access.")
    for label, value in (("user name", user), ("password", password)):
        if value and not _TOKEN.fullmatch(value):
            raise RtkError(f"The NTRIP {label} must be 1-64 characters: letters, digits, '.', '_' or '-'.")
    result["ntrip_user"], result["ntrip_password"] = user, password
    access = values.get("access", current["access"])
    if access not in ACCESS:
        raise RtkError("Unknown access setting.")
    result["access"] = access
    return result


def str2str_outputs(config: dict) -> list[str]:
    outputs = ["-out", f"tcpsvr://:{TAP_PORT}"]
    if config["ntrip_enabled"]:
        auth = f"{config['ntrip_user']}:{config['ntrip_password']}@" if config["ntrip_user"] else ""
        outputs += ["-out", f"ntripc://{auth}:{config['ntrip_port']}/{config['mountpoint']}"]
    return outputs


def render_env(config: dict) -> str:
    # Every token is limited to [A-Za-z0-9._:/@-], so systemd needs no quoting
    # and splits the unbraced $STR2STR_OUTPUTS into separate arguments.
    return ("# Generated by netpanel from stream.json; changes here are overwritten.\n"
            f"STR2STR_OUTPUTS={' '.join(str2str_outputs(config))}\n")


def _port_set(ports) -> str:
    return "{ " + ", ".join(str(port) for port in ports) + " }"


def render_nft(config: dict) -> str:
    ports = [TAP_PORT] + ([config["ntrip_port"]] if config["ntrip_port"] != TAP_PORT else [])
    lan_ports = [TAP_PORT] if config["tcp_lan_enabled"] else []
    if config["ntrip_enabled"]:
        lan_ports.append(config["ntrip_port"])
    rules = [f'iifname "lo" tcp dport {_port_set(ports)} accept']
    if lan_ports and config["access"] == "lan_halow":
        rules.append(f"ip saddr {{ {', '.join(LAN_NETWORKS)} }} tcp dport {_port_set(lan_ports)} accept")
    elif lan_ports and config["access"] == "halow":
        rules.append(f'iifname "{HALOW_BRIDGE}" tcp dport {_port_set(lan_ports)} accept')
    rules.append(f"tcp dport {_port_set(ports)} drop")
    body = "".join(f"        {rule}\n" for rule in rules)
    return ("#!/usr/sbin/nft -f\n"
            "# Generated by netpanel from /etc/rtk-base/stream.json; changes here are overwritten.\n\n"
            f"add table inet {NFT_TABLE}\n"
            f"flush table inet {NFT_TABLE}\n"
            f"table inet {NFT_TABLE} {{\n"
            "    chain input {\n"
            "        type filter hook input priority -5; policy accept;\n\n"
            f"{body}"
            "    }\n"
            "}\n")


def _write_private(path: str, text: str) -> None:
    directory = os.path.dirname(path)
    descriptor, temporary = tempfile.mkstemp(prefix=".netpanel-", dir=directory)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


# ---------------------------------------------------------------- positions

def _parse_time(value) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _ecef(values) -> tuple[float, float, float] | None:
    try:
        coordinates = tuple(float(value) for value in values)
    except (TypeError, ValueError):
        return None
    if len(coordinates) != 3 or not all(math.isfinite(v) for v in coordinates):
        return None
    if not 6_000_000 <= math.hypot(*coordinates) <= 6_500_000:
        return None
    return coordinates


def position(values, **extra) -> dict | None:
    coordinates = _ecef(values)
    if coordinates is None:
        return None
    lat, lon, height = rtcm.ecef_to_geodetic(*coordinates)
    return {
        "ecef_m": [value if isinstance(value, str) else f"{value:.4f}" for value in values],
        "lat": round(lat, 8),
        "lon": round(lon, 8),
        "height_m": round(height, 3),
        **extra,
    }


def distance_m(a: dict, b: dict) -> float:
    return math.dist(_ecef(a["ecef_m"]), _ecef(b["ecef_m"]))


def _finite(value, low: float, high: float, label: str) -> float:
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            raise RtkError(f"{label} must be a number.") from None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RtkError(f"{label} must be a number.")
    if not low <= value <= high:
        raise RtkError(f"{label} must be between {low:g} and {high:g}.")
    return float(value)


# ---------------------------------------------------------------- workflow stage

def _fmt_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    hours, rest = divmod(seconds, 3600)
    return f"{hours} h {rest // 60:02d} min" if hours else f"{rest // 60} min"


def derive_stage(files: dict, now: float, boot_id: str, service_state: str = "inactive") -> dict:
    """Where the position workflow stands, from the parsed state files
    (`survey_started`, `survey_status`, `accepted`, `fixed`, `receiver_state`,
    `last_operation`; each a dict or None)."""
    started = files.get("survey_started")
    status = files.get("survey_status")
    accepted = files.get("accepted")
    fixed = files.get("fixed")
    survey = lock = None
    started_at = _parse_time(started.get("started_at")) if started else None

    if accepted:
        lock = {
            "source": accepted.get("coordinate_source"),
            "accepted_at": accepted.get("accepted_at"),
            "arp_source": accepted.get("arp_source"),
            "cold_boot_verified": accepted.get("cold_boot_verified") is True,
            "boot_changed": bool(accepted.get("boot_id")) and accepted.get("boot_id") != boot_id,
        }

    if started and started_at is not None:
        duration = started.get("duration_s")
        duration = duration if isinstance(duration, int) and duration > 0 else 43200
        elapsed = max(0.0, now - started_at)
        captured = _parse_time(status.get("captured_at")) if status else None
        current = status if captured is not None and captured >= started_at else None
        survey = {
            "started_at": started["started_at"],
            "duration_s": duration,
            "elapsed_s": int(elapsed),
            "remaining_s": int(max(0.0, duration - elapsed)),
            "percent": round(min(100.0, 100.0 * elapsed / duration), 1),
            "valid": current.get("valid") if current else None,
            "mean_accuracy_m": current.get("mean_accuracy_m") if current else None,
            "observations": current.get("observations") if current else None,
            "has_fix": current.get("ecef_m") is not None if current else None,
            "refreshed_at": current.get("captured_at") if current else None,
            "refresh_age_s": int(now - captured) if current else None,
            "sample_limit_m": started.get("sample_limit_m"),
        }

    if fixed:
        stage = "verified"
        if service_state == "active":
            title = "Streaming corrections"
            step = "Nothing to do. Point the rover at one of the addresses under Stream settings."
        elif service_state == "failed":
            title, step = "Position verified, service failed", "Check the service log below, then press Start."
        else:
            title, step = "Position verified, not streaming", "Press Start to begin streaming corrections."
    elif lock and not lock["cold_boot_verified"]:
        stage = "locked-awaiting-power-cycle"
        title = "Position locked, waiting for a power cycle"
        if lock["boot_changed"]:
            step = ("This board has restarted since the lock. If it lost power completely (so the "
                    "USB-powered receiver did too), tick the attestation and press Verify.")
        else:
            step = ("Hard power-cycle this board: unplug its power for at least 10 seconds so the "
                    "USB-powered receiver loses power too. After it is back, open this tab and press Verify.")
    elif survey and survey["valid"] == 2:
        stage = "survey-complete"
        title = "Survey complete"
        step = "Press Lock surveyed position to store the survey mean in the receiver."
    elif survey:
        stage = "surveying"
        title = "Survey in progress"
        if survey["has_fix"] is False:
            title = "Survey waiting for a satellite fix"
            observations = survey["observations"]
            counted = f" ({observations} observations so far)" if isinstance(observations, int) else ""
            step = ("The receiver has no position fix" + counted + ", so the survey is not collecting "
                    "data and the elapsed time says nothing about progress. Check the antenna's sky view, "
                    "its cable and connectors, then press Refresh survey status.")
        elif survey["remaining_s"] > 0:
            step = (f"Wait about {_fmt_duration(survey['remaining_s'])} for the survey to finish; do not move "
                    "the antenna or unplug the receiver. Status is refreshed with Refresh survey status.")
        else:
            step = ("The planned duration has passed. Press Refresh survey status; the survey completes once "
                    "the receiver reports valid=2 (mean accuracy within the limit).")
    else:
        stage = "no-position"
        title = "No verified base position"
        step = ("Start a survey (12 h or more recommended), or lock coordinates you know from an "
                "independent survey.")
        if lock and lock["cold_boot_verified"]:
            step = "The position records are inconsistent. " + step

    return {"stage": stage, "title": title, "next_step": step, "survey": survey, "lock": lock,
            "last_error": _last_error(files, started_at)}


def _last_error(files: dict, started_at: float | None) -> dict | None:
    record = files.get("last_operation")
    if not record or record.get("result") != "failed":
        return None
    at = _parse_time(record.get("at"))
    later = [started_at]
    for key, field in (("survey_status", "captured_at"), ("accepted", "accepted_at"),
                       ("receiver_state", "captured_at")):
        if files.get(key):
            later.append(_parse_time(files[key].get(field)))
    newest_success = max((t for t in later if t is not None), default=None)
    return {
        "operation": record.get("operation"),
        "at": record.get("at"),
        "error": record.get("error") or "failed",
        "rollback": record.get("rollback"),
        "stale": at is None or (newest_success is not None and at < newest_success),
    }


# ---------------------------------------------------------------- live stream monitor

class StreamMonitor:
    """Reads the service's local TCP output while somebody looks at the
    panel and the output is listening; otherwise its thread is gone."""

    IDLE_S = 30.0                      # stop after this long without a status request wanting it
    READ_TIMEOUT_S = 5.0

    def __init__(self, address: tuple[str, int], clock=time.monotonic):
        self.address = address
        self._clock = clock
        self._lock = threading.Lock()
        self._stats = rtcm.StreamStats()
        self._thread: threading.Thread | None = None
        self._wanted_until = 0.0
        self.connected = False
        self.local_port: int | None = None
        self.error = ""
        self.connected_since: float | None = None

    def want(self) -> None:
        """Keep (or start) monitoring for another IDLE_S seconds."""
        with self._lock:
            self._wanted_until = self._clock() + self.IDLE_S
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="rtk-monitor", daemon=True)
                self._thread.start()

    def _still_wanted(self) -> bool:
        with self._lock:
            return self._clock() < self._wanted_until

    def _loop(self) -> None:
        backoff = 1.0
        while self._still_wanted():
            try:
                with socket.create_connection(self.address, timeout=3) as connection:
                    connection.settimeout(self.READ_TIMEOUT_S)
                    with self._lock:
                        self._stats.reset(self._clock())
                        self.connected, self.error = True, ""
                        self.local_port = connection.getsockname()[1]
                        self.connected_since = time.time()
                    backoff = 1.0
                    while self._still_wanted():
                        data = connection.recv(65536)
                        if not data:
                            raise ConnectionError("the stream closed the connection")
                        with self._lock:
                            self._stats.feed(data, self._clock())
            except (OSError, ConnectionError) as exc:
                message = "no data for 5 s" if isinstance(exc, TimeoutError) else (exc.strerror or str(exc))
                with self._lock:
                    self.connected, self.local_port, self.error = False, None, message
                if self._still_wanted():
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 30.0)
        with self._lock:
            self.connected, self.local_port = False, None

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "connected": self.connected,
                "error": self.error,
                "connected_since": self.connected_since if self.connected else None,
                **self._stats.snapshot(self._clock()),
            }


# ---------------------------------------------------------------- backend

def _host_from_ss(address: str) -> tuple[str, int]:
    host, _, port = address.rpartition(":")
    host = host.strip("[]").split("%", 1)[0]
    if host.startswith("::ffff:"):
        host = host[7:]
    return host, int(port)


class RtkBase:
    """The base-station backend injected into the panel (see rtkjobs.RtkService)."""

    RtkError = RtkError

    def __init__(self, *, runner=run_command, config_dir: str = CONFIG_DIR, state_dir: str = STATE_DIR,
                 configure: str = CONFIGURE, boot_id_path: str = BOOT_ID_PATH, tap_host: str = "127.0.0.1",
                 clock=time.time, monitor: StreamMonitor | None = None, site: dict[str, str] | None = None):
        self.default_stream = default_stream(sitefile.read_site() if site is None else site)
        self._run = runner
        self.config_dir = config_dir
        self.state_dir = state_dir
        self.configure = configure
        self._boot_id_path = boot_id_path
        self._clock = clock
        self.monitor = monitor or StreamMonitor((tap_host, TAP_PORT))
        self.hostname = socket.gethostname()

    # ---- files

    @property
    def stream_path(self) -> str:
        return os.path.join(self.config_dir, "stream.json")

    def load_stream(self) -> dict:
        try:
            with open(self.stream_path, encoding="utf-8") as source:
                stored = json.load(source)
        except FileNotFoundError:
            return dict(self.default_stream)
        except (OSError, ValueError) as exc:
            raise RtkError(f"{self.stream_path} is unreadable ({exc}).") from None
        try:
            return validate_stream(stored if isinstance(stored, dict) else {}, self.default_stream)
        except RtkError as exc:
            raise RtkError(f"{self.stream_path} is invalid: {exc}") from None

    def _json(self, name: str) -> dict | None:
        try:
            with open(os.path.join(self.state_dir, name), encoding="utf-8") as source:
                value = json.load(source)
        except (OSError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    def _state_files(self) -> dict:
        return {
            "survey_started": self._json("survey-started.json"),
            "survey_status": self._json("survey-status.json"),
            "accepted": self._json("accepted-position.json"),
            "fixed": self._json("fixed-verified"),
            "receiver_state": self._json("receiver-state.json"),
            "last_operation": self._json("last-operation.json"),
        }

    def _boot_id(self) -> str:
        try:
            with open(self._boot_id_path, encoding="ascii") as source:
                return source.read().strip()
        except OSError:
            return ""

    # ---- system queries

    def _service(self) -> dict:
        result = self._run(["systemctl", "show", UNIT, "--timestamp=unix", "--property="
                            "LoadState,ActiveState,SubState,Result,NRestarts,StateChangeTimestamp,UnitFileState"],
                           timeout=10)
        props = dict(line.partition("=")[::2] for line in result.stdout.splitlines() if "=" in line)
        since = props.get("StateChangeTimestamp", "")
        restarts = props.get("NRestarts", "")
        service = {
            "unit": UNIT,
            "state": props.get("ActiveState") or "unknown",
            "sub_state": props.get("SubState", ""),
            "result": props.get("Result", ""),
            "loaded": props.get("LoadState") == "loaded",
            "enabled": props.get("UnitFileState", ""),
            "since": int(since[1:]) if since.startswith("@") and since[1:].isdigit() else None,
            "restarts": int(restarts) if restarts.isdigit() else None,
            "log": [],
        }
        if result.returncode != 0:
            service["error"] = result.stderr.strip()
        journal = self._run(["journalctl", "--unit", UNIT, "--lines", "8", "--no-pager", "--quiet",
                             "--output", "short-iso"], timeout=10)
        service["log"] = journal.stdout.splitlines()[-8:] if journal.returncode == 0 else []
        return service

    def _sockets(self, config: dict, own: list[str]) -> tuple[set[int], list[dict]]:
        """Listening output ports and connected clients; `own` are this
        machine's addresses (a client from one of them is local)."""
        result = self._run(["ss", "-tanH"], timeout=10)
        outputs = {TAP_PORT: "tcp"}
        if config["ntrip_enabled"]:
            outputs[config["ntrip_port"]] = "ntrip"
        listening, clients = set(), []
        monitor_port = self.monitor.local_port
        for line in result.stdout.splitlines():
            fields = line.split()
            if len(fields) < 5 or fields[0] not in ("LISTEN", "ESTAB"):
                continue
            try:
                local_port = _host_from_ss(fields[3])[1]
                if local_port not in outputs:
                    continue
                if fields[0] == "LISTEN":
                    listening.add(local_port)
                    continue
                peer_host, peer_port = _host_from_ss(fields[4])
            except ValueError:
                continue
            loopback = peer_host in ("127.0.0.1", "::1")
            if loopback and peer_port == monitor_port:
                continue              # the panel's own monitor connection
            clients.append({"output": outputs[local_port], "port": local_port,
                            "remote": f"{peer_host}:{peer_port}", "local": loopback or peer_host in own})
        return listening, clients

    def _lan_addresses(self) -> list[str]:
        result = self._run(["ip", "-j", "-4", "addr", "show"], timeout=10)
        try:
            interfaces = json.loads(result.stdout or "[]")
        except ValueError:
            return []
        addresses = []
        for interface in interfaces:
            if interface.get("ifname") == "lo":
                continue
            for info in interface.get("addr_info", []):
                address = info.get("local")
                if info.get("family") == "inet" and info.get("scope") == "global" and address:
                    try:
                        if ipaddress.ip_address(address).is_private and address not in addresses:
                            addresses.append(address)   # br-ap shares the uplink's address
                    except ValueError:
                        continue
        return addresses

    def _urls(self, config: dict, addresses: list[str]) -> list[dict]:
        hosts = ["127.0.0.1"] if config["access"] == "local" else [*addresses, f"{self.hostname}.local"]
        urls = []
        for host in hosts:
            if config["ntrip_enabled"]:
                auth = f"{config['ntrip_user']}:<password>@" if config["ntrip_user"] else ""
                urls.append({"kind": "ntrip", "url": f"ntrip://{auth}{host}:{config['ntrip_port']}/{config['mountpoint']}"})
            if config["tcp_lan_enabled"] or config["access"] == "local":
                urls.append({"kind": "tcp", "url": f"tcp://{host}:{TAP_PORT}"})
        return urls

    # ---- status

    def stage(self) -> dict:
        """The workflow stage from the state files alone (no system queries)."""
        return derive_stage(self._state_files(), self._clock(), self._boot_id())

    def status(self) -> dict:
        now = self._clock()
        errors = []
        try:
            config = self.load_stream()
        except RtkError as exc:
            errors.append(str(exc))
            config = dict(self.default_stream)
        service = self._service()
        files = self._state_files()
        workflow = derive_stage(files, now, self._boot_id(), service["state"])
        addresses = self._lan_addresses()
        listening, clients = self._sockets(config, addresses)
        if TAP_PORT in listening:
            self.monitor.want()
        live = self.monitor.snapshot()
        live["listening"] = TAP_PORT in listening

        positions = []
        status = files["survey_status"]
        if workflow["survey"] and workflow["survey"]["refreshed_at"] and status:
            item = position(status.get("ecef_m"), key="survey", label="Survey mean",
                            note="final" if status.get("valid") == 2 else "still averaging",
                            at=status.get("captured_at"))
            if item:
                positions.append(item)
        locked = files["fixed"] or files["accepted"]
        if locked:
            item = position(locked.get("ecef_m"), key="locked", label="Locked base position",
                            note="verified after power cycle" if files["fixed"] else "awaiting power cycle",
                            at=(files["accepted"] or {}).get("accepted_at"))
            if item:
                positions.append(item)
        if live.get("station"):
            item = position(live["station"]["ecef_m"], key="stream",
                            label=f"Broadcast in RTCM {live['station']['message']}",
                            note=f"station ID {live['station']['station_id']}", at=None)
            if item:
                positions.append(item)
        receiver = files["receiver_state"]
        svin = receiver.get("svin") if receiver else None
        if isinstance(svin, dict) and svin.get("mode") == 2:
            captured = _parse_time(receiver.get("captured_at"))
            started = _parse_time((files["survey_started"] or {}).get("started_at"))
            outdated = captured is not None and started is not None and captured < started
            item = position(svin.get("ecef_m"), key="receiver", label="Receiver fixed-mode setting",
                            note="read before the current survey started (outdated)" if outdated else "as last read",
                            at=receiver.get("captured_at"))
            if item:
                positions.append(item)
        distances = [{"from": a["label"], "to": b["label"], "m": round(distance_m(a, b), 3)}
                     for i, a in enumerate(positions) for b in positions[i + 1:]]

        public_config = {**config, "ntrip_password": "", "ntrip_password_set": bool(config["ntrip_password"])}
        return {
            "service": service,
            "workflow": workflow,
            "positions": positions,
            "distances": distances,
            "stream": public_config,
            "access_choices": [{"value": key, "label": label} for key, label in ACCESS.items()],
            "survey_hours": list(SURVEY_HOURS),
            "outputs": [
                {"kind": "tcp", "port": TAP_PORT, "listening": TAP_PORT in listening,
                 "lan": config["tcp_lan_enabled"] and config["access"] != "local"},
                {"kind": "ntrip", "port": config["ntrip_port"], "enabled": config["ntrip_enabled"],
                 "listening": config["ntrip_port"] in listening},
            ],
            "urls": self._urls(config, addresses),
            "clients": clients,
            "live": live,
            "receiver": self._receiver_summary(receiver),
            "error": " ".join(errors),
        }

    @staticmethod
    def _receiver_summary(receiver: dict | None) -> dict | None:
        if not receiver:
            return None
        svin = receiver.get("svin") or {}
        pairs = receiver.get("pairs") or {}
        return {
            "captured_at": receiver.get("captured_at"),
            "firmware": str(receiver.get("firmware", "")).split(",")[0],
            "mode": svin.get("mode"),
            "msm_mode": pairs.get("msm_mode"),
            "arp_1005": pairs.get("arp_1005"),
            "ephemeris": pairs.get("ephemeris"),
        }

    # ---- actions

    def _cmd(self, *args: str, timeout: int = _SURVEY_TIMEOUT) -> dict:
        return {"argv": [self.configure, *args], "timeout": timeout, "check": True}

    @staticmethod
    def _systemctl(verb: str, check: bool = True) -> dict:
        return {"argv": ["systemctl", verb, UNIT], "timeout": _SERVICE_TIMEOUT, "check": check}

    def plan(self, action, params: dict) -> dict:
        """Validate an action against the current state and return its steps.
        Raises RtkError (shown verbatim) when it may not run."""
        if not isinstance(params, dict):
            raise RtkError("The parameters must be an object.")
        files = self._state_files()
        workflow = derive_stage(files, self._clock(), self._boot_id())
        stage = workflow["stage"]

        if action == "survey_status":
            return {"label": "Refresh survey status", "steps": [self._cmd("--survey-status")]}
        if action == "receiver_status":
            return {"label": "Read receiver status", "steps": [self._cmd("--status")]}
        if action == "start_survey":
            hours = params.get("hours")
            if isinstance(hours, bool) or hours not in SURVEY_HOURS:
                raise RtkError(f"Choose a survey duration of {', '.join(map(str, SURVEY_HOURS))} hours.")
            if params.get("confirm") != SURVEY_CONFIRMATION:
                raise RtkError(f"Type {SURVEY_CONFIRMATION} to confirm: a new survey discards the current position.")
            return {"label": f"Start a {hours}-hour survey",
                    "steps": [self._cmd("--survey", "--duration", str(hours * 3600))]}
        if action == "lock_survey":
            status = files["survey_status"]
            if stage != "survey-complete" or not status:
                raise RtkError("The survey is not complete yet (it needs valid=2). Refresh the survey status first.")
            ecef = status.get("ecef_m")
            if (not isinstance(ecef, list) or len(ecef) != 3 or _ecef(ecef) is None
                    or not all(isinstance(v, str) and re.fullmatch(r"-?\d+(?:\.\d+)?", v) for v in ecef)):
                raise RtkError("The stored survey mean is not a valid ECEF position.")
            return {"label": "Lock surveyed position", "steps": [self._cmd("--lock", *ecef)]}
        if action == "lock_known":
            source = params.get("source")
            if not isinstance(source, str) or not source.strip():
                raise RtkError("Describe where the coordinates come from (e.g. the survey report).")
            source = source.strip()
            if len(source) > 200 or any(ord(ch) < 32 or ord(ch) == 127 for ch in source):
                raise RtkError("The source description must be one line of at most 200 characters.")
            if params.get("mode") == "geodetic":
                lat = _finite(params.get("lat"), -90, 90, "Latitude")
                lon = _finite(params.get("lon"), -180, 180, "Longitude")
                height = _finite(params.get("height"), -500, 9000, "Ellipsoidal height")
                xyz = rtcm.geodetic_to_ecef(lat, lon, height)
            elif params.get("mode") == "ecef":
                xyz = tuple(_finite(params.get(axis), -6_500_000, 6_500_000, f"ECEF {axis.upper()}")
                            for axis in ("x", "y", "z"))
                if not 6_000_000 <= math.hypot(*xyz) <= 6_500_000:
                    raise RtkError("These ECEF coordinates are not on the Earth's surface.")
            else:
                raise RtkError("Choose latitude/longitude/height or ECEF coordinates.")
            ecef = [f"{value:.4f}" for value in xyz]
            return {"label": "Lock known coordinates",
                    "steps": [self._cmd("--lock-arp", *ecef, f"--arp-source={source}")]}
        if action == "verify":
            if stage == "locked-awaiting-power-cycle":
                if params.get("attest") is not True:
                    raise RtkError("Confirm that this board and the receiver were completely without power.")
                if not workflow["lock"]["boot_changed"]:
                    raise RtkError("This board has not restarted since the position was locked. "
                                   "Hard power-cycle it first.")
                verify = self._cmd("--verify-fixed", "--restore-rtcm", "--attest-receiver-cold-cycle")
            elif stage == "verified":
                verify = self._cmd("--verify-fixed", "--restore-rtcm")
            else:
                raise RtkError("There is no locked position to verify yet.")
            return {"label": "Verify position and start streaming",
                    "steps": [verify, self._systemctl("reset-failed", check=False), self._systemctl("start")]}
        if action == "rtcm_only":
            if stage not in ("locked-awaiting-power-cycle", "verified"):
                raise RtkError("RTCM settings can only be re-applied once a position is locked.")
            return {"label": "Re-apply RTCM output settings", "steps": [self._cmd("--rtcm-only")]}
        if action == "service":
            verb = params.get("verb")
            if verb == "stop":
                return {"label": "Stop the base service", "steps": [self._systemctl("stop")]}
            if verb in ("start", "restart"):
                if stage != "verified":
                    raise RtkError("The service only starts with a verified position; finish the workflow first.")
                return {"label": f"{verb.capitalize()} the base service",
                        "steps": [self._systemctl("reset-failed", check=False), self._systemctl(verb)]}
            if verb == "enable":
                if stage != "verified":
                    raise RtkError("Enable the service at boot only once the position is verified; "
                                   "finish the workflow first.")
                return {"label": "Enable the base service at boot", "steps": [self._systemctl("enable")]}
            if verb == "disable":
                return {"label": "Disable the base service at boot", "steps": [self._systemctl("disable")]}
            raise RtkError("Unknown service action.")
        if action == "stream":
            config = validate_stream(params.get("values"), self.load_stream())
            return {"label": "Save stream settings",
                    "steps": [{"call": "write_stream", "config": config}, {"call": "restart_if_active"}]}
        raise RtkError("Unknown action.")

    def execute(self, plan: dict) -> str:
        """Run the steps of `plan`; returns their output. A failing step stops
        the plan and raises RtkError with the command's own message."""
        output = []
        for step in plan["steps"]:
            call = step.get("call")
            if call == "write_stream":
                self.write_stream(step["config"])
                output.append("Stream settings saved and firewall rules applied.")
            elif call == "restart_if_active":
                state = self._run(["systemctl", "is-active", UNIT], timeout=10).stdout.strip()
                if state == "active":
                    self._step({"argv": ["systemctl", "restart", UNIT], "timeout": _SERVICE_TIMEOUT, "check": True})
                    output.append("The base service was restarted with the new settings.")
                else:
                    output.append("The base service is not running; the settings apply when it starts.")
            else:
                text = self._step(step)
                if text:
                    output.append(text)
        return "\n".join(output)

    def _step(self, step: dict) -> str:
        result = self._run(step["argv"], timeout=step["timeout"])
        if result.returncode != 0 and step["check"]:
            message = (result.stderr.strip() or result.stdout.strip()
                       or f"{os.path.basename(step['argv'][0])} exited with status {result.returncode}")
            raise RtkError(message)
        return result.stdout.strip()

    def write_stream(self, config: dict) -> None:
        """Write stream.json, str2str.env and lan.nft (each atomically, root
        only) after the firewall rules passed `nft -c`, then load the rules."""
        nft_path = os.path.join(self.config_dir, "lan.nft")
        os.makedirs(self.config_dir, mode=0o700, exist_ok=True)
        descriptor, candidate = tempfile.mkstemp(prefix=".netpanel-check-", suffix=".nft", dir=self.config_dir)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                output.write(render_nft(config))
            self._step({"argv": ["nft", "-c", "-f", candidate], "timeout": 15, "check": True})
        finally:
            os.unlink(candidate)
        _write_private(self.stream_path, json.dumps(config, indent=2, sort_keys=True) + "\n")
        _write_private(os.path.join(self.config_dir, "str2str.env"), render_env(config))
        _write_private(nft_path, render_nft(config))
        self._step({"argv": ["nft", "-f", nft_path], "timeout": 15, "check": True})
