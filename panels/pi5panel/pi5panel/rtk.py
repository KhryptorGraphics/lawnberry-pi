"""The GPS / RTK tab: the receiver's fix, the correction source, and switching it.

The receiver (Quectel LC29H) is read from the NMEA bridge: rtk-gps-bridge (str2str)
owns the UART and serves its output on TCP 127.0.0.1:5015; this panel only reads it.
rtk-corrections (str2str) feeds RTCM to the receiver from the source configured in
/etc/default/rtk-ntrip (root, 0600). Switching the source rewrites that file and
restarts rtk-corrections. The file carries both key sets so either unit reads it:

* the gps-admin-era unit reads RTK_SOURCE (ntrip|tcp), NTRIP_* and RTK_TCP_HOST/PORT;
* the repository's unit (plan WP7.6) reads RTK_BASE_ADDR/RTK_BASE_PORT (own base when
  set) and otherwise NTRIP_*; an own-base file keeps the NTRIP_* of the last NTRIP
  source, so clearing RTK_BASE_ADDR returns to it.

Every switch is checked by the WP7 revert rule: within CUTOVER_WINDOW_S the receiver
must report RTK fixed (GGA quality 4) for CUTOVER_EPOCHS consecutive epochs with a
correction age under CUTOVER_MAX_AGE_S. Otherwise the last good file is restored and
rtk-corrections restarted. Positions never leave this module: the tab shows fix
quality, satellites and accuracy figures, not coordinates. Ported from gps-admin's
receiver.py and sources.py.
"""

from __future__ import annotations

import base64
import json
import os
import re
import secrets
import socket
import threading
import time
from collections.abc import Callable

from . import geo, nmea, rtcm
from .cache import Cached
from .errors import CommandError, ConflictError, ValidationError
from .files import read_optional, write_atomic
from .runner import failure_text

BRIDGE = ("127.0.0.1", 5015)
ENV_FILE = "/etc/default/rtk-ntrip"
CORRECTIONS_UNIT = "rtk-corrections.service"
UNITS = ("rtk-gps-bridge.service", CORRECTIONS_UNIT, "gpsd.service")
SOURCES_FILE = "rtk-sources.json"
LEGACY_SOURCES = "/etc/gps-admin/sources.json"  # gps-admin's profiles, adopted once
#: The board that serves the Alta and carries the RTK base, (name, address): property A's, elsewhere
#: the site file's ALTA_ACCESS_POINT.
ALTA_ACCESS_POINT = ("Pi Zero 2 W", "192.168.1.16")
OWN_BASE = (ALTA_ACCESS_POINT[1], 5017)


def own_base_name(board: str) -> str:
    return f"Own base station ({board}, raw RTCM over TCP)"


OWN_BASE_NAME = own_base_name(ALTA_ACCESS_POINT[0])
CUTOVER_WINDOW_S = 20 * 60
CUTOVER_EPOCHS = 300
CUTOVER_MAX_AGE_S = 5.0
STREAM_STALE_S = 15.0
AGENT = "NTRIP pi5panel/1.0"

NAME = re.compile(r"[A-Za-z0-9 ._,()/+@:-]{1,60}")
HOST = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?")
MOUNT = re.compile(r"[A-Za-z0-9._+-]{1,100}")
USER = re.compile(r"[A-Za-z0-9._+@-]{0,100}")
PASSWORD = re.compile(r"[A-Za-z0-9._+,=!~^%-]{0,100}")
_STATUS = re.compile(r"\[([CWE-]{5})\]\s+(\d+) B\s+(\d+) bps")
_STREAM = {"C": "connected", "W": "waiting", "E": "error", "-": "closed"}


class SourceError(ValidationError):
    """A profile is invalid, or a correction source could not be read."""


# ---- profiles and the environment file -----------------------------------------------


def _text(data: dict, key: str, pattern: re.Pattern, what: str) -> str:
    value = str(data.get(key) or "").strip()
    if not pattern.fullmatch(value):
        raise SourceError(f"The {what} is not accepted (allowed: {pattern.pattern}).")
    return value


def clean_profile(data: dict, previous: dict | None = None) -> dict:
    """A validated profile from form data. An absent password keeps the previous one."""
    kind = data.get("type")
    if kind not in ("ntrip", "tcp"):
        raise SourceError("The type is NTRIP or TCP.")
    try:
        port = int(data.get("port") or 0)
    except (TypeError, ValueError):
        port = 0
    if not 1 <= port <= 65535:
        raise SourceError("The port is a number from 1 to 65535.")
    profile = {
        "id": previous["id"] if previous else secrets.token_hex(4),
        "name": _text(data, "name", NAME, "name"),
        "type": kind,
        "host": _text(data, "host", HOST, "host"),
        "port": port,
    }
    if kind == "ntrip":
        profile["mount"] = _text(data, "mount", MOUNT, "mountpoint")
        profile["user"] = _text(data, "user", USER, "user name")
        if data.get("password") is None and previous and previous["type"] == "ntrip":
            profile["password"] = previous.get("password", "")
        else:
            profile["password"] = _text(data, "password", PASSWORD, "password")
    return profile


def target(profile: dict) -> str:
    where = f"{profile['host']}:{profile['port']}"
    return f"{where}/{profile['mount']}" if profile["type"] == "ntrip" else where


def read_env(text: str) -> dict[str, str]:
    env = {}
    for line in text.splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#"):
            env[key.strip()] = value.strip()
    return env


def env_identity(env: dict[str, str]) -> tuple:
    """What rtk-corrections runs, from either unit's point of view."""
    if env.get("RTK_BASE_ADDR"):
        return ("tcp", env["RTK_BASE_ADDR"], env.get("RTK_BASE_PORT") or "5017")
    if env.get("RTK_SOURCE", "ntrip") == "tcp":
        return ("tcp", env.get("RTK_TCP_HOST"), env.get("RTK_TCP_PORT"))
    return (
        "ntrip",
        env.get("NTRIP_CASTER"),
        env.get("NTRIP_PORT"),
        env.get("NTRIP_MOUNT"),
        env.get("NTRIP_USER"),
        env.get("NTRIP_PASS"),
    )


def identity(profile: dict) -> tuple:
    base = (profile["type"], profile["host"], str(profile["port"]))
    if profile["type"] == "ntrip":
        return (*base, profile["mount"], profile["user"], profile["password"])
    return base


def render_env(profile: dict, position: dict, current: dict[str, str]) -> str:
    """The rtk-corrections environment file for a profile. `current` is the file being
    replaced: an own-base file keeps its NTRIP_* keys as the fallback."""
    lines = [
        "# Written by pi5panel (GPS / RTK tab); change the correction source there.",
        f"# Profile: {profile['name']}",
        f"RTK_SOURCE={profile['type']}",
    ]
    if profile["type"] == "ntrip":
        ntrip = {
            "NTRIP_CASTER": profile["host"],
            "NTRIP_PORT": str(profile["port"]),
            "NTRIP_MOUNT": profile["mount"],
            "NTRIP_USER": profile["user"],
            "NTRIP_PASS": profile["password"],
        }
        base = ("", "")
    else:
        ntrip = {
            key: current.get(key, "")
            for key in ("NTRIP_CASTER", "NTRIP_PORT", "NTRIP_MOUNT", "NTRIP_USER", "NTRIP_PASS")
        }
        lines += [f"RTK_TCP_HOST={profile['host']}", f"RTK_TCP_PORT={profile['port']}"]
        base = (profile["host"], str(profile["port"]))
    lines += [f"{key}={value}" for key, value in ntrip.items()]
    lines += [
        "# Own base station (raw RTCM over TCP); empty selects the NTRIP source above",
        f"RTK_BASE_ADDR={base[0]}",
        f"RTK_BASE_PORT={base[1]}",
        "# Approximate rover position for the NTRIP GGA uplink (deg, deg, metres)",
        f"RTK_LAT={position['lat']}",
        f"RTK_LON={position['lon']}",
        f"RTK_HGT={position['hgt']}",
    ]
    return "\n".join(lines) + "\n"


def clean_position(data: dict) -> dict:
    try:
        lat, lon, hgt = float(data["lat"]), float(data["lon"]), float(data["hgt"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SourceError("The uplink position needs latitude, longitude and height.") from exc
    if not (-90 <= lat <= 90 and -180 <= lon <= 180 and -1000 <= hgt <= 9000):
        raise SourceError("The uplink position is out of range.")
    return {"lat": round(lat, 4), "lon": round(lon, 4), "hgt": round(hgt, 1)}


def parse_stream_status(text: str, now: float) -> dict | None:
    """str2str's five-second status line from `journalctl -o short-unix`; None when
    there is none in the lines read, or it is older than STREAM_STALE_S."""
    for line in reversed(text.splitlines()):
        match = _STATUS.search(line)
        if not match:
            continue
        try:
            stamp = float(line.split(None, 1)[0])
        except (ValueError, IndexError):
            return None
        age = now - stamp
        if age > STREAM_STALE_S:
            return None
        return {
            "input": _STREAM[match.group(1)[0]],
            "output": _STREAM[match.group(1)[1]],
            "bytes": int(match.group(2)),
            "bps": int(match.group(3)),
            "age_s": round(max(0.0, age), 1),
        }
    return None


# ---- the receiver --------------------------------------------------------------------


class Reader(threading.Thread):
    """Reads the bridge port for as long as the process lives. Read-only: nothing is
    ever written to the receiver from here."""

    def __init__(
        self,
        address: tuple[str, int],
        state: nmea.ReceiverState,
        on_epoch: Callable[[dict], None],
        *,
        wall=time.time,
    ):
        super().__init__(name="rtk-reader", daemon=True)
        self.address = address
        self.state = state
        self.connected = False
        self.last_rx = 0.0
        self.last_epoch = 0.0
        self.error: str | None = "not connected yet"
        self._on_epoch = on_epoch
        self._wall = wall
        self._halt = threading.Event()

    def stop(self) -> None:
        self._halt.set()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                sock = socket.create_connection(self.address, timeout=5)
            except OSError as exc:
                self.error = f"NMEA bridge {self.address[0]}:{self.address[1]}: {exc}"
                self._halt.wait(3)
                continue
            sock.settimeout(0.2)
            self.connected, self.error = True, None
            try:
                self._read(sock)
            except Exception as exc:  # nothing the receiver prints may end the reader
                self.error = f"{type(exc).__name__}: {exc}"
            finally:
                self.connected = False
                sock.close()
            self._halt.wait(2)

    def _epoch(self) -> None:
        self.last_epoch = self._wall()
        fix = self.state.snapshot().get("fix")
        if fix:
            self._on_epoch(fix)

    def _read(self, sock: socket.socket) -> None:
        buf = b""
        while not self._halt.is_set():
            try:
                data = sock.recv(8192)
            except TimeoutError:
                # The receiver prints one burst per fix; the pause after it ends the epoch.
                if self.state.flush():
                    self._epoch()
                continue
            if not data:
                self.error = "the NMEA bridge closed the connection"
                return
            self.last_rx = self._wall()
            *lines, buf = (buf + data).split(b"\n")
            if len(buf) > 4096:
                buf = b""
            for raw in lines:
                fields = nmea.parse(raw.strip())
                if fields is not None and self.state.feed(fields):
                    self._epoch()


# ---- correction source tests ---------------------------------------------------------


def _open(profile: dict, position: dict, timeout: float = 10) -> tuple[socket.socket, bytes]:
    """Connect to a source; returns the socket and stream bytes that came with the reply."""
    where = (profile["host"], profile["port"])
    try:
        sock = socket.create_connection(where, timeout=timeout)
    except OSError as exc:
        raise SourceError(f"Cannot connect to {where[0]}:{where[1]}: {exc}") from exc
    if profile["type"] == "tcp":
        return sock, b""
    try:
        login = base64.b64encode(f"{profile['user']}:{profile['password']}".encode()).decode()
        sock.sendall(
            f"GET /{profile['mount']} HTTP/1.0\r\nUser-Agent: {AGENT}\r\n"
            f"Authorization: Basic {login}\r\n\r\n".encode()
        )
        reply = b""
        while b"\r\n" not in reply and len(reply) < 4096:
            chunk = sock.recv(4096)
            if not chunk:
                break
            reply += chunk
        status, _, rest = reply.partition(b"\r\n")
        if status.startswith(b"ICY 200") or status.startswith(b"HTTP/1.1 200"):
            sock.sendall(nmea.gga(position["lat"], position["lon"], position["hgt"]))
            return sock, rest
        if b"SOURCETABLE" in status:
            raise SourceError(f"The caster has no mountpoint {profile['mount']}.")
        if b" 401" in status:
            raise SourceError("The caster refused the user name or password (401).")
        raise SourceError(f"The caster answered: {status[:80].decode('latin-1')}")
    except OSError as exc:
        sock.close()
        raise SourceError(f"Caster {where[0]}:{where[1]}: {exc}") from exc
    except SourceError:
        sock.close()
        raise


def _checks(seconds, received, frames, crc_errors, found, baseline) -> list[dict]:
    checks = []

    def add(level: str, text: str) -> None:
        checks.append({"level": level, "text": text})

    if not received:
        add("fail", f"Connected, but no data arrived in {seconds:.0f} s.")
        return checks
    if not frames:
        add("fail", "Data arrives, but it is not RTCM 3.")
        return checks
    add("ok", f"RTCM 3 stream, {received * 8 / seconds:.0f} bit/s, {frames} messages.")
    if crc_errors:
        add("warn", f"{crc_errors} corrupted messages (CRC).")
    if found["station"] is None:
        add(
            "fail",
            f"No base position (message 1005 or 1006) in {seconds:.0f} s. The rover cannot "
            "compute RTK without it; some bases send it only every 10 to 30 s.",
        )
    elif baseline is not None:
        km = baseline / 1000
        if km <= 15:
            add("ok", f"The base is {km:.2f} km from the rover.")
        else:
            add(
                "warn",
                f"The base is {km:.1f} km from the rover; Quectel recommends at most 15 km for "
                "this receiver.",
            )
    systems = found["systems"]
    if not systems:
        add("fail", "No MSM observation messages (1071 to 1137); the rover needs MSM4, 5 or 7.")
        return checks
    wrong = sorted(name for name, s in systems.items() if s["msm"] not in (4, 5, 7))
    if wrong:
        add("warn", f"{', '.join(wrong)}: the rover accepts MSM4, MSM5 and MSM7 only.")
    dual = sorted(n for n, s in systems.items() if len(s["common_bands"]) >= 2)
    if dual:
        add("ok", f"Two bands in common with the rover (L1 + L5): {', '.join(dual)}.")
    else:
        add("warn", "No constellation has two bands in common with the rover; expect a slow fix.")
    return checks


# ---- the tab -------------------------------------------------------------------------


class Cutover:
    """One source switch under the revert rule."""

    def __init__(self, source: dict, previous: dict, previous_env: bytes, *, wall: float):
        self.to = source
        self.previous = previous
        self.previous_env = previous_env  # never leaves this process: it holds a password
        self.started_at = wall
        self.deadline = wall + CUTOVER_WINDOW_S
        self.consecutive = 0
        self.best = 0
        self.epochs = 0
        self.state = "watching"
        self.message = (
            f"Waiting for {CUTOVER_EPOCHS} consecutive RTK-fixed epochs with corrections "
            f"under {CUTOVER_MAX_AGE_S:g} s old."
        )
        self.finished_at: float | None = None

    def observe(self, quality, age) -> bool:
        """Count one epoch; True when it completes the rule."""
        if self.state != "watching":
            return False
        self.epochs += 1
        if quality == 4 and age is not None and age < CUTOVER_MAX_AGE_S:
            self.consecutive += 1
            self.best = max(self.best, self.consecutive)
        else:
            self.consecutive = 0
        return self.consecutive >= CUTOVER_EPOCHS

    def public(self, wall: float) -> dict:
        return {
            "to": self.to,
            "previous": self.previous,
            "state": self.state,
            "message": self.message,
            "started_at": self.started_at,
            "deadline": self.deadline,
            "seconds_left": max(0, round(self.deadline - wall)) if self.state == "watching" else 0,
            "consecutive": self.consecutive,
            "best": self.best,
            "epochs": self.epochs,
            "needed": CUTOVER_EPOCHS,
            "finished_at": self.finished_at,
        }


class Rtk:
    def __init__(
        self,
        runner,
        services,
        *,
        state_dir: str,
        env_file: str = ENV_FILE,
        bridge: tuple[str, int] = BRIDGE,
        legacy_sources: str = LEGACY_SOURCES,
        own_base: tuple[str, int] = OWN_BASE,
        own_base_name: str = OWN_BASE_NAME,
        wall=time.time,
        start_threads: bool = True,
    ):
        self._run = runner
        self._services = services
        self._path = os.path.join(state_dir, SOURCES_FILE)
        self.env_file = env_file
        self._legacy = legacy_sources
        self._own_base = own_base
        self._own_base_name = own_base_name
        self._wall = wall
        self._lock = threading.RLock()
        self._test_lock = threading.Lock()
        self.cutover: Cutover | None = None
        # systemctl and journalctl are the slow reads: the tab polls every second.
        self._units = Cached(lambda: self._services.status(UNITS), 5.0)
        self._corrections = Cached(self._stream, 5.0)
        self.state = nmea.ReceiverState()
        self.reader = Reader(bridge, self.state, self._on_epoch, wall=wall)
        self._data = self._load()
        if start_threads:
            self.reader.start()
            threading.Thread(target=self._ticker, name="rtk-cutover", daemon=True).start()

    # ---- stored profiles

    def _env(self) -> tuple[bytes | None, dict[str, str]]:
        raw = read_optional(self.env_file)
        return raw, read_env(raw.decode("utf-8", "replace")) if raw else {}

    def _load(self) -> dict:
        raw = read_optional(self._path)
        if raw is not None:
            try:
                data = json.loads(raw)
                if isinstance(data, dict) and isinstance(data.get("profiles"), list):
                    return data
            except ValueError:
                pass
        data = self._adopt()
        self._save(data)
        return data

    def _adopt(self) -> dict:
        """First run: gps-admin's profiles if it has any, else what rtk-corrections runs;
        and the own base station."""
        profiles: list[dict] = []
        position = None
        try:
            legacy = json.loads(read_optional(self._legacy) or b"{}")
        except (OSError, ValueError):
            legacy = {}
        for entry in legacy.get("profiles", []) if isinstance(legacy, dict) else []:
            try:
                profiles.append(
                    {**clean_profile(entry), "id": str(entry.get("id") or secrets.token_hex(4))}
                )
            except (SourceError, AttributeError):
                continue
        if isinstance(legacy, dict) and isinstance(legacy.get("position"), dict):
            try:
                position = clean_position(legacy["position"])
            except SourceError:
                position = None
        _, env = self._env()
        if not profiles and env.get("NTRIP_CASTER"):
            try:
                profiles.append(
                    clean_profile(
                        {
                            "type": "ntrip",
                            "name": f"{env['NTRIP_CASTER']} / {env.get('NTRIP_MOUNT', '')}"[:60],
                            "host": env["NTRIP_CASTER"],
                            "port": env.get("NTRIP_PORT") or 2101,
                            "mount": env.get("NTRIP_MOUNT", ""),
                            "user": env.get("NTRIP_USER", ""),
                            "password": env.get("NTRIP_PASS", ""),
                        }
                    )
                )
            except SourceError:
                pass
        host, port = self._own_base
        if not any(
            p["type"] == "tcp" and p["host"] == host and p["port"] == port for p in profiles
        ):
            profiles.append(
                {
                    "id": secrets.token_hex(4),
                    "name": self._own_base_name,
                    "type": "tcp",
                    "host": host,
                    "port": port,
                }
            )
        if position is None:
            try:
                position = clean_position(
                    {
                        "lat": env.get("RTK_LAT"),
                        "lon": env.get("RTK_LON"),
                        "hgt": env.get("RTK_HGT"),
                    }
                )
            except SourceError:
                position = {"lat": 0.0, "lon": 0.0, "hgt": 0.0}
        return {"profiles": profiles, "position": position}

    def _save(self, data: dict | None = None) -> None:
        os.makedirs(os.path.dirname(self._path), mode=0o700, exist_ok=True)
        payload = json.dumps(data if data is not None else self._data, indent=1) + "\n"
        write_atomic(self._path, payload.encode(), 0o600)

    def _get(self, profile_id) -> dict:
        for profile in self._data["profiles"]:
            if profile["id"] == profile_id:
                return profile
        raise SourceError("There is no such profile.")

    def active_id(self) -> str | None:
        _, env = self._env()
        running = env_identity(env)
        return next((p["id"] for p in self._data["profiles"] if identity(p) == running), None)

    def sources(self) -> dict:
        with self._lock:
            active = self.active_id()
            _, env = self._env()
            kind, host, port, *rest = env_identity(env)
            profiles = []
            for p in self._data["profiles"]:
                entry = {k: v for k, v in p.items() if k != "password"}
                entry["target"] = target(p)
                entry["has_password"] = bool(p.get("password"))
                entry["own_base"] = p["type"] == "tcp" and (p["host"], p["port"]) == self._own_base
                profiles.append(entry)
            running = next((p for p in profiles if p["id"] == active), None)
            if running is None:
                where = f"{host}:{port}" + (f"/{rest[0]}" if rest and rest[0] else "")
                running = {
                    "id": None,
                    "name": "Set outside this panel" if host else "Not configured",
                    "type": kind,
                    "target": where if host else "",
                }
            return {
                "profiles": profiles,
                "active": active,
                "running": {k: running.get(k) for k in ("id", "name", "type", "target")},
                "env_file": self.env_file,
                "env_present": os.path.exists(self.env_file),
            }

    # ---- switching and the revert rule

    def _restart(self) -> str:
        result = self._run(["systemctl", "restart", CORRECTIONS_UNIT], timeout=60)
        return "" if result.returncode == 0 else failure_text(result, f"restart {CORRECTIONS_UNIT}")

    def activate(self, values) -> dict:
        if not isinstance(values, dict):
            raise ValidationError("Invalid request.")
        with self._lock:
            profile = self._get(values.get("id"))
            raw, env = self._env()
            if identity(profile) == env_identity(env):
                raise ConflictError(f"{profile['name']} is already the correction source.")
            previous_id = self.active_id()
            previous = {
                "id": previous_id,
                "name": next(
                    (p["name"] for p in self._data["profiles"] if p["id"] == previous_id),
                    "the previous source",
                ),
            }
            # A switch made while another is still unproven reverts to the last proven file.
            watching = self.cutover if self.cutover and self.cutover.state == "watching" else None
            good_env = watching.previous_env if watching else (raw or b"")
            if watching:
                previous = watching.previous
            write_atomic(
                self.env_file,
                render_env(profile, self._data["position"], env).encode(),
                0o600,
            )
            error = self._restart()
            if error:
                if raw is None:
                    os.unlink(self.env_file)
                else:
                    write_atomic(self.env_file, raw, 0o600)
                self._restart()
                raise CommandError(f"{error}. The previous source file is back.")
            source = {"id": profile["id"], "name": profile["name"], "target": target(profile)}
            self.cutover = Cutover(source, previous, good_env, wall=self._wall())
            return {
                "ok": True,
                "message": f"Switched to {profile['name']}. Reverting to {previous['name']} unless "
                f"RTK fixed holds for {CUTOVER_EPOCHS} epochs within "
                f"{CUTOVER_WINDOW_S // 60} minutes.",
                "cutover": self.cutover.public(self._wall()),
            }

    def _on_epoch(self, fix: dict) -> None:
        with self._lock:
            cutover = self.cutover
            if cutover is None or cutover.state != "watching":
                return
            if cutover.observe(fix.get("quality"), fix.get("age")):
                cutover.state = "confirmed"
                cutover.finished_at = self._wall()
                cutover.message = f"Confirmed: {CUTOVER_EPOCHS} consecutive RTK-fixed epochs on {cutover.to['name']}."
                cutover.previous_env = b""

    def tick(self) -> None:
        """Revert a switch whose window ran out (called every few seconds)."""
        with self._lock:
            cutover = self.cutover
            if cutover is None or cutover.state != "watching" or self._wall() < cutover.deadline:
                return
            reason = (
                f"No {CUTOVER_EPOCHS} consecutive RTK-fixed epochs on {cutover.to['name']} within "
                f"{CUTOVER_WINDOW_S // 60} minutes (best run {cutover.best})."
            )
            try:
                write_atomic(self.env_file, cutover.previous_env, 0o600)
            except OSError as exc:
                cutover.state = "revert_failed"
                cutover.message = f"{reason} Restoring {self.env_file} failed: {exc}"
            else:
                error = self._restart()
                cutover.state = "revert_failed" if error else "reverted"
                cutover.message = (
                    f"{reason} The previous file is back, but {error}."
                    if error
                    else f"{reason} Reverted to {cutover.previous['name']}."
                )
            cutover.finished_at = self._wall()
            cutover.previous_env = b""

    def _ticker(self) -> None:
        while True:
            time.sleep(2.0)
            try:
                self.tick()
            except Exception as exc:  # the next tick tries again; the panel goes on
                print(f"pi5panel: RTK revert check failed: {exc}", flush=True)

    # ---- profiles

    def save_profile(self, values) -> dict:
        if not isinstance(values, dict):
            raise ValidationError("Invalid request.")
        with self._lock:
            previous = self._get(values["id"]) if values.get("id") else None
            profile = clean_profile(values, previous)
            was_active = previous is not None and previous["id"] == self.active_id()
            if previous:
                self._data["profiles"][self._data["profiles"].index(previous)] = profile
            else:
                self._data["profiles"].append(profile)
            self._save()
            message = f"Profile {profile['name']} saved."
            if was_active and identity(previous) != identity(profile):
                result = self.activate({"id": profile["id"]})
                message = f"{message} {result['message']}"
            return {"ok": True, "message": message, "id": profile["id"]}

    def delete_profile(self, values) -> dict:
        profile_id = values.get("id") if isinstance(values, dict) else None
        with self._lock:
            profile = self._get(profile_id)
            if profile_id == self.active_id():
                raise ConflictError("This profile is in use; switch to another source first.")
            self._data["profiles"].remove(profile)
            self._save()
        return {"ok": True, "message": f"Profile {profile['name']} deleted."}

    def test(self, values, seconds: float = 12.0) -> dict:
        """Read a source for a few seconds and report what the rover would get from it."""
        if not isinstance(values, dict):
            raise ValidationError("Invalid request.")
        with self._lock:
            profile = dict(self._get(values.get("id")))
            position = dict(self._data["position"])
        if not self._test_lock.acquire(blocking=False):
            raise ConflictError("Another source test is running; try again in a moment.")
        try:
            sock, data = _open(profile, position)
            frames, found, received, count = rtcm.Frames(), rtcm.Summary(), 0, 0
            end = time.monotonic() + seconds
            try:
                sock.settimeout(1.0)
                while True:
                    received += len(data)
                    for payload in frames.feed(data):
                        count += 1
                        found.add(payload)
                    if time.monotonic() >= end:
                        break
                    try:
                        data = sock.recv(8192)
                    except TimeoutError:
                        data = b""
                        continue
                    if not data:
                        break
            except OSError as exc:
                raise SourceError(f"{target(profile)}: {exc}") from exc
            finally:
                sock.close()
        finally:
            self._test_lock.release()
        result = found.result()
        station = result["station"]
        fix = self.state.snapshot().get("fix") or {}
        rover = (
            (fix["lat"], fix["lon"], fix.get("alt_hae") or 0.0)
            if fix.get("lat") is not None and fix.get("lon") is not None
            else (position["lat"], position["lon"], position["hgt"])
        )
        baseline = (
            geo.distance(rover, (station["lat"], station["lon"], station["height"]))
            if station
            else None
        )
        checks = _checks(seconds, received, count, frames.crc_errors, result, baseline)
        levels = {c["level"] for c in checks}
        return {
            "profile": profile["name"],
            "target": target(profile),
            "seconds": seconds,
            "bytes": received,
            "frames": count,
            "crc_errors": frames.crc_errors,
            "messages": result["messages"],
            # The base's identity and antenna, never its position.
            "station_id": station["id"] if station else None,
            "antenna_height_m": station["antenna_height"] if station else None,
            "receiver": result["receiver"],
            "antenna": result["antenna"],
            "systems": result["systems"],
            "baseline_km": round(baseline / 1000, 2) if baseline is not None else None,
            "checks": checks,
            "verdict": "fail" if "fail" in levels else "warn" if "warn" in levels else "ok",
        }

    # ---- reading

    def _stream(self) -> dict:
        """str2str's newest status line (None without one) and when it was read."""
        result = self._run(
            ["journalctl", "-u", CORRECTIONS_UNIT, "-n", "20", "-o", "short-unix", "--no-pager"],
            timeout=10,
        )
        wall = self._wall()
        status = parse_stream_status(result.stdout, wall) if result.returncode == 0 else None
        return {
            "status": status,
            "read_at": wall,
            "error": "" if result.returncode == 0 else failure_text(result, "journalctl"),
        }

    def corrections(self) -> dict:
        """The stream status with its age brought up to now (the read is cached)."""
        cached = self._corrections.get()
        status = cached["status"]
        if status is not None:
            status = {
                **status,
                "age_s": round(status["age_s"] + (self._wall() - cached["read_at"]), 1),
            }
        return {"status": status, "error": cached["error"]}

    def fix(self) -> dict | None:
        """The newest epoch without its position."""
        fix = self.state.snapshot().get("fix")
        if not fix:
            return None
        keep = (
            "utc", "date", "quality", "quality_name", "sats_used", "hdop", "pdop", "vdop",
            "age", "station", "quality_since", "quality_since_start", "speed", "epe",
        )  # fmt: skip
        return {key: fix.get(key) for key in keep}

    def summary(self) -> dict:
        wall = self._wall()
        reader = self.reader
        return {
            "connected": reader.connected,
            "error": reader.error,
            "fix": self.fix(),
            "fix_age_s": round(wall - reader.last_epoch, 1) if reader.last_epoch else None,
            "cutover": self.cutover.public(wall) if self.cutover else None,
        }

    def state_view(self) -> dict:
        wall = self._wall()
        reader = self.reader
        snapshot = self.state.snapshot()
        stats = snapshot.get("stats") or {}
        scatter = stats.get("scatter") or {}
        return {
            "receiver": {
                "bridge": f"{reader.address[0]}:{reader.address[1]}",
                "connected": reader.connected,
                "error": reader.error,
                "rx_age_s": round(wall - reader.last_rx, 1) if reader.last_rx else None,
            },
            "fix": self.fix(),
            "fix_age_s": round(wall - reader.last_epoch, 1) if reader.last_epoch else None,
            "satellites": snapshot.get("sats", []),
            "stats": {
                "window_s": stats.get("window"),
                "epochs": stats.get("epochs", 0),
                "by_quality": stats.get("by_quality", {}),
                "fixed_pct": stats.get("fixed_pct"),
                # Scatter of the fixed epochs, in metres; never the mean position.
                "scatter": {
                    k: scatter.get(k) for k in ("n", "std_e", "std_n", "std_u", "drms", "max_h")
                }
                if scatter
                else None,
            },
            "source": self.sources(),
            "cutover": self.cutover.public(wall) if self.cutover else None,
            "rule": {
                "window_s": CUTOVER_WINDOW_S,
                "epochs": CUTOVER_EPOCHS,
                "max_age_s": CUTOVER_MAX_AGE_S,
            },
            "corrections": self.corrections(),
            "units": self._units.get(),
            "read_at": wall,
        }
