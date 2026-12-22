"""NetworkManager access through `nmcli -t` and `busctl`.

Every command goes through the injected runner (see runner.run_command).
Every mutation runs inside a NetworkManager checkpoint, so a change that cuts
the browser off is rolled back unless it is confirmed.
"""

from __future__ import annotations

import ipaddress
import json
import math
import re
import sys
import threading
import time
from collections.abc import Callable, Sequence

from .errors import CommandError, ConflictError, ValidationError
from .runner import CommandResult

Runner = Callable[..., CommandResult]

HIDDEN_DEVICE_TYPES = frozenset({"loopback", "wifi-p2p"})
CHECKPOINT_TIMEOUT = 90
# NetworkManager's own rollback timer runs this much longer than the panel's:
# the panel reverts first, including what checkpoints do not cover (settings
# of profiles that are not active), and NetworkManager's timer only fires if
# the panel is gone.
CHECKPOINT_GRACE = 15
# NM_CHECKPOINT_CREATE_FLAG: destroy-all (1) | delete-new-connections (2) | disconnect-new-devices (4)
CHECKPOINT_FLAGS = 7
MAX_DNS_SERVERS = 8

_NM_BUS = (
    "org.freedesktop.NetworkManager",
    "/org/freedesktop/NetworkManager",
    "org.freedesktop.NetworkManager",
)
_CHECKPOINT_PATH = re.compile(r"^/org/freedesktop/NetworkManager/Checkpoint/\d+$")
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_STATE = re.compile(r"^(\d+) \((.*)\)$")
_INDEXED_KEY = re.compile(r"^(.*)\[\d+\]$")

_DEVICE_FIELDS = (
    "GENERAL.DEVICE,GENERAL.TYPE,GENERAL.HWADDR,GENERAL.DRIVER,GENERAL.STATE,"
    "GENERAL.CONNECTION,GENERAL.CON-UUID,IP4.ADDRESS,IP4.GATEWAY,IP4.DNS,"
    "IP6.ADDRESS,IP6.GATEWAY,IP6.DNS"
)
_SCAN_FIELDS = ("IN-USE", "BSSID", "SSID", "CHAN", "FREQ", "SIGNAL", "SECURITY")
_ACTIVE_AP_FIELDS = ("DEVICE", "ACTIVE", "SSID", "SIGNAL")
_PROFILE_LIST_FIELDS = ("NAME", "UUID", "TYPE", "DEVICE", "AUTOCONNECT")
_WIFI_PROFILE_FIELDS = (
    "connection.uuid,connection.interface-name,802-11-wireless.ssid,"
    "802-11-wireless.mode,802-11-wireless.mac-address"
)
_IP_PROFILE_FIELDS = (
    "connection.uuid,connection.interface-name,connection.autoconnect,"
    "802-11-wireless.mode,802-11-wireless.mac-address,802-3-ethernet.mac-address,"
    "ipv4.method,ipv4.addresses,ipv4.gateway,ipv4.dns,ipv4.route-metric"
)
# Profile settings set_ipv4 and wifi_join change, restored on revert.
_IPV4_SETTINGS = ("ipv4.method", "ipv4.addresses", "ipv4.gateway", "ipv4.dns", "ipv4.route-metric",
                  "connection.autoconnect")
_BINDING_SETTINGS = ("connection.autoconnect", "connection.autoconnect-retries",
                     "802-11-wireless.mac-address", "connection.interface-name")
_LIST_SETTINGS = frozenset({"ipv4.addresses", "ipv4.dns"})
# Device type (nmcli GENERAL.TYPE) -> connection type, where the names differ.
_CONNECTION_TYPES = {"ethernet": "802-3-ethernet", "wifi": "802-11-wireless"}


# --------------------------------------------------------------------------
# nmcli terse output
# --------------------------------------------------------------------------

def split_terse(line: str) -> list[str]:
    """Split one tabular `nmcli -t` line: fields are separated by ':' and a
    literal ':' or '\\' inside a value is escaped with a backslash."""
    fields: list[str] = []
    current: list[str] = []
    chars = iter(line)
    for ch in chars:
        if ch == "\\":
            current.append(next(chars, "\\"))
        elif ch == ":":
            fields.append("".join(current))
            current = []
        else:
            current.append(ch)
    fields.append("".join(current))
    return fields


def parse_table(text: str, columns: Sequence[str]) -> list[dict[str, str]]:
    """Parse tabular terse output into one dict per line; malformed lines
    (wrong field count) are dropped."""
    rows = []
    for line in text.split("\n"):
        if not line:
            continue
        values = split_terse(line)
        if len(values) == len(columns):
            rows.append(dict(zip(columns, values, strict=False)))
    return rows


def parse_records(text: str) -> list[dict[str, list[str]]]:
    """Parse multiline terse output (`device show`, `connection show ID`).

    Each line is KEY:VALUE with the value NOT escaped (it is the rest of the
    line), records are separated by blank lines, and multi-valued properties
    appear as KEY[1], KEY[2], ... which are collected into one list."""
    records: list[dict[str, list[str]]] = []
    current: dict[str, list[str]] = {}
    for line in text.split("\n"):
        if not line:
            if current:
                records.append(current)
                current = {}
            continue
        key, sep, value = line.partition(":")
        if not sep:
            continue
        indexed = _INDEXED_KEY.match(key)
        if indexed:
            key = indexed.group(1)
        current.setdefault(key, []).append(value)
    if current:
        records.append(current)
    return records


def _first(record: dict[str, list[str]], key: str) -> str:
    values = record.get(key)
    return values[0] if values else ""


def _int(text: str, default: int = 0) -> int:
    match = re.match(r"-?\d+", text)
    return int(match.group()) if match else default


def _csv(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def _message(result: CommandResult, tool: str) -> str:
    text = " ".join((result.stderr or result.stdout).split())
    return text[:500] or f"{tool} exited with status {result.returncode}"


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------

def validate_uuid(value) -> str:
    if not isinstance(value, str) or not _UUID.match(value):
        raise ValidationError("Invalid profile UUID.")
    return value


def validate_ssid(value) -> str:
    if not isinstance(value, str):
        raise ValidationError("A network name (SSID) is required.")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError:
        raise ValidationError("The network name is not valid text.") from None
    if not 1 <= size <= 32:
        raise ValidationError("The network name (SSID) must be 1 to 32 bytes long.")
    if "\x00" in value:
        raise ValidationError("The network name must not contain NUL characters.")
    return value


def validate_passphrase(value) -> str:
    """Returns '' for "no passphrase", otherwise a valid WPA passphrase."""
    if value is None or value == "":
        return ""
    if not isinstance(value, str):
        raise ValidationError("The passphrase must be text.")
    if not 8 <= len(value) <= 63:
        raise ValidationError("The passphrase must be 8 to 63 characters long.")
    if any(not " " <= ch <= "~" for ch in value):
        raise ValidationError("The passphrase may only contain printable ASCII characters.")
    return value


def _ipv4(value, what: str) -> ipaddress.IPv4Address:
    if not isinstance(value, str):
        raise ValidationError(f"{what} must be an IPv4 address.")
    try:
        address = ipaddress.IPv4Address(value.strip())
    except ValueError:
        raise ValidationError(f"{what} is not a valid IPv4 address.") from None
    if address.is_unspecified or address.is_multicast or address.is_loopback or address.is_reserved:
        raise ValidationError(f"{what} is not a usable host address.")
    return address


def validate_ipv4_config(data) -> dict:
    """Validate and normalise the IPv4 form. Returns a dict with method,
    address ('a.b.c.d/n' or ''), gateway, dns (list), metric (int or None)
    and autoconnect."""
    if not isinstance(data, dict):
        raise ValidationError("Invalid IPv4 settings.")
    method = data.get("method")
    if method not in ("auto", "manual"):
        raise ValidationError("The method must be DHCP (auto) or static (manual).")
    autoconnect = data.get("autoconnect")
    if not isinstance(autoconnect, bool):
        raise ValidationError("Autoconnect must be on or off.")
    metric = data.get("metric")
    if metric == "":
        metric = None
    if metric is not None and (
        isinstance(metric, bool) or not isinstance(metric, int) or not 0 <= metric <= 0xFFFFFFFF
    ):
        raise ValidationError("The route metric must be a whole number between 0 and 4294967295, or blank.")

    config = {"method": method, "address": "", "gateway": "", "dns": [], "metric": metric, "autoconnect": autoconnect}
    if method == "auto":
        return config

    address = _ipv4(data.get("address"), "The address")
    prefix = data.get("prefix")
    if isinstance(prefix, bool) or not isinstance(prefix, int) or not 1 <= prefix <= 32:
        raise ValidationError("The prefix length must be a whole number between 1 and 32.")
    network = ipaddress.IPv4Interface(f"{address}/{prefix}").network
    if prefix <= 30 and address in (network.network_address, network.broadcast_address):
        raise ValidationError("The address is the network or broadcast address of its subnet.")
    config["address"] = f"{address}/{prefix}"

    gateway = data.get("gateway")
    if gateway not in (None, ""):
        gateway = _ipv4(gateway, "The gateway")
        if gateway == address:
            raise ValidationError("The gateway must differ from the interface address.")
        if prefix <= 30 and gateway not in network:
            raise ValidationError(f"The gateway is outside the subnet {network}.")
        config["gateway"] = str(gateway)

    dns = data.get("dns", [])
    if not isinstance(dns, list) or len(dns) > MAX_DNS_SERVERS:
        raise ValidationError(f"DNS servers must be a list of at most {MAX_DNS_SERVERS} IPv4 addresses.")
    config["dns"] = [str(_ipv4(server, "A DNS server")) for server in dns]
    return config


# --------------------------------------------------------------------------
# Checkpoints (lockout protection)
# --------------------------------------------------------------------------

def _start_timer(delay: float, callback: Callable[[], None]) -> Callable[[], None]:
    """Run `callback` after `delay` seconds; returns a function that cancels it."""
    timer = threading.Timer(max(0.0, delay), callback)
    timer.daemon = True
    timer.start()
    return timer.cancel


class CheckpointManager:
    """Runs one change at a time inside an NM checkpoint and tracks the
    pending confirmation. The panel rolls back when the window ends;
    NetworkManager's own timer (CHECKPOINT_GRACE later) is the fallback.

    A checkpoint only restores devices and the profiles active on them, so a
    change registers `on_revert` undos for profiles it edits and `on_confirm`
    actions for steps that cannot be undone (deleting an inactive profile)."""

    def __init__(self, runner: Runner, *, timeout: int = CHECKPOINT_TIMEOUT,
                 clock: Callable[[], float] = time.monotonic, lock=None,
                 schedule: Callable[[float, Callable[[], None]], Callable[[], None]] = _start_timer):
        self._runner = runner
        self.timeout = timeout
        self._clock = clock
        self._schedule = schedule
        self._lock = lock if lock is not None else threading.RLock()  # must be re-entrant
        self._record: dict | None = None
        # Optional callable returning a reason (str) why no change may start now.
        self.blocker: Callable[[], str | None] | None = None

    def _busctl(self, method: str, signature: str, *args: str) -> str:
        argv = ["busctl", "--json=short", "call", *_NM_BUS, method, signature, *args]
        result = self._runner(argv, input=None, timeout=30)
        if result.returncode != 0:
            raise CommandError(_message(result, "busctl"))
        return result.stdout

    def pending(self) -> dict | None:
        with self._lock:
            record = self._record
            if record is None:
                return None
            return {
                "description": record["description"],
                "state": record["state"],  # applying | pending | finishing
                "seconds_remaining": max(0, math.ceil(record["expires"] - self._clock())),
                "timeout": self.timeout,
            }

    def blocking_reason(self) -> str | None:
        with self._lock:
            if self._record is None:
                return None
            return "Another network change is pending; confirm or revert it first."

    def on_revert(self, undo: Callable[[], None]) -> None:
        """For use inside a change: `undo` runs before the checkpoint is rolled back."""
        with self._lock:
            self._record["undo"].append(undo)

    def on_confirm(self, action: Callable[[], None]) -> None:
        """For use inside a change: `action` runs once the change is confirmed."""
        with self._lock:
            self._record["commit"].append(action)

    def run(self, description: str, change: Callable[[], None]) -> dict:
        """Create a checkpoint, run `change`, and return the pending record.
        If `change` raises, roll back immediately and re-raise."""
        with self._lock:
            reason = self.blocking_reason() or (self.blocker() if self.blocker else None)
            if reason:
                raise ConflictError(reason)
            record = self._record = {
                "description": description, "state": "applying", "path": None,
                "expires": self._clock() + self.timeout, "undo": [], "commit": [], "cancel": None,
            }
        try:
            record["path"] = self._create()
        except BaseException:
            self._drop(record)
            raise
        try:
            change()
        except BaseException as exc:
            problems = self._roll_back(record)
            self._drop(record)
            if isinstance(exc, CommandError):
                raise CommandError(" ".join([str(exc), *(problems or ["The change was rolled back."])])) from exc
            raise
        with self._lock:
            remaining = record["expires"] - self._clock()
            if remaining > 0:
                record["state"] = "pending"
                record["cancel"] = self._schedule(remaining, lambda: self._expire(record))
                return self.pending()
        self._roll_back(record)
        self._drop(record)
        raise CommandError("The change took longer than the rollback window, so it has been reverted.")

    def confirm(self) -> None:
        """Keep the pending change (CheckpointDestroy), then run its on_confirm actions."""
        record = self._take()
        try:
            self._busctl("CheckpointDestroy", "o", record["path"])
        except BaseException as exc:
            # "does not exist": NetworkManager's own timer has rolled it back.
            if "does not exist" in str(exc) or not self._release(record):
                self._roll_back(record)
                self._drop(record)
                raise CommandError("The change is no longer pending: it has been reverted.") from exc
            raise
        self._drop(record)
        try:
            for action in record["commit"]:
                action()
        except CommandError as exc:
            raise CommandError(f"The change was kept, but finishing it failed: {exc}") from exc

    def revert(self) -> str:
        """Undo the pending change. Returns a warning (possibly empty) about
        what could not be restored."""
        record = self._take()
        problems = self._roll_back(record)
        self._drop(record)
        return " ".join(problems)

    def _take(self) -> dict:
        with self._lock:
            record = self._record
            if record is None:
                raise ConflictError("No network change is pending.")
            if record["state"] != "pending":
                raise ConflictError("The network change is still being applied."
                                    if record["state"] == "applying" else "The network change is being finished.")
            record["state"] = "finishing"
            return record

    def _release(self, record: dict) -> bool:
        """Make a record taken by _take pending again, unless its window has
        ended meanwhile (the timer skipped it). Returns whether it is pending."""
        with self._lock:
            if self._clock() >= record["expires"]:
                return False
            record["state"] = "pending"
            return True

    def _expire(self, record: dict) -> None:
        with self._lock:
            if self._record is not record or record["state"] != "pending":
                return  # finished meanwhile, or being finished (see _release)
            record["state"] = "finishing"
        problems = self._roll_back(record)
        self._drop(record)
        if problems:
            print(f"netpanel: automatic rollback of {record['description']!r}: {' '.join(problems)}",
                  file=sys.stderr)

    def _drop(self, record: dict) -> None:
        with self._lock:
            if self._record is record:
                self._record = None
            if record["cancel"]:
                record["cancel"]()

    def _create(self) -> str:
        try:
            reply = self._busctl("CheckpointCreate", "aouu", "0", str(self.timeout + CHECKPOINT_GRACE),
                                 str(CHECKPOINT_FLAGS))
        except CommandError as exc:
            raise CommandError(f"Could not create a rollback checkpoint, so nothing was changed: {exc}") from exc
        try:
            path = json.loads(reply)["data"][0]
        except (ValueError, LookupError, TypeError):
            path = None
        if not isinstance(path, str) or not _CHECKPOINT_PATH.match(path):
            raise CommandError("NetworkManager returned an unexpected checkpoint reply; nothing was changed.")
        return path

    def _roll_back(self, record: dict) -> list[str]:
        """Run the undos, then roll the checkpoint back (CheckpointRollback,
        reply `a{su}`: device path -> result, 0 = restored). Returns problems."""
        problems = []
        for undo in reversed(record["undo"]):
            try:
                undo()
            except CommandError as exc:
                problems.append(f"A saved profile could not be restored ({exc}).")
        try:
            reply = self._busctl("CheckpointRollback", "o", record["path"])
        except CommandError as exc:
            if "does not exist" not in str(exc):  # else NetworkManager already rolled it back
                problems.append(f"Rolling back failed ({exc}); NetworkManager reverts on its own "
                                f"within {self.timeout + CHECKPOINT_GRACE} s of the change.")
            return problems
        try:
            failed = [path for path, code in json.loads(reply)["data"][0].items() if code]
        except (ValueError, LookupError, TypeError, AttributeError):
            failed = []
        if failed:
            problems.append(f"NetworkManager could not fully restore {len(failed)} device(s).")
        return problems


# --------------------------------------------------------------------------
# NetworkManager operations
# --------------------------------------------------------------------------

class NetworkManager:
    def __init__(self, runner: Runner, *, lock=None, clock: Callable[[], float] = time.monotonic,
                 schedule: Callable[[float, Callable[[], None]], Callable[[], None]] = _start_timer):
        self._runner = runner
        self.checkpoints = CheckpointManager(runner, clock=clock, lock=lock, schedule=schedule)

    def _nmcli(self, *args: str, input: str | None = None, timeout: float = 20) -> str:
        result = self._runner(["nmcli", *args], input=input, timeout=timeout)
        if result.returncode != 0:
            raise CommandError(_message(result, "nmcli"))
        return result.stdout

    def _restore_on_revert(self, uuid: str, settings: Sequence[str]) -> None:
        """Inside a change: put `settings` of profile `uuid` back as they are
        now if the change is reverted. Checkpoints only restore active profiles."""
        listing = self._nmcli("-t", "-f", ",".join(("connection.uuid", *settings)), "connection", "show", "uuid", uuid)
        records = parse_records(listing)
        record = records[0] if records else {}
        args: list[str] = []
        for name in settings:
            value = _first(record, name)
            args += [name, ",".join(_csv(value)) if name in _LIST_SETTINGS else value]
        self.checkpoints.on_revert(lambda: self._nmcli("connection", "modify", "uuid", uuid, *args))

    # ---- queries ----------------------------------------------------------

    def devices(self) -> list[dict]:
        """Every device except loopback and wifi-p2p."""
        devices = []
        for record in parse_records(self._nmcli("-t", "-f", _DEVICE_FIELDS, "device", "show")):
            name = _first(record, "GENERAL.DEVICE")
            kind = _first(record, "GENERAL.TYPE")
            if not name or kind in HIDDEN_DEVICE_TYPES:
                continue
            state_text = _first(record, "GENERAL.STATE")
            state = _STATE.match(state_text)
            code, label = (int(state.group(1)), state.group(2)) if state else (0, state_text)
            devices.append({
                "name": name,
                "type": kind,
                "state": label,
                "state_code": code,
                # Unmanaged devices belong to access points and are read-only here.
                "managed": label != "unmanaged",
                "connection": _first(record, "GENERAL.CONNECTION"),
                "uuid": _first(record, "GENERAL.CON-UUID"),
                "mac": _first(record, "GENERAL.HWADDR"),
                "driver": _first(record, "GENERAL.DRIVER"),
                "ipv4": {
                    "addresses": record.get("IP4.ADDRESS", []),
                    "gateway": _first(record, "IP4.GATEWAY"),
                    "dns": record.get("IP4.DNS", []),
                },
                "ipv6": {
                    "addresses": record.get("IP6.ADDRESS", []),
                    "gateway": _first(record, "IP6.GATEWAY"),
                    "dns": record.get("IP6.DNS", []),
                },
                "wifi": {"ssid": "", "signal": None} if kind == "wifi" else None,
            })
        return devices

    def default_routes(self) -> list[dict]:
        """Kernel default routes, best (lowest metric) first."""
        result = self._runner(["ip", "-j", "route", "show", "default"], input=None, timeout=10)
        if result.returncode != 0:
            return []
        try:
            entries = json.loads(result.stdout or "[]")
        except ValueError:
            return []
        routes = [{
            "device": entry.get("dev", ""),
            "gateway": entry.get("gateway", ""),
            "metric": entry.get("metric", 0),
            "protocol": entry.get("protocol", ""),
            "source": entry.get("prefsrc", ""),
        } for entry in entries if isinstance(entry, dict)]
        routes.sort(key=lambda route: route["metric"])
        return routes

    def status(self) -> dict:
        devices = self.devices()
        stations = {d["name"]: d for d in devices if d["type"] == "wifi" and d["managed"]}
        if stations:
            try:
                listing = self._nmcli("-t", "-f", ",".join(_ACTIVE_AP_FIELDS),
                                      "device", "wifi", "list", "--rescan", "no")
            except CommandError:
                listing = ""
            for row in parse_table(listing, _ACTIVE_AP_FIELDS):
                device = stations.get(row["DEVICE"])
                if device and row["ACTIVE"] == "yes":
                    device["wifi"] = {"ssid": row["SSID"], "signal": _int(row["SIGNAL"])}
        return {
            "devices": devices,
            "routes": self.default_routes(),
            "pending": self.checkpoints.pending(),
        }

    def _device(self, name, *, wifi: bool = False) -> dict:
        """Resolve a user-supplied device name against the discovered,
        managed devices."""
        if not isinstance(name, str) or not name:
            raise ValidationError("A device name is required.")
        for device in self.devices():
            if device["name"] == name:
                if not device["managed"]:
                    raise ValidationError(f"{name} is not managed by NetworkManager and is read-only here.")
                if wifi and device["type"] != "wifi":
                    raise ValidationError(f"{name} is not a Wi-Fi device.")
                return device
        raise ValidationError("Unknown device.")

    def _profiles(self) -> list[dict[str, str]]:
        listing = self._nmcli("-t", "-f", ",".join(_PROFILE_LIST_FIELDS), "connection", "show")
        return parse_table(listing, _PROFILE_LIST_FIELDS)

    def _profile_details(self, fields: str, uuids: Sequence[str]) -> dict[str, dict[str, list[str]]]:
        """Settings of several profiles in one nmcli call, keyed by UUID."""
        if not uuids:
            return {}
        selectors = [arg for uuid in uuids for arg in ("uuid", uuid)]
        listing = self._nmcli("-t", "-f", fields, "connection", "show", *selectors)
        return {_first(record, "connection.uuid"): record for record in parse_records(listing)}

    def wifi_scan(self, device) -> dict:
        self._device(device, wifi=True)
        base = ("-t", "-f", ",".join(_SCAN_FIELDS), "device", "wifi", "list", "ifname", device, "--rescan")
        warning = ""
        try:
            listing = self._nmcli(*base, "yes", timeout=30)
        except CommandError as exc:
            warning = f"Could not rescan ({exc}); showing the last known results."
            listing = self._nmcli(*base, "no")
        best: dict[str, dict] = {}
        for row in parse_table(listing, _SCAN_FIELDS):
            ssid = row["SSID"]
            if not ssid:
                continue  # hidden network; joined by typing its name
            network = {
                "ssid": ssid,
                "in_use": row["IN-USE"] == "*",
                "signal": _int(row["SIGNAL"]),
                "security": "" if row["SECURITY"] == "--" else row["SECURITY"],
                "channel": _int(row["CHAN"]),
                "frequency": _int(row["FREQ"]),
                "bssid": row["BSSID"],
            }
            known = best.get(ssid)
            if known is None or (network["in_use"], network["signal"]) > (known["in_use"], known["signal"]):
                best[ssid] = network
        networks = sorted(best.values(), key=lambda n: (not n["in_use"], -n["signal"], n["ssid"]))
        return {"device": device, "networks": networks, "warning": warning}

    def saved_wifi(self) -> list[dict]:
        """Saved Wi-Fi client profiles (access-point profiles are left out)."""
        profiles = [p for p in self._profiles() if p["TYPE"] == "802-11-wireless"]
        details = self._profile_details(_WIFI_PROFILE_FIELDS, [p["UUID"] for p in profiles])
        saved = []
        for profile in profiles:
            detail = details.get(profile["UUID"], {})
            if _first(detail, "802-11-wireless.mode") == "ap":
                continue
            saved.append({
                "name": profile["NAME"],
                "uuid": profile["UUID"],
                "ssid": _first(detail, "802-11-wireless.ssid"),
                "device": profile["DEVICE"],  # non-empty while active
                "autoconnect": profile["AUTOCONNECT"] == "yes",
                "interface": _first(detail, "connection.interface-name"),
                "mac": _first(detail, "802-11-wireless.mac-address"),
            })
        return saved

    def _interface_profiles(self, device: dict) -> list[dict]:
        """Profiles that can run on `device`, with their IPv4 settings; the
        active one first."""
        kind = _CONNECTION_TYPES.get(device["type"], device["type"])
        candidates = [
            p for p in self._profiles()
            if p["UUID"] == device["uuid"] or (p["TYPE"] == kind and p["DEVICE"] in ("", device["name"]))
        ]
        details = self._profile_details(_IP_PROFILE_FIELDS, [p["UUID"] for p in candidates])
        mac = device["mac"].upper()
        profiles = []
        for candidate in candidates:
            detail = details.get(candidate["UUID"])
            if detail is None:
                continue
            active = candidate["UUID"] == device["uuid"]
            bound_mac = (_first(detail, "802-11-wireless.mac-address")
                         or _first(detail, "802-3-ethernet.mac-address")).upper()
            bound_name = _first(detail, "connection.interface-name")
            if not active and (
                _first(detail, "802-11-wireless.mode") == "ap"
                or bound_name not in ("", device["name"])
                or bound_mac not in ("", mac)
            ):
                continue
            addresses = _csv(_first(detail, "ipv4.addresses"))
            address, _, prefix = (addresses[0] if addresses else "").partition("/")
            metric = _int(_first(detail, "ipv4.route-metric"), -1)
            profiles.append({
                "name": candidate["NAME"],
                "uuid": candidate["UUID"],
                "active": active,
                "method": _first(detail, "ipv4.method"),
                "address": address,
                "prefix": _int(prefix, 24) if address else None,
                "extra_addresses": max(0, len(addresses) - 1),
                "gateway": _first(detail, "ipv4.gateway"),
                "dns": _csv(_first(detail, "ipv4.dns")),
                "metric": metric if metric >= 0 else None,
                "autoconnect": _first(detail, "connection.autoconnect") == "yes",
            })
        profiles.sort(key=lambda p: not p["active"])
        return profiles

    def interface(self, device) -> dict:
        return {"device": device, "profiles": self._interface_profiles(self._device(device))}

    # ---- mutations (always inside a checkpoint) ---------------------------

    def wifi_join(self, device, ssid, passphrase="", hidden=False) -> dict:
        self._device(device, wifi=True)
        ssid = validate_ssid(ssid)
        passphrase = validate_passphrase(passphrase)
        if not isinstance(hidden, bool):
            raise ValidationError("The hidden flag must be true or false.")

        def change() -> None:
            existing = {p["UUID"] for p in self._profiles()}
            args = ["--wait", "30"]
            if passphrase:
                args.append("--ask")  # nmcli then reads the passphrase from stdin
            args += ["device", "wifi", "connect", ssid, "ifname", device]
            if hidden:
                args += ["hidden", "yes"]
            self._nmcli(*args, input=passphrase + "\n" if passphrase else None, timeout=45)

            shown = parse_records(self._nmcli("-t", "-f", "GENERAL.HWADDR,GENERAL.CON-UUID",
                                              "device", "show", device))
            record = shown[0] if shown else {}
            uuid, mac = _first(record, "GENERAL.CON-UUID"), _first(record, "GENERAL.HWADDR")
            # Make sure the active profile really is the network asked for
            # before rebinding it.
            joined = self._profile_details("connection.uuid,802-11-wireless.ssid", [uuid] if uuid else [])
            if not mac or _first(joined.get(uuid, {}), "802-11-wireless.ssid") != ssid:
                raise CommandError(f"{device} did not end up connected to the requested network.")
            if uuid in existing:  # a new profile is deleted by the rollback itself
                self._restore_on_revert(uuid, _BINDING_SETTINGS)
            self._nmcli("connection", "modify", "uuid", uuid,
                        "connection.autoconnect", "yes",
                        "connection.autoconnect-retries", "0",
                        "802-11-wireless.mac-address", mac,
                        "connection.interface-name", "")

        return self.checkpoints.run(f"Join Wi-Fi network \u201c{ssid}\u201d on {device}", change)

    def wifi_forget(self, uuid) -> dict:
        uuid = validate_uuid(uuid)
        profile = next((p for p in self.saved_wifi() if p["uuid"] == uuid), None)
        if profile is None:
            raise ValidationError("Unknown Wi-Fi profile.")

        def delete() -> None:
            self._nmcli("connection", "delete", "uuid", uuid)

        def defer() -> None:
            # Inactive: no checkpoint can bring it back, and deleting it changes
            # nothing on the network, so it is deleted once the change is confirmed.
            self.checkpoints.on_confirm(delete)

        # Forgetting the active profile disconnects, so that happens inside the
        # checkpoint, whose rollback restores the profile.
        return self.checkpoints.run(f"Forget Wi-Fi network \u201c{profile['name']}\u201d",
                                    delete if profile["device"] else defer)

    def set_ipv4(self, device, uuid, settings) -> dict:
        dev = self._device(device)
        uuid = validate_uuid(uuid)
        config = validate_ipv4_config(settings)
        if all(p["uuid"] != uuid for p in self._interface_profiles(dev)):
            raise ValidationError("That profile does not belong to this device.")

        # In DHCP mode address, gateway and DNS are '' which resets them.
        args = ["connection", "modify", "uuid", uuid,
                "ipv4.method", config["method"],
                "ipv4.addresses", config["address"],
                "ipv4.gateway", config["gateway"],
                "ipv4.dns", ",".join(config["dns"]),
                "ipv4.route-metric", "" if config["metric"] is None else str(config["metric"]),
                "connection.autoconnect", "yes" if config["autoconnect"] else "no"]

        def change() -> None:
            self._restore_on_revert(uuid, _IPV4_SETTINGS)
            self._nmcli(*args)
            if uuid != dev["uuid"]:
                return  # not active: takes effect when the profile is next activated
            try:
                self._nmcli("device", "reapply", device)
            except CommandError:
                self._nmcli("--wait", "30", "connection", "up", "uuid", uuid, "ifname", device, timeout=45)

        return self.checkpoints.run(f"IPv4 settings of {device}", change)

    def device_connect(self, device) -> dict:
        self._device(device)
        return self.checkpoints.run(
            f"Connect {device}",
            lambda: self._nmcli("--wait", "30", "device", "connect", device, timeout=45),
        )

    def device_disconnect(self, device) -> dict:
        self._device(device)
        return self.checkpoints.run(
            f"Disconnect {device}",
            lambda: self._nmcli("device", "disconnect", device),
        )
