"""HaLow access point: real radio metrics, LAN relay health and association events.

The Morse driver reports placeholder 5 GHz numbers through nl80211 (VHT-MCS 7,
160 MHz, 650 Mbit/s, signal 0 dBm, 5640 MHz), so none of `iw`'s link numbers
are used. The sources, as checked on this AP (firmware rel_mm6108_2_2_2):

* `hostapd_cli_s1g all_sta`: per-station traffic, connected/inactive time and
  `signal`, the driver's RSSI of the station's received frames. It reads 0
  when the driver has no reading (seen for one station) and is then shown as n/a.
* `morse_cli stats -j`: chip-wide TX MCS histogram, retry table, noise, FCS
  failures, beacon counters and chip temperature.
* `morse_cli channel`: operating frequency and widths.
* debugfs `morse/mmrc_table_csv`: the rate controller's per-station TX
  attempts and successes per MCS.
* `iw station dump`: only mac80211's per-station TX retry/failure counters,
  which it derives from the firmware's TX status reports.

Nothing on this firmware reports the MCS of received frames.
"""

from __future__ import annotations

import csv
import io
import ipaddress
import json
import re
import threading
import time

from .runner import run_command

IFACE = "halow0"
BRIDGE = "br-ap"
OFFER_TABLE = "4737"            # netpanel.ap: rule priority and table for relayed DHCP offers
AP_UNIT = f"netpanel-ap@{IFACE}.service"
RELAY_UNIT = "netpanel-relay.service"
HOSTAPD_CLI = "/usr/local/sbin/hostapd_cli_s1g"
MORSE_CLI = "/usr/local/bin/morse_cli"
CTRL_DIR = "/run/netpanel/hostapd"
RUN_DIR = "/run/netpanel"
DEBUGFS = "/sys/kernel/debug/ieee80211"

SAMPLE_INTERVAL_S = 4           # a snapshot younger than this is reused
WINDOW_S = 60                   # counter deltas cover about this much time
MIN_WINDOW_S = 8
HISTORY_S = 600
EVENT_LIMIT = 20

_MAC = re.compile(r"^[0-9a-f]{2}(?::[0-9a-f]{2}){5}$", re.I)


def _read_text(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as source:
        return source.read()


def _int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _number(value) -> int | float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    try:
        return float(value) if "." in str(value) else int(value)
    except (TypeError, ValueError):
        return None


def _numbers(value) -> list[int]:
    """A morse_cli histogram: a JSON number or a string of space-separated numbers."""
    if isinstance(value, int) and not isinstance(value, bool):
        return [value]
    if not isinstance(value, str):
        return []
    numbers = [_int(part) for part in value.split()]
    return [] if None in numbers else numbers


# ---------------------------------------------------------------- parsers


def parse_kv(text: str) -> dict[str, str]:
    """`key=value` lines (hostapd_cli status)."""
    return dict(line.strip().split("=", 1) for line in text.splitlines() if "=" in line)


def parse_all_sta(text: str) -> list[dict]:
    """`hostapd_cli all_sta`: a MAC line followed by its key=value lines."""
    blocks: list[dict[str, str]] = []
    for line in text.splitlines():
        line = line.strip()
        if _MAC.match(line):
            blocks.append({"mac": line.lower()})
        elif blocks and "=" in line:
            key, _, value = line.partition("=")
            blocks[-1].setdefault(key, value)
    stations = []
    for raw in blocks:
        signal = _int(raw.get("signal"))
        stations.append({
            "mac": raw["mac"],
            "aid": _int(raw.get("aid")),
            "authorized": "[AUTHORIZED]" in raw.get("flags", ""),
            "rssi_dbm": signal if signal else None,     # 0: the driver has no reading
            "connected_s": _int(raw.get("connected_time")),
            "inactive_ms": _int(raw.get("inactive_msec")),
            "rx_bytes": _int(raw.get("rx_bytes")),
            "tx_bytes": _int(raw.get("tx_bytes")),
            "rx_packets": _int(raw.get("rx_packets")),
            "tx_packets": _int(raw.get("tx_packets")),
        })
    return stations


_STATS = {
    "uptime_us": "System uptime (usec)",
    "tx_total": "TX Total",
    "tx_ack_timeout": "TX ACK timeout",
    "tx_lifetime_expired": "TX lifetime expired",
    "rx_total": "RX total",
    "rx_fcs_ok": "RX pass FCS",
    "rx_fcs_fail": "RX MPDUs with FCS fail",
    "beacons_tx": "Beacons TX",
    "beacons_expired": "Beacons TX lifetime expired",
    "noise_dbm": "Noise (dBm)",
    "temperature_c": "Temperature (C)",
    "frequency_hz": "Current RF frequency (Hz)",
    "bw_mhz": "Current Operating BW (MHz)",
    "primary_bw_mhz": "Current Primary Channel BW (MHz)",
}
COUNTERS = ("tx_total", "tx_ack_timeout", "tx_lifetime_expired", "rx_total", "rx_fcs_ok", "rx_fcs_fail",
            "beacons_tx", "beacons_expired")


def parse_morse_stats(text: str) -> dict:
    """`morse_cli -i <iface> stats -j`. Raises ValueError if it is not that."""
    data = json.loads(text)
    if not isinstance(data, dict) or "TX MCS" not in data:
        raise ValueError("not morse_cli statistics")
    stats = {key: _number(data.get(label)) for key, label in _STATS.items()}
    stats["tx_mcs"] = _numbers(data.get("TX MCS"))
    rows = [row for row in data.get("Retry table") or [] if isinstance(row, dict)]
    retries = {_int(row.get("Retry")): _int(row.get("Count")) or 0 for row in rows}
    retries.pop(None, None)
    stats["retries"] = [retries.get(index, 0) for index in range(max(retries) + 1)] if retries else []
    return stats


def parse_channel(text: str) -> dict | None:
    """`morse_cli -i <iface> channel`."""
    fields = {
        "frequency_khz": r"Operating Frequency:\s*(\d+)\s*kHz",
        "bw_mhz": r"Operating BW:\s*(\d+)\s*MHz",
        "primary_bw_mhz": r"Primary BW:\s*(\d+)\s*MHz",
        "primary_index": r"Primary Channel Index:\s*(\d+)",
    }
    found = {key: re.search(pattern, text) for key, pattern in fields.items()}
    if not found["frequency_khz"]:
        return None
    channel = {key: int(match.group(1)) if match else None for key, match in found.items()}
    channel["frequency_mhz"] = channel.pop("frequency_khz") / 1000
    return channel


def parse_mmrc_csv(text: str) -> dict[str, list[list[int]]]:
    """debugfs morse/mmrc_table_csv -> {mac: [[successes, attempts] per MCS]},
    summed over bandwidths and guard intervals."""
    stations: dict[str, list[list[int]]] = {}
    for row in csv.DictReader(io.StringIO(text)):
        mac = (row.get("mac_address") or "").lower()
        mcs = _int((row.get("mcs") or "").removeprefix("MCS"))
        success, attempts = _int(row.get("total_success")), _int(row.get("total_attempts"))
        if not _MAC.match(mac) or mcs is None or not 0 <= mcs < 16 or success is None or attempts is None:
            continue
        table = stations.setdefault(mac, [])
        while len(table) <= mcs:
            table.append([0, 0])
        table[mcs][0] += success
        table[mcs][1] += attempts
    return stations


def parse_iw_counters(text: str) -> dict[str, dict]:
    """The TX retry/failure counters from `iw dev <iface> station dump`; its
    rate, signal and frequency lines are placeholders and are ignored."""
    stations: dict[str, dict] = {}
    current = None
    for line in text.splitlines():
        match = re.match(r"Station ([0-9a-fA-F:]{17})", line)
        if match:
            current = stations[match.group(1).lower()] = {"tx_retries": None, "tx_failed": None}
            continue
        key, _, value = line.strip().partition(":")
        if current is not None and key in ("tx retries", "tx failed"):
            current[key.replace(" ", "_")] = _int(value.strip())
    return stations


_EVENT_PATTERNS = (
    (re.compile(r"AP-STA-CONNECTED (\S+)"), "connected"),
    (re.compile(r"AP-STA-DISCONNECTED (\S+)"), "disconnected"),
    (re.compile(r"STA (\S+) IEEE 802\.11: associated"), "associated"),
    (re.compile(r"STA (\S+) IEEE 802\.11: (?:disassociated|deauthenticated)"), "left"),
    (re.compile(r"\bAP-ENABLED\b()"), "ap-enabled"),
    (re.compile(r"\bAP-DISABLED\b()"), "ap-disabled"),
)


def parse_ap_events(text: str, limit: int = EVENT_LIMIT) -> list[dict]:
    """Association events from `journalctl -o json` of the AP unit, newest
    first. hostapd logs each line twice (stdout and syslog); only the stdout
    copy, which also carries the AP-* events, is used."""
    events = []
    for line in text.splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        message = entry.get("MESSAGE") if isinstance(entry, dict) else None
        if not isinstance(message, str) or entry.get("SYSLOG_IDENTIFIER") == "hostapd_s1g":
            continue
        at = _int(entry.get("__REALTIME_TIMESTAMP"))
        kind = mac = ""
        if entry.get("SYSLOG_IDENTIFIER") == "systemd":
            if message.startswith("Started "):
                kind = "service-started"
            elif message.startswith("Stopped "):
                kind = "service-stopped"
            elif "Failed with result" in message:
                kind = "service-failed"
        else:
            for pattern, name in _EVENT_PATTERNS:
                match = pattern.search(message)
                if match:
                    kind, mac = name, match.group(1).lower()
                    break
        if kind:
            if kind.startswith("service-"):
                text_part = message.split(" - ", 1)[0]       # "Started netpanel-ap@halow0.service"
            else:
                text_part = message.split(": ", 1)[1] if message.startswith(f"{IFACE}: ") else message
            events.append({"at": at / 1e6 if at else None, "kind": kind, "mac": mac, "text": text_part})
    return events[::-1][:limit]


# ---------------------------------------------------------------- deltas


def counter_delta(current, base):
    """Element-wise current - base for counters (numbers or nested lists of
    them). None if a counter went backwards (reset) or the shapes differ."""
    if isinstance(current, list) and isinstance(base, list):
        if len(current) < len(base):
            return None
        padded = base + [0 if not isinstance(item, list) else [0] * len(item) for item in current[len(base):]]
        parts = [counter_delta(c, b) for c, b in zip(current, padded, strict=False)]
        return None if any(part is None for part in parts) else parts
    if isinstance(current, (int, float)) and isinstance(base, (int, float)):
        return current - base if current >= base else None
    return None


# ---------------------------------------------------------------- relay health


def _json_list(text: str) -> list:
    try:
        value = json.loads(text or "[]")
    except ValueError:
        return []
    return value if isinstance(value, list) else []


def relay_state(read=_read_text) -> dict:
    """What the relay runs on, {"uplink", "address"}; {} while it has no uplink."""
    try:
        state = json.loads(read(f"{RUN_DIR}/relay.json"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def station_addresses(neighbours: list, relay_address: str) -> dict[str, str]:
    """MAC -> IPv4 address of the stations in the bridge's neighbour table. Like the relay, only the
    uplink's network counts: a controller answers over the radio for its end of the cable between the
    two controllers as well (10.73.56.0/30), and that address is not reached through this board."""
    try:
        network = ipaddress.ip_network(relay_address, strict=False)
    except ValueError:                  # no uplink yet
        network = ipaddress.ip_network("0.0.0.0/0")
    return {entry["lladdr"].lower(): entry["dst"] for entry in neighbours
            if entry.get("lladdr") and entry.get("dst") and "FAILED" not in (entry.get("state") or [])
            and ipaddress.ip_address(entry["dst"]) in network}


def evaluate_relay(*, active: bool, state: dict, rules: list, offer_routes: list, helper: bool,
                   proxy_arp: str, forwarding: str, host_routes: list, proxies: list,
                   clients: list[dict]) -> dict:
    """Health of the relay from what the system shows; `clients` are the
    associated stations with the IPv4 address the bridge sees for them."""
    uplink = state.get("uplink", "")
    rule = any(str(r.get("priority")) == OFFER_TABLE and str(r.get("table")) == OFFER_TABLE for r in rules)
    offer = any(r.get("dev") == BRIDGE for r in offer_routes)
    routed = {r.get("dst") for r in host_routes}
    proxied = {(p.get("dst"), p.get("dev")) for p in proxies}
    checks = [
        {"label": f"{RELAY_UNIT} running", "ok": active, "detail": "" if active else "inactive"},
        {"label": "Uplink", "ok": bool(uplink),
         "detail": f"{uplink} ({state.get('address', '')})" if uplink else "no uplink with an IPv4 address"},
        {"label": "dhcp-helper (DHCP relay)", "ok": helper, "detail": "" if helper else "not running"},
        {"label": f"Policy rule pref {OFFER_TABLE} (DHCP offers into {BRIDGE})", "ok": rule,
         "detail": "" if rule else "missing"},
        {"label": f"Table {OFFER_TABLE} route via {BRIDGE}", "ok": offer, "detail": "" if offer else "missing"},
        {"label": f"Proxy ARP on {BRIDGE}", "ok": proxy_arp == "1", "detail": "" if proxy_arp == "1" else "off"},
        {"label": "IPv4 forwarding", "ok": forwarding == "1", "detail": "" if forwarding == "1" else "off"},
    ]
    rows, missing = [], []
    for client in clients:
        ip = client.get("ip")
        if not ip:
            rows.append({**client, "route": False, "proxy": False})
            missing.append(f"{client['mac']} has no IPv4 address on {BRIDGE} yet")
            continue
        row = {**client, "route": ip in routed, "proxy": (ip, uplink) in proxied}
        rows.append(row)
        if not row["route"]:
            missing.append(f"no /32 route for {ip}")
        if not row["proxy"]:
            missing.append(f"no proxy ARP entry for {ip} on {uplink or 'the uplink'}")
    failed = [check for check in checks if not check["ok"]]
    if failed:
        badge = {"kind": "error", "label": "broken",
                 "reason": "; ".join(f"{c['label']}: {c['detail']}" for c in failed)}
    elif missing:
        badge = {"kind": "warn", "label": "incomplete", "reason": "; ".join(missing)}
    else:
        badge = {"kind": "ok", "label": "relaying",
                 "reason": f"{len(rows)} client(s) routed and proxied on {uplink}"}
    return {"uplink": uplink, "address": state.get("address", ""), "checks": checks, "clients": rows,
            "proxy_entries": sorted(p.get("dst", "") for p in proxies if p.get("dev") == uplink),
            "host_routes": sorted(dst for dst in routed if dst), "badge": badge}


# ---------------------------------------------------------------- monitor


class HalowMonitor:
    """Samples the AP at most every SAMPLE_INTERVAL_S and keeps a short
    history so that counters can be shown as deltas over about WINDOW_S."""

    def __init__(self, runner=run_command, *, config_path: str = "", names=dict,
                 read=None, clock=time.monotonic, wall=time.time):
        self._run = runner
        self._read = read or _read_text
        self._clock = clock
        self._wall = wall
        self.config_path = config_path
        self.names = names                 # returns IPv4 address -> device name; leases change
        self._lock = threading.Lock()
        self._history: list[tuple[float, dict]] = []
        self._cached: tuple[float, dict] | None = None

    def status(self) -> dict:
        with self._lock:
            now = self._clock()
            if self._cached and now - self._cached[0] < SAMPLE_INTERVAL_S:
                return self._cached[1]
            result = self._sample(now)
            self._cached = (now, result)
            return result

    # ---- helpers

    def _out(self, argv: list[str], timeout: float = 5) -> str:
        result = self._run(argv, timeout=timeout)
        return result.stdout if result.returncode == 0 else ""

    def _file(self, path: str) -> str:
        try:
            return self._read(path)
        except OSError:
            return ""

    def _tx_power(self) -> int | None:
        try:
            value = json.loads(self._file(self.config_path) or "{}").get("tx_power")
        except (ValueError, AttributeError):
            return None
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def _baseline(self, now: float) -> tuple[float, dict] | None:
        old = [entry for entry in self._history if now - entry[0] >= MIN_WINDOW_S]
        if not old:
            return None
        settled = [entry for entry in old if now - entry[0] >= WINDOW_S]
        return settled[-1] if settled else old[0]

    def _relay(self, stations: list[dict], state: dict) -> dict:
        pid = self._file(f"{RUN_DIR}/dhcp-helper.pid").strip()
        helper = pid.isdigit() and self._file(f"/proc/{pid}/comm").strip() == "dhcp-helper"
        return evaluate_relay(
            active=self._run(["systemctl", "is-active", "--quiet", RELAY_UNIT], timeout=5).returncode == 0,
            state=state,
            rules=_json_list(self._out(["ip", "-j", "-4", "rule", "show"])),
            offer_routes=_json_list(self._out(["ip", "-j", "-4", "route", "show", "table", OFFER_TABLE])),
            helper=helper,
            proxy_arp=self._file(f"/proc/sys/net/ipv4/conf/{BRIDGE}/proxy_arp").strip(),
            forwarding=self._file("/proc/sys/net/ipv4/ip_forward").strip(),
            host_routes=_json_list(self._out(["ip", "-j", "-4", "route", "show", "dev", BRIDGE])),
            proxies=_json_list(self._out(["ip", "-j", "-4", "neigh", "show", "proxy"])),
            clients=[{"mac": s["mac"], "ip": s["ip"], "name": s["name"]} for s in stations],
        )

    def _sample(self, now: float) -> dict:
        status = parse_kv(self._out([HOSTAPD_CLI, "-p", CTRL_DIR, "-i", IFACE, "status"]))
        stations = parse_all_sta(self._out([HOSTAPD_CLI, "-p", CTRL_DIR, "-i", IFACE, "all_sta"]))
        errors = []
        try:
            stats = parse_morse_stats(self._out([MORSE_CLI, "-i", IFACE, "stats", "-j"], timeout=10))
        except ValueError:
            stats = None
            errors.append("morse_cli stats could not be read.")
        channel = parse_channel(self._out([MORSE_CLI, "-i", IFACE, "channel"]))
        phy = status.get("phy", "")
        mmrc = {}
        if re.fullmatch(r"phy\d+", phy):
            mmrc = parse_mmrc_csv(self._file(f"{DEBUGFS}/{phy}/morse/mmrc_table_csv"))
        counters = parse_iw_counters(self._out(["iw", "dev", IFACE, "station", "dump"]))
        state = relay_state(self._read)
        addresses = station_addresses(_json_list(self._out(["ip", "-j", "-4", "neigh", "show", "dev", BRIDGE])),
                                      state.get("address", ""))
        names = self.names()
        for station in stations:
            station["ip"] = addresses.get(station["mac"], "")
            station["name"] = names.get(station["ip"], "")
            station.update(counters.get(station["mac"], {"tx_retries": None, "tx_failed": None}))
            station["tx_mcs_total"] = mmrc.get(station["mac"], [])

        sample = {"stations": {s["mac"]: s for s in stations}}
        if stats:
            sample.update({key: stats[key] for key in COUNTERS}, tx_mcs=stats["tx_mcs"], retries=stats["retries"])
        base_entry = self._baseline(now)
        window = now - base_entry[0] if base_entry else None
        base = base_entry[1] if base_entry else {}

        def delta(key):
            if window is None or key not in sample or key not in base:
                return None
            return counter_delta(sample[key], base[key])

        for station in stations:
            before = base.get("stations", {}).get(station["mac"])
            same = (window is not None and before is not None and station["connected_s"] is not None
                    and before["connected_s"] is not None and station["connected_s"] >= before["connected_s"])
            for key in ("tx_retries", "tx_failed"):
                station[key + "_window"] = counter_delta(station[key], before[key]) if same else None
            station["tx_mcs_window"] = counter_delta(station["tx_mcs_total"], before["tx_mcs_total"]) if same else None
            for key in ("rx", "tx"):
                moved = counter_delta(station[key + "_bytes"], before[key + "_bytes"]) if same else None
                station[key + "_bps"] = round(moved * 8 / window) if moved is not None else None

        self._history.append((now, sample))
        self._history = [entry for entry in self._history if now - entry[0] <= HISTORY_S]

        running = status.get("state") == "ENABLED"
        relay = self._relay(stations, state)
        if not status:
            badge = {"kind": "error", "label": "down", "reason": f"hostapd on {IFACE} does not answer ({AP_UNIT})."}
        elif not running:
            badge = {"kind": "error", "label": status.get("state", "?").lower(),
                     "reason": f"hostapd state is {status.get('state', 'unknown')}, not ENABLED."}
        elif not stations:
            badge = {"kind": "warn", "label": "no stations", "reason": "Broadcasting, but no station is associated."}
        elif relay["badge"]["kind"] != "ok":
            badge = {"kind": "warn", "label": "relay " + relay["badge"]["label"], "reason": relay["badge"]["reason"]}
        else:
            names = ", ".join(s["name"] or s["mac"] for s in stations)
            badge = {"kind": "ok", "label": "serving", "reason": f"{len(stations)} station(s): {names}."}
        if stats is None and badge["kind"] == "ok":
            badge = {"kind": "warn", "label": "no radio stats", "reason": errors[0]}

        return {
            "available": True,
            "error": " ".join(errors),
            "sampled_at": self._wall(),
            "window_s": round(window, 1) if window is not None else None,
            "badge": badge,
            "ap": {"state": status.get("state", ""), "running": running, "ssid": status.get("ssid[0]", ""),
                   "bssid": status.get("bssid[0]", ""), "unit": AP_UNIT},
            "channel": channel,
            "tx_power_dbm": self._tx_power(),
            "radio": {key: stats[key] for key in ("noise_dbm", "temperature_c", "uptime_us")} if stats else None,
            "tx_mcs": {"total": stats["tx_mcs"], "window": delta("tx_mcs")} if stats else None,
            "retries": {"total": stats["retries"], "window": delta("retries")} if stats else None,
            "counters": {key: {"total": stats[key], "window": delta(key)} for key in COUNTERS} if stats else None,
            "stations": stations,
            "relay": relay,
            "events": parse_ap_events(self._out(["journalctl", "--unit", AP_UNIT, "--lines", "400", "--no-pager",
                                                 "--output", "json", "--output-fields",
                                                 "MESSAGE,SYSLOG_IDENTIFIER"], timeout=10)),
        }
