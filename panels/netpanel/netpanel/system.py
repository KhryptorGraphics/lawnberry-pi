"""System health and the uplink, for the Overview."""

from __future__ import annotations

import glob
import os
import re

from . import sitefile

UPLINK_DEVICE = "wlan0"
#: The access points' own static addresses on the house LAN: property A's (docs/halow-topology.md),
#: elsewhere the site file's PI_ACCESS_POINT and ALTA_ACCESS_POINT.
ACCESS_POINTS = {"PI_ACCESS_POINT": "192.168.1.36", "ALTA_ACCESS_POINT": "192.168.1.16"}

TEMP_WARN_C, TEMP_ERROR_C = 70, 80
LOAD_WARN, LOAD_ERROR = 1.5, 3.0  # 1-minute load per CPU
MEM_WARN, MEM_ERROR = 15, 5  # available memory, percent
DISK_WARN, DISK_ERROR = 85, 95  # used, percent
_RANK = {"ok": 0, "": 0, "warn": 1, "error": 2}


def _read_text(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as source:
        return source.read()


def _level(value: float, warn: float, error: float, higher_is_worse: bool = True) -> str:
    if not higher_is_worse:
        value, warn, error = -value, -warn, -error
    return "error" if value >= error else "warn" if value >= warn else "ok"


def worst(badges: list[dict]) -> str:
    return max((b["kind"] for b in badges), key=lambda kind: _RANK.get(kind, 0), default="ok")


def health(read=_read_text, statvfs=os.statvfs, zones=None, cpu_count=None) -> dict:
    """CPU temperature, load, memory, disk and uptime, each with a level."""
    items = {}
    temps = []
    for zone in zones if zones is not None else sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        try:
            kind = read(f"{zone}/type").strip()
            temps.append((kind, int(read(f"{zone}/temp").strip()) / 1000))
        except (OSError, ValueError):
            continue
    cpu = [t for kind, t in temps if "cpu" in kind] or [t for _, t in temps]
    if cpu:
        hottest = max(cpu)
        zones = [{"name": kind.removesuffix("_thermal_zone"), "c": round(t, 1)} for kind, t in temps]
        items["temperature"] = {
            "value": round(hottest, 1),
            "level": _level(hottest, TEMP_WARN_C, TEMP_ERROR_C),
            "zones": zones,
        }
    try:
        one, five, fifteen = (float(x) for x in read("/proc/loadavg").split()[:3])
        cpus = cpu_count or os.cpu_count() or 1
        items["load"] = {
            "value": [one, five, fifteen],
            "cpus": cpus,
            "level": _level(one / cpus, LOAD_WARN, LOAD_ERROR),
        }
    except (OSError, ValueError):
        pass
    try:
        meminfo = {
            key: int(value.split()[0])
            for key, _, value in (line.partition(":") for line in read("/proc/meminfo").splitlines())
            if value.strip()
        }
        total, available = meminfo["MemTotal"], meminfo["MemAvailable"]
        percent = 100 * available / total
        items["memory"] = {
            "total_mb": total // 1024,
            "available_mb": available // 1024,
            "available_pct": round(percent),
            "level": _level(percent, MEM_WARN, MEM_ERROR, False),
        }
    except (OSError, ValueError, KeyError, ZeroDivisionError):
        pass
    try:
        fs = statvfs("/")
        total, free = fs.f_blocks * fs.f_frsize, fs.f_bavail * fs.f_frsize
        used = 100 * (total - free) / total
        items["disk"] = {
            "total_gb": round(total / 1e9, 1),
            "free_gb": round(free / 1e9, 1),
            "used_pct": round(used),
            "level": _level(used, DISK_WARN, DISK_ERROR),
        }
    except (OSError, ZeroDivisionError):
        pass
    try:
        items["uptime_s"] = int(float(read("/proc/uptime").split()[0]))
    except (OSError, ValueError, IndexError):
        pass

    problems = []
    names = {"temperature": "CPU temperature", "load": "Load", "memory": "Available memory", "disk": "Disk"}
    for key, name in names.items():
        if key not in items:
            problems.append(("warn", f"{name} could not be read"))
        elif items[key]["level"] != "ok":
            problems.append(
                (
                    items[key]["level"],
                    {
                        "temperature": lambda i: f"CPU at {i['value']} °C",
                        "load": lambda i: f"load {i['value'][0]:.2f} on {i['cpus']} CPUs",
                        "memory": lambda i: f"only {i['available_pct']} % memory available",
                        "disk": lambda i: f"disk {i['used_pct']} % full",
                    }[key](items[key]),
                )
            )
    kind = worst([{"kind": level} for level, _ in problems])
    reason = "; ".join(text for _, text in problems) or "Temperature, load, memory and disk are normal."
    items["badge"] = {
        "kind": kind,
        "label": {"ok": "healthy", "warn": "check", "error": "critical"}[kind],
        "reason": reason,
    }
    return items


def parse_iw_link(text: str) -> dict:
    """`iw dev <wifi> link` of an ordinary (non-HaLow) Wi-Fi station."""
    link = {}
    for key, pattern, convert in (
        ("bssid", r"Connected to ([0-9a-f:]{17})", str),
        ("ssid", r"SSID: (.*)", str),
        ("freq_mhz", r"freq: ([\d.]+)", float),
        ("signal_dbm", r"signal: (-?\d+) dBm", int),
        ("rx_bitrate", r"rx bitrate: ([\d.]+ MBit/s)", str),
        ("tx_bitrate", r"tx bitrate: ([\d.]+ MBit/s)", str),
    ):
        match = re.search(pattern, text)
        if match:
            link[key] = convert(match.group(1).strip())
    return link


def expected_uplink(site: dict[str, str]) -> dict:
    """What this board's uplink should be: the house Wi-Fi (LAN_SSID; "" is not judged) and the
    addresses of the access points, one of which is this board's own."""
    return {"ssid": site.get("LAN_SSID", ""),
            "addresses": [sitefile.access_point_address(site, key, built_in)
                          for key, built_in in ACCESS_POINTS.items()]}


def uplink(device: dict | None, routes: list[dict], profile: dict | None, link: dict, gateway: dict | None,
           expected: dict) -> dict:
    """The uplink against `expected` (expected_uplink): connected to that network, an access
    point's address, preferred default route, gateway answering."""
    name = UPLINK_DEVICE
    if device is None:
        return {"device": name, "badge": {"kind": "error", "label": "missing", "reason": f"{name} does not exist."}}
    addresses = [a.split("/")[0] for a in device["ipv4"]["addresses"]]
    own = next((a for a in expected["addresses"] if a in addresses), "")
    wanted = own or " or ".join(expected["addresses"])
    ssid = (device.get("wifi") or {}).get("ssid") or link.get("ssid", "")
    connected = device["state_code"] == 100
    preferred = bool(routes) and routes[0]["device"] == name
    method = (profile or {}).get("method", "")
    problems = []
    if not connected:
        problems.append(("error", f"{name} is {device['state']}"))
    else:
        if expected["ssid"] and ssid != expected["ssid"]:
            problems.append(("warn", f"joined “{ssid}”, expected “{expected['ssid']}”"))
        if not own:
            problems.append(("warn", f"address {', '.join(addresses) or 'none'}, expected {wanted}"))
        if profile is not None and method not in ("manual", "auto"):
            used = method or "an unknown method"
            problems.append(
                (
                    "warn",
                    f"profile “{profile.get('name', '')}” uses {used}, not a supported address method",
                )
            )
        if not preferred:
            other = routes[0]["device"] if routes else ""
            problems.append(("warn", f"default route prefers {other}" if other else "no default route"))
        if gateway and not gateway.get("pending") and not gateway.get("ok"):
            problems.append(("error", f"gateway {device['ipv4']['gateway']} does not answer"))
    kind = worst([{"kind": level} for level, _ in problems])
    label = {"ok": "up", "warn": "check", "error": "down" if not connected else "degraded"}[kind]
    reason = (
        "; ".join(text for _, text in problems)
        or f"Connected to {ssid} at {own}; default route and gateway OK."
    )
    return {
        "device": name,
        "state": device["state"],
        "ssid": ssid,
        "addresses": device["ipv4"]["addresses"],
        "gateway": device["ipv4"]["gateway"],
        "gateway_probe": gateway,
        "method": method,
        "preferred": preferred,
        "link": link,
        "expected": {"device": name, "ssid": expected["ssid"], "address": wanted},
        "badge": {"kind": kind, "label": label, "reason": reason},
    }
