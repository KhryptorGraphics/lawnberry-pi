"""The Devices card: the three machines of the mower setup and how this
Alta reaches each of them over the LAN and over HaLow.

Pings run in a background thread and are cached; a page load never waits
for them. Every probe is bound to an interface with `ping -I <ifname>`:

* HaLow probes to halow0. An address-bound ping would follow the
  `from 192.168.1.93 lookup 915` rule, which falls back to the main table
  (Wi-Fi) once halow0 loses its route.
* LAN probes to the house Wi-Fi dongle. eth0 is the Pi 5 controller link
  (10.73.56.0/30) and never carries management traffic. halow0 also has a
  route to 192.168.1.0/24, so an unbound ping would leave through HaLow
  while the LAN link is down.

Either way the card would show a link healthy while it is down.

The Pi 5's HaLow address is a DHCP lease that changes, so the card asks the Pi
for it over the controller cable each time. A Pi that does not tell is shown as
"not known", never as down.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HALOW_INTERFACE = "halow0"
LAN_INTERFACES = ("wlx3c330000831e",)                # the house LAN; eth0 is the Pi 5 controller link
CACHE_S = 15

#: The built-in table (docs/halow-topology.md). An operator corrects an address in DEVICES_FILE
#: rather than here. A machine with `ask` has no HaLow address: it is asked for it at that address.
MACHINES = (
    {"name": "pizero", "label": "Pi Zero 2 W", "role": "RTK base station and HaLow access point",
     "lan": "192.168.1.16", "halow": "192.168.1.16", "panel": "http://192.168.1.16:1337/"},
    {"name": "pi5", "label": "Raspberry Pi 5", "role": "Rover: GNSS, LawnBerry",
     "lan": "192.168.1.60", "ask": "10.73.56.1", "panel": "http://192.168.1.60:1337/"},
    {"name": "ubuntu-22", "label": "Libre Computer Alta", "role": "Mower second computer: HaLow client, Sense HAT IMU",
     "lan": "192.168.1.63", "halow": "192.168.1.93", "panel": "http://192.168.1.63:1337/",
     "self": True},
)

#: Optional per-installation address overrides: ``{"pizero": {"lan": "...", "halow": "..."}}``.
DEVICES_FILE = "/etc/altapanel/devices.json"

#: The only keys a file may override. A label or a role is this module's business.
_OVERRIDABLE = ("lan", "halow")


def load_machines(path: str = DEVICES_FILE) -> tuple[dict, ...]:
    """The machine table with the addresses in ``path`` applied over the built-ins.

    Only an address the table has can be corrected: the Pi 5's HaLow lease is asked for, and an
    old one in a file must not replace the answer. Unknown machine names are ignored (a typo
    must not invent a card), non-string values are ignored, and any read or parse problem
    falls back to the built-in table: a bad file must not empty the card.
    """
    try:
        overrides = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return MACHINES
    if not isinstance(overrides, dict):
        return MACHINES
    machines = []
    for machine in MACHINES:
        override = overrides.get(machine["name"])
        if isinstance(override, dict):
            machine = {**machine, **{key: override[key] for key in _OVERRIDABLE
                                     if key in machine and isinstance(override.get(key), str)}}
        machines.append(machine)
    return tuple(machines)


def reported_halow_addresses(host: str, port: int = 8081) -> list[str]:
    """The addresses the LawnBerry backend at `host` says its HaLow radio holds; [] when it does not say."""
    connection = http.client.HTTPConnection(host, port, timeout=2.0)
    try:
        connection.request("GET", "/api/v2/halow/link")
        reply = connection.getresponse()
        addresses = json.loads(reply.read(65536)).get("addresses") if reply.status == 200 else None
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        return []
    finally:
        connection.close()
    return [a for a in addresses if _ipv4(a)] if isinstance(addresses, list) else []


def _ipv4(value) -> bool:
    try:
        return isinstance(value, str) and bool(ipaddress.IPv4Address(value))
    except ValueError:
        return False


_LOSS = re.compile(r"(\d+) packets transmitted, (\d+) (?:packets )?received")
_RTT = re.compile(r"= [\d.]+/([\d.]+)/[\d.]+/")


def parse_ping(result) -> dict:
    """`ping` output -> {ok, loss_pct, rtt_ms, error}."""
    loss = _LOSS.search(result.stdout)
    rtt = _RTT.search(result.stdout)
    if not loss:
        text = (result.stderr or result.stdout).strip().splitlines()
        return {"ok": False, "loss_pct": None, "rtt_ms": None, "error": text[-1] if text else "ping failed"}
    sent, received = int(loss.group(1)), int(loss.group(2))
    return {"ok": received > 0, "loss_pct": round(100 * (sent - received) / sent) if sent else None,
            "rtt_ms": float(rtt.group(1)) if rtt else None,
            "error": "" if received else "no reply"}


def _usable(interface: dict) -> bool:
    return interface["up"] and interface["state"] in ("up", "unknown") and bool(interface["ipv4"])


def halow_down_reason(interfaces: list[dict]) -> str:
    """Why HaLow pings cannot run ("" when halow0 is up with an IPv4 address)."""
    halow = next((i for i in interfaces if i["name"] == HALOW_INTERFACE), None)
    if halow is None:
        return f"{HALOW_INTERFACE} does not exist"
    if halow["state"] not in ("up", "unknown") or not halow["up"]:
        return f"{HALOW_INTERFACE} is {halow['state']}"
    if not halow["ipv4"]:
        return f"{HALOW_INTERFACE} has no IPv4 address"
    return ""


def lan_interface(interfaces: list[dict]) -> str:
    """The LAN link to bind LAN probes to: the house Wi-Fi dongle; "" if it is not usable."""
    by_name = {i["name"]: i for i in interfaces}
    return next((name for name in LAN_INTERFACES if name in by_name and _usable(by_name[name])), "")


class Devices:
    def __init__(self, runner, network, *, clock=time.monotonic, wall=time.time,
                 devices_file=DEVICES_FILE, ask=reported_halow_addresses):
        self._run = runner
        self._network = network
        # Read once: the card pings what it was given, and a file edited mid-flight is picked
        # up on the next start rather than half-way through a measurement.
        self._machines = load_machines(devices_file)
        self._ask = ask
        self._clock = clock
        self._wall = wall
        self._lock = threading.Lock()
        self._result: dict | None = None
        self._measured_at = -CACHE_S
        self._busy = False

    def _ping(self, target: str, interface: str) -> dict:
        argv = ["ping", "-n", "-q", "-c", "3", "-i", "0.2", "-W", "1", "-I", interface, target]
        return {**parse_ping(self._run(argv, timeout=6)), "interface": interface}

    def _located(self, machine: dict, interfaces: list[dict]) -> dict:
        """The machine with its HaLow address: the table's, or the one it reports on halow0's network."""
        if "ask" not in machine:
            return dict(machine)
        own = next((i["ipv4"][0] for i in interfaces if i["name"] == HALOW_INTERFACE and i["ipv4"]), None)
        near = [a for a in (self._ask(machine["ask"]) if own else [])
                if ipaddress.ip_address(a) in ipaddress.ip_interface(own).network]
        return {**machine, "halow": near[0] if near else ""}

    def measure(self) -> dict:
        """Ping everything now (blocking); used by the background refresh."""
        interfaces = self._network.interfaces(details=False)
        located = [self._located(machine, interfaces) for machine in self._machines]
        halow_down = halow_down_reason(interfaces)
        lan = lan_interface(interfaces)
        lan_down = "" if lan else "no LAN interface up"
        jobs = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for machine in located:
                if machine.get("self"):
                    continue
                if lan:
                    jobs[(machine["name"], "lan")] = pool.submit(self._ping, machine["lan"], lan)
                if machine["halow"] and not halow_down:
                    jobs[(machine["name"], "halow")] = pool.submit(self._ping, machine["halow"], HALOW_INTERFACE)
            results = {key: future.result() for key, future in jobs.items()}
        machines = []
        for machine in located:
            entry = dict(machine)
            if machine.get("self"):
                entry["lan_probe"] = {"ok": not lan_down, "self": True, "error": lan_down, "interface": lan}
                entry["halow_probe"] = {"ok": not halow_down, "self": True, "error": halow_down,
                                        "interface": "" if halow_down else HALOW_INTERFACE}
            else:
                entry["lan_probe"] = results.get((machine["name"], "lan")) or \
                    {"ok": False, "loss_pct": None, "rtt_ms": None, "error": f"down: {lan_down}", "interface": ""}
                entry["halow_probe"] = results.get((machine["name"], "halow")) or \
                    {"ok": False if halow_down else None, "loss_pct": None, "rtt_ms": None, "interface": "",
                     "error": f"down: {halow_down}" if halow_down else "address not known: the machine did not tell it"}
            machines.append(entry)
        return {"machines": machines, "measured_at": self._wall(), "halow_down": halow_down, "lan_down": lan_down,
                "lan_interface": lan}

    def _refresh(self) -> None:
        try:
            result = self.measure()
        except Exception as exc:  # the card shows the failure; the panel goes on
            result = {"machines": [dict(m) for m in self._machines], "measured_at": self._wall(),
                      "error": f"{type(exc).__name__}: {exc}"}
        with self._lock:
            self._result = result
            self._measured_at = self._clock()
            self._busy = False

    def state(self) -> dict:
        """The cached result; starts a background refresh when it is older
        than CACHE_S. Never waits for pings."""
        with self._lock:
            stale = self._clock() - self._measured_at >= CACHE_S
            if stale and not self._busy:
                self._busy = True
                threading.Thread(target=self._refresh, name="devices", daemon=True).start()
            result = self._result
            busy = self._busy
        if result is None:
            return {"machines": [dict(m) for m in self._machines], "measured_at": None,
                    "measuring": True}
        return {**result, "measuring": busy}
