"""The Devices card: the three machines of the mower setup and how this
Alta reaches each of them over the LAN and over HaLow.

Pings run in a background thread and are cached; a page load never waits
for them. Every probe is bound to an interface with `ping -I <ifname>`:

* HaLow probes to halow0. An address-bound ping would follow the
  `from 192.168.1.93 lookup 915` rule, which falls back to the main table
  (eth0 / Wi-Fi) once halow0 loses its route.
* LAN probes to eth0, else the Wi-Fi dongle. halow0 also has a route to
  192.168.1.0/24, so an unbound ping would leave through HaLow while both
  LAN links are down.

Either way the card would show a link healthy while it is down.
"""

from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HALOW_INTERFACE = "halow0"
LAN_INTERFACES = ("eth0", "wlx3c330000831e")       # in order of preference
CACHE_S = 15

MACHINES = (
    {"name": "orangepi4pro", "label": "Orange Pi 4 Pro", "role": "RTK base station and HaLow access point",
     "lan": "192.168.1.61", "halow": "192.168.1.61", "panel": "http://192.168.1.61:1337/"},
    {"name": "pi5", "label": "Raspberry Pi 5", "role": "Rover: GNSS, LawnBerry",
     "lan": "192.168.1.60", "halow": "192.168.1.184", "panel": "http://192.168.1.60:1337/"},
    {"name": "ubuntu-22", "label": "Libre Computer Alta", "role": "Mower second computer: HaLow client, Sense HAT IMU",
     "lan": "192.168.1.80", "lan_alt": "192.168.1.63", "halow": "192.168.1.93", "panel": "http://192.168.1.63:1337/",
     "self": True},
)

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
    """The LAN link to bind LAN probes to: eth0, else the Wi-Fi dongle; "" if neither is usable."""
    by_name = {i["name"]: i for i in interfaces}
    return next((name for name in LAN_INTERFACES if name in by_name and _usable(by_name[name])), "")


class Devices:
    def __init__(self, runner, network, *, clock=time.monotonic, wall=time.time):
        self._run = runner
        self._network = network
        self._clock = clock
        self._wall = wall
        self._lock = threading.Lock()
        self._result: dict | None = None
        self._measured_at = -CACHE_S
        self._busy = False

    def _ping(self, target: str, interface: str) -> dict:
        argv = ["ping", "-n", "-q", "-c", "3", "-i", "0.2", "-W", "1", "-I", interface, target]
        return {**parse_ping(self._run(argv, timeout=6)), "interface": interface}

    def measure(self) -> dict:
        """Ping everything now (blocking); used by the background refresh."""
        interfaces = self._network.interfaces(details=False)
        halow_down = halow_down_reason(interfaces)
        lan = lan_interface(interfaces)
        lan_down = "" if lan else "no LAN interface up"
        jobs = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for machine in MACHINES:
                if machine.get("self"):
                    continue
                if lan:
                    jobs[(machine["name"], "lan")] = pool.submit(self._ping, machine["lan"], lan)
                if not halow_down:
                    jobs[(machine["name"], "halow")] = pool.submit(self._ping, machine["halow"], HALOW_INTERFACE)
            results = {key: future.result() for key, future in jobs.items()}
        machines = []
        for machine in MACHINES:
            entry = dict(machine)
            if machine.get("self"):
                entry["lan_probe"] = {"ok": not lan_down, "self": True, "error": lan_down, "interface": lan}
                entry["halow_probe"] = {"ok": not halow_down, "self": True, "error": halow_down,
                                        "interface": "" if halow_down else HALOW_INTERFACE}
            else:
                entry["lan_probe"] = results.get((machine["name"], "lan")) or \
                    {"ok": False, "loss_pct": None, "rtt_ms": None, "error": f"down: {lan_down}", "interface": ""}
                entry["halow_probe"] = results.get((machine["name"], "halow")) or \
                    {"ok": False, "loss_pct": None, "rtt_ms": None, "error": f"down: {halow_down}", "interface": ""}
            machines.append(entry)
        return {"machines": machines, "measured_at": self._wall(), "halow_down": halow_down, "lan_down": lan_down,
                "lan_interface": lan}

    def _refresh(self) -> None:
        try:
            result = self.measure()
        except Exception as exc:  # the card shows the failure; the panel goes on
            result = {"machines": [dict(m) for m in MACHINES], "measured_at": self._wall(),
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
            return {"machines": [dict(m) for m in MACHINES], "measured_at": None, "measuring": True}
        return {**result, "measuring": busy}
