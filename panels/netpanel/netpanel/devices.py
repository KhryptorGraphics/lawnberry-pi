"""The three machines of the mower setup and their reachability from here.

Pings run in a background thread and are cached for TTL_S, so a page load
never waits for them. HaLow probes are bound to the bridge: the relay deletes
a client's /32 route on br-ap when it leaves, and an unbound ping would then
go out over wlan0 and could be answered over Wi-Fi.
"""

from __future__ import annotations

import json
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .runner import run_command

HALOW_BRIDGE = "br-ap"
PANEL_PORT = 1337
TTL_S = 15

MACHINES = (
    {"id": "orangepi", "name": "Orange Pi 4 Pro", "hostname": "orangepi4pro",
     "role": "RTK base station + HaLow access point",
     "lan": ["192.168.1.61"], "halow": "", "halow_note": "access point (br-ap); clients reach it at 192.168.1.61",
     "panel": "http://192.168.1.61:1337/"},
    {"id": "pi5", "name": "Raspberry Pi 5", "hostname": "pi5",
     "role": "Rover (LC29H-DA GNSS, LawnBerry)",
     "lan": ["192.168.1.60"], "halow": "192.168.1.184", "halow_note": "",
     "panel": "http://192.168.1.60:1337/"},
    {"id": "alta", "name": "Libre Computer Alta", "hostname": "ubuntu-22",
     "role": "Mower second computer, Sense HAT IMU",
     "lan": ["192.168.1.80", "192.168.1.63"], "halow": "192.168.1.93", "halow_note": "",
     "panel": "http://192.168.1.63:1337/"},
)


def halow_names() -> dict[str, str]:
    """HaLow address -> machine name, for labelling access-point stations."""
    return {m["halow"]: m["name"] for m in MACHINES if m["halow"]}


def parse_ping(text: str) -> dict:
    """Summary lines of `ping -q`."""
    sent = re.search(r"(\d+) packets transmitted, (\d+) (?:packets )?received", text)
    rtt = re.search(r"= [\d.]+/([\d.]+)/[\d.]+", text)
    if not sent:
        return {"ok": False, "loss_pct": None, "rtt_ms": None, "error": "no reply"}
    transmitted, received = int(sent.group(1)), int(sent.group(2))
    loss = round(100 * (transmitted - received) / transmitted) if transmitted else 100
    return {"ok": received > 0, "loss_pct": loss, "rtt_ms": float(rtt.group(1)) if rtt and received else None,
            "error": "" if received else "no reply"}


def _connect(host: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class Prober:
    """Reachability of a set of targets, measured in the background.

    A target is {"key", "address", "via"}: `via` names the interface the
    probe must leave through (None: whatever the routing table picks), and
    "panel" targets check that TCP port PANEL_PORT accepts connections."""

    def __init__(self, runner=run_command, *, clock=time.monotonic, connect=None, ttl: float = TTL_S,
                 start=None):
        self._run = runner
        self._clock = clock
        self._connect = connect or _connect
        self._ttl = ttl
        self._start = start or (lambda work: threading.Thread(target=work, name="probe", daemon=True).start())
        self._lock = threading.Lock()
        self._results: dict[str, dict] = {}
        self._measured_at: float | None = None
        self._busy = False

    def results(self, targets: list[dict]) -> dict:
        """The cached results now; starts a refresh when they are older than
        the TTL (or cover other targets). Never waits for a probe."""
        keys = {target["key"] for target in targets}
        with self._lock:
            stale = (self._measured_at is None or self._clock() - self._measured_at >= self._ttl
                     or not keys <= self._results.keys())
            begin = stale and not self._busy
            self._busy = self._busy or begin
            age = None if self._measured_at is None else round(self._clock() - self._measured_at, 1)
            snapshot = {"results": {key: self._results[key] for key in keys if key in self._results},
                        "age_s": age, "measuring": self._busy}
        if begin:
            self._start(lambda: self._refresh(list(targets)))
        return snapshot

    def _refresh(self, targets: list[dict]) -> None:
        measured: dict[str, dict] = {}
        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                keys = (t["key"] for t in targets)
                measured = dict(zip(keys, pool.map(self.probe, targets), strict=False))
        finally:
            with self._lock:
                self._results.update(measured)
                self._measured_at = self._clock()
                self._busy = False

    def probe(self, target: dict) -> dict:
        address, via = target["address"], target.get("via")
        if target.get("panel"):
            up = self._connect(address, PANEL_PORT, 2.0)
            return {"ok": up, "loss_pct": None, "rtt_ms": None, "error": "" if up else f"port {PANEL_PORT} closed"}
        argv = ["ping", "-n", "-q", "-c", "3", "-i", "0.2", "-W", "1"]
        if via:
            route = self._run(["ip", "-j", "-4", "route", "get", address], timeout=5)
            try:
                dev = (json.loads(route.stdout or "[]") or [{}])[0].get("dev", "")
            except (ValueError, AttributeError):
                dev = ""
            if dev != via:
                return {"ok": False, "loss_pct": None, "rtt_ms": None,
                        "error": f"down: no route via {via}" + (f" (route uses {dev})" if dev else "")}
            argv += ["-I", via]
        return parse_ping(self._run(argv + [address], timeout=8).stdout)


def targets(hostname: str) -> list[dict]:
    """Probe targets for every machine except this one."""
    found = []
    for machine in MACHINES:
        if machine["hostname"] == hostname:
            continue
        for address in machine["lan"]:
            found.append({"key": f"lan:{address}", "address": address, "via": None})
        if machine["halow"]:
            found.append({"key": f"halow:{machine['halow']}", "address": machine["halow"], "via": HALOW_BRIDGE})
        host = machine["panel"].split("//", 1)[1].split(":", 1)[0]
        found.append({"key": f"panel:{host}", "address": host, "panel": True})
    return found


def cards(hostname: str, probe: dict) -> dict:
    """The Devices card: every machine with its measured paths."""
    results = probe["results"]
    machines = []
    for machine in MACHINES:
        this = machine["hostname"] == hostname
        lan = [{"address": a, **({"self": True} if this else results.get(f"lan:{a}", {"pending": True}))}
               for a in machine["lan"]]
        halow = None
        if machine["halow"]:
            halow = {"address": machine["halow"],
                     **({"self": True} if this else results.get(f"halow:{machine['halow']}", {"pending": True}))}
        host = machine["panel"].split("//", 1)[1].split(":", 1)[0]
        panel = {"self": True} if this else results.get(f"panel:{host}", {"pending": True})
        if this:
            badge = {"kind": "ok", "label": "this machine", "reason": "Serving this page."}
        else:
            paths = [p for p in lan + ([halow] if halow else []) if not p.get("pending")]
            down = [f"{'HaLow' if p is halow else 'LAN'} {p['address']}: {p.get('error') or 'no reply'}"
                    for p in paths if not p.get("ok")]
            lossy = [f"{p['address']} {p['loss_pct']}% loss" for p in paths if p.get("ok") and p.get("loss_pct")]
            if not paths:
                badge = {"kind": "", "label": "measuring", "reason": "First measurement is running."}
            elif len(down) == len(paths):
                badge = {"kind": "error", "label": "unreachable", "reason": "; ".join(down)}
            elif down or lossy:
                badge = {"kind": "warn", "label": "degraded", "reason": "; ".join(down + lossy)}
            else:
                badge = {"kind": "ok", "label": "reachable", "reason": "Every path answers."}
        machines.append({key: machine[key] for key in ("id", "name", "hostname", "role", "halow_note", "panel")}
                        | {"self": this, "lan": lan, "halow": halow, "panel_status": panel, "badge": badge})
    return {"machines": machines, "age_s": probe["age_s"], "measuring": probe["measuring"], "ttl_s": TTL_S}
