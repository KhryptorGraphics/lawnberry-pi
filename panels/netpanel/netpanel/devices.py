"""The machines of the mower setup and their reachability from here.

Pings run in a background thread and are cached for TTL_S, so a page load
never waits for them. HaLow probes are bound to the bridge: the relay deletes
a client's /32 route on br-ap when it leaves, and an unbound ping would then
go out over wlan0 and could be answered over Wi-Fi.

LAN addresses are this property's (the site file). No HaLow address is kept:
it is a DHCP lease. A machine is looked for among the stations of this access
point by the hostname its own panel gives; the first Alta also by its radio's
MAC (the Pi 5's is random at each boot). One that is not found is "not
known", never down: it may be on the other access point.
"""

from __future__ import annotations

import http.client
import json
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import sitefile
from .halow import relay_state, station_addresses
from .runner import run_command

HALOW_BRIDGE = "br-ap"
PANEL_PORT = 1337
TTL_S = 15


def machine_table(site: dict[str, str]) -> tuple[dict, ...]:
    """The mower's computers at this property's LAN addresses (property A's without a site file)."""
    return (
        {"id": "pi5", "name": "Raspberry Pi 5", "hostname": "pi5",
         "role": "Rover (LC29H-DA GNSS, LawnBerry)",
         "lan": [sitefile.address(site, "PI_ADDRESS", "192.168.1.60")]},
        {"id": "alta", "name": "Libre Computer Alta", "hostname": "ubuntu-22",
         "role": "Mower second computer, Sense HAT IMU",
         "lan": [sitefile.address(site, "ALTA_ADDRESS", "192.168.1.63")],
         "halow_mac": "a8:dd:9f:4d:c6:17"},       # the first Alta's radio; any Alta is found by its hostname
    )


MACHINES = machine_table({})


NOT_FOUND = {"address": "", "ok": None, "loss_pct": None, "rtt_ms": None,
             "error": "not found among this access point's stations"}


def panel_hostname(address: str) -> str:
    """What the panel at this address calls its host (it tells without a sign-in); "" when nobody does."""
    connection = http.client.HTTPConnection(address, PANEL_PORT, timeout=2.0)
    try:
        connection.request("GET", "/api/session")
        reply = connection.getresponse()
        name = json.loads(reply.read(4096)).get("hostname") if reply.status == 200 else ""
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        return ""
    finally:
        connection.close()
    return name if isinstance(name, str) else ""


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
                 start=None, ask=None, relay=relay_state, table: tuple[dict, ...] = MACHINES):
        self.table = table
        self._run = runner
        self._relay = relay                       # -> {"uplink", "address"} of the LAN relay
        self._clock = clock
        self._connect = connect or _connect
        self._ask = ask or panel_hostname
        self._hostnames: dict[str, str] = {}      # station MAC -> the hostname its panel gave
        self._ttl = ttl
        self._start = start or (lambda work: threading.Thread(target=work, name="probe", daemon=True).start())
        self._lock = threading.Lock()
        self._results: dict[str, dict] = {}
        self._measured_at: float | None = None
        self._busy = False

    def _neighbours(self) -> dict[str, str]:
        """MAC -> IPv4 address of the stations the bridge knows."""
        try:
            entries = json.loads(self._run(["ip", "-j", "-4", "neigh", "show", "dev", HALOW_BRIDGE], timeout=5).stdout
                                 or "[]")
        except ValueError:
            return {}
        return station_addresses(entries, self._relay().get("address", ""))

    def stations(self) -> dict[str, str]:
        """Machine id -> its HaLow address, for the machines that are stations of this access point."""
        found = {}
        for mac, station in self._neighbours().items():
            for machine in self.table:
                # A second mower's boards may be called pi5-b and ubuntu-22-b.
                if (mac == machine.get("halow_mac")
                        or f"{self._hostnames.get(mac, '')}-".startswith(f"{machine['hostname']}-")):
                    found[machine["id"]] = station
        return found

    def names(self) -> dict[str, str]:
        """HaLow address -> machine name, for labelling access-point stations."""
        stations = self.stations()
        return {stations[m["id"]]: m["name"] for m in self.table if m["id"] in stations}

    def _identify(self) -> None:
        """Ask each station that is not known yet for its hostname (network: only in the background)."""
        fixed = {machine.get("halow_mac") for machine in self.table}
        for mac, station in self._neighbours().items():
            if mac not in fixed and not self._hostnames.get(mac):
                self._hostnames[mac] = self._ask(station)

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
            self._identify()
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


def targets(hostname: str, stations: dict[str, str], table: tuple[dict, ...] = MACHINES) -> list[dict]:
    """Probe targets for every machine except this one; `stations` is Prober.stations()."""
    found = []
    for machine in table:
        if machine["hostname"] == hostname:
            continue
        for lan in machine["lan"]:
            found.append({"key": f"lan:{lan}", "address": lan, "via": None})
        station = stations.get(machine["id"])
        if station:
            found.append({"key": f"halow:{station}", "address": station, "via": HALOW_BRIDGE})
        host = machine["lan"][0]
        found.append({"key": f"panel:{host}", "address": host, "panel": True})
    return found


def cards(hostname: str, probe: dict, stations: dict[str, str], table: tuple[dict, ...] = MACHINES) -> dict:
    """The Devices card: every machine with its measured paths."""
    results = probe["results"]
    machines = []
    for machine in table:
        this = machine["hostname"] == hostname
        lan = [{"address": a, **({"self": True} if this else results.get(f"lan:{a}", {"pending": True}))}
               for a in machine["lan"]]
        station = stations.get(machine["id"])
        halow = NOT_FOUND
        if station:
            halow = {"address": station,
                     **({"self": True} if this else results.get(f"halow:{station}", {"pending": True}))}
        host = machine["lan"][0]                  # the panel link follows the LAN address
        panel = {"self": True} if this else results.get(f"panel:{host}", {"pending": True})
        if this:
            badge = {"kind": "ok", "label": "this machine", "reason": "Serving this page."}
        else:
            paths = [p for p in lan + ([halow] if station else []) if not p.get("pending")]
            unknown = "" if station else f"HaLow: {halow['error']}"
            down = [f"{'HaLow' if p is halow else 'LAN'} {p['address']}: {p.get('error') or 'no reply'}"
                    for p in paths if not p.get("ok")]
            lossy = [f"{p['address']} {p['loss_pct']}% loss" for p in paths if p.get("ok") and p.get("loss_pct")]
            if not paths:
                badge = {"kind": "", "label": "measuring", "reason": "First measurement is running."}
            elif len(down) == len(paths) and unknown:
                badge = {"kind": "warn", "label": "not known", "reason": "; ".join([*down, unknown])}
            elif len(down) == len(paths):
                badge = {"kind": "error", "label": "unreachable", "reason": "; ".join(down)}
            elif down or lossy:
                badge = {"kind": "warn", "label": "degraded", "reason": "; ".join(down + lossy)}
            else:
                badge = {"kind": "ok", "label": "reachable",
                         "reason": f"The LAN answers; {unknown}." if unknown else "Every path answers."}
        machines.append({key: machine[key] for key in ("id", "name", "hostname", "role")}
                        | {"panel": f"http://{host}:{PANEL_PORT}/", "self": this, "lan": lan, "halow": halow,
                           "panel_status": panel, "badge": badge})
    return {"machines": machines, "age_s": probe["age_s"], "measuring": probe["measuring"], "ttl_s": TTL_S}
