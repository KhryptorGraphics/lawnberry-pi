"""Read-only view of the network: interfaces, Wi-Fi links and default routes.

The Alta's links are configured by systemd-networkd (netplan + .network files)
and wpa_supplicant, not NetworkManager. eth0 and the USB Wi-Fi dongle carry
the remote access to this board, so the panel only ever reads them.
"""

from __future__ import annotations

import json
import os

HALOW_INTERFACE = "halow0"


def parse_iw_link(text: str) -> dict:
    """`iw dev X link` -> {connected, bssid, ssid, freq_mhz, signal_dbm, rx_bitrate, tx_bitrate}."""
    link = {"connected": False, "bssid": "", "ssid": "", "freq_mhz": None, "signal_dbm": None,
            "rx_bitrate": "", "tx_bitrate": ""}
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("Connected to "):
            link["connected"] = True
            link["bssid"] = line.split()[2]
        elif line.startswith("SSID:"):
            link["ssid"] = line[5:].strip()
        elif line.startswith("freq:"):
            try:
                link["freq_mhz"] = float(line[5:].split()[0])
            except (ValueError, IndexError):
                pass
        elif line.startswith("signal:"):
            try:
                link["signal_dbm"] = int(line[7:].split()[0])
            except (ValueError, IndexError):
                pass
        elif line.startswith("rx bitrate:"):
            link["rx_bitrate"] = line[11:].strip()
        elif line.startswith("tx bitrate:"):
            link["tx_bitrate"] = line[11:].strip()
    return link


def parse_networkctl(text: str) -> dict[str, dict]:
    """`networkctl list --no-legend` -> {name: {type, operational, setup}}."""
    links = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 5 and fields[0].isdigit():
            links[fields[1]] = {"type": fields[2], "operational": fields[3], "setup": fields[4]}
    return links


def _json(result) -> list:
    if result.returncode != 0:
        return []
    try:
        data = json.loads(result.stdout or "[]")
    except ValueError:
        return []
    return data if isinstance(data, list) else []


class Network:
    def __init__(self, runner, sys_root: str = "/sys"):
        self._run = runner
        self._sys = sys_root

    def _driver(self, name: str) -> str:
        try:
            return os.path.basename(os.readlink(os.path.join(self._sys, "class/net", name, "device/driver")))
        except OSError:
            return ""

    def _wireless(self, name: str) -> bool:
        base = os.path.join(self._sys, "class/net", name)
        return os.path.isdir(os.path.join(base, "wireless")) or os.path.exists(os.path.join(base, "phy80211"))

    def routes(self) -> list[dict]:
        routes = []
        for entry in _json(self._run(["ip", "-j", "route", "show", "default"], timeout=10)):
            if not isinstance(entry, dict) or not entry.get("dev"):
                continue
            metric = entry.get("metric", 0)
            routes.append({"device": entry["dev"], "gateway": entry.get("gateway", ""),
                           "metric": metric if isinstance(metric, int) else 0,
                           "source": entry.get("prefsrc", ""), "protocol": entry.get("protocol", "")})
        routes.sort(key=lambda route: route["metric"])
        return routes

    def interfaces(self, *, details: bool = True) -> list[dict]:
        """Every interface except loopback. `details` adds the Wi-Fi link
        (one `iw` call per wireless interface)."""
        setup = parse_networkctl(self._run(["networkctl", "list", "--no-legend", "--no-pager"], timeout=10).stdout) \
            if details else {}
        interfaces = []
        for entry in _json(self._run(["ip", "-j", "addr", "show"], timeout=10)):
            if not isinstance(entry, dict):
                continue
            name = entry.get("ifname", "")
            if not name or entry.get("link_type") == "loopback":
                continue
            ipv4, ipv6 = [], []
            for addr in entry.get("addr_info") or []:
                if not isinstance(addr, dict) or "local" not in addr:
                    continue
                text = f"{addr['local']}/{addr.get('prefixlen', '')}"
                (ipv4 if addr.get("family") == "inet" else ipv6).append(text)
            wireless = self._wireless(name)
            item = {
                "name": name,
                "state": str(entry.get("operstate", "UNKNOWN")).lower(),
                "up": "UP" in (entry.get("flags") or []),
                "mac": entry.get("address", ""),
                "mtu": entry.get("mtu"),
                "kind": "halow" if name == HALOW_INTERFACE else "wifi" if wireless else "ethernet"
                        if entry.get("link_type") == "ether" else str(entry.get("link_type", "")),
                "ipv4": ipv4,
                "ipv6": ipv6,
                "driver": self._driver(name),
            }
            if details:
                item["networkd"] = setup.get(name)
                if wireless and name != HALOW_INTERFACE:
                    item["wifi"] = parse_iw_link(self._run(["iw", "dev", name, "link"], timeout=10).stdout)
            interfaces.append(item)
        return interfaces

    @staticmethod
    def owner_of(interfaces: list[dict], address: str) -> str:
        """The interface holding `address` (the address a request arrived on)."""
        address = address.removeprefix("::ffff:")
        for item in interfaces:
            if any(cidr.split("/")[0] == address for cidr in item["ipv4"] + item["ipv6"]):
                return item["name"]
        return ""

    def policy(self) -> dict:
        """Policy routing: `ip rule` plus the routes of every extra table a rule uses."""
        rules = []
        tables = []
        for entry in _json(self._run(["ip", "-j", "rule", "show"], timeout=10)):
            if not isinstance(entry, dict):
                continue
            table = str(entry.get("table", ""))
            source = entry.get("src", "all")
            if source != "all" and entry.get("srclen") is not None:
                source = f"{source}/{entry['srclen']}" if entry["srclen"] != 32 else source
            rules.append({"priority": entry.get("priority"), "from": source, "table": table})
            if table and table not in ("local", "main", "default") and table not in tables:
                tables.append(table)
        routes = {}
        for table in tables:
            routes[table] = [{"destination": r.get("dst", ""), "gateway": r.get("gateway", ""),
                              "device": r.get("dev", ""), "source": r.get("prefsrc", "")}
                             for r in _json(self._run(["ip", "-j", "route", "show", "table", table], timeout=10))
                             if isinstance(r, dict)]
        return {"rules": rules, "tables": routes}

    def state(self, local_address: str = "") -> dict:
        interfaces = self.interfaces()
        return {"interfaces": interfaces, "routes": self.routes(), "policy": self.policy(),
                "via": self.owner_of(interfaces, local_address) if local_address else ""}
