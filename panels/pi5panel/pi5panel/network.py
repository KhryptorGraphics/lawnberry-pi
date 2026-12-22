"""The Network tab: interfaces, default routes, and the Wi-Fi station on wlan0.

wlan0 is configured by netplan (renderer networkd): the access points under
`wifis.wlan0.access-points` in /etc/netplan/*.yaml become /run/netplan/wpa-wlan0.conf,
which netplan-wpa-wlan0.service hands to wpa_supplicant. The panel adds networks to
its own file (PANEL_FILE) and edits or forgets a network in whichever file defines it.

A change is applied without `netplan apply`, which would also reconfigure eth0 (the
controller link to the Alta): `netplan generate`, then a restart of
netplan-wpa-wlan0.service alone. It is then verified, and rolled back when it does not
verify within VERIFY_S:

* join:   wlan0 associated to the joined network and holding an IPv4 address;
* forget: wlan0 associated to any network and holding an IPv4 address.

Rolling back restores the netplan files byte for byte and applies them the same way.
netplan's YAML is read and written with PyYAML, which netplan itself depends on.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time

from .errors import CommandError, UnavailableError, ValidationError
from .files import read_optional, write_atomic
from .jobs import FAILED, ROLLED_BACK, SUCCEEDED, JobSlot
from .runner import failure_text

WIFI_INTERFACE = "wlan0"
HALOW_INTERFACE = "halow0"
LINK_INTERFACE = "eth0"
NETPLAN_DIR = "/etc/netplan"
PANEL_FILE = "70-pi5panel-wifi.yaml"
SUPPLICANT_UNIT = "netplan-wpa-wlan0.service"
CLIENT_DIR = "/run/pi5panel"  # wpa_cli's reply socket; /tmp is private to the unit
VERIFY_S = 45.0
POLL_S = 1.5
SCAN_ATTEMPTS = 3
SECURITIES = ("psk", "sae", "open")
_HEX_KEY = re.compile(r"[0-9a-fA-F]{64}")


# ---- parsing -------------------------------------------------------------------------


def parse_iw_link(text: str) -> dict:
    """`iw dev X link` -> {connected, bssid, ssid, freq_mhz, signal_dbm, rx_bitrate, tx_bitrate}."""
    link = {
        "connected": False,
        "bssid": "",
        "ssid": "",
        "freq_mhz": None,
        "signal_dbm": None,
        "rx_bitrate": "",
        "tx_bitrate": "",
    }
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
                link["signal_dbm"] = int(float(line[7:].split()[0]))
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


def parse_key_values(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and key and key not in values:
            values[key.strip()] = value.strip()
    return values


def parse_list_networks(text: str) -> list[dict]:
    """`wpa_cli list_networks` -> [{id, ssid, current, disabled}]."""
    networks = []
    for line in text.splitlines()[1:]:
        fields = line.split("\t")
        if len(fields) >= 2 and fields[0].isdigit():
            flags = fields[3] if len(fields) > 3 else ""
            networks.append(
                {
                    "id": int(fields[0]),
                    "ssid": fields[1],
                    "current": "[CURRENT]" in flags,
                    "disabled": "[DISABLED]" in flags,
                }
            )
    return networks


def _security_of(block: list[str]) -> str:
    text = "\n".join(block)
    rsn = re.search(r"^\s*RSN:(.*?)(?=^\s*\S+:|\Z)", text, re.MULTILINE | re.DOTALL)
    suites = rsn.group(1) if rsn else ""
    if rsn:
        has_psk = re.search(r"\bPSK\b", suites) is not None
        has_sae = re.search(r"\bSAE\b", suites) is not None
        if "802.1X" in suites and not (has_psk or has_sae):
            return "enterprise"
        if has_sae and not has_psk:
            return "wpa3"
        if has_sae:
            return "wpa2/wpa3"
        return "wpa2"
    if re.search(r"^\s*WPA:", text, re.MULTILINE):
        return "wpa"
    if re.search(r"capability:.*\bPrivacy\b", text):
        return "wep"
    return "open"


def parse_scan(text: str) -> list[dict]:
    """`iw dev X scan`: one entry per SSID (its strongest BSS), strongest first."""
    blocks: list[list[str]] = []
    for line in text.splitlines():
        if line.startswith("BSS "):
            blocks.append([line])
        elif blocks:
            blocks[-1].append(line)
    best: dict[str, dict] = {}
    for block in blocks:
        bssid = block[0].split()[1].split("(")[0]
        entry = {
            "bssid": bssid,
            "ssid": "",
            "freq_mhz": None,
            "signal_dbm": None,
            "security": _security_of(block),
            "associated": "-- associated" in block[0],
            "bss_count": 1,
        }
        for raw in block[1:]:
            line = raw.strip()
            if line.startswith("SSID:"):
                entry["ssid"] = line[5:].strip()
            elif line.startswith("freq:"):
                try:
                    entry["freq_mhz"] = round(float(line[5:].split()[0]))
                except (ValueError, IndexError):
                    pass
            elif line.startswith("signal:"):
                try:
                    entry["signal_dbm"] = round(float(line[7:].split()[0]))
                except (ValueError, IndexError):
                    pass
        if not entry["ssid"]:
            continue  # hidden networks cannot be joined from a scan
        known = best.get(entry["ssid"])
        if known is None:
            best[entry["ssid"]] = entry
            continue
        count = known["bss_count"] + 1
        if (entry["signal_dbm"] or -999) > (known["signal_dbm"] or -999):
            entry["associated"] = entry["associated"] or known["associated"]
            best[entry["ssid"]] = entry
        else:
            known["associated"] = known["associated"] or entry["associated"]
        best[entry["ssid"]]["bss_count"] = count
    return sorted(best.values(), key=lambda e: e["signal_dbm"] or -999, reverse=True)


def _json(result) -> list:
    if result.returncode != 0:
        return []
    try:
        data = json.loads(result.stdout or "[]")
    except ValueError:
        return []
    return data if isinstance(data, list) else []


# ---- validation ----------------------------------------------------------------------


def validate_ssid(ssid) -> str:
    if not isinstance(ssid, str) or not 1 <= len(ssid.encode("utf-8", "surrogatepass")) <= 32:
        raise ValidationError("The network name must be 1 to 32 bytes long.")
    if any(ord(char) < 32 or ord(char) == 127 for char in ssid):
        raise ValidationError("The network name may not contain control characters.")
    return ssid


def validate_auth(security, passphrase) -> dict:
    """The netplan `auth` mapping for a network; {} for an open one."""
    if security not in SECURITIES:
        raise ValidationError("Choose WPA2 (PSK), WPA3 (SAE) or open.")
    if security == "open":
        return {}
    if not isinstance(passphrase, str):
        raise ValidationError("Enter the network's passphrase.")
    if _HEX_KEY.fullmatch(passphrase):
        if security != "psk":
            raise ValidationError("A 64-hex-digit key works with WPA2 (PSK) only.")
        return {"key-management": "psk", "password": passphrase.lower()}
    if not 8 <= len(passphrase) <= 63:
        raise ValidationError("The passphrase must be 8 to 63 characters long.")
    if any(not 32 <= ord(char) <= 126 for char in passphrase):
        raise ValidationError("The passphrase may only use printable ASCII characters.")
    return {"key-management": security, "password": passphrase}


# ---- netplan files -------------------------------------------------------------------


def _yaml():
    try:
        import yaml  # noqa: PLC0415 - netplan's own dependency, only needed here
    except ImportError:
        raise UnavailableError(
            "python3-yaml is not installed, so the netplan files cannot be read."
        ) from None
    return yaml


def _access_points(document) -> dict | None:
    """The `wifis.wlan0.access-points` mapping of one netplan document, if any."""
    if not isinstance(document, dict):
        return None
    network = document.get("network")
    wifis = network.get("wifis") if isinstance(network, dict) else None
    wlan = wifis.get(WIFI_INTERFACE) if isinstance(wifis, dict) else None
    points = wlan.get("access-points") if isinstance(wlan, dict) else None
    return points if isinstance(points, dict) else None


def _point_security(point) -> str:
    auth = point.get("auth") if isinstance(point, dict) else None
    if not isinstance(auth, dict) or not auth:
        return "psk" if isinstance(point, dict) and point.get("password") else "open"
    return str(auth.get("key-management", "psk"))


class Netplan:
    """The netplan YAML files that define wlan0's access points."""

    def __init__(self, directory: str = NETPLAN_DIR):
        self.directory = directory

    def path(self, name: str) -> str:
        return os.path.join(self.directory, name)

    def files(self) -> list[str]:
        try:
            names = os.listdir(self.directory)
        except OSError:
            return []
        return sorted(n for n in names if n.endswith(".yaml"))

    def load(self, name: str):
        yaml = _yaml()
        raw = read_optional(self.path(name))
        if raw is None:
            return None
        try:
            return yaml.safe_load(raw.decode("utf-8")) or {}
        except (yaml.YAMLError, UnicodeDecodeError) as exc:
            raise ValidationError(f"{name} is not valid YAML: {exc}") from None

    def saved(self) -> tuple[list[dict], list[str]]:
        """Saved networks (the later file wins, as in netplan) and per-file read errors."""
        networks: dict[str, dict] = {}
        errors = []
        for name in self.files():
            try:
                points = _access_points(self.load(name))
            except (ValidationError, OSError) as exc:
                errors.append(str(exc) if isinstance(exc, ValidationError) else f"{name}: {exc}")
                continue
            for ssid, point in (points or {}).items():
                networks[str(ssid)] = {
                    "ssid": str(ssid),
                    "file": name,
                    "security": _point_security(point),
                    "panel_managed": name == PANEL_FILE,
                }
        return sorted(networks.values(), key=lambda n: n["ssid"].lower()), errors

    def write(self, name: str, document) -> None:
        yaml = _yaml()
        text = (
            "# Wi-Fi networks added in pi5panel (Network tab). Edited by the panel.\n"
            if name == PANEL_FILE
            else ""
        )
        text += yaml.safe_dump(document, sort_keys=False, allow_unicode=True)
        write_atomic(self.path(name), text.encode("utf-8"), 0o600)

    def set_point(self, name: str, ssid: str, auth: dict) -> None:
        document = self.load(name)
        if document is None:
            document = {"network": {"version": 2}}
        network = document.setdefault("network", {})
        network.setdefault("version", 2)
        wifis = network.setdefault("wifis", {})
        wlan = wifis.setdefault(WIFI_INTERFACE, {})
        if name == PANEL_FILE:
            wlan.setdefault("dhcp4", True)
            wlan.setdefault("optional", True)
        points = wlan.setdefault("access-points", {})
        key = next((k for k in points if str(k) == ssid), ssid)
        points[key] = {"auth": auth} if auth else {}
        self.write(name, document)

    def remove_point(self, name: str, ssid: str) -> None:
        document = self.load(name)
        points = _access_points(document)
        key = next((k for k in (points or {}) if str(k) == ssid), None)
        if key is None:
            raise ValidationError(f"{ssid} is not saved in {name}.")
        del points[key]
        wlan = document["network"]["wifis"][WIFI_INTERFACE]
        if not points:
            del wlan["access-points"]
        if name == PANEL_FILE and not points:
            os.unlink(self.path(name))  # nothing of the panel's own is left
            return
        self.write(name, document)


# ---- the tab -------------------------------------------------------------------------


class Network:
    def __init__(
        self,
        runner,
        *,
        sys_root: str = "/sys",
        netplan_dir: str = NETPLAN_DIR,
        client_dir: str = CLIENT_DIR,
        jobs: JobSlot | None = None,
        wall=time.time,
        monotonic=time.monotonic,
        sleep=time.sleep,
        verify_s: float = VERIFY_S,
    ):
        self._run = runner
        self._sys = sys_root
        self.netplan = Netplan(netplan_dir)
        self._client_dir = client_dir
        self.jobs = jobs or JobSlot(wall=wall)
        self._wall = wall
        self._monotonic = monotonic
        self._sleep = sleep
        self._verify_s = verify_s
        self._scan_lock = threading.Lock()
        self._scan: dict = {"results": [], "scanned_at": None, "error": ""}

    # ---- reading

    def _wireless(self, name: str) -> bool:
        base = os.path.join(self._sys, "class/net", name)
        return os.path.isdir(os.path.join(base, "wireless")) or os.path.exists(
            os.path.join(base, "phy80211")
        )

    def _driver(self, name: str) -> str:
        try:
            return os.path.basename(
                os.readlink(os.path.join(self._sys, "class/net", name, "device/driver"))
            )
        except OSError:
            return ""

    def routes(self) -> list[dict]:
        routes = []
        for entry in _json(self._run(["ip", "-j", "route", "show", "default"], timeout=10)):
            if not isinstance(entry, dict) or not entry.get("dev"):
                continue
            metric = entry.get("metric", 0)
            routes.append(
                {
                    "device": entry["dev"],
                    "gateway": entry.get("gateway", ""),
                    "metric": metric if isinstance(metric, int) else 0,
                    "source": entry.get("prefsrc", ""),
                    "protocol": entry.get("protocol", ""),
                }
            )
        routes.sort(key=lambda route: route["metric"])
        return routes

    def interfaces(self, *, details: bool = True) -> list[dict]:
        """Every interface except loopback. `details` adds networkd's view and the
        Wi-Fi link (one `iw` call per wireless interface)."""
        setup = (
            parse_networkctl(
                self._run(["networkctl", "list", "--no-legend", "--no-pager"], timeout=10).stdout
            )
            if details
            else {}
        )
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
            if name == HALOW_INTERFACE:
                kind = "halow"
            elif wireless:
                kind = "wifi"
            elif entry.get("link_type") == "ether":
                kind = "ethernet"
            else:
                kind = str(entry.get("link_type", ""))
            item = {
                "name": name,
                "state": str(entry.get("operstate", "UNKNOWN")).lower(),
                "up": "UP" in (entry.get("flags") or []),
                "carrier": "NO-CARRIER" not in (entry.get("flags") or []),
                "mac": entry.get("address", ""),
                "mtu": entry.get("mtu"),
                "kind": kind,
                "ipv4": ipv4,
                "ipv6": ipv6,
                "driver": self._driver(name),
            }
            if details:
                item["networkd"] = setup.get(name)
                # The HaLow driver reports placeholder 5 GHz figures through nl80211.
                if wireless and name != HALOW_INTERFACE:
                    item["wifi"] = parse_iw_link(
                        self._run(["iw", "dev", name, "link"], timeout=10).stdout
                    )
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

    def _wpa(self, *args: str, timeout: float = 10):
        return self._run(
            ["wpa_cli", "-s", self._client_dir, "-i", WIFI_INTERFACE, *args], timeout=timeout
        )

    def _supplicant(self) -> dict:
        result = self._wpa("status")
        if result.returncode != 0:
            return {"available": False, "error": failure_text(result, "wpa_cli status")}
        values = parse_key_values(result.stdout)
        return {
            "available": True,
            "error": "",
            "state": values.get("wpa_state", ""),
            "ssid": values.get("ssid", ""),
            "bssid": values.get("bssid", ""),
            "key_mgmt": values.get("key_mgmt", ""),
            "ip_address": values.get("ip_address", ""),
        }

    def wifi(self, interfaces: list[dict] | None = None) -> dict:
        interfaces = interfaces if interfaces is not None else self.interfaces()
        wlan = next((i for i in interfaces if i["name"] == WIFI_INTERFACE), None)
        try:
            saved, file_errors = self.netplan.saved()
            saved_error = "; ".join(file_errors)
        except UnavailableError as exc:
            saved, saved_error = [], str(exc)
        supplicant = self._supplicant() if wlan else {"available": False, "error": ""}
        current = supplicant.get("ssid") if supplicant.get("state") == "COMPLETED" else ""
        for network in saved:
            network["current"] = bool(current) and network["ssid"] == current
        with self._scan_lock:
            scan = dict(self._scan)
        return {
            "interface": WIFI_INTERFACE,
            "present": wlan is not None,
            "link": (wlan or {}).get("wifi"),
            "ipv4": (wlan or {}).get("ipv4", []),
            "supplicant": supplicant,
            "saved": saved,
            "saved_error": saved_error,
            "panel_file": PANEL_FILE,
            "scan": scan,
            "job": self.jobs.current(),
            "busy": self.jobs.busy,
        }

    def summary(self) -> dict:
        """wlan0 for the Overview: one `iw` call, no supplicant or netplan reads."""
        interfaces = self.interfaces(details=False)
        wlan = next((i for i in interfaces if i["name"] == WIFI_INTERFACE), None)
        link = (
            parse_iw_link(self._run(["iw", "dev", WIFI_INTERFACE, "link"], timeout=10).stdout)
            if wlan
            else None
        )
        return {
            "present": wlan is not None,
            "ipv4": (wlan or {}).get("ipv4", []),
            "link": link,
            "interfaces": interfaces,
        }

    def state(self, local_address: str = "") -> dict:
        interfaces = self.interfaces()
        return {
            "interfaces": interfaces,
            "routes": self.routes(),
            "via": self.owner_of(interfaces, local_address) if local_address else "",
            "wifi": self.wifi(interfaces),
            "read_at": self._wall(),
        }

    # ---- scan

    def scan(self) -> dict:
        if not os.path.exists(os.path.join(self._sys, "class/net", WIFI_INTERFACE)):
            raise UnavailableError(f"{WIFI_INTERFACE} is not present: there is nothing to scan.")
        if not self._scan_lock.acquire(blocking=False):
            raise CommandError("A scan is already running.")
        try:
            for attempt in range(SCAN_ATTEMPTS):
                result = self._run(["iw", "dev", WIFI_INTERFACE, "scan"], timeout=30)
                if result.returncode == 0:
                    break
                if "busy" not in (result.stderr + result.stdout).lower():
                    break
                if attempt + 1 < SCAN_ATTEMPTS:
                    self._sleep(2.0)
            if result.returncode != 0:
                self._scan = {**self._scan, "error": failure_text(result, "iw scan")}
                raise CommandError(self._scan["error"])
            self._scan = {
                "results": parse_scan(result.stdout),
                "scanned_at": self._wall(),
                "error": "",
            }
            return dict(self._scan)
        finally:
            self._scan_lock.release()

    # ---- changes

    def _apply(self, job) -> CommandError | None:
        """netplan generate + restart wlan0's supplicant; the error instead of raising."""
        job.step("netplan generate")
        result = self._run(["netplan", "generate"], timeout=60)
        if result.returncode != 0:
            return CommandError(failure_text(result, "netplan generate"))
        job.step(f"systemctl restart {SUPPLICANT_UNIT}")
        result = self._run(["systemctl", "restart", SUPPLICANT_UNIT], timeout=60)
        if result.returncode != 0:
            return CommandError(failure_text(result, f"systemctl restart {SUPPLICANT_UNIT}"))
        return None

    def _has_ipv4(self) -> bool:
        for entry in _json(
            self._run(["ip", "-j", "-4", "addr", "show", "dev", WIFI_INTERFACE], timeout=10)
        ):
            if isinstance(entry, dict) and any(
                isinstance(a, dict) and a.get("family") == "inet"
                for a in entry.get("addr_info") or []
            ):
                return True
        return False

    def _wait_for(self, ssid: str | None) -> str:
        """The SSID wlan0 associated to (with an IPv4 address) within the verify time;
        "" when it did not. `ssid` None accepts any network."""
        deadline = self._monotonic() + self._verify_s
        while True:
            status = self._supplicant()
            if (
                status.get("state") == "COMPLETED"
                and (ssid is None or status.get("ssid") == ssid)
                and self._has_ipv4()
            ):
                return status.get("ssid") or "?"
            if self._monotonic() >= deadline:
                return ""
            self._sleep(POLL_S)

    def _select(self, ssid: str, job) -> None:
        result = self._wpa("list_networks")
        network = next((n for n in parse_list_networks(result.stdout) if n["ssid"] == ssid), None)
        if network is None:
            job.step(f"{ssid} is not in the supplicant's list; it picks the network itself")
            return
        job.step(f"wpa_cli select_network {network['id']}")
        self._wpa("select_network", str(network["id"]))

    def _rollback(self, job, originals: dict[str, bytes | None], reason: str) -> tuple[str, str]:
        job.step("restoring the previous netplan files")
        try:
            for name, payload in originals.items():
                if read_optional(self.netplan.path(name)) == payload:
                    continue
                if payload is None:
                    try:
                        os.unlink(self.netplan.path(name))
                    except FileNotFoundError:
                        pass
                else:
                    write_atomic(self.netplan.path(name), payload, 0o600)
        except OSError as exc:
            return FAILED, f"{reason} Restoring the netplan files failed too: {exc}"
        error = self._apply(job)
        if error is not None:
            return FAILED, f"{reason} Re-applying the previous configuration failed: {error}"
        back = self._wait_for(None)
        if back:
            return ROLLED_BACK, f"{reason} The previous configuration is back; wlan0 is on {back}."
        return (
            ROLLED_BACK,
            f"{reason} The previous configuration is back, but wlan0 has not associated yet.",
        )

    def _change(self, job, edit, verify_ssid: str | None, select: str | None) -> tuple[str, str]:
        names = self.netplan.files()
        originals = {name: read_optional(self.netplan.path(name)) for name in names}
        originals.setdefault(PANEL_FILE, read_optional(self.netplan.path(PANEL_FILE)))
        job.step("writing the netplan file")
        try:
            edit()
        except (OSError, ValidationError) as exc:
            return FAILED, f"The netplan file could not be written: {exc}"
        error = self._apply(job)
        if error is not None:
            return self._rollback(job, originals, f"Applying failed: {error}.")
        if select:
            self._select(select, job)
        job.step(f"waiting up to {self._verify_s:g} s for wlan0 to associate")
        reached = self._wait_for(verify_ssid)
        if select:
            self._wpa("enable_network", "all")  # every saved network stays a candidate
        if not reached:
            target = verify_ssid or "any network"
            return self._rollback(
                job, originals, f"wlan0 did not associate to {target} within {self._verify_s:g} s."
            )
        return SUCCEEDED, f"wlan0 is on {reached}."

    def join(self, values) -> dict:
        if not isinstance(values, dict):
            raise ValidationError("Invalid request.")
        ssid = validate_ssid(values.get("ssid"))
        auth = validate_auth(values.get("security"), values.get("passphrase"))
        saved, _ = self.netplan.saved()
        target = next((n["file"] for n in saved if n["ssid"] == ssid), PANEL_FILE)

        def work(job):
            return self._change(
                job, lambda: self.netplan.set_point(target, ssid, auth), ssid, select=ssid
            )

        return {"job": self.jobs.start("join", f"Joining {ssid}", work)}

    def forget(self, values) -> dict:
        if not isinstance(values, dict):
            raise ValidationError("Invalid request.")
        ssid = validate_ssid(values.get("ssid"))
        saved, _ = self.netplan.saved()
        network = next((n for n in saved if n["ssid"] == ssid), None)
        if network is None:
            raise ValidationError(f"{ssid} is not a saved network.")
        if len(saved) == 1:
            raise ValidationError(
                f"{ssid} is the only saved network: forgetting it would leave wlan0 with none."
            )

        def work(job):
            return self._change(
                job, lambda: self.netplan.remove_point(network["file"], ssid), None, select=None
            )

        return {"job": self.jobs.start("forget", f"Forgetting {ssid}", work)}
