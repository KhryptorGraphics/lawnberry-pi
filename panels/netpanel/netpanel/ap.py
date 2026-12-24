"""Access points and the LAN relay behind them.

Every access point runs under hostapd and joins the bridge ``br-ap``. The relay
supervisor turns that bridge into an extension of the uplink's LAN: a DHCP relay,
plus proxy ARP for each client's address on the uplink and for the whole LAN
towards the clients. It also announces the clients on the uplink, because some
Wi-Fi chips never hear the question. Clients are therefore addressed by the LAN's own DHCP server
and both sides reach each other. A plain layer-2 bridge is not an option, because
a Wi-Fi station uplink cannot carry other devices' MAC addresses.

Systemd runs the long-lived parts through this module's command line::

    python3 -m netpanel.ap run <radio>      # netpanel-ap@<radio>.service
    python3 -m netpanel.ap cleanup <radio>
    python3 -m netpanel.ap relay            # netpanel-relay.service
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

STATE_DIR = Path(os.environ.get("NETPANEL_STATE_DIR", "/etc/netpanel")) / "ap"
RUN_DIR = Path("/run/netpanel")
CTRL_DIR = RUN_DIR / "hostapd"
RELAY_STATE = RUN_DIR / "relay.json"
RELAY_SETTINGS = STATE_DIR / "relay-settings.json"
RELAY_UNIT = "netpanel-relay.service"
BRIDGE = "br-ap"
NET = Path("/sys/class/net")
# Seconds between two announcements of the clients on the uplink. A host that looks for a client
# asks for three seconds before it gives up, so one announcement always falls into that time.
ANNOUNCE_S = 2
# Only a client heard within this many seconds is announced. One that moved to another access
# point stays in hostapd's list for minutes, and two relays must not claim it by turns.
ANNOUNCE_IDLE_S = 15
# Policy-routing table (and rule priority) that sends relayed DHCP replies into the bridge.
OFFER_TABLE = "4737"
COUNTRY = "US"

HOSTAPD = {"wifi": "/usr/sbin/hostapd", "halow": "/usr/local/sbin/hostapd_s1g"}
HOSTAPD_CLI = {"wifi": "/usr/sbin/hostapd_cli", "halow": "/usr/local/sbin/hostapd_cli_s1g"}

# US 802.11ah channels: centre frequency = 902 MHz + 0.5 MHz x channel number.
# The module's US board configuration (Quectel BCF, section .regdom_US) flags
# the outermost 1 and 2 MHz channels, so they are neither offered nor used as
# a primary channel.
HALOW_EDGE_CHANNELS = {1: (1, 51), 2: (2, 50)}
HALOW_CHANNELS = {
    8: (12, 28, 44),
    4: (8, 16, 24, 32, 40, 48),
    2: tuple(range(6, 47, 4)),
    1: tuple(range(3, 50, 2)),
}
HALOW_OP_CLASS = {1: 68, 2: 69, 4: 70, 8: 71}
HALOW_BAND_CENTRE_MHZ = 915.0

# FCC 15.247(b)(3)/(4): 30 dBm conducted into antennas of up to 6 dBi; above
# 6 dBi the conducted limit drops dB for dB, i.e. 36 dBm EIRP. The driver
# applies no antenna gain of its own, so this cap is the only one that does.
ANTENNA_GAIN_DBI = 10
HALOW_MAX_TX_DBM = min(30, 36 - ANTENNA_GAIN_DBI)

WIFI_CHANNELS_24 = tuple(range(1, 12))
WIFI_CHANNELS_5 = (36, 40, 44, 48, 149, 153, 157, 161, 165)
WIFI_DRIVER_LABELS = {"aicwf_sdio": "Built-in Wi-Fi", "iwlwifi": "Intel Wi-Fi"}

_RADIO_ID = re.compile(r"^[A-Za-z0-9_.-]{1,12}$")
_phy_cache: dict[tuple[str, str], dict] = {}


class ApError(Exception):
    """A failure whose message is meant for the person using the panel."""


def _run(argv: list[str], timeout: float = 15) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(argv, 1, "", str(exc))


def _unit(radio_id: str) -> str:
    return f"netpanel-ap@{radio_id}.service"


def _is_active(unit: str) -> bool:
    return _run(["systemctl", "is-active", "--quiet", unit]).returncode == 0


# ---------------------------------------------------------------- discovery


def _interfaces_by_phy() -> dict[str, list[dict]]:
    """Parse ``iw dev`` into {phy: [{name, type, freq}]}."""
    phys: dict[str, list[dict]] = {}
    current: dict | None = None
    phy = ""
    for line in _run(["iw", "dev"]).stdout.splitlines():
        text = line.strip()
        if line.startswith("phy#"):
            phy = "phy" + line[4:].strip()
            phys[phy] = []
            current = None
        elif text.startswith("Interface "):
            current = {"name": text[10:], "type": "", "freq": 0}
            phys[phy].append(current)
        elif text.startswith("Unnamed/"):
            current = None
        elif current is not None and text.startswith("type "):
            current["type"] = text[5:]
        elif current is not None and text.startswith("channel "):
            match = re.search(r"\((\d+) MHz\)", text)
            if match:
                current["freq"] = int(match.group(1))
    return phys


def _driver(iface: str) -> str:
    return os.path.basename(os.path.realpath(f"/sys/class/net/{iface}/device/driver"))


def _phy_caps(phy: str, driver: str) -> dict:
    """AP capability of a wiphy; cached because it never changes for a driver."""
    key = (phy, driver)
    if key not in _phy_cache:
        info = _run(["iw", "phy", phy, "info"]).stdout
        modes = re.search(r"Supported interface modes:\n((?:\t\t \* .*\n)+)", info)
        ap = bool(modes and re.search(r"\* AP\n", modes.group(1)))
        combos = info.split("valid interface combinations:", 1)[-1]
        concurrent = any(
            re.search(r"#\{[^}]*\bmanaged\b", combo) and re.search(r"#\{[^}]*\bAP\b", combo)
            for combo in combos.split("\n\t\t * ")
        )
        _phy_cache[key] = {
            "ap": ap,
            "concurrent": ap and concurrent,
            "band5": bool(re.search(r"\b5180(\.0)? MHz", info)),
        }
    return _phy_cache[key]


def _discover() -> list[dict]:
    """Radios present now, plus configured HaLow radios that are not attached."""
    radios: list[dict] = []
    for phy, ifaces in _interfaces_by_phy().items():
        if not ifaces:
            continue
        driver = _driver(ifaces[0]["name"])
        if driver.startswith("morse"):
            iface = ifaces[0]["name"]
            radios.append(
                {
                    "id": iface,
                    "kind": "halow",
                    "phy": phy,
                    "present": True,
                    "ap_iface": iface,
                    "station": None,
                    "driver": driver,
                    "label": f"HaLow radio ({iface})",
                }
            )
            continue
        station = next((i for i in ifaces if i["type"] == "managed" and not i["name"].startswith("ap-")), None)
        if station is None:
            continue
        name = station["name"]
        radios.append(
            {
                "id": name,
                "kind": "wifi",
                "phy": phy,
                "present": True,
                "ap_iface": f"ap-{name}",
                "station": station,
                "driver": driver,
                "caps": _phy_caps(phy, driver),
                "label": f"{WIFI_DRIVER_LABELS.get(driver, 'Wi-Fi adapter')} ({name})",
            }
        )
    present = {radio["id"] for radio in radios}
    if STATE_DIR.is_dir():
        for path in sorted(STATE_DIR.glob("halow*.json")):
            if path.stem not in present and _RADIO_ID.match(path.stem):
                radios.append(
                    {
                        "id": path.stem,
                        "kind": "halow",
                        "phy": None,
                        "present": False,
                        "ap_iface": path.stem,
                        "station": None,
                        "driver": "",
                        "label": f"HaLow radio ({path.stem})",
                    }
                )
    return sorted(radios, key=lambda radio: (radio["kind"] != "wifi", radio["id"]))


def _find(radio_id: str) -> dict:
    if isinstance(radio_id, str) and _RADIO_ID.match(radio_id):
        for radio in _discover():
            if radio["id"] == radio_id:
                return radio
    raise ApError("Unknown radio.")


# ------------------------------------------------------------ configuration


def _defaults(radio: dict) -> dict:
    host = socket.gethostname()
    if radio["kind"] == "halow":
        return {
            "enabled": False,
            "ssid": f"{host}-{radio['id']}",
            "passphrase": "",
            "channel": "8:12",
            "tx_power": HALOW_MAX_TX_DBM,
            "country": COUNTRY,
            "beacon_int": 100,
            "dtim_period": 2,
        }
    return {"enabled": False, "ssid": f"{host}-ap", "passphrase": "", "channel": "auto"}


def _load(radio: dict) -> dict:
    config = _defaults(radio)
    try:
        config.update(json.loads((STATE_DIR / f"{radio['id']}.json").read_text()))
    except (OSError, ValueError):
        pass
    return config


def _save(radio_id: str, config: dict) -> None:
    STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = STATE_DIR / f"{radio_id}.json"
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump(config, handle, indent=2)
        handle.write("\n")
    os.replace(tmp, path)


def _halow_label(width: int, channel: int) -> str:
    centre = 902 + channel / 2
    return f"{width} MHz wide, channel {channel} ({centre - width / 2:g}-{centre + width / 2:g} MHz)"


def _channel_choices(radio: dict) -> list[dict]:
    if radio["kind"] == "halow":
        return [
            {"value": f"{width}:{channel}", "label": _halow_label(width, channel)}
            for width in (8, 4, 2, 1)
            for channel in HALOW_CHANNELS[width]
        ]
    choices = [{"value": "auto", "label": "Automatic (channel 6, or the uplink's channel)"}]
    choices += [{"value": str(c), "label": f"{c} (2.4 GHz)"} for c in WIFI_CHANNELS_24]
    if radio.get("caps", {}).get("band5"):
        choices += [{"value": str(c), "label": f"{c} (5 GHz)"} for c in WIFI_CHANNELS_5]
    return choices


def _fields(radio: dict) -> list[dict]:
    halow = radio["kind"] == "halow"
    fields = [
        {"name": "enabled", "label": "Enabled", "type": "checkbox"},
        {"name": "ssid", "label": "Network name", "type": "text", "required": True, "maxlength": 32},
        {
            "name": "passphrase",
            "type": "password",
            "minlength": 8,
            "maxlength": 63,
            "label": "Passphrase (WPA3-SAE)" if halow else "Passphrase (WPA2)",
        },
        {
            "name": "channel",
            "label": "Channel",
            "type": "select",
            "choices": _channel_choices(radio),
            "help": ""
            if halow
            else "While this radio is also the Wi-Fi uplink, the access point has to share the "
            "uplink's channel and this setting is ignored.",
        },
    ]
    if halow:
        fields.append(
            {
                "name": "tx_power",
                "label": "Transmit power",
                "type": "number",
                "min": 0,
                "max": HALOW_MAX_TX_DBM,
                "step": 1,
                "unit": "dBm",
                "help": f"Conducted power. {HALOW_MAX_TX_DBM} dBm is the FCC limit for a "
                f"{ANTENNA_GAIN_DBI} dBi antenna (36 dBm EIRP). This is an upper bound: "
                "the module never exceeds its own calibrated maximum for the channel, "
                "which is lower on the channels at the band edges.",
            }
        )
        fields.append(
            {
                "name": "country",
                "label": "Country code",
                "type": "text",
                "minlength": 2,
                "maxlength": 2,
                "help": "Two-letter ISO 3166-1 alpha-2 regulatory domain (for example US). "
                "It selects the allowed channels and transmit-power rules; changing it "
                "restarts the access point.",
            }
        )
        fields.append(
            {
                "name": "beacon_int",
                "label": "Beacon interval",
                "type": "number",
                "min": 20,
                "max": 1000,
                "step": 1,
                "unit": "TU",
                "help": "Beacons per second = 1024 / this value. 100 TU (about 10 beacons/s) "
                "is the usual choice; shorter intervals find clients faster but cost airtime.",
            }
        )
        fields.append(
            {
                "name": "dtim_period",
                "label": "DTIM period",
                "type": "number",
                "min": 1,
                "max": 10,
                "step": 1,
                "help": "Beacons between delivery-traffic indications. Larger values let sleeping "
                "clients sleep longer at the cost of multicast latency.",
            }
        )
    return fields


def _validate(radio: dict, values: dict) -> dict:
    if not isinstance(values, dict):
        raise ApError("Invalid settings.")
    config = {"enabled": values.get("enabled") is True}
    ssid = values.get("ssid")
    if not isinstance(ssid, str) or not 1 <= len(ssid.encode()) <= 32:
        raise ApError("The network name must be 1 to 32 bytes long.")
    if any(ord(char) < 32 or ord(char) == 127 for char in ssid):
        raise ApError("The network name must not contain control characters.")
    config["ssid"] = ssid
    passphrase = values.get("passphrase", "")
    if not isinstance(passphrase, str):
        raise ApError("Invalid passphrase.")
    if passphrase or config["enabled"]:
        if not 8 <= len(passphrase) <= 63:
            raise ApError("The passphrase must be 8 to 63 characters long.")
        if any(not 32 <= ord(char) <= 126 for char in passphrase) or passphrase != passphrase.strip():
            raise ApError(
                "The passphrase may only use printable ASCII characters and must not start or end with a space."
            )
    config["passphrase"] = passphrase
    channel = values.get("channel")
    if channel not in {choice["value"] for choice in _channel_choices(radio)}:
        raise ApError("Choose one of the listed channels.")
    config["channel"] = channel
    if radio["kind"] == "halow":
        power = values.get("tx_power")
        if isinstance(power, bool) or not isinstance(power, (int, float)) or not 0 <= power <= HALOW_MAX_TX_DBM:
            raise ApError(f"Transmit power must be between 0 and {HALOW_MAX_TX_DBM} dBm.")
        config["tx_power"] = int(power)
        country = values.get("country", COUNTRY)
        if not isinstance(country, str) or not re.fullmatch(r"[A-Z]{2}", country):
            raise ApError("The country code must be two upper-case letters (ISO 3166-1 alpha-2), for example US.")
        config["country"] = country
        beacon = values.get("beacon_int", 100)
        if isinstance(beacon, bool) or not isinstance(beacon, (int, float)) or not 20 <= beacon <= 1000:
            raise ApError("The beacon interval must be between 20 and 1000 TU.")
        config["beacon_int"] = int(beacon)
        dtim = values.get("dtim_period", 2)
        if isinstance(dtim, bool) or not isinstance(dtim, (int, float)) or not 1 <= dtim <= 10:
            raise ApError("The DTIM period must be between 1 and 10.")
        config["dtim_period"] = int(dtim)
    return config


def _unsupported(radio: dict) -> str:
    """Why this radio cannot host an access point, or '' if it can."""
    if radio["kind"] == "halow":
        return ""
    caps = radio["caps"]
    if not caps["ap"]:
        return "This adapter's driver does not support access-point mode."
    if not caps["concurrent"]:
        return "This adapter cannot run an access point alongside its client connection."
    return ""


# ------------------------------------------------------------------- status


def _hostapd_status(radio: dict) -> dict:
    out = _run([HOSTAPD_CLI[radio["kind"]], "-p", str(CTRL_DIR), "-i", radio["ap_iface"], "status"], timeout=5).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def _clients(radio: dict) -> list[dict]:
    neighbours = {}
    try:
        for entry in json.loads(_run(["ip", "-j", "-4", "neigh", "show", "dev", BRIDGE]).stdout or "[]"):
            if entry.get("lladdr"):
                neighbours[entry["lladdr"].lower()] = entry.get("dst", "")
    except ValueError:
        pass
    clients: list[dict] = []
    for line in _run(["iw", "dev", radio["ap_iface"], "station", "dump"]).stdout.splitlines():
        text = line.strip()
        if text.startswith("Station "):
            mac = text.split()[1].lower()
            clients.append({"mac": mac, "ip": neighbours.get(mac, ""), "signal": ""})
        elif text.startswith("signal:") and clients and radio["kind"] == "wifi":
            # The Morse driver reports a placeholder signal through nl80211;
            # HaLow radio metrics come from netpanel.halow instead.
            clients[-1]["signal"] = " ".join(text.split()[1:3])
    return clients


def _state(radio: dict, config: dict) -> dict:
    if not radio["present"]:
        return {
            "running": False,
            "clients": [],
            "detail": "Radio not detected. Settings are kept and applied when it appears.",
        }
    if not _is_active(_unit(radio["id"])):
        return {"running": False, "clients": [], "detail": "Stopped."}
    status = _hostapd_status(radio)
    if status.get("state") != "ENABLED":
        return {"running": False, "clients": [], "detail": "Starting."}
    if radio["kind"] == "halow":
        width, channel = (int(part) for part in config["channel"].split(":"))
        where = _halow_label(width, channel)
    else:
        where = f"channel {status.get('channel', '?')} ({status.get('freq', '?')} MHz)"
    return {"running": True, "clients": _clients(radio), "detail": f"Broadcasting on {where}."}


def list_radios() -> list[dict]:
    radios = []
    for radio in _discover():
        config = _load(radio)
        note = _unsupported(radio)
        radios.append(
            {
                "id": radio["id"],
                "label": radio["label"],
                "kind": radio["kind"],
                "available": not note,
                "note": note,
                "fields": _fields(radio),
                "values": config,
                "state": _state(radio, config) if not note else {"running": False, "detail": "", "clients": []},
            }
        )
    return radios


def relay_settings() -> dict:
    """The DHCP relay's optional unicast server; empty means broadcast on the uplink."""
    try:
        data = json.loads(RELAY_SETTINGS.read_text())
    except (OSError, ValueError):
        data = {}
    server = data.get("server", "")
    return {"server": server if isinstance(server, str) else ""}


def set_relay_settings(values: dict) -> dict:
    server = values.get("server", "") if isinstance(values, dict) else ""
    if not isinstance(server, str):
        raise ApError("Invalid DHCP server address.")
    server = server.strip()
    if server:
        try:
            ipaddress.IPv4Address(server)
        except ValueError:
            raise ApError("The DHCP server must be an IPv4 address, for example 192.168.1.1.") from None
    STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = RELAY_SETTINGS.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump({"server": server}, handle, indent=2)
        handle.write("\n")
    os.replace(tmp, RELAY_SETTINGS)
    result = _run(["systemctl", "restart", RELAY_UNIT], timeout=40)
    if result.returncode != 0:
        raise ApError(f"The relay could not be restarted: {result.stderr.strip()}")
    return {"server": server}


def relay_status() -> dict:
    active = _is_active(RELAY_UNIT)
    settings = relay_settings()
    try:
        state = json.loads(RELAY_STATE.read_text()) if active else {}
    except (OSError, ValueError):
        state = {}
    uplink = state.get("uplink", "")
    mode = "unicast" if settings["server"] else "broadcast"
    if not active:
        detail = "Idle. Starts with the first access point."
    elif uplink:
        detail = (
            f"Access-point clients reach the LAN through {uplink} "
            f"({state.get('address', '')}); the LAN's DHCP server assigns their addresses."
        )
    else:
        detail = "Waiting for an uplink with an IPv4 address."
    return {"active": active, "uplink": uplink, "server": settings["server"], "mode": mode, "detail": detail}


def restart_ap(radio_id: str) -> dict:
    radio = _find(radio_id)
    unit = _unit(radio["id"])
    result = _run(["systemctl", "restart", unit], timeout=40)
    if result.returncode != 0:
        raise ApError(f"The access point could not be restarted: {result.stderr.strip()}")
    return {"radio": radio["id"], "unit": unit}


def kick_station(radio_id: str, mac: str) -> dict:
    radio = _find(radio_id)
    if not isinstance(mac, str) or not re.fullmatch(r"(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}", mac):
        raise ApError("Invalid station MAC address.")
    result = _run(
        [HOSTAPD_CLI[radio["kind"]], "-p", str(CTRL_DIR), "-i", radio["ap_iface"], "deauthenticate", mac.lower()],
        timeout=10,
    )
    if result.returncode != 0:
        raise ApError(f"The station could not be disconnected: {(result.stderr or result.stdout).strip()}")
    return {"radio": radio["id"], "mac": mac.lower()}


# -------------------------------------------------------------------- apply


def _journal_tail(unit: str) -> str:
    out = _run(["journalctl", "-u", unit, "-n", "6", "--no-pager", "-o", "cat"]).stdout
    return " | ".join(line.strip() for line in out.splitlines() if line.strip())


def apply(radio_id: str, values: dict) -> None:
    radio = _find(radio_id)
    note = _unsupported(radio)
    if note:
        raise ApError(note)
    config = _validate(radio, values)
    _save(radio["id"], config)
    unit = _unit(radio["id"])
    # HaLow units are started by udev when the radio appears; Wi-Fi units by systemd at boot.
    boot = radio["kind"] == "wifi"
    if not config["enabled"]:
        _run(["systemctl", "disable", "--now", unit] if boot else ["systemctl", "stop", unit], timeout=40)
        return
    if boot:
        _run(["systemctl", "enable", unit])
    if not radio["present"]:
        return
    result = _run(["systemctl", "restart", unit], timeout=40)
    if result.returncode != 0:
        raise ApError(f"The access point could not be started: {result.stderr.strip()}")
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        if not _is_active(unit):
            break
        if _hostapd_status(radio).get("state") == "ENABLED":
            return
        time.sleep(1)
    raise ApError(f"The access point did not come up. {_journal_tail(unit)}")


# ------------------------------------------------------- hostapd supervision


def _hex(text: str) -> str:
    return text.encode().hex()


def _common_conf(radio: dict, config: dict) -> list[str]:
    return [
        f"interface={radio['ap_iface']}",
        f"bridge={BRIDGE}",
        "driver=nl80211",
        f"ctrl_interface={CTRL_DIR}",
        f"ssid2={_hex(config['ssid'])}",
        f"country_code={config.get('country', COUNTRY)}",
        f"beacon_int={config.get('beacon_int', 100)}",
        f"dtim_period={config.get('dtim_period', 2)}",
        "wmm_enabled=1",
        "wpa=2",
        "rsn_pairwise=CCMP",
    ]


def _wifi_channel(radio_id: str, config: dict) -> int:
    """The uplink's channel while the radio is associated, else the configured one."""
    link = _run(["iw", "dev", radio_id, "link"]).stdout
    match = re.search(r"freq: (\d+)", link)
    if match:
        freq = int(match.group(1))
        return 14 if freq == 2484 else (freq - 2407) // 5 if freq < 3000 else (freq - 5000) // 5
    return 6 if config["channel"] == "auto" else int(config["channel"])


def _wifi_conf(radio: dict, config: dict, channel: int) -> list[str]:
    return _common_conf(radio, config) + [
        "ieee80211d=1",
        f"hw_mode={'g' if channel <= 14 else 'a'}",
        f"channel={channel}",
        "ieee80211n=1",
        "wpa_key_mgmt=WPA-PSK",
        f"wpa_passphrase={config['passphrase']}",
    ]


def _halow_primary_index(width: int, channel: int) -> int:
    """Index of the primary 1 MHz channel within the operating channel.

    The primary sits as close to the outer edge of the band as the module allows,
    so two radios on the outermost channels keep their primaries furthest apart.
    Channel numbers follow hostapd_s1g's morse_calculate_primary_s1g_channel().
    """
    upper = 902 + channel / 2 > HALOW_BAND_CENTRE_MHZ
    for index in range(width - 1, -1, -1) if upper else range(width):
        primary_1mhz = channel - (width - 1) + 2 * index
        primary_2mhz = channel - (width - 2) + 4 * (index // 2)
        if primary_1mhz not in HALOW_EDGE_CHANNELS[1] and (width == 1 or primary_2mhz not in HALOW_EDGE_CHANNELS[2]):
            return index
    return 0


def _halow_conf(radio: dict, config: dict) -> list[str]:
    width, channel = (int(part) for part in config["channel"].split(":"))
    return _common_conf(radio, config) + [
        "hw_mode=a",
        "ieee80211ah=1",
        f"op_class={HALOW_OP_CLASS[width]}",
        f"channel={channel}",
        f"s1g_prim_chwidth={1 if width >= 2 else 0}",
        f"s1g_prim_1mhz_chan_index={_halow_primary_index(width, channel)}",
        "s1g_capab=[SHORT-GI-ALL]",
        "wpa_key_mgmt=SAE",
        "ieee80211w=2",
        "sae_pwe=1",
        f"sae_password={config['passphrase']}",
    ]


def _write_conf(radio: dict, lines: list[str]) -> str:
    CTRL_DIR.mkdir(mode=0o750, parents=True, exist_ok=True)
    path = RUN_DIR / f"hostapd-{radio['id']}.conf"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write("\n".join(lines) + "\n")
    return str(path)


def _serve_wifi(radio: dict, config: dict) -> int:
    """Run hostapd on a virtual AP interface, following the uplink's channel."""
    apif = radio["ap_iface"]
    if not os.path.exists(f"/sys/class/net/{apif}"):
        added = _run(["iw", "dev", radio["id"], "interface", "add", apif, "type", "__ap"])
        if added.returncode != 0:
            print(f"cannot create {apif}: {added.stderr.strip()}", file=sys.stderr)
            return 1
    stopping = False
    child: subprocess.Popen | None = None

    def stop(*_args) -> None:
        nonlocal stopping
        stopping = True
        if child and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while not stopping:
        channel = _wifi_channel(radio["id"], config)
        child = subprocess.Popen([HOSTAPD["wifi"], _write_conf(radio, _wifi_conf(radio, config, channel))])
        while child.poll() is None and not stopping:
            time.sleep(5)
            if child.poll() is None and _wifi_channel(radio["id"], config) != channel:
                print("uplink changed channel; restarting the access point", file=sys.stderr)
                child.terminate()
                child.wait()
                break
        else:
            return 0 if stopping else child.returncode or 1
    return 0


def _exec_halow(radio: dict, config: dict) -> int:
    # A wiphy-wide limit stays in mac80211 (local->user_power_level) across
    # interface and hostapd restarts and caps every power the morse driver picks
    # for a channel (morse_mac_set_txpower); hostapd_s1g never sets power itself.
    power = _run(["iw", "phy", radio["phy"], "set", "txpower", "fixed", str(config["tx_power"] * 100)])
    if power.returncode != 0:
        print(f"cannot set transmit power: {power.stderr.strip()}", file=sys.stderr)
        return 1
    binary = HOSTAPD["halow"]
    os.execv(binary, [binary, _write_conf(radio, _halow_conf(radio, config))])
    return 1


def run_ap(radio_id: str) -> int:
    radio = _find(radio_id)
    config = _load(radio)
    if not config["enabled"]:
        return 0
    if not radio["present"]:
        print(f"{radio_id}: radio not present", file=sys.stderr)
        return 1
    # hostapd would create a missing bridge itself and tear it down again on exit,
    # so wait for the relay's bridge instead.
    deadline = time.monotonic() + 15
    while not os.path.exists(f"/sys/class/net/{BRIDGE}"):
        if time.monotonic() > deadline:
            print(f"{BRIDGE} is missing; is {RELAY_UNIT} running?", file=sys.stderr)
            return 1
        time.sleep(0.2)
    return _serve_wifi(radio, config) if radio["kind"] == "wifi" else _exec_halow(radio, config)


def cleanup(radio_id: str) -> int:
    if not _RADIO_ID.match(radio_id):
        return 1
    apif = f"ap-{radio_id}"
    if os.path.exists(f"/sys/class/net/{apif}"):
        _run(["iw", "dev", apif, "del"])
    (RUN_DIR / f"hostapd-{radio_id}.conf").unlink(missing_ok=True)
    return 0


# -------------------------------------------------------------------- relay


def _json(argv: list[str]) -> list:
    try:
        return json.loads(_run(argv).stdout or "[]")
    except ValueError:
        return []


def _uplink() -> tuple[str, str]:
    """Interface and address (a.b.c.d/len) behind the lowest-metric default route."""
    routes = [
        route
        for route in _json(["ip", "-j", "-4", "route", "show", "default"])
        if route.get("dev") not in (None, BRIDGE)
    ]
    routes.sort(key=lambda route: route.get("metric", 0))
    for route in routes:
        try:
            info = _json(["ip", "-j", "-4", "addr", "show", "dev", route["dev"], "scope", "global"])[0]["addr_info"][0]
            return route["dev"], f"{info['local']}/{info['prefixlen']}"
        except LookupError:
            continue
    return "", ""


def _sysctl(name: str, value: str | None = None) -> str:
    path = Path("/proc/sys/net/ipv4") / name
    if value is None:
        return path.read_text().strip()
    if path.exists():
        path.write_text(value)
    return value


def _present_macs() -> dict[str, float]:
    """MAC addresses behind the bridge now, each with the seconds since it was last
    heard: associated stations, plus whatever the bridge has learned on ports that
    are not radios (0)."""
    macs: dict[str, float] = {}
    wired: list[str] = []
    try:
        ports = os.listdir(NET / BRIDGE / "brif")
    except OSError:
        return macs
    for port in ports:
        if not (NET / port / "phy80211").exists():
            wired.append(port)
            continue
        mac = ""
        for line in _run(["iw", "dev", port, "station", "dump"]).stdout.splitlines():
            if line.startswith("Station "):
                mac = line.split()[1].lower()
                macs[mac] = 0.0
            elif line.strip().startswith("inactive time:"):
                macs[mac] = int(line.split()[2]) / 1000
    if wired:
        for entry in _json(["bridge", "-j", "fdb", "show", "br", BRIDGE]):
            if entry.get("ifname") in wired and entry.get("state") != "permanent":
                macs[entry.get("mac", "").lower()] = 0.0
    return macs


def _forget(uplink: str, ip: str, known: dict[str, str]) -> None:
    known.pop(ip, None)
    _run(["ip", "route", "del", f"{ip}/32", "dev", BRIDGE])
    _run(["ip", "neigh", "del", "proxy", ip, "dev", uplink])


def _offer_route(network: str | None) -> None:
    """Route DHCP replies (UDP 67 -> 68) sent from this host to `network` via
    the bridge, or remove that routing (None). dhcp-helper unicasts an offer to
    an address the client does not hold yet, before the relay has given it a
    host route, so the uplink's subnet route would otherwise carry it there."""
    while _run(["ip", "-4", "rule", "del", "pref", OFFER_TABLE]).returncode == 0:
        pass
    _run(["ip", "-4", "route", "flush", "table", OFFER_TABLE])
    if network:
        _run(["ip", "-4", "route", "add", network, "dev", BRIDGE, "table", OFFER_TABLE])
        _run(
            [
                "ip",
                "-4",
                "rule",
                "add",
                "pref",
                OFFER_TABLE,
                "iif",
                "lo",
                "ipproto",
                "udp",
                "sport",
                "67",
                "dport",
                "68",
                "lookup",
                OFFER_TABLE,
            ]
        )


def _sync_clients(uplink: str, address: str, known: dict[str, str], present: dict[str, float]) -> None:
    """Give every client behind the bridge a host route and a proxy-ARP entry on
    the uplink, and withdraw both once the client has left or stopped answering."""
    interface = ipaddress.ip_interface(address)
    unreachable: set[str] = set()
    for entry in _json(["ip", "-j", "-4", "neigh", "show", "dev", BRIDGE]):
        ip = entry.get("dst", "")
        mac = (entry.get("lladdr") or "").lower()
        if "FAILED" in entry.get("state", []):
            unreachable.add(ip)
        elif (
            mac in present
            and known.get(ip) != mac
            and ip != str(interface.ip)
            and ipaddress.ip_address(ip) in interface.network
        ):
            known[ip] = mac
            _run(["ip", "route", "replace", f"{ip}/32", "dev", BRIDGE])
            _run(["ip", "neigh", "replace", "proxy", ip, "dev", uplink])
    for ip, mac in list(known.items()):
        if ip in unreachable or mac not in present:
            _forget(uplink, ip, known)


def _announce(uplink: str, known: dict[str, str], present: dict[str, float]) -> None:
    """Say on the uplink that the clients are reached through this host, without being asked.

    The Wi-Fi chips of the Orange Pi (aic8800) and of the Pi Zero (brcmfmac) answer ARP for this
    host's own address in their firmware and drop every request for another one. The proxy-ARP
    entries are then never asked, and nobody on the LAN finds a client. The broadcast reply serves
    a host that is looking for a client, or that still has it at another access point. The reply
    to each neighbour renews what that host knows, so that it does not stop in the middle of a
    conversation to ask a question that is never heard."""
    clients = [ip for ip, mac in known.items() if present.get(mac, ANNOUNCE_IDLE_S) < ANNOUNCE_IDLE_S]
    if not clients:
        return
    everyone = b"\xff" * 6
    hosts = [
        (bytes.fromhex(entry["lladdr"].replace(":", "")), socket.inet_aton(entry["dst"]))
        for entry in _json(["ip", "-j", "-4", "neigh", "show", "dev", uplink])
        if entry.get("lladdr")
    ]
    try:
        own = bytes.fromhex((NET / uplink / "address").read_text().strip().replace(":", ""))
        with socket.socket(socket.AF_PACKET, socket.SOCK_RAW) as link:
            link.bind((uplink, 0))
            for client in map(socket.inet_aton, clients):
                sender = struct.pack("!HHHBBH", 0x0806, 1, 0x0800, 6, 4, 2) + own + client
                for mac, ip in [(everyone, client), *hosts]:
                    link.send(mac + own + sender + mac + ip)
    except OSError as exc:  # the uplink went away; relay() follows it in its next round
        print(f"cannot announce clients on {uplink}: {exc}", file=sys.stderr)


def relay() -> int:
    """Keep br-ap relayed to whichever interface carries the default route."""
    RUN_DIR.mkdir(mode=0o755, parents=True, exist_ok=True)
    forwarding_before = _sysctl("ip_forward")
    stopping = False

    def stop(*_args) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if not os.path.exists(f"/sys/class/net/{BRIDGE}"):
        subprocess.run(
            ["ip", "link", "add", BRIDGE, "type", "bridge", "stp_state", "0", "forward_delay", "0"], check=True
        )
    subprocess.run(["ip", "link", "set", BRIDGE, "up"], check=True)
    # Towards the clients the bridge answers ARP for everything on the uplink side.
    _sysctl(f"conf/{BRIDGE}/proxy_arp", "1")
    _sysctl(f"neigh/{BRIDGE}/proxy_delay", "0")
    monitor = subprocess.Popen(["ip", "monitor", "neigh", "dev", BRIDGE], stdout=subprocess.PIPE)
    os.set_blocking(monitor.stdout.fileno(), False)
    uplink = address = delay_before = ""
    announced = float("-inf")
    helper: subprocess.Popen | None = None
    known: dict[str, str] = {}

    def detach() -> None:
        nonlocal helper
        for ip in list(known):
            _forget(uplink, ip, known)
        if helper:
            helper.terminate()
            helper.wait()
            helper = None
            # Written as root before the relay dropped privileges, so it cannot remove it itself.
            (RUN_DIR / "dhcp-helper.pid").unlink(missing_ok=True)
        if uplink:
            _sysctl(f"neigh/{uplink}/proxy_delay", delay_before)
            _offer_route(None)

    try:
        while not stopping and monitor.poll() is None:
            target = _uplink()
            if target != (uplink, address) or (helper and helper.poll() is not None):
                detach()
                uplink, address = target
                subprocess.run(["ip", "-4", "addr", "flush", "dev", BRIDGE], check=False)
                if uplink:
                    # The bridge borrows the uplink's address: the DHCP relay signs
                    # requests with it and the LAN's server answers to it.
                    subprocess.run(["ip", "addr", "add", address.split("/")[0] + "/32", "dev", BRIDGE], check=True)
                    _offer_route(str(ipaddress.ip_interface(address).network))
                    _sysctl("ip_forward", "1")
                    delay_before = _sysctl(f"neigh/{uplink}/proxy_delay")
                    _sysctl(f"neigh/{uplink}/proxy_delay", "0")
                    settings = relay_settings()
                    if settings["server"]:
                        helper_args = [
                            "/usr/sbin/dhcp-helper",
                            "-n",
                            "-s",
                            settings["server"],
                            "-i",
                            BRIDGE,
                            "-r",
                            str(RUN_DIR / "dhcp-helper.pid"),
                        ]
                    else:
                        helper_args = [
                            "/usr/sbin/dhcp-helper",
                            "-n",
                            "-b",
                            uplink,
                            "-i",
                            BRIDGE,
                            "-r",
                            str(RUN_DIR / "dhcp-helper.pid"),
                        ]
                    helper = subprocess.Popen(helper_args)
                RELAY_STATE.write_text(json.dumps({"uplink": uplink, "address": address}))
            if uplink:
                clients_before = set(known)
                present = _present_macs()
                _sync_clients(uplink, address, known, present)
                if set(known) - clients_before or time.monotonic() - announced >= ANNOUNCE_S:
                    _announce(uplink, known, present)
                    announced = time.monotonic()
            # Wake on neighbour changes so a new client is routed before it announces itself.
            select.select([monitor.stdout], [], [], ANNOUNCE_S)
            try:
                while os.read(monitor.stdout.fileno(), 65536):
                    pass
            except BlockingIOError:
                pass
    finally:
        detach()
        monitor.terminate()
        _sysctl("ip_forward", forwarding_before)
        RELAY_STATE.unlink(missing_ok=True)
        subprocess.run(["ip", "link", "del", BRIDGE], check=False)
    return 0 if stopping else 1


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[1] == "run":
        return run_ap(argv[2])
    if len(argv) == 3 and argv[1] == "cleanup":
        return cleanup(argv[2])
    if len(argv) == 2 and argv[1] == "relay":
        return relay()
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
