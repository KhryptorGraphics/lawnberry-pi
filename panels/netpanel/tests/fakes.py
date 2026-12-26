"""Test doubles: a command runner that imitates nmcli/busctl/ip closely enough
to drive netpanel end to end, and an access-point backend.

Nothing here touches the real network.
"""

from __future__ import annotations

import json
import os
import threading

from netpanel.runner import CommandResult

os.environ["LAWNBERRY_SITE_FILE"] = os.devnull    # never the site file of the machine the tests run on

WIRED_UUID = "11111111-1111-4111-8111-111111111111"
HOME_UUID = "22222222-2222-4222-8222-222222222222"
OFFICE_UUID = "33333333-3333-4333-8333-333333333333"
HOTSPOT_UUID = "44444444-4444-4444-8444-444444444444"
OTHER_UUID = "55555555-5555-4555-8555-555555555555"
JOINED_UUID = "66666666-6666-4666-8666-666666666666"
WLAN0_MAC = "AA:BB:CC:00:00:02"
CHECKPOINT_PREFIX = "/org/freedesktop/NetworkManager/Checkpoint/"


def escape(value: str) -> str:
    """Escape a value the way tabular `nmcli -t` does."""
    return value.replace("\\", "\\\\").replace(":", "\\:")


def ok(stdout: str = "") -> CommandResult:
    return CommandResult(0, stdout, "")


def error(message: str, code: int = 10) -> CommandResult:
    return CommandResult(code, "", message + "\n")


class FakeRunner:
    """Records every call as (argv, input) and answers like the real tools."""

    def __init__(self):
        self.calls: list[tuple[list[str], str | None]] = []
        self.failures: list[tuple] = []  # (predicate(argv), CommandResult)
        self.checkpoints = 0
        self.live_checkpoint: str | None = None
        self.rollbacks: list[str] = []
        self.destroyed: list[str] = []
        self.routes = [
            {"dst": "default", "gateway": "192.168.1.1", "dev": "wlan0", "protocol": "dhcp",
             "metric": 600, "flags": []},
            {"dst": "default", "gateway": "192.168.1.1", "dev": "end0", "protocol": "dhcp",
             "prefsrc": "192.168.1.59", "metric": 100, "flags": []},
        ]
        self.devices = {
            "end0": {"type": "ethernet", "mac": "AA:BB:CC:00:00:01", "driver": "dwmac-sunxi",
                     "state": "100 (connected)", "uuid": WIRED_UUID,
                     "ip4": ["192.168.1.59/24"], "gw4": "192.168.1.1", "dns4": ["192.168.1.1", "9.9.9.9"],
                     "ip6": ["fd00::59/64", "fe80::1/64"]},
            "wlan0": {"type": "wifi", "mac": WLAN0_MAC, "driver": "aicwf_sdio",
                      "state": "100 (connected)", "uuid": HOME_UUID,
                      "ip4": ["192.168.1.61/24"], "gw4": "192.168.1.1", "dns4": ["192.168.1.1"], "ip6": []},
            "wlan1": {"type": "wifi", "mac": "AA:BB:CC:00:00:03", "driver": "morse",
                      "state": "10 (unmanaged)", "uuid": "", "ip4": ["10.42.0.1/24"], "gw4": "", "dns4": [], "ip6": []},
            "lo": {"type": "loopback", "mac": "00:00:00:00:00:00", "driver": "unknown",
                   "state": "100 (connected (externally))", "uuid": "", "ip4": ["127.0.0.1/8"], "gw4": "",
                   "dns4": [], "ip6": ["::1/128"]},
            "p2p-dev-wlan0": {"type": "wifi-p2p", "mac": "", "driver": "", "state": "30 (disconnected)",
                              "uuid": "", "ip4": [], "gw4": "", "dns4": [], "ip6": []},
        }
        self.profiles = {
            WIRED_UUID: {"name": "Wired connection 1", "type": "802-3-ethernet", "ifname": "end0",
                         "autoconnect": "yes", "method": "auto", "addresses": "", "gateway": "", "dns": "",
                         "metric": "-1", "ether_mac": ""},
            HOME_UUID: {"name": "Home: 5G", "type": "802-11-wireless", "ifname": "", "autoconnect": "yes",
                        "method": "manual", "addresses": "192.168.1.61/24, 192.168.1.62/24",
                        "gateway": "192.168.1.1", "dns": "192.168.1.1,9.9.9.9", "metric": "600",
                        "ssid": "Home: 5G", "mode": "infrastructure", "wifi_mac": WLAN0_MAC},
            OFFICE_UUID: {"name": "Office", "type": "802-11-wireless", "ifname": "", "autoconnect": "no",
                          "method": "auto", "addresses": "", "gateway": "", "dns": "", "metric": "-1",
                          "ssid": "Office", "mode": "infrastructure", "wifi_mac": ""},
            HOTSPOT_UUID: {"name": "Hotspot", "type": "802-11-wireless", "ifname": "", "autoconnect": "yes",
                           "method": "shared", "addresses": "", "gateway": "", "dns": "", "metric": "-1",
                           "ssid": "Pi-AP", "mode": "ap", "wifi_mac": ""},
            OTHER_UUID: {"name": "Elsewhere", "type": "802-11-wireless", "ifname": "", "autoconnect": "yes",
                         "method": "auto", "addresses": "", "gateway": "", "dns": "", "metric": "-1",
                         "ssid": "Elsewhere", "mode": "infrastructure", "wifi_mac": "AA:BB:CC:99:99:99"},
        }
        # (device, in use, bssid, ssid, channel, MHz, signal, security)
        self.access_points = [
            ("wlan0", False, "AA:BB:CC:DD:EE:02", "Home: 5G", 1, 2412, 60, "WPA2"),
            ("wlan0", True, "AA:BB:CC:DD:EE:01", "Home: 5G", 36, 5180, 80, "WPA2"),
            ("wlan0", False, "AA:BB:CC:DD:EE:03", "back\\slash", 6, 2437, 40, ""),
            ("wlan0", False, "AA:BB:CC:DD:EE:04", "", 11, 2462, 30, "WPA2"),
            ("wlan0", False, "AA:BB:CC:DD:EE:05", "<img src=x onerror=alert(1)>", 11, 2462, 90, "WPA2 WPA3"),
        ]

    # ---- test helpers ------------------------------------------------------

    def fail_when(self, predicate, message: str = "Error: simulated failure.") -> None:
        self.failures.append((predicate, error(message)))

    def argvs(self, *words: str) -> list[list[str]]:
        """Recorded argv lists that contain all the given words."""
        return [argv for argv, _ in self.calls if all(word in argv for word in words)]

    def mutations(self) -> list[list[str]]:
        """Recorded calls that would have changed the system."""
        changing = {"modify", "connect", "disconnect", "delete", "up", "reapply",
                    "CheckpointCreate", "CheckpointRollback", "CheckpointDestroy"}
        return [argv for argv, _ in self.calls if changing & set(argv)]

    # ---- the runner --------------------------------------------------------

    def __call__(self, argv, input=None, timeout=30):
        argv = list(argv)
        self.calls.append((argv, input))
        for predicate, result in self.failures:
            if predicate(argv):
                return result
        if argv[0] == "ip":
            return ok(json.dumps(self.routes))
        if argv[0] == "busctl":
            return self._busctl(argv)
        if argv[0] == "nmcli":
            return self._nmcli(argv[1:], input)
        return error(f"{argv[0]}: command not found", 127)

    def _busctl(self, argv):
        method = argv[6]
        if method == "CheckpointCreate":
            self.checkpoints += 1
            self.live_checkpoint = f"{CHECKPOINT_PREFIX}{self.checkpoints}"
            return ok(json.dumps({"type": "o", "data": [self.live_checkpoint]}))
        path = argv[-1]
        if path != self.live_checkpoint:
            return error(f"Call failed: checkpoint {path} does not exist", 1)
        self.live_checkpoint = None
        if method == "CheckpointRollback":
            self.rollbacks.append(path)
            return ok(json.dumps({"type": "a{su}", "data": [{"/org/freedesktop/NetworkManager/Devices/2": 0}]}))
        self.destroyed.append(path)
        return ok()  # the real CheckpointDestroy prints nothing

    def _nmcli(self, args, input):
        fields: list[str] = []
        while args and args[0].startswith("-"):
            option = args.pop(0)
            if option == "-f":
                fields = args.pop(0).split(",")
            elif option == "--wait":
                args.pop(0)
        if args[:2] == ["device", "show"]:
            return self._device_show(fields, args[2:])
        if args[:3] == ["device", "wifi", "list"]:
            return self._wifi_list(fields, args[3:])
        if args[:3] == ["device", "wifi", "connect"]:
            ssid, device = args[3], args[5]
            self.profiles.setdefault(JOINED_UUID, {
                "name": ssid, "type": "802-11-wireless", "ifname": device, "autoconnect": "yes",
                "method": "auto", "addresses": "", "gateway": "", "dns": "", "metric": "-1",
                "ssid": ssid, "mode": "infrastructure", "wifi_mac": ""})
            self.devices[device]["uuid"] = JOINED_UUID
            return ok(f"Device '{device}' successfully activated.\n")
        if args[:2] == ["connection", "show"]:
            return self._connection_show(fields, args[2:])
        if args[:3] == ["connection", "delete", "uuid"]:
            if self.profiles.pop(args[3], None) is None:
                return error(f"Error: unknown connection '{args[3]}'.")
            return ok()
        if args[:3] == ["connection", "modify", "uuid"]:
            profile = self.profiles.get(args[3])
            if profile is None:
                return error(f"Error: unknown connection '{args[3]}'.")
            for name, value in zip(args[4::2], args[5::2], strict=False):
                key = _MODIFIABLE[name]
                profile[key] = "-1" if key == "metric" and value == "" else value
            return ok()
        if args[0] in ("device", "connection"):
            return ok()  # up, connect, disconnect, reapply
        return error("Error: unsupported fake nmcli call.", 2)

    def _device_show(self, fields, names):
        if names and names[0] not in self.devices:
            return error(f"Error: Device '{names[0]}' not found.")
        blocks = []
        for name, dev in self.devices.items():
            if names and name != names[0]:
                continue
            profile = self.profiles.get(dev["uuid"], {})
            single = {"GENERAL.DEVICE": name, "GENERAL.TYPE": dev["type"], "GENERAL.HWADDR": dev["mac"],
                      "GENERAL.DRIVER": dev["driver"], "GENERAL.STATE": dev["state"],
                      "GENERAL.CONNECTION": profile.get("name", ""), "GENERAL.CON-UUID": dev["uuid"],
                      "IP4.GATEWAY": dev["gw4"], "IP6.GATEWAY": ""}
            multi = {"IP4.ADDRESS": dev["ip4"], "IP4.DNS": dev["dns4"], "IP6.ADDRESS": dev["ip6"], "IP6.DNS": []}
            lines = []
            for field in fields:
                if field in single:
                    lines.append(f"{field}:{single[field]}")
                else:
                    lines += [f"{field}[{i}]:{value}" for i, value in enumerate(multi[field], 1)]
            blocks.append("\n".join(lines) + "\n")
        return ok("\n".join(blocks))

    def _wifi_list(self, fields, args):
        device = args[args.index("ifname") + 1] if "ifname" in args else None
        lines = []
        for dev, in_use, bssid, ssid, channel, mhz, signal, security in self.access_points:
            if device and dev != device:
                continue
            row = {"DEVICE": dev, "ACTIVE": "yes" if in_use else "no", "IN-USE": "*" if in_use else " ",
                   "BSSID": bssid, "SSID": ssid, "CHAN": str(channel), "FREQ": f"{mhz} MHz",
                   "SIGNAL": str(signal), "SECURITY": security}
            lines.append(":".join(escape(row[field]) for field in fields))
        return ok("\n".join(lines) + "\n")

    def _connection_show(self, fields, args):
        if not args:
            active = {dev["uuid"]: name for name, dev in self.devices.items() if dev["uuid"]}
            lines = []
            for uuid, profile in self.profiles.items():
                row = {"NAME": profile["name"], "UUID": uuid, "TYPE": profile["type"],
                       "DEVICE": active.get(uuid, ""), "AUTOCONNECT": profile["autoconnect"]}
                lines.append(":".join(escape(row[field]) for field in fields))
            return ok("\n".join(lines) + "\n")
        blocks = []
        for uuid in args[1::2]:
            profile = self.profiles.get(uuid)
            if profile is None:
                return error(f"Error: {uuid} - no such connection profile.")
            values = {
                "connection.id": profile["name"], "connection.uuid": uuid,
                "connection.interface-name": profile["ifname"], "connection.autoconnect": profile["autoconnect"],
                "connection.autoconnect-retries": profile.get("retries", "-1"),
                "802-11-wireless.ssid": profile.get("ssid"), "802-11-wireless.mode": profile.get("mode"),
                "802-11-wireless.mac-address": profile.get("wifi_mac"),
                "802-3-ethernet.mac-address": profile.get("ether_mac"),
                "ipv4.method": profile["method"], "ipv4.addresses": profile["addresses"],
                "ipv4.gateway": profile["gateway"], "ipv4.dns": profile["dns"],
                "ipv4.route-metric": profile["metric"],
            }
            # Like nmcli, leave out settings the profile type does not have.
            blocks.append("".join(f"{field}:{values[field]}\n" for field in fields if values[field] is not None))
        return ok("\n".join(blocks))


# nmcli setting -> FakeRunner profile key, for `connection modify`.
_MODIFIABLE = {
    "connection.interface-name": "ifname", "connection.autoconnect": "autoconnect",
    "connection.autoconnect-retries": "retries", "802-11-wireless.mac-address": "wifi_mac",
    "ipv4.method": "method", "ipv4.addresses": "addresses", "ipv4.gateway": "gateway",
    "ipv4.dns": "dns", "ipv4.route-metric": "metric",
}


class FakeScheduler:
    """Stands in for nm._start_timer: records timers instead of starting threads."""

    def __init__(self):
        self.timers: list[dict] = []

    def __call__(self, delay, callback):
        timer = {"delay": delay, "callback": callback, "live": True}
        self.timers.append(timer)
        return lambda: timer.update(live=False)

    def live(self) -> list[dict]:
        return [timer for timer in self.timers if timer["live"]]

    def fire(self) -> None:
        for timer in self.live():
            timer["live"] = False
            timer["callback"]()


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class FakeApBackend:
    """Implements the netpanel.ap contract in memory."""

    class ApError(Exception):
        pass

    FIELDS = [
        {"name": "enabled", "label": "Enabled", "type": "checkbox"},
        {"name": "ssid", "label": "Network name", "type": "text", "required": True, "maxlength": 32},
        {"name": "passphrase", "label": "Passphrase", "type": "password", "minlength": 8, "maxlength": 63},
        {"name": "channel", "label": "Channel", "type": "select",
         "choices": [{"value": "1", "label": "1 (2412 MHz)"}, {"value": "6", "label": "6 (2437 MHz)"}]},
        {"name": "tx_power", "label": "Transmit power", "type": "number", "min": 0, "max": 26, "step": 1,
         "unit": "dBm", "help": "Lower this indoors."},
    ]

    def __init__(self):
        self.applied: list[tuple[str, dict]] = []
        self.broken = False               # list_radios/relay_status raise
        self.started = threading.Event()  # set when apply() begins
        self.release = threading.Event()  # apply() waits for this
        self.release.set()
        self.values = {
            "wlan1": {"enabled": True, "ssid": "Pi-AP", "passphrase": "bench_ap_passphrase",
                      "channel": "6", "tx_power": 20},
            "halow0": {"enabled": False, "ssid": "Pi-HaLow", "passphrase": "", "channel": "1", "tx_power": 10},
        }

    def list_radios(self) -> list[dict]:
        if self.broken:
            raise RuntimeError("radio driver exploded")
        return [
            {"id": "wlan1", "label": "Built-in Wi-Fi", "kind": "wifi", "available": True, "note": "",
             "fields": self.FIELDS, "values": dict(self.values["wlan1"]),
             "state": {"running": True, "detail": "Serving 1 client on channel 6",
                       "clients": [{"mac": "de:ad:be:ef:00:01", "ip": "10.42.0.17", "signal": "-51 dBm"}]}},
            {"id": "halow0", "label": "HaLow radio", "kind": "halow", "available": False,
             "note": "Radio not plugged in.", "fields": self.FIELDS, "values": dict(self.values["halow0"]),
             "state": {"running": False, "detail": "Stopped", "clients": []}},
        ]

    def apply(self, radio_id: str, values: dict) -> None:
        self.started.set()
        self.release.wait(10)
        if radio_id not in self.values:
            raise self.ApError(f"No such radio: {radio_id}")
        if values.get("enabled") and len(values.get("passphrase") or "") < 8:
            raise self.ApError("The passphrase must be at least 8 characters.")
        if values.get("ssid") == "crash":
            raise ZeroDivisionError("backend bug")
        self.applied.append((radio_id, dict(values)))
        self.values[radio_id] = dict(values)

    def relay_status(self) -> dict:
        if self.broken:
            raise RuntimeError("relay exploded")
        return {"active": True, "uplink": "wlan0", "detail": "Forwarding LAN clients through wlan0"}

    def relay_settings(self) -> dict:
        return {"server": ""}
