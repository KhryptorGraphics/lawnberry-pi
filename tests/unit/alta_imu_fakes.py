"""Test doubles: a command runner that answers like the Alta's ip, networkctl,
iw, systemctl, journalctl, i2cdetect, ldto and the HaLow tools, and an I2C bus
made of register maps. Nothing here touches the real system.
"""

from __future__ import annotations

import json


class CommandResult:
    """Stand-in for the panel's runner result: (returncode, stdout, stderr)."""

    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def ok(stdout: str = "") -> CommandResult:
    return CommandResult(0, stdout, "")


def error(message: str, code: int = 1) -> CommandResult:
    return CommandResult(code, "", message + "\n")


class FakeClock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


def _addr(ifname, link_type, mac, operstate, addresses):
    info = []
    for cidr in addresses:
        local, prefix = cidr.split("/")
        info.append(
            {
                "family": "inet6" if ":" in local else "inet",
                "local": local,
                "prefixlen": int(prefix),
            }
        )
    return {
        "ifname": ifname,
        "flags": ["BROADCAST", "MULTICAST", "UP", "LOWER_UP"],
        "mtu": 1500,
        "operstate": operstate,
        "link_type": link_type,
        "address": mac,
        "addr_info": info,
    }


# What `i2cdetect -y 1` prints with an MPU-6050 at 0x68 and a driver-owned 0x50.
I2CDETECT_MPU = """\
     0  1  2  3  4  5  6  7  8  9  a  b  c  d  e  f
00:                         -- -- -- -- -- -- -- -- 
10: -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- 
20: -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- 
30: -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- 
40: -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- 
50: UU -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- 
60: -- -- -- -- -- -- -- -- 68 -- -- -- -- -- -- -- 
70: -- -- -- -- -- -- -- --                         
"""

IW_LINK = """\
Connected to ca:c5:99:0c:20:d1 (on wlx3c330000831e)
\tSSID: Binky <b>
\tfreq: 2422
\tRX: 6979327 bytes (28874 packets)
\tsignal: -41 dBm
\trx bitrate: 65.0 MBit/s MCS 7
\ttx bitrate: 72.2 MBit/s MCS 7 short GI

\tbss flags:\t
"""


# Real output of the Alta's morse_cli 2.2.2 and wpa_cli_s1g, shortened.
MORSE_STATS = """\
System uptime (usec)                            : 10406166611
Retry table
    Retry    Count    Avg Time
    0        35217    2011
RX total                                        : 246163
RX pass FCS                                     : 243264
TX Total                                        : 24729
TX MCS                                          : 929 34 97 109 248 659 1517 21136 0 0 0 0 0
TX ACK valid                                    : 21588
TX ACK timeout                                  : 2274
TX round-trip success (%)                       : 90
Beacons RX                                      : 96599
Beacon loss                                     : 0
RX MPDUs with FCS fail                          : 2899
Temperature (C)                                 : 39
Received power (dBm)                            : -25
Noise (dBm)                                     : -90
Interference freq offset from LO (kHz)          :
Narrowband interference power (dBm)             : -81
"""
MORSE_CHANNEL = """\
Full Channel Information
\tOperating Frequency: 916000 kHz
\tOperating BW: 8 MHz
\tPrimary BW: 2 MHz
\tPrimary Channel Index: 7
"""
SIGNAL_POLL = (
    "RSSI=-25\nLINKSPEED=650\nNOISE=9999\nFREQUENCY=5640\nWIDTH=160 MHz\n"
    "CENTER_FRQ1=5570\nAVG_RSSI=-27\n"
)


class FakeRunner:
    """Records every call and answers like the real tools."""

    WPA_CLI = "/fake/wpa_cli_s1g"
    MORSE_CLI = "/fake/morse_cli"

    def __init__(self, apply_command: str = "/fake/halow-client-apply"):
        self.calls: list[list[str]] = []
        self.apply_command = apply_command
        self.apply_result = ok("halow-client: applied (ssid orangepi4pro-halow0, metric 700)\n")
        self.wpa_result = ok("OK\n")
        self.halow_addresses: list[str] | None = None  # None: no halow0 interface
        self.units = {
            "altapanel.service": ("Alta admin panel", "loaded", "active", "running", "enabled"),
            "halow-overlay.service": ("HaLow overlay", "loaded", "active", "exited", "enabled"),
            "systemd-networkd.service": (
                "Network Configuration",
                "loaded",
                "active",
                "running",
                "enabled",
            ),
            "ssh.service": (
                "OpenBSD Secure Shell server",
                "loaded",
                "active",
                "running",
                "enabled",
            ),
            "glances.service": ("Glances", "loaded", "active", "running", "enabled"),
            "wpa_supplicant@wlx3c330000831e.service": (
                "WPA supplicant",
                "loaded",
                "active",
                "running",
                "enabled",
            ),
        }
        self.i2c = {}  # bus -> i2cdetect output
        self.overlays = ["halow", "i2c-2"]
        self.pings: list[list[str]] = []
        self.unreachable: set[str] = set()

    def argvs(self, word: str) -> list[list[str]]:
        return [argv for argv in self.calls if word in argv]

    def mutations(self) -> list[list[str]]:
        return [
            argv
            for argv in self.calls
            if (argv[0] == "systemctl" and argv[1] in ("restart", "reset-failed", "start", "stop"))
            or argv[0] == self.apply_command
            or (argv[0] == self.WPA_CLI and argv[-1] != "signal_poll")
        ]

    def __call__(self, argv, input=None, timeout=30):
        argv = list(argv)
        self.calls.append(argv)
        tool = argv[0]
        if argv[:4] == ["ip", "-j", "addr", "show"]:
            links = [
                _addr("lo", "loopback", "00:00:00:00:00:00", "UNKNOWN", ["127.0.0.1/8"]),
                _addr(
                    "eth0", "ether", "3a:88:d1:44:81:c5", "UP", ["192.168.1.80/24", "fdf1::81c5/64"]
                ),
                _addr("wlx3c330000831e", "ether", "3c:33:00:00:83:1e", "UP", ["192.168.1.63/24"]),
            ]
            if self.halow_addresses is not None:
                links.append(
                    _addr("halow0", "ether", "0c:bf:74:00:00:01", "UP", self.halow_addresses)
                )
            return ok(json.dumps(links))
        if argv[:4] == ["ip", "-j", "rule", "show"]:
            return ok(
                json.dumps(
                    [
                        {"priority": 0, "src": "all", "table": "local"},
                        {"priority": 915, "src": "192.168.1.93", "table": "915"},
                        {"priority": 32766, "src": "all", "table": "main"},
                    ]
                )
            )
        if argv[:5] == ["ip", "-j", "route", "show", "table"]:
            return ok(json.dumps([{"dst": "default", "gateway": "192.168.1.1", "dev": "halow0"}]))
        if tool == "ping":
            self.pings.append(argv)
            target = argv[-1]
            if target in self.unreachable:
                return CommandResult(
                    1,
                    f"--- {target} ping statistics ---\n3 packets transmitted, 0 received, "
                    "100% packet loss, time 405ms\n",
                    "",
                )
            return ok(
                f"--- {target} ping statistics ---\n3 packets transmitted, 3 received, "
                "0% packet loss, time 403ms\n"
                "rtt min/avg/max/mdev = 1.912/2.481/3.210/0.540 ms\n"
            )
        if tool == self.MORSE_CLI and argv[-1] == "stats":
            return ok(MORSE_STATS)
        if tool == self.MORSE_CLI and argv[-1] == "channel":
            return ok(MORSE_CHANNEL)
        if tool == self.WPA_CLI and argv[-1] == "signal_poll":
            return ok(SIGNAL_POLL)
        if argv[:5] == ["ip", "-j", "route", "show", "default"]:
            routes = [
                {
                    "dst": "default",
                    "gateway": "192.168.1.1",
                    "dev": "wlx3c330000831e",
                    "protocol": "dhcp",
                    "prefsrc": "192.168.1.63",
                    "metric": 600,
                    "flags": [],
                },
                {
                    "dst": "default",
                    "gateway": "192.168.1.1",
                    "dev": "eth0",
                    "protocol": "dhcp",
                    "prefsrc": "192.168.1.80",
                    "metric": 100,
                    "flags": [],
                },
            ]
            return ok(json.dumps(routes))
        if tool == "networkctl":
            return ok(
                "  1 lo              loopback carrier  unmanaged\n"
                "  2 eth0            ether    routable configured\n"
                "  3 wlx3c330000831e wlan     routable configured\n"
            )
        if tool == "iw":
            return ok(IW_LINK)
        if tool == "systemctl" and argv[1] == "show":
            units = [word for word in argv[2:] if not word.startswith("--")]
            blocks = []
            for unit in units:
                desc, load, active, sub, enabled = self.units.get(
                    unit, ("", "not-found", "inactive", "dead", "")
                )
                blocks.append(
                    "\n".join(
                        [
                            f"Id={unit}",
                            f"Description={desc}",
                            f"LoadState={load}",
                            f"ActiveState={active}",
                            f"SubState={sub}",
                            "Result=success",
                            "NRestarts=0",
                            "StateChangeTimestampMonotonic=5000000",
                            f"UnitFileState={enabled}",
                        ]
                    )
                )
            return ok("\n\n".join(blocks) + "\n")
        if tool == "systemctl" and argv[1] == "list-units":
            lines = [
                f"{unit} {load} {active} {sub} {desc}"
                for unit, (desc, load, active, sub, _) in sorted(self.units.items())
                if unit.startswith(("halow", "wpa_supplicant", "glances"))
            ]
            return ok("\n".join(lines) + "\n")
        if tool == "systemctl":
            return ok()
        if tool == "journalctl":
            return ok(
                "2026-12-07T02:30:00+0000 ubuntu-22 halow-watchdog[1]: <script>alert(1)</script>\n"
            )
        if tool == "i2cdetect":
            bus = int(argv[-1])
            return (
                ok(self.i2c[bus])
                if bus in self.i2c
                else error(f"Error: Could not open file `/dev/i2c-{bus}'")
            )
        if tool == "ldto":
            return ok("#Overlays active:\n" + "\n".join(self.overlays) + "\n")
        if tool == self.WPA_CLI:
            return self.wpa_result
        if tool == self.apply_command:
            return self.apply_result
        return error(f"{tool}: not faked", 127)


class FakeI2c:
    """Register maps per (bus, address) for the bus scan."""

    def __init__(self, devices=None):
        self.devices = devices or {}
        self.reads: list[tuple[int, int, int, int]] = []

    def read(self, bus, address, register, length):
        self.reads.append((bus, address, register, length))
        registers = self.devices.get((bus, address))
        if registers is None:
            raise OSError(121, "Remote I/O error")
        return bytes(registers.get(register + i, 0) for i in range(length))


class FakeSenseHatBus:
    """The Sense HAT's I2C devices as register maps, with the LSM9DS1 FIFO:
    queue (gyro, accel) raw triples with `push`; reads of 0x2F report the
    count, burst reads from 0x18 pop 12-byte slots. Records every write."""

    def __init__(self, *, mag=(5153, -1485, -1252), present=(0x6A, 0x1C, 0x5C, 0x5F, 0x46)):
        self.present = set(present)
        self.writes: list[tuple[int, int, int]] = []
        self.addressed: set[int] = set()
        self.fifo: list[bytes] = []
        self.overrun = False
        self.mag = mag
        self.path = "/dev/i2c-fake"

    def push(self, gyro, accel, count=1):
        raw = b"".join(int(v).to_bytes(2, "little", signed=True) for v in (*gyro, *accel))
        self.fifo.extend([raw] * count)
        if len(self.fifo) > 32:
            del self.fifo[: len(self.fifo) - 32]
            self.overrun = True

    def close(self):
        pass

    def write(self, address, register, value):
        self.addressed.add(address)
        if address not in self.present:
            raise OSError(121, "Remote I/O error")
        self.writes.append((address, register, value))

    def read(self, address, register, length):
        self.addressed.add(address)
        if address not in self.present:
            raise OSError(121, "Remote I/O error")
        if register == 0x0F:
            return bytes([{0x6A: 0x68, 0x1C: 0x3D, 0x5C: 0xBD, 0x5F: 0xBC}.get(address, 0)])
        if address == 0x6A and register == 0x2F:
            value = min(len(self.fifo), 32) | (0x40 if self.overrun else 0)
            self.overrun = False
            return bytes([value])
        if address == 0x6A and register == 0x18:
            slots, self.fifo = self.fifo[: length // 12], self.fifo[length // 12 :]
            return b"".join(slots)
        if address == 0x6A and register == 0x15:
            return (80).to_bytes(2, "little", signed=True)  # 25 + 80/16 = 30 C
        if address == 0x1C and register == 0x27:
            return bytes([0x08]) + b"".join(
                int(v).to_bytes(2, "little", signed=True) for v in self.mag
            )
        if address == 0x5C and register == 0x28 | 0x80:
            return (4096 * 1013).to_bytes(3, "little") + (0).to_bytes(2, "little", signed=True)
        if address == 0x5F and register == 0x30 | 0x80:
            return bytes([40, 160, 80, 240, 0, 0, 0, 0, 0, 0, 0x70, 0x17, 0, 0, 0xE8, 0x03])
        if address == 0x5F and register == 0x28 | 0x80:
            return (3000).to_bytes(2, "little", signed=True) + (500).to_bytes(
                2, "little", signed=True
            )
        return bytes(length)
