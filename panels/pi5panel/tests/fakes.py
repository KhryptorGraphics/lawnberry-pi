"""Test doubles: a command runner that answers like the Pi's tools from captured outputs, a
backend that answers from captured JSON, a fake /proc, /sys and /dev tree, and an NMEA
bridge. Nothing here touches the real machine or network."""

from __future__ import annotations

import json
import os
import socket
import threading
import time

from pi5panel import geo, nmea, rtcm
from pi5panel.runner import CommandResult

# Never the site file of the machine the tests run on.
os.environ["LAWNBERRY_SITE_FILE"] = os.devnull

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "fixtures")


def fixture(name: str) -> str:
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as handle:
        return handle.read()


def fixture_bytes(name: str) -> bytes:
    with open(os.path.join(FIXTURES, name), "rb") as handle:
        return handle.read()


def backend_fixture(name: str):
    return json.loads(fixture(os.path.join("backend", name)))


def ok(stdout: str = "") -> CommandResult:
    return CommandResult(0, stdout, "")


def fail(message: str, code: int = 1) -> CommandResult:
    return CommandResult(code, "", message + "\n")


# ---------------------------------------------------------------- the machine's files


def write(path: str, text: str = "", mode: int | None = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    if mode is not None:
        os.chmod(path, mode)


def read(path: str, mode: str = "r"):
    with open(path, mode) as handle:
        return handle.read()


def make_root(base: str, *, hailo: bool = True) -> dict[str, str]:
    """A fake /proc, /sys, /dev and /etc under `base`. Returns the roots by name."""
    sys_root = os.path.join(base, "sys")
    dev_root = os.path.join(base, "dev")
    proc = os.path.join(base, "proc")
    write(os.path.join(proc, "stat"), "cpu  4705 150 3120 80000 200 0 100 0 0 0\n")
    write(
        os.path.join(proc, "meminfo"),
        "MemTotal: 8388608 kB\nMemFree: 1048576 kB\nMemAvailable: 6291456 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
    )
    write(os.path.join(proc, "loadavg"), "0.42 0.38 0.30 1/400 12345\n")
    write(os.path.join(proc, "uptime"), "93784.12 350000.00\n")
    write(os.path.join(proc, "device-tree", "model"), "Raspberry Pi 5 Model B Rev 1.0\x00")
    write(
        os.path.join(base, "etc", "os-release"), 'PRETTY_NAME="Ubuntu 24.04.3 LTS"\nNAME="Ubuntu"\n'
    )
    write(os.path.join(sys_root, "class/thermal/thermal_zone0/type"), "cpu-thermal\n")
    write(os.path.join(sys_root, "class/thermal/thermal_zone0/temp"), "56300\n")
    write(
        os.path.join(sys_root, "devices/system/cpu/cpufreq/policy0/scaling_cur_freq"), "2400000\n"
    )
    write(
        os.path.join(sys_root, "devices/system/cpu/cpufreq/policy0/cpuinfo_max_freq"), "2400000\n"
    )
    write(os.path.join(sys_root, "devices/system/cpu/cpufreq/policy0/related_cpus"), "0 1 2 3\n")
    write(os.path.join(sys_root, "devices/platform/soc/soc:firmware/get_throttled"), "0x0\n")
    for name, carrier, operstate in (
        ("eth0", "1", "up"),
        ("wlan0", "1", "up"),
        ("halow0", "1", "up"),
    ):
        write(os.path.join(sys_root, "class/net", name, "carrier"), carrier + "\n")
        write(os.path.join(sys_root, "class/net", name, "operstate"), operstate + "\n")
    write(os.path.join(sys_root, "class/net/eth0/speed"), "1000\n")
    for name in ("wlan0", "halow0"):
        os.makedirs(os.path.join(sys_root, "class/net", name, "wireless"), exist_ok=True)
        write(
            os.path.join(sys_root, "class/net", name, "phy80211/name"),
            "phy0\n" if name == "wlan0" else "phy1\n",
        )
    write(os.path.join(sys_root, "module/morse/parameters/country"), "US\n")
    # PCI: the Hailo-8 and the RP1
    pci = os.path.join(sys_root, "bus/pci/devices")
    for address, vendor, device, klass in (
        ("0001:00:00.0", "0x14e4", "0x2712", "0x060400"),
        ("0001:01:00.0", "0x1e60", "0x2864", "0x0b4000"),
        ("0002:01:00.0", "0x1de4", "0x0001", "0x020000"),
    ):
        write(os.path.join(pci, address, "vendor"), vendor + "\n")
        write(os.path.join(pci, address, "device"), device + "\n")
        write(os.path.join(pci, address, "class"), klass + "\n")
    os.makedirs(os.path.join(sys_root, "bus/pci/drivers/hailo"), exist_ok=True)
    os.symlink(
        os.path.join(sys_root, "bus/pci/drivers/hailo"), os.path.join(pci, "0001:01:00.0", "driver")
    )
    # USB: a hub and the stereo camera
    usb = os.path.join(sys_root, "bus/usb/devices")
    write(os.path.join(usb, "usb1/idVendor"), "1d6b\n")
    write(os.path.join(usb, "usb1/idProduct"), "0002\n")
    write(os.path.join(usb, "usb1/product"), "xHCI Host Controller\n")
    write(os.path.join(usb, "usb1/speed"), "480\n")
    write(os.path.join(usb, "usb1/bDeviceClass"), "09\n")
    write(os.path.join(usb, "1-1/idVendor"), "05a3\n")
    write(os.path.join(usb, "1-1/idProduct"), "9422\n")
    write(os.path.join(usb, "1-1/manufacturer"), "ELP\n")
    write(os.path.join(usb, "1-1/product"), "3D USB Camera\n")
    write(os.path.join(usb, "1-1/speed"), "480\n")
    write(os.path.join(usb, "1-1/bDeviceClass"), "ef\n")
    # video and I2C
    for number, name in (
        (0, "3D USB Camera"),
        (1, "3D USB Camera"),
        (2, "rp1-cfe-csi2_ch0"),
        (20, "pispbe-input"),
    ):
        write(os.path.join(sys_root, "class/video4linux", f"video{number}", "name"), name + "\n")
        write(os.path.join(dev_root, f"video{number}"), "")
    for number, name in ((11, "107d508200.i2c"), (13, "107d508200.i2c"), (14, "rp1-i2c")):
        write(os.path.join(sys_root, "class/i2c-dev", f"i2c-{number}", "name"), name + "\n")
        write(os.path.join(dev_root, f"i2c-{number}"), "")
    # serial by id
    os.makedirs(os.path.join(dev_root, "serial/by-id"), exist_ok=True)
    write(os.path.join(dev_root, "ttyUSB0"), "")
    os.symlink(
        os.path.join(dev_root, "ttyUSB0"),
        os.path.join(dev_root, "serial/by-id/usb-Silicon_Labs_CP2102N-if00-port0"),
    )
    if hailo:
        write(os.path.join(dev_root, "hailo0"), "")
    return {"sys": sys_root, "dev": dev_root, "root": base}


# ---------------------------------------------------------------- the runner


class FakeRunner:
    """Records every call as (argv, input) and answers like the Pi's tools. `rules` are
    (predicate(argv), result-or-callable) pairs checked before the defaults, newest first;
    a callable may return None to pass the call on."""

    def __init__(self, morse_cli: str = "/opt/morse_cli"):
        self.morse_cli = morse_cli
        self.calls: list[tuple[list[str], str | None]] = []
        self.rules: list[tuple] = []
        self.unit_state = {
            "pi5panel.service": ("active", "running", "enabled"),
            "lawnberry-backend.service": ("active", "running", "enabled"),
            "lawnberry-camera.service": ("active", "running", "enabled"),
            "lawnberry-frontend.service": ("active", "running", "enabled"),
            "rtk-gps-bridge.service": ("active", "running", "enabled"),
            "rtk-corrections.service": ("active", "running", "enabled"),
            "gpsd.service": ("active", "running", "enabled"),
            "halow-bringup.service": ("active", "exited", "enabled"),
            "wpa_supplicant@halow0.service": ("active", "running", "enabled"),
            "halow-txcap.service": ("active", "exited", "enabled"),
            "halow-failover.service": ("active", "running", "enabled"),
            "halow-lan-routes.timer": ("active", "waiting", "enabled"),
            "halow-preferred-scan.timer": ("active", "waiting", "enabled"),
            "netplan-wpa-wlan0.service": ("active", "running", "enabled"),
            "systemd-networkd.service": ("active", "running", "enabled"),
            "ssh.service": ("active", "running", "enabled"),
            "systemd-timesyncd.service": ("active", "running", "enabled"),
        }
        self.supplicant = {
            "wlan0": ("COMPLETED", "Acorn"),
            "halow0": ("COMPLETED", "orangepi4pro-halow0"),
        }
        self.wlan_has_ipv4 = True
        self.ping_output = (
            "PING 10.73.56.2 (10.73.56.2) from 10.73.56.1 eth0: 56(84) bytes of data.\n\n"
            "--- 10.73.56.2 ping statistics ---\n"
            "5 packets transmitted, 5 received, 0% packet loss, time 804ms\n"
            "rtt min/avg/max/mdev = 0.455/0.612/0.801/0.121 ms\n"
        )

    def add(self, predicate, result) -> None:
        self.rules.insert(0, (predicate, result))

    def commands(self, *prefix: str) -> list[list[str]]:
        return [argv for argv, _ in self.calls if argv[: len(prefix)] == list(prefix)]

    def __call__(self, argv, input=None, timeout=30.0):
        argv = list(argv)
        self.calls.append((argv, input))
        for predicate, result in self.rules:
            if predicate(argv):
                answer = result(argv) if callable(result) else result
                if answer is not None:  # a rule that returns None leaves the call to the next one
                    return answer
        return self._default(argv)

    # ---- defaults

    def _show(self, units) -> str:
        blocks = []
        for unit in units:
            if unit in self.unit_state:
                active, sub, enabled = self.unit_state[unit]
                blocks.append(
                    f"Id={unit}\nDescription=Fake {unit}\nLoadState=loaded\nActiveState={active}\n"
                    f"SubState={sub}\nResult=success\nNRestarts=0\nStateChangeTimestampMonotonic=1000000\n"
                    f"UnitFileState={enabled}\n"
                )
            else:
                blocks.append(
                    f"Id={unit}\nDescription={unit}\nLoadState=not-found\nActiveState=inactive\nSubState=dead\n"
                )
        return "\n".join(blocks)

    def _default(self, argv):
        head = argv[0]
        if head == "systemctl":
            return self._systemctl(argv)
        if head == "journalctl":
            if "-o" in argv and "short-unix" in argv:
                return ok(fixture("rtk-journal.txt"))
            if "--disk-usage" in argv:
                return ok("Archived and active journals take up 4.0G in the file system.\n")
            if "--list-boots" in argv:
                return ok(
                    "-1 aaaa Mon 2026-12-04 Mon 2026-12-05\n 0 bbbb Mon 2026-12-05 Mon 2026-12-07\n"
                )
            return ok(
                "2026-12-07T06:00:03-05:00 pi5 fake[1]: started\n2026-12-07T06:00:04-05:00 pi5 fake[1]: ready\n"
            )
        if head == "ip":
            return self._ip(argv)
        if head == "networkctl":
            return ok(fixture("networkctl.txt"))
        if head == "iw":
            return self._iw(argv)
        if head == "wpa_cli":
            return self._wpa_cli(argv)
        if head == self.morse_cli:
            if "stats" in argv:
                return ok(fixture("morse-stats.txt"))
            if "channel" in argv:
                return ok(fixture("morse-channel.txt"))
            if "version" in argv:
                return ok("FW Version: 1.14.4\nHW Version: MM6108\n")
        if head == "timedatectl":
            return ok(fixture("timedatectl.txt"))
        if head == "ping":
            return ok(self.ping_output)
        if head == "netplan":
            return ok()
        return fail(f"fake runner: no answer for {' '.join(argv)}", 127)

    def _systemctl(self, argv):
        verb = argv[1]
        if verb == "show":
            units = [a for a in argv[2:] if not a.startswith("--")]
            return ok(self._show(units))
        if verb in ("list-units", "list-unit-files"):
            return ok(
                "".join(
                    f"{unit} loaded {state[0]} {state[1]} Fake\n"
                    for unit, state in sorted(self.unit_state.items())
                )
            )
        if verb in ("restart", "reset-failed", "reboot", "poweroff", "start", "stop"):
            return ok()
        if verb == "is-active":
            return ok("\n".join(self.unit_state.get(u, ("inactive",))[0] for u in argv[2:]) + "\n")
        return fail(f"fake runner: systemctl {verb}", 1)

    def _ip(self, argv):
        if "addr" in argv:
            data = json.loads(fixture("ip-addr.json"))
            if "dev" in argv:
                name = argv[argv.index("dev") + 1]
                data = [i for i in data if i["ifname"] == name]
                if name == "wlan0" and not self.wlan_has_ipv4:
                    for entry in data:
                        entry["addr_info"] = [
                            a for a in entry["addr_info"] if a["family"] != "inet"
                        ]
            if "-4" in argv:
                for entry in data:
                    entry["addr_info"] = [a for a in entry["addr_info"] if a["family"] == "inet"]
            return ok(json.dumps(data))
        if "route" in argv:
            return ok(fixture("ip-route.json"))
        return fail("fake runner: ip", 1)

    def _iw(self, argv):
        if argv[1] == "dev" and argv[3] == "link":
            return (
                ok(fixture("iw-link-wlan0.txt")) if argv[2] == "wlan0" else ok("Not connected.\n")
            )
        if argv[1] == "dev" and argv[3] == "scan":
            return ok(fixture("iw-scan-wlan0.txt"))
        if argv[1] == "dev" and argv[3] == "info":
            return ok(fixture("iw-info-halow0.txt"))
        if argv[1] == "phy":
            return ok()
        return fail("fake runner: iw", 1)

    def _wpa_cli(self, argv):
        iface = argv[argv.index("-i") + 1]
        verb = argv[argv.index("-i") + 2]
        args = argv[argv.index("-i") + 3 :]
        state, ssid = self.supplicant.get(iface, ("DISCONNECTED", ""))
        if verb == "status":
            if iface == "halow0" and state == "COMPLETED":
                return ok(fixture("wpa-status-halow0.txt"))
            return ok(
                f"wpa_state={state}\n"
                + (
                    f"ssid={ssid}\nbssid=02:00:00:00:00:04\nkey_mgmt=WPA2-PSK\nip_address=192.168.1.60\n"
                    if state == "COMPLETED"
                    else ""
                )
            )
        if verb == "list_networks":
            return ok(
                "network id / ssid / bssid / flags\n0\tAcorn\tany\t[CURRENT]\n1\tBarn-2.4\tany\t\n"
            )
        if verb in ("reassociate", "reconfigure", "select_network", "enable_network", "disconnect"):
            return ok("OK\n")
        if verb == "scan":
            return ok("OK\n")
        if verb == "scan_results":
            return ok(fixture("wpa-scan-results.txt"))
        if verb == "bss":
            return ok(fixture("wpa-bss.txt"))
        return fail(f"fake runner: wpa_cli {verb} {args}", 1)


# ---------------------------------------------------------------- the backend


class FakeBackend:
    """Answers `Backend` requests from captured JSON. `down` makes it unreachable; a path in
    `statuses` answers with that status (a 404 body is FastAPI's)."""

    ROUTES = {
        "/health": "health.json",
        "/api/v2/tractor/state": "tractor.json",
        "/api/v2/controllers": "controllers.json",
        "/api/v2/sensors/imu/status": "imu.json",
        "/api/v2/sensors/health": "sensors.json",
        "/api/v2/halow/link": "halow-link.json",
        "/api/v2/camera/status": "camera-status.json",
        "/api/v2/ai/detectors": "detectors.json",
    }

    def __init__(self):
        self.down = False
        self.statuses: dict[str, int] = {}
        self.overrides: dict[str, object] = {}
        self.posts: list[tuple[str, object]] = []
        self.post_status = 200
        self.dark = False  # the camera frames are black (a dark room at night)
        self.stereo_status: dict = {
            "state": "active",
            "error": None,
            "frame_count": 4821,
            "width": 2560,
            "height": 960,
            "eye_width": 1280,
            "last_frame_age_s": 0.12,
        }
        self.stereo_age = 0.12  # X-Frame-Age-S of a stereo frame
        self.stereo_refusal: str | None = None  # the backend refuses frames: 503 with this reason
        self.stereo_headers: dict[str, str] = {}  # replaces headers of a stereo frame answer
        self.stereo_body: bytes | None = None  # replaces the JPEG of both eyes
        self.depth_status: int | None = (
            None  # the backend answers eye=depth with this (a 4xx: no view)
        )
        self.depth_reason = "OpenCV is not available to compute depth"
        self.depth_valid = 0.41  # X-Depth-Valid-Fraction of the depth map
        self.raw_requests: list[str] = []

    def _frame_bytes(self) -> bytes:
        return fixture_bytes("frame-dark.jpg" if self.dark else "frame.jpg")

    def stereo_eye_bytes(self, eye: str) -> bytes:
        if self.stereo_body is not None:
            return self.stereo_body
        if self.dark:
            return fixture_bytes("frame-dark.jpg" if eye == "left" else "jpeg/dark-420.jpg")
        return fixture_bytes("frame.jpg" if eye == "left" else "jpeg/bright-444.jpg")

    def raw(self, url, timeout):
        """The fetch for image routes: (status, lower-case headers, body)."""
        if self.down:
            raise OSError("Connection refused")
        target = "/" + url.split("//", 1)[1].split("/", 1)[1]
        self.raw_requests.append(target)
        path, _, query = target.partition("?")
        status = self.statuses.get(path)
        if status is not None:
            return (
                status,
                {"content-type": "application/json"},
                json.dumps({"detail": "Not Found" if status == 404 else "error"}).encode(),
            )
        if path == "/api/v2/camera/stereo/frame":
            eye = dict(part.split("=", 1) for part in query.split("&") if "=" in part).get("eye")
            if eye == "depth" and self.depth_status is not None:
                body = json.dumps({"status": "error", "reason": self.depth_reason}).encode()
                return self.depth_status, {"content-type": "application/json"}, body
            if eye not in ("left", "right", "depth"):
                return 422, {"content-type": "application/json"}, b'{"detail": "bad eye"}'
            if self.stereo_refusal is not None:
                return (
                    503,
                    {"content-type": "application/json"},
                    json.dumps({"status": "unavailable", "reason": self.stereo_refusal}).encode(),
                )
            headers = {
                "content-type": "image/jpeg",
                "x-frame-age-s": str(self.stereo_age),
                "x-frame-id": f"stereo_{eye}_000042",
                **self.stereo_headers,
            }
            if eye == "depth":
                headers["x-depth-valid-fraction"] = str(self.depth_valid)
                headers["x-frame-id"] = "depth_000007"
            return 200, headers, self.stereo_eye_bytes(eye)
        return 404, {"content-type": "application/json"}, b'{"detail": "Not Found"}'

    def frame_reply(self) -> dict:
        import base64

        data = base64.b64encode(self._frame_bytes()).decode()
        return {
            "status": "success",
            "data": {
                "metadata": {
                    "frame_id": "frame_000381",
                    "timestamp": "2026-12-07T11:00:19.131169Z",
                    "width": 640,
                    "height": 360,
                    "format": "jpeg",
                },
                "data": data,
            },
        }

    def __call__(self, method, url, body, timeout):
        if self.down:
            raise OSError("Connection refused")
        path = "/" + url.split("//", 1)[1].split("/", 1)[1]
        if method == "POST":
            payload = json.loads(body) if body else None
            self.posts.append((path, payload))
            if self.post_status != 200:
                return self.post_status, json.dumps(
                    {"detail": "Cannot re-arm: the peer is lost."}
                ).encode()
            return 200, json.dumps(backend_fixture("controllers.json")).encode()
        status = self.statuses.get(path)
        if status is not None:
            return status, json.dumps(
                {"detail": "Not Found" if status == 404 else "error"}
            ).encode()
        if path == "/api/v2/camera/stereo/status":
            return 200, json.dumps(self.stereo_status).encode()
        if path == "/api/v2/camera/frame":
            payload = self.overrides.get(path, self.frame_reply())
            return 200, json.dumps(payload).encode()
        if path in self.overrides:
            return 200, json.dumps(self.overrides[path]).encode()
        name = self.ROUTES.get(path)
        if name is None:
            return 404, json.dumps({"detail": "Not Found"}).encode()
        return 200, json.dumps(backend_fixture(name)).encode()


# ---------------------------------------------------------------- the NMEA bridge


def _gga(quality: int, sats: int, age: float | None, second: int) -> str:
    age_text = "" if age is None else f"{age:.1f}"
    return nmea.frame(
        f"GNGGA,0712{second:02d}.00,3028.0000,N,09108.0000,W,{quality},{sats:02d},0.8,25.0,M,-26.0,M,{age_text},0000"
    ).decode()


def nmea_epoch(second: int, quality: int = 4, sats: int = 24, age: float | None = 1.0) -> bytes:
    """One epoch of sentences at an invented position (the panel never shows positions)."""
    lines = [
        _gga(quality, sats, age, second),
        nmea.frame(
            f"GNRMC,0712{second:02d}.00,A,3028.0000,N,09108.0000,W,0.05,12.0,071226,,,R"
        ).decode(),
        nmea.frame("GNGSA,A,3,03,04,09,16,22,26,31,,,,,,1.2,0.8,0.9,1").decode(),
        nmea.frame("GPGSV,1,1,04,03,45,120,44,04,30,200,41,09,60,010,47,16,20,300,38,1").decode(),
        nmea.frame("GAGSV,1,1,03,02,50,100,42,07,35,250,40,11,15,330,36,7").decode(),
        nmea.frame("PQTMEPE,2,0.012,0.010,0.020,0.016,0.026,0.9").decode(),
    ]
    return "".join(lines).encode("ascii")


class NmeaServer:
    """A TCP server that sends `epochs` (an iterable of (quality, age)) once a `period`."""

    def __init__(
        self,
        quality: int = 4,
        age: float | None = 1.0,
        period: float = 0.05,
        host: str = "127.0.0.1",
    ):
        self.quality, self.age, self.period = quality, age, period
        self._sock = socket.socket()
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, 0))
        self._sock.listen(4)
        self.address = self._sock.getsockname()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        self._sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except (TimeoutError, OSError):
                continue
            threading.Thread(target=self._feed, args=(conn,), daemon=True).start()

    def _feed(self, conn: socket.socket) -> None:
        second = 0
        try:
            while not self._stop.is_set():
                conn.sendall(nmea_epoch(second % 60, self.quality, age=self.age))
                second += 1
                time.sleep(self.period)
        except OSError:
            pass
        finally:
            conn.close()

    def close(self) -> None:
        self._stop.set()
        self._sock.close()


# ---------------------------------------------------------------- RTCM streams


def bits(*fields):
    """Pack (value, width) fields MSB first, zero padded to whole bytes."""
    acc = total = 0
    for value, width in fields:
        acc = (acc << width) | (value & ((1 << width) - 1))
        total += width
    pad = -total % 8
    return (acc << pad).to_bytes((total + pad) // 8, "big")


BASE = (12.0, 34.0, 100.0)  # an invented position, not a place the mower works


def message_1006(station_id=1234, antenna_height=1.5):
    x, y, z = geo.geodetic_to_ecef(*BASE)
    return bits(
        (1006, 12), (station_id, 12), (0, 6), (1, 1), (0, 1), (1, 1), (0, 1),
        (round(x * 1e4), 38), (0, 2), (round(y * 1e4), 38), (0, 2), (round(z * 1e4), 38),
        (round(antenna_height * 1e4), 16),
    )  # fmt: skip


def message_msm(kind, sat_count, signal_bits):
    sat_mask = (1 << 64) - (1 << (64 - sat_count))  # the first sat_count satellites
    signal_mask = 0
    for signal in signal_bits:
        signal_mask |= 1 << (32 - signal)
    return bits((kind, 12), (7, 12), (123456, 30), (0, 1), (0, 3), (0, 7), (0, 2), (0, 2), (0, 1), (0, 3),
                (sat_mask, 64), (signal_mask, 32))  # fmt: skip


def text_field(value):
    return (len(value), 8), *((ord(c), 8) for c in value)


def message_1033():
    fields = [(1033, 12), (7, 12), *text_field("ANT123"), (0, 8), *text_field("S1"),
              *text_field("LC29H"), *text_field("1.2"), *text_field("R9")]  # fmt: skip
    return bits(*fields)


def rtcm_stream() -> bytes:
    """One burst of a plausible base: its position, then GPS, Galileo and BeiDou MSM4."""
    payloads = [
        message_1006(),
        message_1033(),
        message_msm(1074, 9, (2, 23)),
        message_msm(1094, 8, (2, 24)),
        message_msm(1124, 12, (2, 22)),
    ]
    return b"".join(rtcm.encode(p) for p in payloads)


class StreamServer:
    """A TCP server that answers each client with `reply` (bytes, may be empty) and then
    sends `burst` every `period` seconds until the client leaves. `requests` collects what
    clients sent first (an NTRIP request line and headers)."""

    def __init__(
        self,
        burst: bytes = b"",
        reply: bytes = b"",
        period: float = 0.02,
        read_request: bool = False,
    ):
        self.burst, self.reply, self.period, self.read_request = burst, reply, period, read_request
        self.requests: list[bytes] = []
        self._sock = socket.socket()
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(4)
        self.port = self._sock.getsockname()[1]
        self._stop = threading.Event()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        self._sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except (TimeoutError, OSError):
                continue
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn: socket.socket) -> None:
        try:
            if self.read_request:
                request = b""
                conn.settimeout(2)
                while b"\r\n\r\n" not in request:
                    chunk = conn.recv(4096)
                    if not chunk:
                        return
                    request += chunk
                self.requests.append(request)
            if self.reply:
                conn.sendall(self.reply)
            while self.burst and not self._stop.is_set():
                conn.sendall(self.burst)
                time.sleep(self.period)
        except OSError:
            pass
        finally:
            conn.close()

    def close(self) -> None:
        self._stop.set()
        self._sock.close()
