"""A whole panel on fakes: every component is driven by the fake runner, the fake backend and
a temporary /sys, /dev, /proc and /etc tree. Used by the HTTP tests and by the development
server (devserver.py), so what the browser tests see is what the HTTP tests exercise."""

from __future__ import annotations

import json
import os
import threading
import time

from fakes import FakeBackend, FakeRunner, NmeaServer, make_root, write

from pi5panel.backend import Backend
from pi5panel.devices import Devices
from pi5panel.halow import Halow
from pi5panel.link import AltaLink
from pi5panel.network import Network
from pi5panel.rtk import Rtk
from pi5panel.sensors import Sensors
from pi5panel.server import create_server, expected_ap_from
from pi5panel.services import Services
from pi5panel.stereo import Stereo
from pi5panel.system import Power, SystemInfo

PSK = "-".join(("test", "psk", "phrase", "1"))
WPA = (
    "ctrl_interface=DIR=/run/wpa_supplicant GROUP=netdev\ncountry=US\n\nnetwork={\n"
    '    ssid="orangepi4pro-halow0"\n    proto=RSN\n    key_mgmt=SAE\n'
    '    sae_password="' + "-".join(("test", "sae", "phrase", "1")) + '"\n    ieee80211w=2\n}\n'
)
CLOUD_INIT = "network:\n  version: 2\n  ethernets:\n    eth0:\n      dhcp4: true\n"
ACORN = (
    "network:\n  version: 2\n  wifis:\n    wlan0:\n      access-points:\n        Acorn:\n"
    f"          auth:\n            key-management: psk\n            password: {PSK}\n"
)
ENV = (
    "RTK_SOURCE=ntrip\nNTRIP_CASTER=caster.example.org\nNTRIP_PORT=2101\nNTRIP_MOUNT=MOUNT1\n"
    "NTRIP_USER=someone@example.org\nRTK_BASE_ADDR=\nRTK_BASE_PORT=\n"
    "RTK_LAT=12.0\nRTK_LON=34.0\nRTK_HGT=100.0\n"
)


class Fakes:
    """The fakes behind one panel, so a test can steer them."""

    def __init__(self, base: str, nmea_quality: int = 4):
        self.base = base
        self.roots = make_root(base)
        self.runner = FakeRunner(morse_cli=os.path.join(base, "bin", "morse_cli"))
        write(self.runner.morse_cli, "#!/bin/sh\n", 0o755)
        self.backend = FakeBackend()
        self.netplan = os.path.join(base, "netplan")
        write(os.path.join(self.netplan, "50-cloud-init.yaml"), CLOUD_INIT, 0o600)
        write(os.path.join(self.netplan, "99-acorn.yaml"), ACORN, 0o600)
        self.wpa = os.path.join(base, "etc", "wpa_supplicant-halow0.conf")
        write(self.wpa, WPA, 0o600)
        self.env_file = os.path.join(base, "etc", "rtk-ntrip")
        write(self.env_file, ENV, 0o600)
        self.state_dir = os.path.join(base, "state")
        self.nmea = NmeaServer(quality=nmea_quality, age=1.0, period=0.25)
        self.wall = time.time
        self.halow_args: dict = {}  # what a property's site file adds, as __main__ passes it
        self.rtk_args: dict = {}

    def components(self) -> dict:
        backend = Backend("http://backend.test", fetch=self.backend, fetch_raw=self.backend.raw)
        services = Services(self.runner)
        return {
            "backend": backend,
            "system": SystemInfo(self.roots["root"]),
            "power": Power(self.runner, hostname=lambda: "pi5"),
            "services": services,
            "network": Network(
                self.runner,
                sys_root=self.roots["sys"],
                netplan_dir=self.netplan,
                client_dir=os.path.join(self.base, "run"),
                verify_s=2.0,
                sleep=lambda s: None,
            ),
            "halow": Halow(
                self.runner,
                services,
                state_dir=self.state_dir,
                sys_root=self.roots["sys"],
                wpa_path=self.wpa,
                txpower_env=os.path.join(self.base, "etc", "halow-txpower"),
                morse_cli=self.runner.morse_cli,
                legacy_settings=os.path.join(self.base, "none.json"),
                client_dir=os.path.join(self.base, "run"),
                expected_from_backend=expected_ap_from(backend),
                **self.halow_args,
            ),
            "link": AltaLink(self.runner, backend, sys_root=self.roots["sys"]),
            "rtk": Rtk(
                self.runner,
                services,
                state_dir=self.state_dir,
                env_file=self.env_file,
                bridge=self.nmea.address,
                legacy_sources=os.path.join(self.base, "none-sources.json"),
                **self.rtk_args,
            ),
            "sensors": Sensors(backend),
            "stereo": Stereo(backend),
            "devices": Devices(sys_root=self.roots["sys"], dev_root=self.roots["dev"]),
        }

    def close(self) -> None:
        self.nmea.close()


def start_server(fakes: Fakes, port: int = 0):
    """(server, base_url); serving in a daemon thread. Call server.shutdown() and
    server.server_close() when done."""
    server = create_server(
        "127.0.0.1", port, state_dir=fakes.state_dir, runner=fakes.runner, quiet=True,
        **fakes.components(),
    )  # fmt: skip
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    ).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def dump(value) -> str:
    return json.dumps(value)
