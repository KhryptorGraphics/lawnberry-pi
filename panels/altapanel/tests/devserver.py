#!/usr/bin/python3
"""Development launcher: the real server on loopback with the fake runner and
fake I2C bus from tests/fakes.py, and HaLow files in a temporary directory.
Nothing on this machine is changed. The system facts (Overview) are real.

  /usr/bin/python3 tests/devserver.py [--port N] [--password PW] [--no-halow]
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import math  # noqa: E402
import threading  # noqa: E402

from fakes import FakeI2c, FakeRunner, FakeSenseHatBus  # noqa: E402
from test_imu import detect_output  # noqa: E402
from altapanel.auth import PasswordStore  # noqa: E402
from altapanel.devices import Devices  # noqa: E402
from altapanel.halow import Halow  # noqa: E402
from altapanel.imu import Imu  # noqa: E402
from altapanel.network import Network  # noqa: E402
from alta_imu.sampler import SenseHat  # noqa: E402
from altapanel.server import create_server  # noqa: E402
from altapanel.services import Services  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=0, help="default: any free port")
    parser.add_argument("--password", default="devpassword")
    parser.add_argument("--no-halow", action="store_true", help="simulate the HaLow client not being installed")
    args = parser.parse_args()

    def stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    with tempfile.TemporaryDirectory(prefix="altapanel-dev-") as tmp:
        path = lambda name: os.path.join(tmp, name)  # noqa: E731
        PasswordStore(path("state")).set(args.password)
        os.makedirs(path("sys/bus/i2c/devices/i2c-2"))
        with open(path("sys/bus/i2c/devices/i2c-2/name"), "w") as handle:
            handle.write("Meson I2C adapter\n")
        runner = FakeRunner(apply_command=path("apply"))
        runner.WPA_CLI = path("wpa_cli")
        runner.i2c = {2: detect_output(0x1C, 0x46, 0x5C, 0x5F, 0x6A)}
        if not args.no_halow:
            runner.halow_addresses = ["192.168.1.184/24"]
            os.makedirs(path("sys/class/net/halow0"))
            runner.units["halow-client.service"] = ("HaLow client (wpa_supplicant_s1g)", "loaded", "active", "running", "enabled")
            runner.units["halow-watchdog.service"] = ("HaLow link watchdog", "loaded", "active", "running", "enabled")
            for name in ("apply", "wpa_cli"):
                with open(path(name), "w") as handle:
                    handle.write("#!/bin/sh\n")
                os.chmod(path(name), 0o755)
            with open(path("settings.json"), "w") as handle:
                json.dump({"ssid": "pizero-halow0", "passphrase": "placeholder_passphrase", "country": "US",
                           "dhcp": True, "route_metric": 700}, handle)
            now = int(time.time())
            with open(path("state.json"), "w") as handle:
                json.dump({"interface": "halow0", "driver_loaded": True, "associated": True,
                           "ssid": "pizero-halow0", "bssid": "0c:bf:74:12:34:56", "signal_dbm": -58,
                           "freq_mhz": 916.0, "ipv4": "192.168.1.184/24", "gateway_reachable": True,
                           "since": now - 4000, "reconnects": 1, "driver_reloads": 0,
                           "last_event": "2026-12-07T01:30:00Z associated", "updated": 4102444800}, handle)
        services = Services(runner)
        i2c = FakeI2c({(2, 0x6A): {0x0F: 0x68}, (2, 0x1C): {0x0F: 0x3D}})
        bus = FakeSenseHatBus()
        sensehat = SenseHat(open_bus=lambda: bus, settings_path=path("state/imu.json"))

        def vibrate():   # a 12 Hz, 0.05 g shake on z plus a slow roll, fed in real time
            start = time.monotonic()
            sent = 0
            while True:
                due = int((time.monotonic() - start) * 119)
                for i in range(sent, due):
                    t = i / 119
                    roll = math.radians(5 * math.sin(2 * math.pi * 0.1 * t))
                    az = math.cos(roll) + 0.05 * math.sin(2 * math.pi * 12 * t)
                    bus.push((int(5 * 2 * math.pi * 0.1 * math.cos(2 * math.pi * 0.1 * t) / 0.00875), 0, 0),
                             (0, int(math.sin(roll) / 0.000061), int(az / 0.000061)))
                    bus.mag = (int((40 + 20 * math.cos(t / 3)) / 0.014), int(-(20 * math.sin(t / 3)) / 0.014), 2000)
                sent = due
                time.sleep(0.02)

        threading.Thread(target=vibrate, daemon=True).start()
        sensehat.start()
        network = Network(runner, path("sys"))
        server = create_server("127.0.0.1", args.port, state_dir=path("state"), runner=runner,
                               network=network, services=services,
                               devices=Devices(runner, network, ask=lambda host: ["192.168.1.245"]),
                               halow=Halow(runner, services, state_path=path("state.json"),
                                           settings_path=path("settings.json"), apply_command=path("apply"),
                                           wpa_cli=path("wpa_cli"), morse_cli=runner.MORSE_CLI, sys_root=path("sys")),
                               imu=Imu(runner, i2c=i2c, sys_root=path("sys"), dev_root=path("dev")), sensehat=sensehat)
        print(f"altapanel dev server: http://127.0.0.1:{server.server_address[1]}/ (password: {args.password})",
              flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
