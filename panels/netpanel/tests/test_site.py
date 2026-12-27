"""This property's values from the site file: the uplink, and a panel at another property that
answers without one value of the first."""

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from fakes import FakeRunner
from test_rtkbase import FakeSystem
from test_server import ServerCase

from netpanel import system
from netpanel.rtkbase import RtkBase
from netpanel.runner import CommandResult

SECOND = ('SITE_NAME=second\nLAN_SSID="Home: 5G"   # the house Wi-Fi\nPI_ADDRESS=192.168.0.60\n'
          'ALTA_ADDRESS=192.168.0.63\nPI_ACCESS_POINT="Porch AP,192.168.0.36,porch-halow"\n'
          'ALTA_ACCESS_POINT="Shed AP,192.168.0.61,shed-halow"\n')


def uplink(site, addresses, ssid="Acorn"):
    device = {"name": "wlan0", "state": "connected", "state_code": 100, "wifi": {"ssid": ssid},
              "ipv4": {"addresses": addresses, "gateway": "192.168.0.1"}}
    return system.uplink(device, [{"device": "wlan0"}], None, {}, {"ok": True}, system.expected_uplink(site))


def moved(result: CommandResult) -> CommandResult:
    """The same box on the second property's network."""
    return CommandResult(result.returncode, result.stdout.replace("192.168.1.", "192.168.0."), result.stderr)


class SecondRunner(FakeRunner):
    def __call__(self, argv, input=None, timeout=30):
        return moved(super().__call__(argv, input, timeout))


class SecondSystem(FakeSystem):
    def __call__(self, argv, input=None, timeout=30):
        return moved(super().__call__(argv, input, timeout))


class UplinkTest(unittest.TestCase):
    def test_without_a_site_file_the_name_is_not_judged_and_either_access_point_address_is_right(self):
        for address in ("192.168.1.16", "192.168.1.36"):
            with self.subTest(address=address):
                self.assertEqual(uplink({}, [f"{address}/24"])["badge"], {
                    "kind": "ok", "label": "up",
                    "reason": f"Connected to Acorn at {address}; default route and gateway OK."})

    def test_the_site_file_names_the_house_wifi_and_the_access_points(self):
        site = {"LAN_SSID": "Shed-5G", "PI_ACCESS_POINT": "Porch AP,192.168.0.36,porch-halow",
                "ALTA_ACCESS_POINT": "Shed AP,192.168.0.16,shed-halow"}
        self.assertEqual(uplink(site, ["192.168.0.16/24"], "Shed-5G")["badge"]["kind"], "ok")
        self.assertEqual(uplink(site, ["192.168.0.16/24"])["badge"]["reason"], "joined “Acorn”, expected “Shed-5G”")
        self.assertEqual(uplink(site, ["192.168.0.77/24"], "Shed-5G")["badge"]["reason"],
                         "address 192.168.0.77, expected 192.168.0.36 or 192.168.0.16")


class SecondPropertyTest(ServerCase):
    runner_class = SecondRunner

    def new_rtk_backend(self):
        root = tempfile.mkdtemp(prefix="netpanel-site-")
        self.addCleanup(shutil.rmtree, root)
        return RtkBase(runner=SecondSystem(), config_dir=os.path.join(root, "etc"), state_dir=root)

    def setUp(self):
        with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False, encoding="utf-8") as site:
            site.write(SECOND)
        self.addCleanup(os.unlink, site.name)
        for patcher in (mock.patch.dict(os.environ, {"LAWNBERRY_SITE_FILE": site.name}),
                        # No real connections to the machines' panels from a test.
                        mock.patch("netpanel.devices._connect", lambda host, port, timeout: False)):
            patcher.start()
            self.addCleanup(patcher.stop)
        super().setUp()
        self.login()

    def test_no_answer_or_page_names_the_first_property(self):
        answers = {}
        for path in ("/api/status", "/api/wifi/saved", "/api/interface?device=wlan0", "/api/ap", "/api/rtk",
                     "/api/overview", "/api/halow", "/api/services", "/", "/static/app.js"):
            status, body, _ = self.get(path)
            self.assertEqual(status, 200, path)
            answers[path] = body
            text = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)
            for first in ("192.168.1.", "Pi Zero", "pizero", "Orange Pi", "orangepi", "GiggaDev"):
                with self.subTest(path=path, first=first):
                    self.assertNotIn(first, text)
        overview = answers["/api/overview"]
        self.assertEqual([m["panel"] for m in overview["devices"]["machines"]],
                         ["http://192.168.0.60:1337/", "http://192.168.0.63:1337/"])
        self.assertEqual(overview["uplink"]["expected"],
                         {"device": "wlan0", "ssid": "Home: 5G", "address": "192.168.0.61"})
        self.assertIn("/second-BASE", json.dumps(answers["/api/rtk"]["urls"]))
        warnings = {s["unit"]: s["warning"] for s in answers["/api/services"]["services"]}
        self.assertIn("the uplink to Home: 5G ", warnings["NetworkManager.service"])


if __name__ == "__main__":
    unittest.main()
