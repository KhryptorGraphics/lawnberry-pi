import contextlib
import http.server
import io
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from unittest import mock

from fakes import FakeClock, FakeRunner
from altapanel.devices import (
    Devices,
    halow_down_reason,
    lan_interface,
    machine_table,
    parse_ping,
    reported_halow_addresses,
)
from altapanel.network import Network
from altapanel.runner import CommandResult
from altapanel.sitefile import read_site

HOUSE = ["192.168.1.16", "192.168.1.60"]       # LAN addresses of property A's machines


class FakeNetwork:
    def __init__(self, interfaces):
        self.list = interfaces

    def interfaces(self, details=True):
        return self.list


def pi_says(*addresses):
    """The Pi's answer to "which HaLow address do you hold"."""
    return lambda host: list(addresses)


def iface(name, state="up", ipv4=("192.168.1.93/24",)):
    return {"name": name, "state": state, "up": state == "up", "ipv4": list(ipv4)}


class PingParseTest(unittest.TestCase):
    def test_parse(self):
        runner = FakeRunner()
        ok = parse_ping(runner(["ping", "192.168.1.16"]))
        self.assertEqual(ok, {"ok": True, "loss_pct": 0, "rtt_ms": 2.481, "error": ""})
        runner.unreachable.add("192.168.1.60")
        self.assertEqual(parse_ping(runner(["ping", "192.168.1.60"]))["error"], "no reply")
        failed = parse_ping(CommandResult(2, "", "ping: SO_BINDTODEVICE halow0: No such device\n"))
        self.assertEqual((failed["ok"], failed["error"]), (False, "ping: SO_BINDTODEVICE halow0: No such device"))


class DevicesTest(unittest.TestCase):
    def test_halow_pings_are_bound_to_the_interface(self):
        runner = FakeRunner()
        devices = Devices(runner, FakeNetwork([iface("wlx3c330000831e", ipv4=("192.168.1.63/24",)), iface("halow0")]),
                          ask=pi_says("192.168.1.245"))
        result = devices.measure()
        halow_pings = [p for p in runner.pings if "halow0" in p]
        self.assertEqual(sorted(p[-1] for p in halow_pings), ["192.168.1.16", "192.168.1.245"])
        self.assertTrue(all(p[p.index("-I") + 1] == "halow0" for p in halow_pings))
        self.assertFalse(any("192.168.1.93" in p for p in runner.pings))      # never the source-address form
        pi5 = next(m for m in result["machines"] if m["name"] == "pi5")
        self.assertEqual((pi5["lan_probe"]["ok"], pi5["halow_probe"]["rtt_ms"]), (True, 2.481))
        self.assertEqual((pi5["lan_probe"]["interface"], pi5["halow_probe"]["interface"]), ("wlx3c330000831e", "halow0"))
        self.assertTrue(all("-I" in p for p in runner.pings))                 # no unbound ping at all
        self.assertEqual(pi5["halow"], "192.168.1.245")

    def test_the_pi_is_followed_to_a_new_lease(self):
        runner = FakeRunner()
        lease = ["192.168.1.245"]
        devices = Devices(runner, FakeNetwork([iface("wlx3c330000831e", ipv4=("192.168.1.63/24",)), iface("halow0")]),
                          ask=lambda host: list(lease))
        devices.measure()
        lease[0] = "192.168.1.7"
        runner.unreachable.add("192.168.1.245")
        pi5 = next(m for m in devices.measure()["machines"] if m["name"] == "pi5")
        self.assertEqual((pi5["halow"], pi5["halow_probe"]["ok"]), ("192.168.1.7", True))

    def test_a_pi_that_does_not_tell_its_address_is_not_called_down(self):
        runner = FakeRunner()
        network = FakeNetwork([iface("wlx3c330000831e", ipv4=("192.168.1.63/24",)), iface("halow0")])
        pi5 = next(m for m in Devices(runner, network, ask=pi_says()).measure()["machines"] if m["name"] == "pi5")
        self.assertIsNone(pi5["halow_probe"]["ok"])
        self.assertIn("not known", pi5["halow_probe"]["error"])
        self.assertTrue(pi5["lan_probe"]["ok"])
        self.assertEqual([p[-1] for p in runner.pings if "halow0" in p], ["192.168.1.16"])

    def test_lan_probes_fall_back_to_the_wifi_dongle(self):
        runner = FakeRunner()
        result = Devices(runner, FakeNetwork([iface("eth0", state="down", ipv4=()),
                                              iface("wlx3c330000831e", ipv4=("192.168.1.63/24",)),
                                              iface("halow0")]), ask=pi_says("192.168.1.245")).measure()
        lan_pings = [p for p in runner.pings if p[-1] in ("192.168.1.60", "192.168.1.16") and "halow0" not in p]
        self.assertEqual(len(lan_pings), 2)
        self.assertTrue(all(p[p.index("-I") + 1] == "wlx3c330000831e" for p in lan_pings))
        self.assertEqual(result["lan_interface"], "wlx3c330000831e")
        self.assertEqual(result["machines"][0]["lan_probe"]["interface"], "wlx3c330000831e")

    def test_only_halow_up_reports_lan_down_without_pinging(self):
        runner = FakeRunner()
        result = Devices(runner, FakeNetwork([iface("eth0", state="down", ipv4=()),
                                              iface("wlx3c330000831e", state="down", ipv4=()),
                                              iface("halow0")]), ask=pi_says("192.168.1.245")).measure()
        self.assertEqual(result["lan_down"], "no LAN interface up")
        self.assertTrue(all(p[p.index("-I") + 1] == "halow0" for p in runner.pings))   # only the HaLow probes ran
        self.assertEqual(len(runner.pings), 2)
        for machine in result["machines"]:
            self.assertFalse(machine["lan_probe"]["ok"])
            self.assertIn("no LAN interface up", machine["lan_probe"]["error"])
        self.assertTrue(result["machines"][1]["halow_probe"]["ok"])

    def test_the_real_alta_uses_its_dongle(self):
        alta = [iface("eth0", ipv4=("10.73.56.2/30",)), iface("wlx3c330000831e", ipv4=("192.168.1.63/24",)),
                iface("halow0", ipv4=("192.168.1.94/24",))]
        self.assertEqual(lan_interface(alta, HOUSE), "wlx3c330000831e")

    def test_the_lan_interface_is_never_halow0_the_cable_or_another_network(self):
        for interfaces in ([iface("eth0", ipv4=("192.168.1.80/24",)), iface("halow0")],   # eth0 is the cable port
                           [iface("enx0", ipv4=("10.73.56.2/30",))],                       # so is that subnet
                           [iface("wlx0", ipv4=("10.0.0.7/24",))],                         # a phone's hotspot
                           [iface("wlx0", state="down", ipv4=("192.168.1.63/24",))],
                           [iface("wlx0", ipv4=())]):
            with self.subTest(interfaces=interfaces):
                self.assertEqual(lan_interface(interfaces, HOUSE), "")

    def test_the_wifi_wins_over_a_wired_adapter_on_the_same_network(self):
        wired = {**iface("enx0", ipv4=("192.168.1.70/24",)), "kind": "ethernet"}
        wifi = {**iface("wlx0", ipv4=("192.168.1.63/24",)), "kind": "wifi"}
        self.assertEqual(lan_interface([wired, wifi], HOUSE), "wlx0")
        self.assertEqual(lan_interface([wired], HOUSE), "enx0")

    def test_this_altas_halow_address_is_what_halow0_holds_now(self):
        halow = iface("halow0", ipv4=("192.168.1.94/24",))
        devices = Devices(FakeRunner(), FakeNetwork([iface("wlx3c330000831e", ipv4=("192.168.1.63/24",)), halow]),
                          ask=pi_says())
        def shown():
            return next(m for m in devices.measure()["machines"] if m.get("self"))["halow"]

        self.assertEqual(shown(), "192.168.1.94")
        halow["ipv4"] = []                                        # the lease is gone: nothing old is shown
        self.assertEqual(shown(), "")

    def test_halow_down_is_reported_without_pinging(self):
        for interfaces, reason in (([], "halow0 does not exist"),
                                   ([iface("halow0", state="down")], "halow0 is down"),
                                   ([iface("halow0", ipv4=())], "halow0 has no IPv4 address")):
            with self.subTest(reason=reason):
                runner = FakeRunner()
                result = Devices(runner, FakeNetwork([iface("wlx3c330000831e", ipv4=("192.168.1.63/24",)), *interfaces])).measure()
                self.assertEqual(result["halow_down"], reason)
                self.assertFalse(any("halow0" in p for p in runner.pings))
                self.assertEqual(len(runner.pings), 2)                       # the LAN pings still run
                for machine in result["machines"]:
                    self.assertFalse(machine["halow_probe"]["ok"])
                    self.assertIn(reason, machine["halow_probe"]["error"])

    def test_down_reason(self):
        self.assertEqual(halow_down_reason([iface("halow0")]), "")

    def test_state_never_waits_and_caches(self):
        runner = FakeRunner()
        runner.halow_addresses = ["192.168.1.93/24"]
        clock = FakeClock()
        devices = Devices(runner, Network(runner, sys_root="/nonexistent"), clock=clock,
                          ask=pi_says("192.168.1.245"))
        first = devices.state()
        self.assertTrue(first["measuring"])
        deadline = time.monotonic() + 5
        while devices.state()["measuring"] and time.monotonic() < deadline:
            time.sleep(0.01)
        second = devices.state()
        self.assertIsNotNone(second["measured_at"])
        count = len(runner.pings)
        devices.state()
        self.assertEqual(len(runner.pings), count)                            # cached
        clock.now += 16
        devices.state()
        deadline = time.monotonic() + 5
        while devices.state()["measuring"] and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertGreater(len(runner.pings), count)


class SiteFileTest(unittest.TestCase):
    """This property's addresses and names come from the site file."""

    def _file(self, body):
        handle = tempfile.NamedTemporaryFile("w", suffix=".env", delete=False, encoding="utf-8")
        with handle:
            handle.write(body)
        self.addCleanup(os.unlink, handle.name)
        return handle.name

    def test_without_a_file_the_cards_are_the_first_propertys(self):
        cards = Devices(FakeRunner(), FakeNetwork([])).state()["machines"]
        self.assertEqual([(m["name"], m["label"], m["lan"], m["panel"]) for m in cards], [
            ("pizero", "Pi Zero 2 W", "192.168.1.16", "http://192.168.1.16:1337/"),
            ("pi5", "Raspberry Pi 5", "192.168.1.60", "http://192.168.1.60:1337/"),
            ("ubuntu-22", "Libre Computer Alta", "192.168.1.63", "http://192.168.1.63:1337/"),
        ])

    def test_another_propertys_file_gives_the_addresses_names_and_links(self):
        path = self._file('# the second property\nPI_ADDRESS=192.168.0.60      # the mower\n'
                          'ALTA_ADDRESS = "192.168.0.63"\nALTA_ACCESS_POINT="Shed AP,192.168.0.16,shed-halow" # RTK\n')
        runner = FakeRunner()
        network = FakeNetwork([iface("eth0", ipv4=("10.73.56.2/30",)),
                               iface("wlx00c0ca000001", ipv4=("192.168.0.63/24",)),
                               iface("halow0", ipv4=("192.168.0.94/24",))])
        with mock.patch.dict(os.environ, {"LAWNBERRY_SITE_FILE": path}):
            devices = Devices(runner, network, ask=pi_says("192.168.0.245"))
        result = devices.measure()
        lan = {p[-1]: p[p.index("-I") + 1] for p in runner.pings if "halow0" not in p}
        self.assertEqual(lan, {"192.168.0.16": "wlx00c0ca000001", "192.168.0.60": "wlx00c0ca000001"})
        ap, pi5, alta = result["machines"]
        self.assertEqual((ap["label"], ap["panel"]), ("Shed AP", "http://192.168.0.16:1337/"))
        self.assertEqual((pi5["panel"], alta["panel"], alta["halow"]),
                         ("http://192.168.0.60:1337/", "http://192.168.0.63:1337/", "192.168.0.94"))
        self.assertNotIn("192.168.1.", json.dumps(result))

    def test_what_cannot_be_used_is_logged_and_the_rest_applies(self):
        path = self._file('PI_ADDRESS=192.168.0.60\nALTA_ADDRESS="192.168.0.63\nnonsense\n'
                          'ALTA_ACCESS_POINT=Shed AP,192.168.0.16\n')
        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            table = machine_table(read_site(path))
        self.assertEqual([m["lan"] for m in table], ["192.168.1.16", "192.168.0.60", "192.168.1.63"])
        for said in ("line 2", "line 3", "ALTA_ACCESS_POINT"):
            self.assertIn(said, log.getvalue())


class ReportedAddressTest(unittest.TestCase):
    """The question itself, against a real HTTP server."""

    def ask(self, status, body):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                paths.append(self.path)
                self.send_response(status)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        paths = []
        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        answer = reported_halow_addresses("127.0.0.1", port=server.server_port)
        self.assertEqual(paths, ["/api/v2/halow/link"])
        return answer

    def test_answers(self):
        self.assertEqual(self.ask(200, b'{"state": "up", "addresses": ["192.168.1.245"]}'), ["192.168.1.245"])
        for status, body in ((200, b'{"state": "up"}'),          # a backend from before the field
                             (200, b'{"addresses": "192.168.1.245"}'), (200, b'{"addresses": ["-I", 7]}'),
                             (200, b"[]"), (200, b"not json"), (503, b'{"addresses": ["192.168.1.245"]}')):
            with self.subTest(body=body):
                self.assertEqual(self.ask(status, body), [])

    def test_nobody_answers(self):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        self.assertEqual(reported_halow_addresses("127.0.0.1", port=port), [])


if __name__ == "__main__":
    unittest.main()
