import http.server
import json
import os
import socket
import tempfile
import threading
import time
import unittest

from fakes import FakeClock, FakeRunner
from altapanel.devices import (
    MACHINES,
    Devices,
    halow_down_reason,
    lan_interface,
    load_machines,
    parse_ping,
    reported_halow_addresses,
)
from altapanel.network import Network
from altapanel.runner import CommandResult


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

    def test_lan_interface_choice(self):
        self.assertEqual(lan_interface([iface("wlx3c330000831e"), iface("eth0")]), "wlx3c330000831e")
        self.assertEqual(lan_interface([iface("eth0", ipv4=())]), "")             # up but no address
        self.assertEqual(lan_interface([iface("halow0")]), "")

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


class MachinesFileTest(unittest.TestCase):
    """The addresses live in one optional file: a DHCP lease is not a constant."""

    def _file(self, body):
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        with handle:
            handle.write(body)
        self.addCleanup(os.unlink, handle.name)
        return handle.name

    def test_overrides_an_address_and_keeps_everything_else(self):
        path = self._file(json.dumps({"pizero": {"halow": "192.168.1.17"}}))
        machines = load_machines(path)
        zero = next(m for m in machines if m["name"] == "pizero")
        self.assertEqual(zero["halow"], "192.168.1.17")
        self.assertEqual(zero["lan"], "192.168.1.16")
        self.assertEqual(zero["label"], "Pi Zero 2 W")            # only the addresses are a file's business
        self.assertEqual([m["name"] for m in machines], [m["name"] for m in MACHINES])

    def test_unknown_names_and_values_are_ignored(self):
        path = self._file(json.dumps({"pi9": {"lan": "10.0.0.1"}, "pi5": {"lan": 7, "label": "x"}}))
        self.assertEqual(load_machines(path), MACHINES)

    def test_a_missing_or_broken_file_falls_back_to_the_builtins(self):
        for path in ("/nonexistent/devices.json", self._file("{not json"), self._file("[]")):
            with self.subTest(path=path):
                self.assertEqual(load_machines(path), MACHINES)

    def test_measure_pings_the_address_from_the_file(self):
        path = self._file(json.dumps({"pi5": {"lan": "192.168.1.61", "halow": "192.168.1.185"}}))
        runner = FakeRunner()
        devices = Devices(runner, FakeNetwork([iface("wlx3c330000831e", ipv4=("192.168.1.63/24",)),
                                               iface("halow0")]), devices_file=path, ask=pi_says("192.168.1.245"))
        devices.measure()
        pinged = [p[-1] for p in runner.pings]
        self.assertIn("192.168.1.61", pinged)
        self.assertIn("192.168.1.245", pinged)
        self.assertNotIn("192.168.1.185", pinged)                 # the Pi's own word, not a lease in a file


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
