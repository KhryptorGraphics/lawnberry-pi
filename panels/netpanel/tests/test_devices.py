import http.server
import json
import threading
import time
import unittest
from unittest import mock

from netpanel import devices
from netpanel.runner import CommandResult

PING_OK = """PING 192.168.1.245 (192.168.1.245) 56(84) bytes of data.

--- 192.168.1.245 ping statistics ---
3 packets transmitted, 3 received, 0% packet loss, time 402ms
rtt min/avg/max/mdev = 3.679/3.891/4.102/0.172 ms
"""
PING_LOSSY = """--- 192.168.1.60 ping statistics ---
3 packets transmitted, 2 received, 33% packet loss, time 405ms
rtt min/avg/max/mdev = 7.1/8.0/8.9/0.9 ms
"""
PING_DEAD = """--- 192.168.1.80 ping statistics ---
3 packets transmitted, 0 received, 100% packet loss, time 2032ms
"""


ALTA_MAC, PI5_MAC = "a8:dd:9f:4d:c6:17", "02:00:00:00:00:60"


class FakeNet:
    """`ip neigh`, `ip route get` and `ping` with a route device and an answer per address, and
    the panels of the stations: `hostnames` is what each address calls itself."""

    def __init__(self, routes=None, answers=None):
        self.routes = routes or {"192.168.1.245": "br-ap", "192.168.1.93": "br-ap"}
        self.answers = answers or {}
        self.neighbours = {ALTA_MAC: "192.168.1.93", PI5_MAC: "192.168.1.245"}
        self.cable = {}                           # MAC -> its second address in the same table
        self.hostnames = {"192.168.1.245": "pi5"}
        self.asked = []
        self.calls = []
        self.gate = None

    def __call__(self, argv, input=None, timeout=30):
        self.calls.append(list(argv))
        if self.gate is not None:
            self.gate.wait(5)
        address = argv[-1]
        if argv[:5] == ["ip", "-j", "-4", "route", "get"]:
            return CommandResult(0, json.dumps([{"dst": address, "dev": self.routes.get(address, "wlan0")}]), "")
        if argv == ["ip", "-j", "-4", "neigh", "show", "dev", "br-ap"]:
            return CommandResult(0, json.dumps([{"dst": ip, "lladdr": mac, "state": ["STALE"]}
                                                for mac, ip in (*self.neighbours.items(), *self.cable.items())]), "")
        if argv[0] == "ping":
            return CommandResult(0, self.answers.get(address, PING_OK), "")
        raise AssertionError(argv)

    def ask(self, address):
        self.asked.append(address)
        return self.hostnames.get(address, "")

    def pings(self):
        return [call for call in self.calls if call[0] == "ping"]


def synchronous(work):
    work()


class ParsePingTest(unittest.TestCase):
    def test_summaries(self):
        self.assertEqual(devices.parse_ping(PING_OK), {"ok": True, "loss_pct": 0, "rtt_ms": 3.891, "error": ""})
        self.assertEqual(devices.parse_ping(PING_LOSSY)["loss_pct"], 33)
        self.assertEqual(devices.parse_ping(PING_DEAD),
                         {"ok": False, "loss_pct": 100, "rtt_ms": None, "error": "no reply"})
        self.assertFalse(devices.parse_ping("ping: connect: Network is unreachable\n")["ok"])


class PanelHostnameTest(unittest.TestCase):
    """The question itself, against a real HTTP server on another port."""

    def ask(self, status, body):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(status if self.path == "/api/session" else 404)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with mock.patch.object(devices, "PANEL_PORT", server.server_port):
                return devices.panel_hostname("127.0.0.1")
        finally:
            server.shutdown()
            server.server_close()

    def test_answers(self):
        self.assertEqual(self.ask(200, b'{"authenticated": false, "hostname": "pi5"}'), "pi5")
        for status, body in ((200, b'{"authenticated": false}'), (200, b'{"hostname": 5}'), (200, b"[]"),
                             (200, b"<html>"), (404, b'{"hostname": "pi5"}')):
            with self.subTest(body=body):
                self.assertEqual(self.ask(status, body), "")


class ProberTest(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.net = FakeNet()

    def prober(self, **kwargs):
        return devices.Prober(self.net, clock=lambda: self.now, connect=lambda host, port, timeout: True,
                              ask=self.net.ask, **kwargs)

    def machines(self, probe):
        """The cards after two page refreshes: the first finds the stations, the second measures them."""
        for _ in range(2):
            self.now += devices.TTL_S
            stations = probe.stations()
            probe.results(devices.targets("pizero", stations))
        results = probe.results(devices.targets("pizero", stations))
        return {m["id"]: m for m in devices.cards("pizero", results, stations)["machines"]}

    def test_halow_ping_is_bound_to_the_bridge(self):
        probe = self.prober(start=synchronous)
        probe.results([{"key": "h", "address": "192.168.1.245", "via": "br-ap"}])
        self.assertEqual(self.net.pings(), [["ping", "-n", "-q", "-c", "3", "-i", "0.2", "-W", "1", "-I", "br-ap",
                                             "192.168.1.245"]])

    def test_halow_is_down_when_the_route_leaves_through_wifi(self):
        # The relay removed the client's /32 route: an unbound ping would be
        # answered over wlan0 and make a dead HaLow link look healthy.
        self.net.routes = {"192.168.1.93": "br-ap"}
        machines = self.machines(self.prober(start=synchronous))
        pi5 = machines["pi5"]
        self.assertFalse(pi5["halow"]["ok"])
        self.assertEqual(pi5["halow"]["error"], "down: no route via br-ap (route uses wlan0)")
        self.assertEqual(pi5["badge"]["kind"], "warn")
        self.assertIn("HaLow 192.168.1.245: down: no route via br-ap", pi5["badge"]["reason"])
        self.assertNotIn("192.168.1.245", [call[-1] for call in self.net.pings()])
        self.assertTrue(machines["alta"]["halow"]["ok"])

    def test_a_new_lease_and_a_new_mac_do_not_hide_the_pi(self):
        # Its radio takes another MAC at each boot, and the router then gives another lease.
        probe = self.prober(start=synchronous)
        self.assertEqual(self.machines(probe)["pi5"]["halow"]["address"], "192.168.1.245")
        self.net.neighbours = {ALTA_MAC: "192.168.1.93", "02:00:00:00:00:61": "192.168.1.7"}
        self.net.hostnames = {"192.168.1.7": "pi5"}
        self.net.routes = {"192.168.1.7": "br-ap", "192.168.1.93": "br-ap"}
        pi5 = self.machines(probe)["pi5"]
        self.assertEqual((pi5["halow"]["address"], pi5["halow"]["ok"]), ("192.168.1.7", True))
        self.assertEqual(pi5["badge"]["kind"], "ok")
        self.assertEqual(probe.names()["192.168.1.7"], "Raspberry Pi 5")

    def test_a_station_is_measured_at_the_address_the_relay_serves(self):
        # A controller answers over the radio for its end of the cable to the other controller too.
        self.net.cable = {ALTA_MAC: "10.73.56.2", PI5_MAC: "10.73.56.1"}
        probe = self.prober(start=synchronous, relay=lambda: {"uplink": "wlan0", "address": "192.168.1.36/24"})
        machines = self.machines(probe)
        self.assertEqual({key: m["halow"]["address"] for key, m in machines.items()},
                         {"pi5": "192.168.1.245", "alta": "192.168.1.93"})
        self.assertEqual({m["badge"]["kind"] for m in machines.values()}, {"ok"})
        self.assertEqual(self.net.asked, ["192.168.1.245"])

    def test_a_machine_that_is_not_a_station_here_is_not_called_down(self):
        self.net.neighbours = {ALTA_MAC: "192.168.1.93"}      # the Pi 5 is on the other access point
        pi5 = self.machines(self.prober(start=synchronous))["pi5"]
        self.assertIsNone(pi5["halow"]["ok"])
        self.assertEqual((pi5["halow"]["address"], pi5["badge"]["kind"]), ("", "ok"))
        self.assertIn("not found among this access point's stations", pi5["badge"]["reason"])

        self.net.answers = {"192.168.1.60": PING_DEAD}        # and its Wi-Fi is off as well
        pi5 = self.machines(self.prober(start=synchronous))["pi5"]
        self.assertEqual((pi5["badge"]["kind"], pi5["badge"]["label"]), ("warn", "not known"))

    def test_a_station_is_asked_for_its_name_once(self):
        probe = self.prober(start=synchronous)
        self.machines(probe)
        self.net.hostnames = {}                               # its panel stops, the station stays
        self.net.answers = {"192.168.1.245": PING_DEAD}
        pi5 = self.machines(probe)["pi5"]
        self.assertEqual((pi5["halow"]["address"], pi5["halow"]["ok"]), ("192.168.1.245", False))
        self.assertEqual(self.net.asked, ["192.168.1.245"])

    def test_an_alta_with_another_radio_is_found_by_its_host_name(self):
        self.net.neighbours = {"02:00:00:00:00:77": "192.168.0.93"}       # not the first Alta's MAC
        self.net.hostnames = {"192.168.0.93": "ubuntu-22"}
        probe = self.prober(start=synchronous, table=devices.machine_table({"ALTA_ADDRESS": "192.168.0.63"}))
        probe.results([])                                                 # asks the new station its name
        self.assertEqual(probe.stations(), {"alta": "192.168.0.93"})
        self.assertEqual(probe.names(), {"192.168.0.93": "Libre Computer Alta"})

    def test_boards_renamed_with_a_suffix_are_found_and_others_are_not(self):
        self.net.neighbours = {f"02:00:00:00:00:{n}": f"192.168.0.{n}" for n in (10, 11, 12, 13)}
        self.net.hostnames = {"192.168.0.10": "pi5-b", "192.168.0.11": "ubuntu-22-b", "192.168.0.12": "pi500",
                              "192.168.0.13": ""}
        probe = self.prober(start=synchronous)
        probe.results([])
        self.assertEqual(probe.stations(), {"pi5": "192.168.0.10", "alta": "192.168.0.11"})

    def test_results_are_cached_and_never_waited_for(self):
        self.net.gate = threading.Event()
        probe = self.prober()
        targets = [{"key": "lan", "address": "192.168.1.60", "via": None}]
        started = time.monotonic()
        first = probe.results(targets)
        self.assertLess(time.monotonic() - started, 1)       # the ping is still blocked
        self.assertEqual((first["results"], first["measuring"]), ({}, True))
        self.net.gate.set()
        deadline = time.monotonic() + 5
        while probe.results(targets)["measuring"] and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(probe.results(targets)["results"]["lan"]["ok"])
        self.assertEqual(len(self.net.pings()), 1)
        self.now += devices.TTL_S - 1                         # still fresh: no new ping
        probe.results(targets)
        self.assertEqual(len(self.net.pings()), 1)
        self.assertGreaterEqual(devices.TTL_S, 10)

    def test_stale_results_trigger_one_refresh(self):
        started = []
        probe = self.prober(start=started.append)
        targets = [{"key": "lan", "address": "192.168.1.60", "via": None}]
        probe.results(targets)
        probe.results(targets)                                # already measuring
        self.assertEqual(len(started), 1)
        started.pop()()
        self.now += devices.TTL_S
        probe.results(targets)
        self.assertEqual(len(started), 1)


class CardsTest(unittest.TestCase):
    def test_this_machine_is_not_probed_and_unreachable_machines_are_red(self):
        stations = {"alta": "192.168.1.93"}
        targets = devices.targets("pizero", stations)
        results = {t["key"]: {"ok": False, "loss_pct": 100, "rtt_ms": None, "error": "no reply"} for t in targets}
        card = devices.cards("pizero", {"results": results, "age_s": 3.0, "measuring": False}, stations)
        machines = {m["id"]: m for m in card["machines"]}
        self.assertEqual(machines["alta"]["badge"]["kind"], "error")
        self.assertEqual([p["address"] for p in machines["alta"]["lan"]], ["192.168.1.63"])
        self.assertEqual(machines["pi5"]["panel"], "http://192.168.1.60:1337/")

    def test_before_the_first_measurement(self):
        card = devices.cards("pizero", {"results": {}, "age_s": None, "measuring": True}, {"pi5": "192.168.1.245"})
        pi5 = next(m for m in card["machines"] if m["id"] == "pi5")
        self.assertTrue(pi5["halow"]["pending"])
        self.assertEqual(pi5["badge"]["label"], "measuring")


if __name__ == "__main__":
    unittest.main()
