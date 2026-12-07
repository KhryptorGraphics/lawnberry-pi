import json
import threading
import time
import unittest

from netpanel import devices
from netpanel.runner import CommandResult

PING_OK = """PING 192.168.1.184 (192.168.1.184) 56(84) bytes of data.

--- 192.168.1.184 ping statistics ---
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


class FakeNet:
    """`ip route get` and `ping` with a route device and an answer per address."""

    def __init__(self, routes=None, answers=None):
        self.routes = routes or {"192.168.1.184": "br-ap", "192.168.1.93": "br-ap"}
        self.answers = answers or {}
        self.calls = []
        self.gate = None

    def __call__(self, argv, input=None, timeout=30):
        self.calls.append(list(argv))
        if self.gate is not None:
            self.gate.wait(5)
        address = argv[-1]
        if argv[:5] == ["ip", "-j", "-4", "route", "get"]:
            return CommandResult(0, json.dumps([{"dst": address, "dev": self.routes.get(address, "wlan0")}]), "")
        if argv[0] == "ping":
            return CommandResult(0, self.answers.get(address, PING_OK), "")
        raise AssertionError(argv)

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


class ProberTest(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.net = FakeNet()

    def prober(self, **kwargs):
        return devices.Prober(self.net, clock=lambda: self.now, connect=lambda host, port, timeout: True, **kwargs)

    def test_halow_ping_is_bound_to_the_bridge(self):
        probe = self.prober(start=synchronous)
        probe.results([{"key": "h", "address": "192.168.1.184", "via": "br-ap"}])
        self.assertEqual(self.net.pings(), [["ping", "-n", "-q", "-c", "3", "-i", "0.2", "-W", "1", "-I", "br-ap",
                                             "192.168.1.184"]])

    def test_halow_is_down_when_the_route_leaves_through_wifi(self):
        # The relay removed the client's /32 route: an unbound ping would be
        # answered over wlan0 and make a dead HaLow link look healthy.
        self.net.routes = {"192.168.1.93": "br-ap"}
        probe = self.prober(start=synchronous)
        probe.results(devices.targets("orangepi4pro"))
        card = devices.cards("orangepi4pro", probe.results(devices.targets("orangepi4pro")))
        pi5 = next(m for m in card["machines"] if m["id"] == "pi5")
        self.assertFalse(pi5["halow"]["ok"])
        self.assertEqual(pi5["halow"]["error"], "down: no route via br-ap (route uses wlan0)")
        self.assertEqual(pi5["badge"]["kind"], "warn")
        self.assertIn("HaLow 192.168.1.184: down: no route via br-ap", pi5["badge"]["reason"])
        self.assertNotIn("192.168.1.184", [call[-1] for call in self.net.pings()])
        alta = next(m for m in card["machines"] if m["id"] == "alta")
        self.assertTrue(alta["halow"]["ok"])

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
        targets = devices.targets("orangepi4pro")
        self.assertFalse(any(t["address"] == "192.168.1.61" for t in targets))
        results = {t["key"]: {"ok": False, "loss_pct": 100, "rtt_ms": None, "error": "no reply"} for t in targets}
        card = devices.cards("orangepi4pro", {"results": results, "age_s": 3.0, "measuring": False})
        machines = {m["id"]: m for m in card["machines"]}
        self.assertTrue(machines["orangepi"]["self"])
        self.assertEqual(machines["orangepi"]["badge"]["kind"], "ok")
        self.assertEqual(machines["alta"]["badge"]["kind"], "error")
        self.assertEqual([p["address"] for p in machines["alta"]["lan"]], ["192.168.1.80", "192.168.1.63"])
        self.assertEqual(machines["pi5"]["panel"], "http://192.168.1.60:1337/")

    def test_before_the_first_measurement(self):
        card = devices.cards("orangepi4pro", {"results": {}, "age_s": None, "measuring": True})
        pi5 = next(m for m in card["machines"] if m["id"] == "pi5")
        self.assertTrue(pi5["halow"]["pending"])
        self.assertEqual(pi5["badge"]["label"], "measuring")


if __name__ == "__main__":
    unittest.main()
