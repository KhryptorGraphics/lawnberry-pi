import time
import unittest

from fakes import FakeClock, FakeRunner
from altapanel.devices import Devices, halow_down_reason, lan_interface, parse_ping
from altapanel.network import Network
from altapanel.runner import CommandResult


class FakeNetwork:
    def __init__(self, interfaces):
        self.list = interfaces

    def interfaces(self, details=True):
        return self.list


def iface(name, state="up", ipv4=("192.168.1.93/24",)):
    return {"name": name, "state": state, "up": state == "up", "ipv4": list(ipv4)}


class PingParseTest(unittest.TestCase):
    def test_parse(self):
        runner = FakeRunner()
        ok = parse_ping(runner(["ping", "192.168.1.61"]))
        self.assertEqual(ok, {"ok": True, "loss_pct": 0, "rtt_ms": 2.481, "error": ""})
        runner.unreachable.add("192.168.1.60")
        self.assertEqual(parse_ping(runner(["ping", "192.168.1.60"]))["error"], "no reply")
        failed = parse_ping(CommandResult(2, "", "ping: SO_BINDTODEVICE halow0: No such device\n"))
        self.assertEqual((failed["ok"], failed["error"]), (False, "ping: SO_BINDTODEVICE halow0: No such device"))


class DevicesTest(unittest.TestCase):
    def test_halow_pings_are_bound_to_the_interface(self):
        runner = FakeRunner()
        devices = Devices(runner, FakeNetwork([iface("eth0", ipv4=("192.168.1.80/24",)), iface("halow0")]))
        result = devices.measure()
        halow_pings = [p for p in runner.pings if "halow0" in p]
        self.assertEqual(sorted(p[-1] for p in halow_pings), ["192.168.1.184", "192.168.1.61"])
        self.assertTrue(all(p[p.index("-I") + 1] == "halow0" for p in halow_pings))
        self.assertFalse(any("192.168.1.93" in p for p in runner.pings))      # never the source-address form
        pi5 = next(m for m in result["machines"] if m["name"] == "pi5")
        self.assertEqual((pi5["lan_probe"]["ok"], pi5["halow_probe"]["rtt_ms"]), (True, 2.481))
        self.assertEqual((pi5["lan_probe"]["interface"], pi5["halow_probe"]["interface"]), ("eth0", "halow0"))
        self.assertTrue(all("-I" in p for p in runner.pings))                 # no unbound ping at all

    def test_lan_probes_fall_back_to_the_wifi_dongle(self):
        runner = FakeRunner()
        result = Devices(runner, FakeNetwork([iface("eth0", state="down", ipv4=()),
                                              iface("wlx3c330000831e", ipv4=("192.168.1.63/24",)),
                                              iface("halow0")])).measure()
        lan_pings = [p for p in runner.pings if p[-1] in ("192.168.1.60", "192.168.1.61") and "halow0" not in p]
        self.assertEqual(len(lan_pings), 2)
        self.assertTrue(all(p[p.index("-I") + 1] == "wlx3c330000831e" for p in lan_pings))
        self.assertEqual(result["lan_interface"], "wlx3c330000831e")
        self.assertEqual(result["machines"][0]["lan_probe"]["interface"], "wlx3c330000831e")

    def test_only_halow_up_reports_lan_down_without_pinging(self):
        runner = FakeRunner()
        result = Devices(runner, FakeNetwork([iface("eth0", state="down", ipv4=()),
                                              iface("wlx3c330000831e", state="down", ipv4=()),
                                              iface("halow0")])).measure()
        self.assertEqual(result["lan_down"], "no LAN interface up")
        self.assertTrue(all(p[p.index("-I") + 1] == "halow0" for p in runner.pings))   # only the HaLow probes ran
        self.assertEqual(len(runner.pings), 2)
        for machine in result["machines"]:
            self.assertFalse(machine["lan_probe"]["ok"])
            self.assertIn("no LAN interface up", machine["lan_probe"]["error"])
        self.assertTrue(result["machines"][1]["halow_probe"]["ok"])

    def test_lan_interface_choice(self):
        self.assertEqual(lan_interface([iface("wlx3c330000831e"), iface("eth0")]), "eth0")
        self.assertEqual(lan_interface([iface("eth0", ipv4=())]), "")             # up but no address
        self.assertEqual(lan_interface([iface("halow0")]), "")

    def test_halow_down_is_reported_without_pinging(self):
        for interfaces, reason in (([], "halow0 does not exist"),
                                   ([iface("halow0", state="down")], "halow0 is down"),
                                   ([iface("halow0", ipv4=())], "halow0 has no IPv4 address")):
            with self.subTest(reason=reason):
                runner = FakeRunner()
                result = Devices(runner, FakeNetwork([iface("eth0", ipv4=("192.168.1.80/24",)), *interfaces])).measure()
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
        devices = Devices(runner, Network(runner, sys_root="/nonexistent"), clock=clock)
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


if __name__ == "__main__":
    unittest.main()
