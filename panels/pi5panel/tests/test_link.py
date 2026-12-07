"""The Alta link tab: eth0 carrier, a cached ping bound to eth0, and the controller heartbeat."""

import os
import tempfile
import unittest

from fakes import FakeBackend, FakeRunner, fail, make_root, write

from pi5panel.backend import Backend
from pi5panel.errors import CommandError
from pi5panel.link import PING_EVERY_S, AltaLink, parse_ping
from pi5panel.runner import CommandResult

PING_OK = (
    "PING 10.73.56.2 (10.73.56.2) from 10.73.56.1 eth0: 56(84) bytes of data.\n\n"
    "--- 10.73.56.2 ping statistics ---\n"
    "5 packets transmitted, 5 received, 0% packet loss, time 804ms\n"
    "rtt min/avg/max/mdev = 0.455/0.612/0.801/0.121 ms\n"
)


class ParsePingTests(unittest.TestCase):
    def test_a_clean_run(self):
        result = parse_ping(CommandResult(0, PING_OK, ""))
        self.assertEqual(
            (result["ok"], result["sent"], result["received"], result["loss_pct"]), (True, 5, 5, 0)
        )
        self.assertEqual(
            (result["rtt_min_ms"], result["rtt_ms"], result["rtt_max_ms"]), (0.455, 0.612, 0.801)
        )
        self.assertEqual(result["error"], "")

    def test_partial_loss_still_ok(self):
        out = PING_OK.replace("5 received, 0%", "4 received, 20%")
        result = parse_ping(CommandResult(0, out, ""))
        self.assertTrue(result["ok"])
        self.assertEqual(result["loss_pct"], 20)

    def test_total_loss_is_not_ok(self):
        out = "5 packets transmitted, 0 received, 100% packet loss, time 804ms\n"
        result = parse_ping(CommandResult(1, out, ""))
        self.assertFalse(result["ok"])
        self.assertEqual(result["loss_pct"], 100)
        self.assertEqual(result["error"], "no reply")
        self.assertIsNone(result["rtt_ms"])

    def test_ping_that_could_not_run(self):
        result = parse_ping(
            CommandResult(2, "", "ping: SO_BINDTODEVICE eth0: Operation not permitted\n")
        )
        self.assertFalse(result["ok"])
        self.assertIn("Operation not permitted", result["error"])
        self.assertEqual(parse_ping(CommandResult(2, "", ""))["error"], "ping failed")


class AltaLinkTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.roots = make_root(self._dir.name)
        self.runner = FakeRunner()
        self.runner.ping_output = PING_OK
        self.fake = FakeBackend()
        self.backend = Backend(
            "http://b", fetch=self.fake, wall=lambda: 100.0, monotonic=lambda: 0.0
        )
        self.now = [1000.0]
        self.link = AltaLink(
            self.runner,
            self.backend,
            sys_root=self.roots["sys"],
            wall=lambda: 5000.0,
            monotonic=lambda: self.now[0],
            start_thread=False,
        )

    def test_carrier_up(self):
        self.assertEqual(
            self.link.carrier(),
            {"present": True, "carrier": True, "operstate": "up", "speed_mbps": 1000},
        )

    def test_carrier_down_and_unknown(self):
        write(os.path.join(self.roots["sys"], "class/net/eth0/carrier"), "0\n")
        self.assertIs(self.link.carrier()["carrier"], False)
        write(os.path.join(self.roots["sys"], "class/net/eth0/carrier"), "")
        self.assertIsNone(self.link.carrier()["carrier"])

    def test_no_eth0(self):
        with tempfile.TemporaryDirectory() as empty:
            link = AltaLink(self.runner, self.backend, sys_root=empty, start_thread=False)
            self.assertEqual(
                link.carrier(),
                {"present": False, "carrier": None, "operstate": "", "speed_mbps": None},
            )

    def test_ping_is_bound_to_eth0_and_cached(self):
        first = self.link.ping()
        self.assertTrue(first["ok"])
        argv = self.runner.commands("ping")[0]
        self.assertEqual(argv[argv.index("-I") + 1], "eth0")
        self.assertEqual(argv[-1], "10.73.56.2")
        self.link.ping()
        self.assertEqual(len(self.runner.commands("ping")), 1)
        self.now[0] += PING_EVERY_S + 1
        self.link.ping()
        self.assertEqual(len(self.runner.commands("ping")), 2)

    def test_a_ping_that_raises_is_reported_not_raised(self):
        self.runner.add(
            lambda argv: argv[0] == "ping", lambda argv: (_ for _ in ()).throw(RuntimeError("boom"))
        )
        result = self.link.ping()
        self.assertFalse(result["ok"])
        self.assertIn("RuntimeError: boom", result["error"])

    def test_addresses(self):
        self.assertEqual(self.link.addresses(), ["10.73.56.1/30"])
        self.runner.add(lambda argv: argv[:3] == ["ip", "-j", "-4"], fail("no such device"))
        self.assertEqual(self.link.addresses(), [])

    def test_state_combines_carrier_ping_and_the_controllers(self):
        state = self.link.state()
        self.assertEqual(state["interface"], "eth0")
        self.assertEqual(state["peer"], "10.73.56.2")
        self.assertTrue(state["carrier"])
        self.assertTrue(state["ping"]["ok"])
        controllers = state["controllers"]
        self.assertTrue(controllers["ok"])
        self.assertIn("peer", controllers["data"])
        self.assertNotIn("documented_response", (controllers["data"]["failover"] or {}))

    def test_state_when_the_backend_is_down(self):
        self.fake.down = True
        controllers = self.link.state()["controllers"]
        self.assertFalse(controllers["ok"])
        self.assertIsNone(controllers["data"])
        self.assertIn("does not answer", controllers["error"])

    def test_summary_has_the_peer_and_failover_states_only(self):
        controllers = self.link.summary()["controllers"]
        self.assertTrue(controllers["ok"])
        self.assertIn("peer", controllers)
        self.assertIn("failover", controllers)
        self.assertNotIn("data", controllers)

    def test_rearm_posts_the_confirmation_and_reports_the_state(self):
        result = self.link.rearm()
        self.assertTrue(result["ok"])
        self.assertEqual(
            self.fake.posts, [("/api/v2/controllers/rearm", {"operator_confirmed": True})]
        )

    def test_a_refused_rearm_raises_with_the_backends_reason(self):
        self.fake.post_status = 409
        with self.assertRaises(CommandError) as raised:
            self.link.rearm()
        self.assertIn("409", str(raised.exception))
        self.assertIn("peer is lost", str(raised.exception))

    def test_rearm_with_the_backend_down(self):
        self.fake.down = True
        with self.assertRaises(CommandError):
            self.link.rearm()


if __name__ == "__main__":
    unittest.main()
