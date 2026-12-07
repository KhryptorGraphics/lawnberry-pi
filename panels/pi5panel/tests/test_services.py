"""systemd units: the listing, the restartable few, and the log reader."""

import threading
import unittest

from fakes import FakeRunner, fail, ok

from pi5panel.errors import CommandError, ConflictError, ValidationError
from pi5panel.services import CORE_UNITS, RESTARTABLE, Services, parse_show, unit_status


class ParseTests(unittest.TestCase):
    def test_parse_show_splits_blocks_on_blank_lines(self):
        text = "Id=a.service\nActiveState=active\n\nId=b.service\nActiveState=failed\nDescription=B = beta\n"
        blocks = parse_show(text)
        self.assertEqual([b["Id"] for b in blocks], ["a.service", "b.service"])
        self.assertEqual(blocks[1]["Description"], "B = beta")  # only the first = splits

    def test_unit_status_for_a_running_unit(self):
        status = unit_status(
            {
                "Id": "lawnberry-backend.service",
                "Description": "Backend",
                "LoadState": "loaded",
                "ActiveState": "active",
                "SubState": "running",
                "Result": "success",
                "NRestarts": "2",
                "UnitFileState": "enabled",
                "StateChangeTimestampMonotonic": "5000000",
            },
            now=1000.0,
            monotonic=65.0,
        )
        self.assertEqual(status["state"], "active")
        self.assertTrue(status["installed"])
        self.assertEqual(status["restarts"], 2)
        self.assertEqual(status["since"], 940)  # 60 s ago
        self.assertTrue(status["restartable"])
        self.assertEqual(status["interrupts"], "")

    def test_unit_status_for_an_absent_unit(self):
        status = unit_status(
            {"Id": "gone.service", "LoadState": "not-found", "ActiveState": "inactive"}
        )
        self.assertFalse(status["installed"])
        self.assertIsNone(status["since"])
        self.assertIsNone(status["restarts"])
        self.assertFalse(status["restartable"])

    def test_a_unit_that_interrupts_an_interface(self):
        self.assertEqual(
            unit_status({"Id": "wpa_supplicant@halow0.service"})["interrupts"], "halow0"
        )
        self.assertEqual(unit_status({"Id": "netplan-wpa-wlan0.service"})["interrupts"], "wlan0")


class ServicesTests(unittest.TestCase):
    def setUp(self):
        self.runner = FakeRunner()
        self.services = Services(self.runner, wall=lambda: 2000.0, monotonic=lambda: 100.0)

    def test_status_keeps_the_order_asked_and_marks_unknown_units(self):
        statuses = self.services.status(["ssh.service", "nothing.service", "gpsd.service"])
        self.assertEqual(
            [s["unit"] for s in statuses], ["ssh.service", "nothing.service", "gpsd.service"]
        )
        self.assertTrue(statuses[0]["installed"])
        self.assertFalse(statuses[1]["installed"])

    def test_status_of_nothing_runs_nothing(self):
        self.assertEqual(self.services.status([]), [])
        self.assertEqual(self.runner.calls, [])

    def test_a_failed_systemctl_marks_every_unit_not_installed(self):
        self.runner.add(
            lambda argv: argv[:2] == ["systemctl", "show"], fail("Failed to connect to bus")
        )
        statuses = self.services.status(["ssh.service"])
        self.assertFalse(statuses[0]["installed"])

    def test_units_lists_the_core_units_first_then_extras_without_templates(self):
        self.runner.add(
            lambda argv: argv[:2] == ["systemctl", "list-units"],
            ok(
                "rtk-base.service loaded inactive dead x\nwpa_supplicant@.service loaded inactive dead x\n"
            ),
        )
        self.runner.add(
            lambda argv: argv[:2] == ["systemctl", "list-unit-files"],
            ok("halow-failover.service enabled enabled\nrtk-base.service disabled enabled\n"),
        )
        units = self.services.units()
        self.assertEqual(units[: len(CORE_UNITS)], list(CORE_UNITS))
        extras = units[len(CORE_UNITS) :]
        self.assertEqual(extras, ["halow-failover.service", "rtk-base.service"])
        self.assertNotIn("wpa_supplicant@.service", units)

    def test_core_units_are_not_listed_twice(self):
        self.runner.add(
            lambda argv: argv[:2] == ["systemctl", "list-units"],
            ok("ssh.service loaded active running x\n"),
        )
        units = self.services.units()
        self.assertEqual(units.count("ssh.service"), 1)

    def test_state_shape(self):
        state = self.services.state()
        self.assertEqual(state["restartable"], sorted(RESTARTABLE))
        self.assertEqual(state["read_at"], 2000.0)
        self.assertTrue(all("unit" in u for u in state["units"]))

    def test_log_reads_the_journal_for_the_given_units(self):
        lines = self.services.log(["a.service", "b.service"], lines=5)
        argv = self.runner.calls[-1][0]
        self.assertEqual(argv[0], "journalctl")
        self.assertIn("--unit", argv)
        self.assertEqual(argv[argv.index("--lines") + 1], "5")
        self.assertEqual(len(lines), 2)

    def test_log_of_a_failed_journalctl_is_empty(self):
        self.runner.add(lambda argv: argv[0] == "journalctl", fail("no access"))
        self.assertEqual(self.services.log(["a.service"]), [])

    def test_unit_log_refuses_unknown_units(self):
        with self.assertRaises(ValidationError):
            self.services.unit_log("not-a-unit.service")
        with self.assertRaises(ValidationError):
            self.services.unit_log(None)
        result = self.services.unit_log("ssh.service")
        self.assertEqual(result["unit"], "ssh.service")

    def test_restart_resets_failed_state_then_restarts(self):
        result = self.services.restart("lawnberry-backend.service")
        self.assertTrue(result["ok"])
        verbs = [argv[1] for argv, _ in self.runner.calls if argv[0] == "systemctl"]
        self.assertEqual(verbs, ["reset-failed", "restart"])

    def test_only_listed_units_restart(self):
        for unit in ("ssh.service", "pi5panel.service", "systemd-networkd.service", "", None):
            with self.assertRaises(ValidationError):
                self.services.restart(unit)
        self.assertEqual(self.runner.calls, [])

    def test_the_panel_cannot_restart_itself_or_the_link(self):
        self.assertNotIn("pi5panel.service", RESTARTABLE)
        self.assertNotIn("systemd-networkd.service", RESTARTABLE)

    def test_a_failed_restart_says_why(self):
        self.runner.add(
            lambda argv: argv[:2] == ["systemctl", "restart"], fail("Job failed. See journalctl")
        )
        with self.assertRaises(CommandError) as raised:
            self.services.restart("gpsd.service")
        self.assertIn("Job failed", str(raised.exception))

    def test_a_second_restart_while_one_runs_is_refused(self):
        entered, release = threading.Event(), threading.Event()

        def slow(argv):
            if argv[:2] == ["systemctl", "restart"]:
                entered.set()
                release.wait(5)
            return ok()

        self.runner.add(lambda argv: True, slow)
        worker = threading.Thread(target=lambda: self.services.restart("gpsd.service"))
        worker.start()
        self.assertTrue(entered.wait(5))
        with self.assertRaises(ConflictError):
            self.services.restart("rtk-corrections.service")
        release.set()
        worker.join(5)

    def test_interrupts(self):
        self.assertEqual(Services.interrupts("wpa_supplicant@halow0.service"), "halow0")
        self.assertEqual(Services.interrupts("gpsd.service"), "")
        self.assertEqual(Services.interrupts(None), "")


if __name__ == "__main__":
    unittest.main()
