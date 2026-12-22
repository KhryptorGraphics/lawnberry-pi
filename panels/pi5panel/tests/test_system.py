"""Host facts from /proc and /sys, the time and journal summary, and the typed-confirmation power actions."""

import os
import tempfile
import unittest

from fakes import FakeRunner, fail, make_root, write

from pi5panel.errors import CommandError, ValidationError
from pi5panel.system import (
    Power,
    SystemInfo,
    _cpu_times,
    parse_journal_usage,
    parse_key_values,
    parse_meminfo,
    parse_os_release,
)


class ParseTests(unittest.TestCase):
    def test_cpu_times_exclude_idle_and_iowait(self):
        busy, total = _cpu_times("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 1 1 1 1 1 1 1\n")
        self.assertEqual(total, 1000)
        self.assertEqual(busy, 150)

    def test_cpu_times_malformed(self):
        self.assertIsNone(_cpu_times(""))
        self.assertIsNone(_cpu_times("cpu a b c d"))
        self.assertIsNone(_cpu_times("cpu 1 2"))

    def test_meminfo(self):
        memory = parse_meminfo(
            "MemTotal: 8000 kB\nMemAvailable: 2000 kB\nSwapTotal: 1000 kB\nSwapFree: 400 kB\n"
        )
        self.assertEqual(memory["total"], 8000 * 1024)
        self.assertEqual(memory["used_percent"], 75.0)
        self.assertEqual(memory["swap_used"], 600 * 1024)

    def test_meminfo_without_available_uses_free_and_without_swap_reports_none_used(self):
        memory = parse_meminfo(
            "MemTotal: 1000 kB\nMemFree: 250 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n"
        )
        self.assertEqual(memory["used_percent"], 75.0)
        self.assertEqual(memory["swap_used"], 0)
        self.assertIsNone(parse_meminfo("")["used_percent"])

    def test_os_release(self):
        self.assertEqual(
            parse_os_release('NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04.3 LTS"\n'),
            "Ubuntu 24.04.3 LTS",
        )
        self.assertEqual(parse_os_release(""), "")

    def test_key_values_first_duplicate_wins(self):
        self.assertEqual(parse_key_values("A=1\nB=2\nA=3\nnoise\n"), {"A": "1", "B": "2"})

    def test_journal_usage_units(self):
        self.assertEqual(
            parse_journal_usage("Archived and active journals take up 4.0G in the file system."),
            4 * 1024**3,
        )
        self.assertEqual(
            parse_journal_usage("journals take up 512.0M in the file system."), 512 * 1024**2
        )
        self.assertEqual(parse_journal_usage("journals take up 96.0K in x"), 96 * 1024)
        self.assertIsNone(parse_journal_usage("nothing here"))


class SystemInfoTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.root = make_root(self._dir.name)["root"]

    def test_overview_reads_the_fixture_tree(self):
        info = SystemInfo(self.root).overview()
        self.assertEqual(info["model"], "Raspberry Pi 5 Model B Rev 1.0")
        self.assertEqual(info["os"], "Ubuntu 24.04.3 LTS")
        self.assertEqual(info["uptime_s"], 93784)
        self.assertEqual(info["load"], [0.42, 0.38, 0.30])
        self.assertEqual(info["soc_celsius"], 56.3)
        self.assertEqual(info["memory"]["used_percent"], 25.0)
        self.assertEqual(
            info["cpu_clusters"], [{"cpus": ["0", "1", "2", "3"], "mhz": 2400, "max_mhz": 2400}]
        )
        self.assertEqual(info["disks"][0]["mount"], "/")

    def test_throttle_flags(self):
        write(
            os.path.join(self.root, "sys/devices/platform/soc/soc:firmware/get_throttled"),
            "0x50005\n",
        )
        throttled = SystemInfo(self.root).overview()["throttled"]
        self.assertTrue(throttled["under_voltage_now"])
        self.assertTrue(throttled["throttled_now"])
        self.assertTrue(throttled["under_voltage_since_boot"])
        self.assertTrue(throttled["throttled_since_boot"])

    def test_no_firmware_node_means_no_throttle_data(self):
        os.unlink(os.path.join(self.root, "sys/devices/platform/soc/soc:firmware/get_throttled"))
        self.assertIsNone(SystemInfo(self.root).overview()["throttled"])

    def test_cpu_percent_is_the_busy_share_since_the_previous_call(self):
        info = SystemInfo(self.root)
        first = info.overview()["cpu_percent"]
        self.assertAlmostEqual(first, 100 * (4705 + 150 + 3120 + 100) / 88275, delta=0.1)
        write(
            os.path.join(self.root, "proc/stat"), "cpu  4705 150 3120 80100 200 0 100 0 0 0\n"
        )  # +100 idle
        self.assertEqual(info.overview()["cpu_percent"], 0.0)
        write(
            os.path.join(self.root, "proc/stat"), "cpu  4805 150 3120 80100 200 0 100 0 0 0\n"
        )  # +100 busy
        self.assertEqual(info.overview()["cpu_percent"], 100.0)

    def test_soc_falls_back_to_the_hottest_zone(self):
        write(os.path.join(self.root, "sys/class/thermal/thermal_zone0/type"), "other\n")
        write(os.path.join(self.root, "sys/class/thermal/thermal_zone1/type"), "gpu\n")
        write(os.path.join(self.root, "sys/class/thermal/thermal_zone1/temp"), "61000\n")
        self.assertEqual(SystemInfo(self.root).overview()["soc_celsius"], 61.0)

    def test_an_empty_tree_gives_empty_values_not_errors(self):
        with tempfile.TemporaryDirectory() as empty:
            info = SystemInfo(empty).overview()
        self.assertIsNone(info["soc_celsius"])
        self.assertIsNone(info["uptime_s"])
        self.assertEqual(info["load"], [])
        self.assertEqual(info["temperatures"], [])


class PowerTests(unittest.TestCase):
    def setUp(self):
        self.runner = FakeRunner()
        self.power = Power(self.runner, hostname=lambda: "pi5", wall=lambda: 5.0)

    def test_details(self):
        details = self.power.details()
        self.assertEqual(details["time"]["timezone"], "America/New_York")
        self.assertTrue(details["time"]["synchronized"])
        self.assertTrue(details["time"]["ntp_enabled"])
        self.assertEqual(details["time"]["daemon"], "systemd-timesyncd")
        self.assertEqual(details["journal"]["bytes"], 4 * 1024**3)
        self.assertEqual(details["journal"]["boots"], 2)
        self.assertEqual(details["hostname"], "pi5")
        self.assertEqual(details["actions"], ["reboot", "shutdown"])

    def test_details_when_timedatectl_fails(self):
        self.runner.add(lambda argv: argv[0] == "timedatectl", fail("Failed to connect to bus"))
        time = self.power.details()["time"]
        self.assertFalse(time["available"])
        self.assertIn("Failed to connect", time["error"])
        self.assertIsNone(time["synchronized"])

    def test_reboot_needs_the_word_typed(self):
        for typed in (None, "", "shutdown", "yes", 3):
            with self.assertRaises(ValidationError):
                self.power.act("reboot", typed)
        self.assertEqual(self.runner.commands("systemctl", "reboot"), [])
        result = self.power.act("reboot", " Reboot ")
        self.assertIn("rebooting", result["message"])
        self.assertEqual(self.runner.commands("systemctl", "reboot"), [["systemctl", "reboot"]])

    def test_shutdown_runs_poweroff(self):
        self.power.act("shutdown", "shutdown")
        self.assertEqual(self.runner.commands("systemctl", "poweroff"), [["systemctl", "poweroff"]])

    def test_unknown_action(self):
        with self.assertRaises(ValidationError):
            self.power.act("halt", "halt")

    def test_a_failing_command_is_reported(self):
        self.runner.add(lambda argv: argv[:2] == ["systemctl", "reboot"], fail("Access denied"))
        with self.assertRaises(CommandError) as raised:
            self.power.act("reboot", "reboot")
        self.assertIn("Access denied", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
