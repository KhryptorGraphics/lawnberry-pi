import unittest
from unittest import mock

from test_server import ServerCase

from netpanel import services
from netpanel.errors import CommandError, ValidationError
from netpanel.runner import CommandResult

SHOW = """Id=netpanel-relay.service
Description=netpanel LAN relay for access-point clients
LoadState=loaded
ActiveState=active
SubState=running
UnitFileState=static
StateChangeTimestamp=@1796621944
Type=simple
MainPID=20985
Result=success
NRestarts=0

Id=morse-halow.service
Description=Load Morse Micro HaLow driver
LoadState=loaded
ActiveState=active
SubState=exited
UnitFileState=enabled
StateChangeTimestamp=@1796614000
Type=oneshot
MainPID=0
Result=success
NRestarts=0

Id=rtk-base.service
Description=RTK base station
LoadState=loaded
ActiveState=failed
SubState=failed
UnitFileState=enabled
StateChangeTimestamp=@1796615000
Type=simple
MainPID=0
Result=exit-code
NRestarts=4
"""


class FakeSystemd:
    def __init__(self):
        self.calls = []

    def __call__(self, argv, input=None, timeout=30):
        self.calls.append(list(argv))
        if argv[:2] == ["systemctl", "show"]:
            return CommandResult(0, SHOW, "")
        if argv[0] == "journalctl":
            return CommandResult(0, "2026-12-07T05:39:04+00:00 orangepi4pro systemd[1]: Started.\n", "")
        return CommandResult(0, "", "")

    def restarts(self):
        return [call for call in self.calls if "restart" in call]


class ServicesTest(unittest.TestCase):
    def setUp(self):
        self.system = FakeSystemd()
        self.scheduled = []
        self.services = services.Services(self.system, schedule=lambda delay, work: self.scheduled.append(work),
                                          notes=lambda: {"rtk-base.service": {"kind": "warn", "label": "waiting",
                                                                              "reason": "Survey in progress."}})

    def test_status(self):
        listed = {s["unit"]: s for s in self.services.status()["services"]}
        self.assertEqual(list(listed), [entry["unit"] for entry in services.UNITS])
        self.assertEqual(listed["netpanel-relay.service"]["badge"]["kind"], "ok")
        self.assertEqual(listed["netpanel-relay.service"]["pid"], 20985)
        self.assertEqual(listed["morse-halow.service"]["badge"]["label"], "done")
        rtk = listed["rtk-base.service"]
        expected = ("warn", "waiting")   # expected while surveying
        self.assertEqual((rtk["badge"]["kind"], rtk["badge"]["label"]), expected)
        self.assertIsNone(rtk["restart"])
        self.assertEqual(listed["NetworkManager.service"]["badge"]["kind"], "error")         # not in this `show` output
        self.assertEqual(len(listed["netpanel.service"]["log"]), 1)

    def test_failed_unit_without_a_note_is_red(self):
        failed = services.assess({"LoadState": "loaded", "ActiveState": "failed", "Result": "exit-code"})
        self.assertEqual(failed["kind"], "error")

    def test_dangerous_restarts_need_the_typed_unit_name(self):
        for unit in ("NetworkManager.service", "netpanel-ap@halow0.service", "netpanel-relay.service"):
            for confirm in (None, True, "yes", unit.upper()):
                with self.assertRaises(ValidationError):
                    self.services.restart(unit, confirm)
        self.assertEqual(self.system.restarts(), [])
        self.services.restart("netpanel-relay.service", "netpanel-relay.service")
        self.assertEqual(self.system.restarts(), [["systemctl", "--no-block", "restart", "netpanel-relay.service"]])

    def test_base_station_and_unknown_units_are_refused(self):
        for unit in ("rtk-base.service", "gps-admin.service", "ssh.service", "", None, ["netpanel.service"]):
            with self.assertRaises(ValidationError):
                self.services.restart(unit, unit if isinstance(unit, str) else True)
        self.assertEqual(self.system.restarts(), [])

    def test_safe_restart_needs_confirmation(self):
        with self.assertRaises(ValidationError):
            self.services.restart("morse-halow.service", None)
        self.services.restart("morse-halow.service", True)
        self.assertEqual(self.system.restarts(), [["systemctl", "--no-block", "restart", "morse-halow.service"]])

    def test_the_panel_restarts_itself_after_replying(self):
        self.services.restart("netpanel.service", True)
        self.assertEqual(self.system.restarts(), [])
        self.scheduled.pop()()
        self.assertEqual(self.system.restarts(), [["systemctl", "--no-block", "restart", "netpanel.service"]])

    def test_systemctl_failure_is_reported(self):
        failing = services.Services(lambda argv, input=None, timeout=30: CommandResult(1, "", "Access denied"))
        with self.assertRaises(CommandError):
            failing.restart("morse-halow.service", True)


class ServicesApiTest(ServerCase):
    def setUp(self):
        # No real connections to the other machines' panels from a test.
        patcher = mock.patch("netpanel.devices._connect", lambda host, port, timeout: False)
        patcher.start()
        self.addCleanup(patcher.stop)
        super().setUp()
        self.login()

    def test_restart_refusal_reaches_the_page_and_runs_nothing(self):
        status, body, _ = self.post("/api/services/restart", {"unit": "NetworkManager.service", "confirm": True})
        self.assertEqual(status, 400)
        self.assertIn("Type NetworkManager.service", body["error"])
        self.assertEqual(self.runner.argvs("restart"), [])

    def test_overview_survives_missing_tools(self):
        # The fake runner knows no hostapd_cli, morse_cli, iw or ping.
        status, body, _ = self.get("/api/overview")
        self.assertEqual(status, 200)
        self.assertEqual(body["halow"]["badge"]["kind"], "error")
        self.assertEqual(body["uplink"]["device"], "wlan0")
        self.assertEqual([m["id"] for m in body["devices"]["machines"]], ["pi5", "alta"])
        self.assertEqual(body["rtk"]["badge"]["label"], "unavailable")


class NetworkOnlyTest(ServerCase):
    """An access point without an RTK base (`serve --network-only`): nothing on its page asks for one."""

    network_only = True

    def test_the_base_is_left_out_everywhere(self):
        page = self.get("/")[1]
        self.assertIn("<body data-network-only>", page)
        self.login()
        with mock.patch("netpanel.devices._connect", lambda host, port, timeout: False):
            overview = self.get("/api/overview")[1]
        self.assertNotIn("rtk", overview)
        self.assertEqual(overview["uplink"]["device"], "wlan0")
        units = [s["unit"] for s in self.get("/api/services")[1]["services"]]
        self.assertEqual(units, [entry["unit"] for entry in services.UNITS if entry["unit"] != "rtk-base.service"])
        self.assertEqual(self.get("/api/rtk")[0], 404)
        self.assertEqual(self.post("/api/rtk/action", {"action": "survey_status"})[0], 404)


if __name__ == "__main__":
    unittest.main()
