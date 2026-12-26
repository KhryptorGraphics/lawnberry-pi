"""The Network tab: interfaces and routes, the wlan0 station, and netplan changes that are verified or rolled back."""

import json
import os
import tempfile
import unittest

from fakes import FakeRunner, fail, fixture, make_root, ok, read, write

from pi5panel import network
from pi5panel.errors import CommandError, UnavailableError, ValidationError
from pi5panel.jobs import FAILED, ROLLED_BACK, SUCCEEDED, JobSlot

try:
    import yaml
except ImportError:  # the Pi has it (netplan depends on it); a bare interpreter may not
    yaml = None

needs_yaml = unittest.skipUnless(yaml, "PyYAML is not installed")

# Built at run time so no password-shaped literal sits in the source.
PSK = "-".join(("test", "psk", "phrase", "1"))
CLOUD_INIT = "network:\n  version: 2\n  ethernets:\n    eth0:\n      dhcp4: true\n"
ACORN = f"""network:
  version: 2
  wifis:
    wlan0:
      access-points:
        Acorn:
          auth:
            key-management: psk
            password: {PSK}
"""


def inline(work):
    work()


class ParseTests(unittest.TestCase):
    def test_iw_link(self):
        link = network.parse_iw_link(fixture("iw-link-wlan0.txt"))
        self.assertTrue(link["connected"])
        self.assertEqual(
            (link["ssid"], link["freq_mhz"], link["signal_dbm"]), ("Acorn", 2422.0, -27)
        )
        self.assertEqual(link["rx_bitrate"], "72.2 MBit/s")

    def test_iw_link_not_connected(self):
        link = network.parse_iw_link("Not connected.\n")
        self.assertFalse(link["connected"])
        self.assertIsNone(link["signal_dbm"])

    def test_networkctl(self):
        links = network.parse_networkctl(fixture("networkctl.txt"))
        self.assertEqual(
            links["halow0"], {"type": "wlan", "operational": "routable", "setup": "configured"}
        )
        self.assertEqual(links["lo"]["setup"], "unmanaged")

    def test_list_networks(self):
        text = "network id / ssid / bssid / flags\n0\tAcorn\tany\t[CURRENT]\n1\tDev\tany\t[DISABLED]\n2\tThird\tany\n"
        self.assertEqual(
            network.parse_list_networks(text),
            [
                {"id": 0, "ssid": "Acorn", "current": True, "disabled": False},
                {"id": 1, "ssid": "Dev", "current": False, "disabled": True},
                {"id": 2, "ssid": "Third", "current": False, "disabled": False},
            ],
        )

    def test_scan_gives_one_entry_per_ssid_strongest_first_with_the_security(self):
        entries = network.parse_scan(fixture("iw-scan-wlan0.txt"))
        by_ssid = {e["ssid"]: e for e in entries}
        self.assertEqual(
            [e["ssid"] for e in entries], ["Acorn", "Barn-5G", "Guest", "Office"]
        )  # hidden one skipped
        acorn = by_ssid["Acorn"]
        self.assertEqual(
            (acorn["signal_dbm"], acorn["freq_mhz"], acorn["bss_count"]), (-27, 2422, 2)
        )
        self.assertTrue(acorn["associated"])
        self.assertEqual(acorn["security"], "wpa2")
        self.assertEqual(by_ssid["Barn-5G"]["security"], "wpa3")
        self.assertEqual(by_ssid["Guest"]["security"], "open")
        self.assertEqual(by_ssid["Office"]["security"], "enterprise")

    def test_scan_security_classes(self):
        def one(rsn=None, extra=""):
            text = (
                "BSS 02:00:00:00:00:01(on wlan0)\n\tfreq: 2412.0\n\tsignal: -50.00 dBm\n\tSSID: x\n"
            )
            if rsn:
                text += f"\tRSN:\t * Version: 1\n\t\t * Authentication suites: {rsn}\n"
            return network.parse_scan(text + extra)[0]["security"]

        self.assertEqual(one("PSK SAE"), "wpa2/wpa3")
        self.assertEqual(one("PSK"), "wpa2")
        self.assertEqual(one(extra="\tWPA:\t * Version: 1\n"), "wpa")
        self.assertEqual(one(extra="\tcapability: ESS Privacy (0x0011)\n"), "wep")


class ValidationTests(unittest.TestCase):
    def test_ssid(self):
        self.assertEqual(network.validate_ssid("Acorn"), "Acorn")
        for bad in ("", "x" * 33, "tab\there", "bell\x07", None, 3):
            with self.assertRaises(ValidationError, msg=bad):
                network.validate_ssid(bad)
        network.validate_ssid("caf\u00e9")

    def test_auth(self):
        self.assertEqual(network.validate_auth("open", None), {})
        self.assertEqual(
            network.validate_auth("psk", PSK), {"key-management": "psk", "password": PSK}
        )
        self.assertEqual(network.validate_auth("sae", PSK)["key-management"], "sae")

    def test_a_64_hex_key_is_a_wpa2_key(self):
        key = "AB" * 32
        self.assertEqual(network.validate_auth("psk", key)["password"], key.lower())
        with self.assertRaises(ValidationError):
            network.validate_auth("sae", key)

    def test_auth_rejections(self):
        for security, passphrase in (
            ("wep", PSK),
            ("psk", None),
            ("psk", "short"),
            ("psk", "x" * 64),
            ("psk", "caf\u00e9caf\u00e9"),
            ("psk", 12345678),
        ):
            with self.assertRaises(ValidationError, msg=(security, passphrase)):
                network.validate_auth(security, passphrase)


@needs_yaml
class NetplanTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.dir = os.path.join(self._dir.name, "netplan")
        write(os.path.join(self.dir, "50-cloud-init.yaml"), CLOUD_INIT, 0o600)
        write(os.path.join(self.dir, "99-acorn.yaml"), ACORN, 0o600)
        self.netplan = network.Netplan(self.dir)

    def test_files_are_the_yaml_ones_in_order(self):
        write(os.path.join(self.dir, "notes.txt"), "x")
        self.assertEqual(self.netplan.files(), ["50-cloud-init.yaml", "99-acorn.yaml"])
        self.assertEqual(network.Netplan(os.path.join(self._dir.name, "missing")).files(), [])

    def test_saved_networks_and_their_security(self):
        saved, errors = self.netplan.saved()
        self.assertEqual(errors, [])
        self.assertEqual(
            saved,
            [{"ssid": "Acorn", "file": "99-acorn.yaml", "security": "psk", "panel_managed": False}],
        )

    def test_the_later_file_wins_for_the_same_ssid(self):
        self.netplan.set_point("99-acorn.yaml", "Other", {})
        write(os.path.join(self.dir, "99-zzz.yaml"), ACORN.replace("psk", "sae"))
        saved, _ = self.netplan.saved()
        acorn = next(n for n in saved if n["ssid"] == "Acorn")
        self.assertEqual((acorn["file"], acorn["security"]), ("99-zzz.yaml", "sae"))

    def test_a_file_that_is_not_yaml_is_reported_not_fatal(self):
        write(os.path.join(self.dir, "60-bad.yaml"), "network: [unclosed")
        saved, errors = self.netplan.saved()
        self.assertEqual([n["ssid"] for n in saved], ["Acorn"])
        self.assertEqual(len(errors), 1)
        self.assertIn("60-bad.yaml", errors[0])

    def test_set_point_creates_the_panels_own_file(self):
        self.netplan.set_point(
            network.PANEL_FILE, "Cafe", {"key-management": "psk", "password": PSK}
        )
        path = self.netplan.path(network.PANEL_FILE)
        text = read(path)
        self.assertTrue(text.startswith("# Wi-Fi networks added in pi5panel"))
        self.assertEqual(oct(os.stat(path).st_mode & 0o777), "0o600")
        document = yaml.safe_load(text)
        wlan = document["network"]["wifis"]["wlan0"]
        self.assertTrue(wlan["dhcp4"])
        self.assertTrue(wlan["optional"])
        self.assertEqual(wlan["access-points"]["Cafe"]["auth"]["key-management"], "psk")
        saved, _ = self.netplan.saved()
        self.assertTrue(next(n for n in saved if n["ssid"] == "Cafe")["panel_managed"])

    def test_an_open_network_has_no_auth_block(self):
        self.netplan.set_point(network.PANEL_FILE, "Open", {})
        document = yaml.safe_load(read(self.netplan.path(network.PANEL_FILE)))
        self.assertEqual(document["network"]["wifis"]["wlan0"]["access-points"]["Open"], {})

    def test_set_point_edits_an_existing_file_in_place(self):
        self.netplan.set_point("99-acorn.yaml", "Acorn", {"key-management": "sae", "password": PSK})
        document = yaml.safe_load(read(self.netplan.path("99-acorn.yaml")))
        self.assertEqual(
            document["network"]["wifis"]["wlan0"]["access-points"]["Acorn"]["auth"][
                "key-management"
            ],
            "sae",
        )

    def test_remove_point(self):
        self.netplan.set_point(network.PANEL_FILE, "Cafe", {})
        self.netplan.set_point(network.PANEL_FILE, "Cafe2", {})
        self.netplan.remove_point(network.PANEL_FILE, "Cafe")
        self.assertEqual(
            [n["ssid"] for n in self.netplan.saved()[0] if n["panel_managed"]], ["Cafe2"]
        )
        self.netplan.remove_point(network.PANEL_FILE, "Cafe2")
        self.assertFalse(
            os.path.exists(self.netplan.path(network.PANEL_FILE))
        )  # nothing of the panel's is left
        with self.assertRaises(ValidationError):
            self.netplan.remove_point("99-acorn.yaml", "NotThere")

    def test_removing_from_a_foreign_file_keeps_the_file(self):
        self.netplan.set_point("99-acorn.yaml", "Second", {})
        self.netplan.remove_point("99-acorn.yaml", "Second")
        self.assertTrue(os.path.exists(self.netplan.path("99-acorn.yaml")))
        self.assertEqual([n["ssid"] for n in self.netplan.saved()[0]], ["Acorn"])


class WlanSim:
    """Plays netplan and wpa_supplicant for wlan0: `restart` re-reads the netplan files and
    associates to the first saved network that is in `reachable`; `select_network` picks one."""

    def __init__(self, directory, reachable, current="Acorn"):
        self.directory, self.reachable, self.current = directory, set(reachable), current
        self.generates = self.restarts = 0
        self.generate_result = None
        self.restart_result = None

    def saved(self):
        ssids = []
        for name in sorted(n for n in os.listdir(self.directory) if n.endswith(".yaml")):
            points = (
                (yaml.safe_load(read(os.path.join(self.directory, name))) or {})
                .get("network", {})
                .get("wifis", {})
                .get("wlan0", {})
                .get("access-points", {})
            )
            ssids += [str(s) for s in points if str(s) not in ssids]
        return ssids

    def __call__(self, argv):
        if argv[:2] == ["netplan", "generate"]:
            self.generates += 1
            return self.generate_result or ok()
        if argv[:3] == ["systemctl", "restart", network.SUPPLICANT_UNIT]:
            self.restarts += 1
            if self.restart_result:
                return self.restart_result
            self.current = next((s for s in self.saved() if s in self.reachable), None)
            return ok()
        if argv[0] == "wpa_cli":
            verb = argv[argv.index("-i") + 2]
            args = argv[argv.index("-i") + 3 :]
            if verb == "status":
                if self.current:
                    return ok(
                        f"wpa_state=COMPLETED\nssid={self.current}\nbssid=02:00:00:00:00:04\nkey_mgmt=WPA2-PSK\nip_address=192.168.1.60\n"
                    )
                return ok("wpa_state=SCANNING\n")
            if verb == "list_networks":
                rows = [
                    f"{i}\t{s}\tany\t{'[CURRENT]' if s == self.current else ''}"
                    for i, s in enumerate(self.saved())
                ]
                return ok("network id / ssid / bssid / flags\n" + "\n".join(rows) + "\n")
            if verb == "select_network":
                ssid = self.saved()[int(args[0])]
                if ssid in self.reachable:
                    self.current = ssid
                return ok("OK\n")
            if verb == "enable_network":
                return ok("OK\n")
        return None


@needs_yaml
class NetworkCase(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        base = self._dir.name
        self.roots = make_root(base)
        self.netplan_dir = os.path.join(base, "netplan")
        write(os.path.join(self.netplan_dir, "50-cloud-init.yaml"), CLOUD_INIT, 0o600)
        write(os.path.join(self.netplan_dir, "99-acorn.yaml"), ACORN, 0o600)
        self.runner = FakeRunner()
        self.sim = WlanSim(self.netplan_dir, {"Acorn", "NewNet", "Cafe"})
        self.runner.add(lambda argv: True, self.sim)
        self.now = [0.0]
        self.jobs = JobSlot(spawn=inline, wall=lambda: 50.0)
        self.network = network.Network(
            self.runner,
            sys_root=self.roots["sys"],
            netplan_dir=self.netplan_dir,
            client_dir=os.path.join(base, "run"),
            jobs=self.jobs,
            wall=lambda: 123.0,
            monotonic=lambda: self.now[0],
            sleep=self._sleep,
            verify_s=10.0,
        )

    def _sleep(self, seconds):
        self.now[0] += seconds

    def files(self):
        return {
            n: read(os.path.join(self.netplan_dir, n)) for n in sorted(os.listdir(self.netplan_dir))
        }


class ReadingTests(NetworkCase):
    def test_interfaces(self):
        by_name = {i["name"]: i for i in self.network.interfaces()}
        self.assertEqual(set(by_name), {"eth0", "wlan0", "halow0"})  # loopback is not listed
        eth0, wlan0, halow0 = by_name["eth0"], by_name["wlan0"], by_name["halow0"]
        self.assertEqual(
            (eth0["kind"], eth0["ipv4"], eth0["state"], eth0["up"], eth0["carrier"]),
            ("ethernet", ["10.73.56.1/30"], "up", True, True),
        )
        self.assertEqual(wlan0["kind"], "wifi")
        self.assertEqual(wlan0["wifi"]["ssid"], "Acorn")
        self.assertEqual(wlan0["networkd"]["setup"], "configured")
        self.assertEqual(halow0["kind"], "halow")
        self.assertNotIn(
            "wifi", halow0
        )  # the driver's nl80211 figures are placeholders: never read
        self.assertEqual(len(wlan0["ipv6"]), 2)

    def test_interfaces_without_details_make_no_extra_calls(self):
        self.network.interfaces(details=False)
        self.assertEqual([a[0] for a, _ in self.runner.calls], ["ip"])

    def test_default_routes_are_ordered_by_metric(self):
        routes = self.network.routes()
        self.assertEqual(
            [(r["device"], r["metric"]) for r in routes], [("wlan0", 600), ("halow0", 700)]
        )
        self.assertEqual(routes[0]["gateway"], "192.168.1.1")

    def test_owner_of_an_address(self):
        interfaces = self.network.interfaces(details=False)
        self.assertEqual(network.Network.owner_of(interfaces, "192.168.1.184"), "halow0")
        self.assertEqual(network.Network.owner_of(interfaces, "::ffff:10.73.56.1"), "eth0")
        self.assertEqual(network.Network.owner_of(interfaces, "127.0.0.1"), "")

    def test_state_for_a_request_that_arrived_on_halow(self):
        state = self.network.state("192.168.1.184")
        self.assertEqual(state["via"], "halow0")
        self.assertEqual(state["wifi"]["supplicant"]["ssid"], "Acorn")
        self.assertEqual([n["ssid"] for n in state["wifi"]["saved"]], ["Acorn"])
        self.assertTrue(state["wifi"]["saved"][0]["current"])
        self.assertEqual(state["read_at"], 123.0)
        self.assertEqual(self.network.state()["via"], "")

    def test_state_never_includes_a_password(self):
        self.assertNotIn(PSK, json.dumps(self.network.state()))

    def test_summary_is_one_iw_call(self):
        summary = self.network.summary()
        self.assertTrue(summary["present"])
        self.assertEqual(summary["ipv4"], ["192.168.1.60/24"])
        self.assertEqual(summary["link"]["signal_dbm"], -27)
        self.assertEqual(len(self.runner.commands("iw")), 1)

    def test_no_wlan0(self):
        os.rename(
            os.path.join(self.roots["sys"], "class/net/wlan0"),
            os.path.join(self.roots["sys"], "gone"),
        )
        without_wlan0 = [i for i in json.loads(fixture("ip-addr.json")) if i["ifname"] != "wlan0"]
        self.runner.add(
            lambda argv: argv[:3] == ["ip", "-j", "addr"], ok(json.dumps(without_wlan0))
        )
        wifi = self.network.wifi()
        self.assertFalse(wifi["present"])
        self.assertEqual(wifi["supplicant"], {"available": False, "error": ""})


class ScanTests(NetworkCase):
    def test_scan(self):
        result = self.network.scan()
        self.assertEqual(result["results"][0]["ssid"], "Acorn")
        self.assertEqual(result["scanned_at"], 123.0)
        self.assertEqual(self.network.wifi()["scan"]["results"], result["results"])

    def test_a_busy_adapter_is_retried(self):
        answers = [
            fail("command failed: Device or resource busy (-16)", 240),
            ok(fixture("iw-scan-wlan0.txt")),
        ]
        self.runner.add(
            lambda argv: argv[:4] == ["iw", "dev", "wlan0", "scan"], lambda argv: answers.pop(0)
        )
        self.assertTrue(self.network.scan()["results"])
        self.assertEqual(self.now[0], 2.0)

    def test_a_failure_is_raised_and_remembered(self):
        self.runner.add(
            lambda argv: argv[:4] == ["iw", "dev", "wlan0", "scan"],
            fail("command failed: Operation not permitted (-1)", 244),
        )
        with self.assertRaises(CommandError):
            self.network.scan()
        self.assertIn("Operation not permitted", self.network.wifi()["scan"]["error"])

    def test_without_wlan0(self):
        os.rename(
            os.path.join(self.roots["sys"], "class/net/wlan0"),
            os.path.join(self.roots["sys"], "gone"),
        )
        with self.assertRaises(UnavailableError):
            self.network.scan()

    def test_a_scan_during_a_scan_is_refused(self):
        self.network._scan_lock.acquire()
        self.addCleanup(self.network._scan_lock.release)
        with self.assertRaises(CommandError):
            self.network.scan()


class JoinTests(NetworkCase):
    def test_joining_a_new_network(self):
        before = self.files()
        result = self.network.join({"ssid": "NewNet", "security": "psk", "passphrase": PSK})
        self.assertEqual(result["job"]["kind"], "join")
        job = self.jobs.current()
        self.assertEqual(job["state"], SUCCEEDED)
        self.assertEqual(job["message"], "wlan0 is on NewNet.")
        files = self.files()
        self.assertEqual(
            files["99-acorn.yaml"], before["99-acorn.yaml"]
        )  # foreign files are untouched
        self.assertIn("NewNet", files[network.PANEL_FILE])
        self.assertEqual((self.sim.generates, self.sim.restarts), (1, 1))
        self.assertEqual(self.sim.current, "NewNet")
        self.assertEqual(
            self.runner.commands("netplan"), [["netplan", "generate"]]
        )  # never `netplan apply`
        self.assertNotIn(["netplan", "apply"], [a for a, _ in self.runner.calls])

    def test_a_network_defined_in_another_file_is_edited_there(self):
        self.network.join({"ssid": "Acorn", "security": "sae", "passphrase": PSK})
        self.assertEqual(self.jobs.current()["state"], SUCCEEDED)
        self.assertNotIn(network.PANEL_FILE, self.files())
        self.assertIn("key-management: sae", self.files()["99-acorn.yaml"])

    def test_the_other_saved_networks_stay_candidates(self):
        self.network.join({"ssid": "NewNet", "security": "psk", "passphrase": PSK})
        verbs = [a[a.index("-i") + 2 :] for a, _ in self.runner.calls if a[0] == "wpa_cli"]
        self.assertIn(["enable_network", "all"], verbs)

    def test_an_unreachable_network_is_rolled_back_to_the_previous_files(self):
        before = self.files()
        self.network.join({"ssid": "Unreachable", "security": "psk", "passphrase": PSK})
        job = self.jobs.current()
        self.assertEqual(job["state"], ROLLED_BACK)
        self.assertEqual(self.files(), before)  # byte for byte, and the panel's new file is gone
        self.assertIn("did not associate to Unreachable", job["message"])
        self.assertIn("wlan0 is on Acorn", job["message"])
        self.assertEqual(
            self.sim.generates, 2
        )  # applied once for the change, once for the rollback
        self.assertGreaterEqual(self.now[0], 10.0)

    def test_a_netplan_generate_failure_rolls_back(self):
        before = self.files()
        self.sim.generate_result = fail("Invalid YAML at /etc/netplan/70.yaml")
        self.network.join({"ssid": "NewNet", "security": "psk", "passphrase": PSK})
        job = self.jobs.current()
        self.assertEqual(job["state"], FAILED)  # the rollback's own generate failed too
        self.assertEqual(self.files(), before)
        self.assertIn("Invalid YAML", job["message"])

    def test_a_failed_restart_rolls_back(self):
        before = self.files()
        failing = [True]

        def restart(argv):
            if failing[0] and argv[:2] == ["systemctl", "restart"]:
                failing[0] = False
                return fail("Job failed")
            return None

        self.runner.add(lambda argv: True, restart)
        self.network.join({"ssid": "NewNet", "security": "psk", "passphrase": PSK})
        job = self.jobs.current()
        self.assertEqual(job["state"], ROLLED_BACK)
        self.assertIn("Job failed", job["message"])
        self.assertEqual(self.files(), before)

    def test_validation_happens_before_any_file_is_touched(self):
        before = self.files()
        for values in (
            {"ssid": "", "security": "psk", "passphrase": PSK},
            {"ssid": "x", "security": "psk", "passphrase": "short"},
            {"ssid": "x", "security": "wep"},
        ):
            with self.assertRaises(ValidationError):
                self.network.join(values)
        with self.assertRaises(ValidationError):
            self.network.join([])
        self.assertEqual(self.files(), before)
        self.assertIsNone(self.jobs.current())

    def test_a_second_change_during_a_job_is_refused(self):
        pending = []
        self.network.jobs = JobSlot(spawn=pending.append)
        self.network.join({"ssid": "NewNet", "security": "psk", "passphrase": PSK})
        with self.assertRaises(Exception) as raised:
            self.network.join({"ssid": "Cafe", "security": "psk", "passphrase": PSK})
        self.assertIn("still running", str(raised.exception))


class ForgetTests(NetworkCase):
    def add_cafe(self):
        self.network.join({"ssid": "Cafe", "security": "psk", "passphrase": PSK})
        self.assertEqual(self.jobs.current()["state"], SUCCEEDED)

    def test_forgetting_a_saved_network(self):
        self.add_cafe()
        self.network.forget({"ssid": "Cafe"})
        job = self.jobs.current()
        self.assertEqual(job["state"], SUCCEEDED)
        self.assertEqual(job["message"], "wlan0 is on Acorn.")
        self.assertNotIn(network.PANEL_FILE, self.files())

    def test_the_only_saved_network_cannot_be_forgotten(self):
        with self.assertRaises(ValidationError) as raised:
            self.network.forget({"ssid": "Acorn"})
        self.assertIn("only saved network", str(raised.exception))

    def test_an_unknown_network(self):
        self.add_cafe()
        with self.assertRaises(ValidationError):
            self.network.forget({"ssid": "Nope"})
        with self.assertRaises(ValidationError):
            self.network.forget({"ssid": ""})

    def test_forgetting_that_leaves_wlan0_without_any_network_is_rolled_back(self):
        self.add_cafe()
        before = self.files()
        self.sim.reachable = {"Cafe"}  # Acorn was in range before; now only Cafe is
        self.sim.current = "Cafe"
        self.network.forget({"ssid": "Cafe"})
        job = self.jobs.current()
        self.assertEqual(job["state"], ROLLED_BACK)
        self.assertEqual(self.files(), before)
        self.assertIn("any network", job["message"])


if __name__ == "__main__":
    unittest.main()
