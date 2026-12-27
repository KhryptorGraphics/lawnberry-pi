"""The HaLow tab: parsers for the radio's output, the station file, and the verified station change."""

import json
import os
import stat
import tempfile
import unittest

from fakes import FakeRunner, fail, fixture, make_root, ok, read, write

from pi5panel import halow
from pi5panel.errors import CommandError, ConflictError, UnavailableError, ValidationError
from pi5panel.jobs import FAILED, ROLLED_BACK, SUCCEEDED, JobSlot
from pi5panel.services import Services

PASSPHRASE = "-".join(("test", "sae", "phrase", "1"))
NEW_PHRASE = "-".join(("another", "test", "phrase", "2"))
WPA = f"""# Managed by the test
ctrl_interface=DIR=/run/wpa_supplicant GROUP=netdev
update_config=0
country=US
sae_pwe=2

network={{
    ssid="orangepi4pro-halow0"
    proto=RSN
    pairwise=CCMP
    key_mgmt=SAE
    sae_password="{PASSPHRASE}"
    ieee80211w=2
}}
"""


def inline(work):
    work()


class ParseTests(unittest.TestCase):
    def test_channel_from_morse_cli(self):
        channel = halow.parse_channel(fixture("morse-channel.txt"))
        self.assertEqual(
            (
                channel["freq_mhz"],
                channel["bw_mhz"],
                channel["primary_bw_mhz"],
                channel["primary_index"],
            ),
            (916.0, 8, 2, 7),
        )
        self.assertEqual(channel["s1g"]["channel"], 28)

    def test_channel_of_garbage(self):
        channel = halow.parse_channel("nothing useful")
        self.assertIsNone(channel["freq_mhz"])
        self.assertIsNone(channel["s1g"])

    def test_radio_counters_and_the_placeholder_signal_is_never_reported(self):
        radio = halow.parse_radio(fixture("morse-stats.txt"))
        self.assertIsNone(radio["rssi_dbm"])  # the driver's RSSI is a placeholder
        self.assertEqual(radio["noise_dbm"], -81)
        self.assertEqual(radio["tx_total"], 624)
        self.assertEqual(radio["tx_success_pct"], 78)
        self.assertEqual(radio["rx_pass_fcs"], 120733)
        self.assertEqual(radio["rx_fcs_fail_pct"], 0.02)
        self.assertEqual(radio["tx_mcs"][:4], [346, 0, 0, 1])
        self.assertEqual(radio["chip_temp_c"], 26)
        self.assertEqual(radio["radio_uptime_s"], 9523)
        self.assertIsNone(radio["snr_db"])  # 0 dB with no MCS estimate is no estimate

    def test_out_of_range_noise_and_interference_are_dropped(self):
        radio = halow.parse_radio("Noise (dBm) : 9999\nNarrowband interference power (dBm) : 12\n")
        self.assertIsNone(radio["noise_dbm"])
        self.assertIsNone(radio["interference_dbm"])
        self.assertIsNone(radio["rx_fcs_fail_pct"])

    def test_mcs_delta(self):
        self.assertEqual(halow.mcs_delta([1, 2, 3], [4, 2, 9]), [3, 0, 6])
        self.assertIsNone(halow.mcs_delta(None, [1]))
        self.assertIsNone(halow.mcs_delta([5, 5], [1, 9]))  # a counter went back: the radio reset
        self.assertIsNone(halow.mcs_delta([1, 2], [1, 2, 3]))

    def test_key_values(self):
        self.assertEqual(halow.parse_key_values("a=1\nb=2\na=9\n", "="), {"a": "1", "b": "2"})
        self.assertEqual(halow.parse_key_values("Key : v\n   sub row\n", ":"), {"Key": "v"})


class WpaFileTests(unittest.TestCase):
    def test_parse_and_render_keep_the_header_and_blocks(self):
        header, blocks = halow.parse_wpa(WPA)
        self.assertEqual(header[0], "# Managed by the test")  # the header is kept verbatim
        self.assertIn("ctrl_interface=DIR=/run/wpa_supplicant GROUP=netdev", header)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(dict(blocks[0])["ssid"], '"orangepi4pro-halow0"')
        rendered = halow.render_wpa(header, blocks)
        self.assertEqual(halow.parse_wpa(rendered), (header, blocks))
        self.assertTrue(rendered.endswith("}\n"))

    def test_a_global_setting_between_blocks_joins_the_header(self):
        header, blocks = halow.parse_wpa(
            'network={\n ssid="a"\n}\ncountry=US\nnetwork={\n ssid="b"\n}\n'
        )
        self.assertIn("country=US", header)
        self.assertEqual(len(blocks), 2)

    def test_comments_between_and_inside_blocks_are_dropped(self):
        _, blocks = halow.parse_wpa(
            'network={\n # note\n ssid="a"\n}\n# between\nnetwork={\n ssid="b"\n}\n'
        )
        self.assertEqual([dict(b)["ssid"] for b in blocks], ['"a"', '"b"'])

    def test_no_blocks(self):
        header, blocks = halow.parse_wpa("country=US\n")
        self.assertEqual((header, blocks), (["country=US"], []))

    def test_decode_and_encode_ssid(self):
        self.assertEqual(halow.decode_ssid('"plain"'), "plain")
        self.assertEqual(halow.decode_ssid("6162"), "ab")
        self.assertEqual(halow.encode_ssid("plain"), '"plain"')
        self.assertEqual(halow.encode_ssid('has"quote'), b'has"quote'.hex())
        self.assertEqual(halow.encode_ssid("caf\u00e9"), "caf\u00e9".encode().hex())
        self.assertEqual(halow.decode_ssid(halow.encode_ssid("caf\u00e9")), "caf\u00e9")

    def test_ssid_limits(self):
        for bad in ("", "x" * 33, "ctl\x01", None, 5):
            with self.assertRaises(ValidationError):
                halow.encode_ssid(bad)
        halow.encode_ssid("x" * 32)

    def test_secret_rules(self):
        self.assertEqual(halow.encode_secret("abcdefgh", "sae"), '"abcdefgh"')
        for bad in ("short", "x" * 64, "caf\u00e9caf\u00e9", None):
            with self.assertRaises(ValidationError):
                halow.encode_secret(bad, "sae")
        with self.assertRaises(ValidationError):
            halow.encode_secret('abcd"efgh', "psk")
        halow.encode_secret('abcd"efgh', "sae")

    def test_block_security(self):
        self.assertEqual(halow.block_security([("key_mgmt", "SAE")]), "sae")
        self.assertEqual(halow.block_security([("key_mgmt", "WPA-PSK")]), "psk")
        self.assertEqual(halow.block_security([("key_mgmt", "NONE")]), "open")
        self.assertEqual(halow.block_security([]), "psk")

    def test_set_key_replaces_appends_and_deletes(self):
        block = [("a", "1"), ("b", "2"), ("a", "3")]
        halow.set_key(block, "a", "9")
        self.assertEqual(block, [("a", "9"), ("b", "2")])
        halow.set_key(block, "c", "4")
        self.assertEqual(block[-1], ("c", "4"))
        halow.set_key(block, "b", None)
        self.assertNotIn("b", dict(block))

    def test_station_block_keeps_other_keys_and_needs_a_secret_for_a_new_security(self):
        _, blocks = halow.parse_wpa(WPA)
        changed = halow.station_block(blocks[0], '"Other"', "sae", None)
        self.assertEqual(dict(changed)["ssid"], '"Other"')
        self.assertEqual(dict(changed)["sae_password"], f'"{PASSPHRASE}"')
        self.assertEqual(dict(changed)["ieee80211w"], "2")
        with self.assertRaises(ValidationError):
            halow.station_block(blocks[0], '"Other"', "psk", None)
        fresh = halow.station_block(None, '"Other"', "psk", '"abcdefgh"')
        self.assertEqual(dict(fresh)["psk"], '"abcdefgh"')
        self.assertEqual(dict(fresh)["ieee80211w"], "0")

    def test_max_legal_power(self):
        self.assertEqual(halow.max_legal_dbm(0), 30)
        self.assertEqual(halow.max_legal_dbm(6), 30)
        self.assertEqual(halow.max_legal_dbm(10), 26)
        self.assertEqual(halow.max_legal_dbm(30), 6)
        self.assertEqual(halow.max_legal_dbm(40), 1)

    def test_scan_results(self):
        rows = halow.parse_scan_results(fixture("wpa-scan-results.txt"))
        self.assertEqual([r[0] for r in rows], ["02:00:00:00:00:05", "02:00:00:00:00:31"])
        self.assertEqual(halow.parse_scan_results("bssid / frequency\nnot a row\n"), [])


class HalowCase(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        base = self._dir.name
        self.roots = make_root(base)
        self.state_dir = os.path.join(base, "state")
        self.wpa = os.path.join(base, "etc", "wpa_supplicant-halow0.conf")
        write(self.wpa, WPA, 0o600)
        self.txpower = os.path.join(base, "etc", "halow-txpower")
        self.morse = os.path.join(base, "bin", "morse_cli")
        write(self.morse, "#!/bin/sh\n", 0o755)
        self.legacy = os.path.join(base, "legacy-halow.json")
        self.runner = FakeRunner(morse_cli=self.morse)
        self.now = [0.0]
        self.expected = [None]
        self.jobs = JobSlot(spawn=inline, wall=lambda: 50.0)
        services = Services(self.runner, wall=lambda: 100.0, monotonic=lambda: 10.0)
        self.halow = halow.Halow(
            self.runner,
            services,
            state_dir=self.state_dir,
            sys_root=self.roots["sys"],
            wpa_path=self.wpa,
            txpower_env=self.txpower,
            morse_cli=self.morse,
            legacy_settings=self.legacy,
            client_dir=os.path.join(base, "run"),
            expected_from_backend=lambda: self.expected[0],
            jobs=self.jobs,
            wall=lambda: 123.0,
            monotonic=lambda: self.now[0],
            sleep=self._sleep,
            verify_s=10.0,
        )

    def _sleep(self, seconds):
        self.now[0] += seconds


class Supplicant:
    """Plays wpa_supplicant: after `reconfigure` it associates to the first network of the file
    when that network is one of `reachable`."""

    def __init__(self, path, reachable, ssid="orangepi4pro-halow0"):
        self.path, self.reachable = path, set(reachable)
        self.state, self.ssid = "COMPLETED", ssid
        self.reconfigures = 0

    def __call__(self, argv):
        verb = argv[argv.index("-i") + 2]
        if verb == "reconfigure":
            self.reconfigures += 1
            _, blocks = halow.parse_wpa(read(self.path))
            wanted = halow.decode_ssid(dict(blocks[0])["ssid"])
            self.state, self.ssid = (
                ("COMPLETED", wanted) if wanted in self.reachable else ("SCANNING", "")
            )
            return ok("OK\n")
        if verb == "status":
            extra = (
                f"ssid={self.ssid}\nbssid=02:00:00:00:00:05\nkey_mgmt=SAE\nip_address=192.168.1.184\n"
                if self.ssid
                else ""
            )
            return ok(f"wpa_state={self.state}\n{extra}")
        return None


class StateTests(HalowCase):
    def test_state_of_a_healthy_station(self):
        state = self.halow.state()
        self.assertTrue(state["present"])
        self.assertEqual(state["station"]["state"], "COMPLETED")
        self.assertEqual(state["station"]["ssid"], "orangepi4pro-halow0")
        self.assertEqual(state["access_point"], "orangepi4pro-halow0")  # no site file: the SSID
        self.assertEqual(state["ipv4"], ["192.168.1.184/24"])
        self.assertTrue(state["driver_loaded"])
        self.assertEqual(state["mac"], "02:00:00:00:00:03")
        self.assertEqual(state["radio"]["channel"]["s1g"]["channel"], 28)
        self.assertEqual(state["radio"]["firmware"], "1.14.4")
        self.assertEqual(state["radio"]["errors"], [])
        self.assertIn("placeholder", state["rssi_note"])
        self.assertEqual(state["read_at"], 123.0)
        self.assertFalse(state["busy"])

    def test_the_passphrase_never_leaves_the_module(self):
        state = self.halow.state()
        self.assertTrue(state["settings"]["passphrase_set"])
        self.assertEqual(
            (
                state["settings"]["ssid"],
                state["settings"]["security"],
                state["settings"]["country"],
            ),
            ("orangepi4pro-halow0", "sae", "US"),
        )
        self.assertNotIn(PASSPHRASE, json.dumps(state))

    def test_tx_power_figures(self):
        tx = self.halow.state()["tx"]
        self.assertEqual(tx["max_legal_dbm"], 26)
        self.assertEqual(tx["target_dbm"], 26)
        self.assertEqual(tx["applied_dbm"], 26.0)
        self.assertIsNone(tx["configured_dbm"])
        self.assertEqual(tx["country"], "US")

    def test_unit_statuses_and_log(self):
        state = self.halow.state()
        self.assertEqual([u["unit"] for u in state["units"]], list(halow.UNITS))
        self.assertTrue(state["log"])

    def test_the_radio_is_cached_and_the_mcs_delta_appears_on_the_second_read(self):
        first = self.halow.radio()
        self.assertIsNone(first["tx_mcs_recent"])
        calls = len(self.runner.calls)
        self.assertIs(self.halow.radio(), first)
        self.assertEqual(len(self.runner.calls), calls)
        self.now[0] += 10
        second = self.halow.radio()
        self.assertEqual(second["tx_mcs_recent"], [0] * len(second["tx_mcs"]))
        self.assertEqual(second["tx_mcs_recent_s"], 10)

    def test_no_morse_cli_is_reported_not_raised(self):
        os.chmod(self.morse, 0o644)
        radio = self.halow.radio()
        self.assertFalse(radio["available"])
        self.assertIn("is not installed", radio["error"])

    def test_a_failing_stats_call(self):
        self.runner.add(
            lambda argv: argv[:1] == [self.morse] and "stats" in argv, fail("ioctl failed")
        )
        radio = self.halow.radio()
        self.assertFalse(radio["available"])
        self.assertEqual(radio["errors"], ["ioctl failed"])

    def test_no_halow_interface(self):
        os.rename(
            os.path.join(self.roots["sys"], "class/net/halow0"),
            os.path.join(self.roots["sys"], "gone"),
        )
        os.rename(
            os.path.join(self.roots["sys"], "module/morse"),
            os.path.join(self.roots["sys"], "gone-module"),
        )
        summary = self.halow.summary()
        self.assertFalse(summary["present"])
        self.assertFalse(summary["driver_loaded"])
        self.assertIsNone(self.halow.radio())
        for action in (self.halow.reconnect, self.halow.scan):
            with self.assertRaises(UnavailableError):
                action()

    def test_a_dead_supplicant(self):
        self.runner.add(
            lambda argv: argv[0] == "wpa_cli", fail("Failed to connect to non-global ctrl_ifname")
        )
        station = self.halow.summary()["station"]
        self.assertFalse(station["available"])
        self.assertIn("Failed to connect", station["error"])

    def test_a_missing_station_file(self):
        os.unlink(self.wpa)
        settings = self.halow.state()["settings"]
        self.assertFalse(settings["file_present"])
        self.assertEqual(settings["networks"], 0)


class ExpectedTests(HalowCase):
    def station(self, **kw):
        return {
            "state": "COMPLETED",
            "ssid": "orangepi4pro-halow0",
            "bssid": "02:00:00:00:00:05",
            **kw,
        }

    def test_nothing_configured(self):
        result = self.halow.expected(self.station())
        self.assertIsNone(result["match"])
        self.assertIn("No expected access point", result["detail"])

    def test_from_the_backend(self):
        self.expected[0] = {"ssid": "orangepi4pro-halow0", "bssid": "02:00:00:00:00:05"}
        result = self.halow.expected(self.station())
        self.assertTrue(result["match"])
        self.assertEqual(result["source"], "backend")

    def test_the_panels_own_setting_wins_over_the_backend(self):
        self.expected[0] = {"ssid": "orangepi4pro-halow0"}
        self.halow.apply_settings({"expected_ssid": "Elsewhere"})
        result = self.halow.expected(self.station())
        self.assertEqual((result["match"], result["source"]), (False, "panel"))
        self.assertIn("not Elsewhere", result["detail"])

    def test_right_network_wrong_access_point(self):
        self.expected[0] = {"ssid": "orangepi4pro-halow0", "bssid": "02:00:00:00:00:99"}
        result = self.halow.expected(self.station())
        self.assertFalse(result["match"])
        self.assertIn("not 02:00:00:00:00:99", result["detail"])

    def test_not_associated(self):
        self.expected[0] = {"ssid": "orangepi4pro-halow0"}
        result = self.halow.expected(self.station(state="SCANNING"))
        self.assertFalse(result["match"])
        self.assertIn("SCANNING", result["detail"])


class TxPowerTests(HalowCase):
    def test_the_legal_maximum_is_written_and_applied(self):
        result = self.halow.set_txpower({"max_legal": True, "antenna_gain_dbi": 10})
        self.assertEqual(result["dbm"], 26)
        self.assertIn("HALOW_TX_DBM=26", read(self.txpower))
        self.assertEqual(stat.S_IMODE(os.stat(self.txpower).st_mode), 0o644)
        self.assertEqual(
            self.runner.commands("iw", "phy"),
            [["iw", "phy", "phy1", "set", "txpower", "fixed", "2600"]],
        )
        settings = json.loads(read(os.path.join(self.state_dir, "halow.json")))
        self.assertEqual(settings["tx"]["antenna_gain_dbi"], 10.0)
        self.assertEqual(
            stat.S_IMODE(os.stat(os.path.join(self.state_dir, "halow.json")).st_mode), 0o600
        )

    def test_a_reduced_power_never_exceeds_the_legal_one(self):
        self.assertEqual(self.halow.set_txpower({"max_legal": False, "reduced_dbm": 20})["dbm"], 20)
        self.assertEqual(self.halow.set_txpower({"max_legal": False, "reduced_dbm": 30})["dbm"], 26)

    def test_a_higher_gain_antenna_lowers_the_limit(self):
        self.assertEqual(
            self.halow.set_txpower({"max_legal": True, "antenna_gain_dbi": 16})["dbm"], 20
        )

    def test_validation(self):
        bad = (
            {"max_legal": "yes"},
            {"reduced_dbm": 0},
            {"reduced_dbm": 31},
            {"reduced_dbm": True},
            {"reduced_dbm": 3.5},
            {"antenna_gain_dbi": -1},
            {"antenna_gain_dbi": 31},
            {"antenna_gain_dbi": "10"},
        )
        for values in bad:
            with self.assertRaises(ValidationError, msg=values):
                self.halow.set_txpower(values)
        with self.assertRaises(ValidationError):
            self.halow.set_txpower("nope")
        self.assertFalse(os.path.exists(self.txpower))

    def test_only_the_us_limit_is_known(self):
        write(os.path.join(self.roots["sys"], "module/morse/parameters/country"), "EU\n")
        with self.assertRaises(ValidationError) as raised:
            self.halow.set_txpower({"max_legal": True})
        self.assertIn("US only", str(raised.exception))

    def test_without_the_radio_only_the_file_is_written(self):
        os.rename(
            os.path.join(self.roots["sys"], "class/net/halow0"),
            os.path.join(self.roots["sys"], "gone"),
        )
        result = self.halow.set_txpower({"max_legal": True})
        self.assertIn("applies it whenever halow0 appears", result["message"])
        self.assertEqual(self.runner.commands("iw", "phy"), [])

    def test_a_failing_iw_is_reported(self):
        self.runner.add(
            lambda argv: argv[:2] == ["iw", "phy"], fail("command failed: Invalid argument (-22)")
        )
        with self.assertRaises(CommandError) as raised:
            self.halow.set_txpower({"max_legal": True})
        self.assertIn("Invalid argument", str(raised.exception))

    def test_gps_admins_choice_is_adopted_once(self):
        write(
            self.legacy,
            json.dumps({"tx": {"max_legal": False, "reduced_dbm": 18, "antenna_gain_dbi": 10.0}}),
        )
        tx = self.halow.state()["tx"]
        self.assertFalse(tx["max_legal"])
        self.assertEqual(tx["target_dbm"], 18)


class ScanTests(HalowCase):
    def test_results_sorted_by_signal_with_channels_and_the_configured_flag(self):
        result = self.halow.scan()
        self.assertEqual(
            [r["ssid"] for r in result["results"]], ["orangepi4pro-halow0", "Other-HaLow"]
        )
        first = result["results"][0]
        self.assertEqual(first["signal_dbm"], -55)
        self.assertTrue(first["configured"])
        self.assertFalse(result["results"][1]["configured"])
        self.assertEqual(first["primary"]["channel"], 35)
        self.assertEqual(first["operating"]["channel"], 28)
        self.assertEqual(result["scanned_at"], 123.0)
        self.assertEqual(self.halow.state()["scan"]["results"], result["results"])

    def test_waits_for_results_that_are_slow(self):
        answers = [ok(""), ok(""), ok(fixture("wpa-scan-results.txt"))]
        self.runner.add(
            lambda argv: "scan_results" in argv,
            lambda argv: answers.pop(0) if len(answers) > 1 else answers[0],
        )
        self.halow.scan()
        self.assertEqual(self.now[0], 3.0)

    def test_a_busy_radio_is_still_waited_for(self):
        self.runner.add(lambda argv: argv[-1] == "scan", ok("FAIL-BUSY\n"))
        self.assertTrue(self.halow.scan()["results"])

    def test_a_refused_scan(self):
        self.runner.add(lambda argv: argv[-1] == "scan", ok("FAIL\n"))
        with self.assertRaises(CommandError):
            self.halow.scan()


class ActionTests(HalowCase):
    def test_reconnect(self):
        self.assertTrue(self.halow.reconnect()["ok"])
        self.assertIn(
            ["wpa_cli", "-s", os.path.join(self._dir.name, "run"), "-i", "halow0", "reassociate"],
            [a for a, _ in self.runner.calls],
        )

    def test_reconnect_refused(self):
        self.runner.add(lambda argv: argv[-1] == "reassociate", ok("FAIL\n"))
        with self.assertRaises(CommandError):
            self.halow.reconnect()

    def test_restart_restarts_the_supplicant_unit(self):
        self.halow.restart()
        self.assertEqual(
            self.runner.commands("systemctl", "restart"),
            [["systemctl", "restart", halow.SUPPLICANT_UNIT]],
        )

    def test_an_action_during_another_is_refused(self):
        self.halow._lock.acquire()
        self.addCleanup(self.halow._lock.release)
        with self.assertRaises(ConflictError):
            self.halow.reconnect()


class ApplySettingsTests(HalowCase):
    def test_expected_access_point_only(self):
        result = self.halow.apply_settings(
            {"expected_ssid": "orangepi4pro-halow0", "expected_bssid": "02:00:00:00:00:AA"}
        )
        self.assertIsNone(result["job"])
        settings = json.loads(read(os.path.join(self.state_dir, "halow.json")))
        self.assertEqual(settings["expected_ssid"], "orangepi4pro-halow0")
        self.assertEqual(settings["expected_bssid"], "02:00:00:00:00:aa")  # stored lower case
        self.assertEqual(read(self.wpa), WPA)  # the station file was not touched

    def test_clearing_the_expected_access_point(self):
        self.halow.apply_settings({"expected_ssid": "x"})
        self.halow.apply_settings({"expected_ssid": "", "expected_bssid": ""})
        self.assertIsNone(self.halow._settings()["expected_ssid"])

    def test_validation(self):
        bad = (
            {"expected_ssid": "x" * 33},
            {"expected_ssid": 5},
            {"expected_bssid": "nope"},
            {"security": "wep"},
            {"ssid": ""},
            {"passphrase": "short"},
        )
        for values in bad:
            with self.assertRaises(ValidationError, msg=values):
                self.halow.apply_settings(values)
        with self.assertRaises(ValidationError):
            self.halow.apply_settings([])
        self.assertEqual(read(self.wpa), WPA)

    def test_a_station_change_is_written_and_verified(self):
        supplicant = Supplicant(self.wpa, {"NewAP"})
        self.runner.add(lambda argv: argv[0] == "wpa_cli", supplicant)
        result = self.halow.apply_settings({"ssid": "NewAP", "passphrase": NEW_PHRASE})
        job = self.jobs.current()
        self.assertEqual(job["state"], SUCCEEDED)
        self.assertEqual(result["job"]["kind"], "halow")
        self.assertIn("NewAP", job["message"])
        header, blocks = halow.parse_wpa(read(self.wpa))
        self.assertEqual(dict(blocks[0])["ssid"], '"NewAP"')
        self.assertEqual(dict(blocks[0])["sae_password"], f'"{NEW_PHRASE}"')
        self.assertEqual(dict(blocks[0])["ieee80211w"], "2")
        self.assertIn("country=US", header)
        self.assertEqual(stat.S_IMODE(os.stat(self.wpa).st_mode), 0o600)
        self.assertEqual(supplicant.reconfigures, 1)

    def test_a_change_that_does_not_associate_is_rolled_back_byte_for_byte(self):
        supplicant = Supplicant(self.wpa, {"orangepi4pro-halow0"})  # NewAP is unreachable
        self.runner.add(lambda argv: argv[0] == "wpa_cli", supplicant)
        self.halow.apply_settings({"ssid": "NewAP"})
        job = self.jobs.current()
        self.assertEqual(job["state"], ROLLED_BACK)
        self.assertEqual(read(self.wpa), WPA)
        self.assertIn("did not associate to NewAP", job["message"])
        self.assertIn("previous settings are back", job["message"])
        self.assertIn("halow0 is back on orangepi4pro-halow0", job["message"])
        self.assertEqual(supplicant.reconfigures, 2)
        self.assertGreaterEqual(self.now[0], 10.0)  # it waited out the verification time

    def test_a_reconfigure_that_fails_is_rolled_back(self):
        self.runner.add(lambda argv: argv[-1] == "reconfigure", ok("FAIL\n"))
        self.halow.apply_settings({"ssid": "NewAP"})
        job = self.jobs.current()
        self.assertEqual(job["state"], FAILED)  # the reload of the previous file failed too
        self.assertEqual(read(self.wpa), WPA)

    def test_a_missing_station_file_is_refused_up_front(self):
        os.unlink(self.wpa)
        with self.assertRaises(UnavailableError):
            self.halow.apply_settings({"ssid": "NewAP", "passphrase": NEW_PHRASE})

    def test_a_running_change_refuses_another(self):
        pending = []
        self.halow.jobs = JobSlot(spawn=pending.append)
        self.halow.apply_settings({"ssid": "NewAP"})
        with self.assertRaises(ConflictError):
            self.halow.apply_settings({"ssid": "Third"})
        with self.assertRaises(ConflictError):
            self.halow.reconnect()


if __name__ == "__main__":
    unittest.main()
