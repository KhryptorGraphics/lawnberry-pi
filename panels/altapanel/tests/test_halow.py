import json
import os
import tempfile
import unittest

from fakes import FakeRunner
from altapanel.errors import ValidationError
from altapanel.halow import MIN_ROUTE_METRIC, Halow, parse_state, public_settings, validate_settings
from altapanel.services import Services

CURRENT = {"ssid": "pizero-halow0", "passphrase": "placeholder_passphrase", "country": "US", "dhcp": True,
           "route_metric": 700, "extra": "kept"}
VALID = {"ssid": "pizero-halow0", "passphrase": None, "country": "US", "dhcp": True, "route_metric": 700}


class ParseStateTest(unittest.TestCase):
    def test_full_state(self):
        text = json.dumps({"interface": "halow0", "driver_loaded": True, "associated": True,
                           "ssid": "pizero-halow0", "bssid": "0c:bf:74:00:00:aa", "signal_dbm": -61,
                           "freq_mhz": 916.0, "ipv4": "192.168.1.184/24", "gateway_reachable": True,
                           "since": 1000, "reconnects": 3, "driver_reloads": 1,
                           "last_event": "2026-12-07T02:30:00Z reassociate: not associated 60s", "updated": 1995})
        state = parse_state(text, now=2000)
        self.assertEqual((state["associated"], state["signal_dbm"], state["freq_mhz"]), (True, -61, 916.0))
        self.assertEqual((state["age_s"], state["stale"], state["duration_s"]), (5, False, 1000))
        self.assertEqual((state["reconnects"], state["driver_reloads"]), (3, 1))

    def test_stale_and_missing_fields(self):
        state = parse_state(json.dumps({"associated": False, "updated": 1900}), now=2000)
        self.assertTrue(state["stale"])
        self.assertEqual(state["age_s"], 100)
        self.assertIsNone(state["since"])
        self.assertIsNone(state["duration_s"])
        self.assertIsNone(state["ssid"])
        self.assertTrue(parse_state("{}", now=2000)["stale"])     # never updated

    def test_wrong_types_become_unknown(self):
        state = parse_state(json.dumps({"associated": "yes", "signal_dbm": "strong", "freq_mhz": True,
                                        "reconnects": False, "ssid": 5, "ipv4": "", "updated": 2000.7}), now=2000)
        self.assertIsNone(state["associated"])
        self.assertIsNone(state["signal_dbm"])
        self.assertIsNone(state["freq_mhz"])
        self.assertIsNone(state["reconnects"])
        self.assertIsNone(state["ssid"])
        self.assertIsNone(state["ipv4"])
        self.assertEqual(state["updated"], 2000)

    def test_not_an_object(self):
        for text in ("[1]", "null", "{broken"):
            with self.assertRaises(ValueError):
                parse_state(text, now=0)


class ValidateSettingsTest(unittest.TestCase):
    def test_blank_passphrase_keeps_the_stored_one_and_unknown_keys_survive(self):
        for blank in (None, ""):
            settings = validate_settings({**VALID, "passphrase": blank}, CURRENT)
            self.assertEqual(settings["passphrase"], "placeholder_passphrase")
            self.assertEqual(settings["extra"], "kept")

    def test_new_passphrase(self):
        self.assertEqual(validate_settings({**VALID, "passphrase": "a new pass!"}, CURRENT)["passphrase"], "a new pass!")

    def test_blank_passphrase_without_a_stored_one(self):
        with self.assertRaises(ValidationError):
            validate_settings(VALID, {})

    def test_rejections(self):
        bad = [
            {"ssid": ""}, {"ssid": "x" * 33}, {"ssid": "é" * 17}, {"ssid": "a\nb"}, {"ssid": 5},
            {"passphrase": "short"}, {"passphrase": "x" * 64}, {"passphrase": " padded pass"},
            {"passphrase": "naïve"}, {"passphrase": 12345678},
            {"country": "us"}, {"country": "USA"}, {"country": "ZZ"}, {"country": None},
            {"dhcp": "true"}, {"dhcp": 1},
            {"route_metric": MIN_ROUTE_METRIC - 1}, {"route_metric": 100}, {"route_metric": 7.5},
            {"route_metric": "700"}, {"route_metric": True}, {"route_metric": 2 ** 32},
        ]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(ValidationError):
                validate_settings({**VALID, **change}, CURRENT)
        with self.assertRaises(ValidationError):
            validate_settings("values", CURRENT)

    def test_edges_accepted(self):
        self.assertEqual(validate_settings({**VALID, "ssid": "x" * 32}, CURRENT)["ssid"], "x" * 32)
        self.assertEqual(validate_settings({**VALID, "route_metric": 601.0}, CURRENT)["route_metric"], 601)
        self.assertEqual(validate_settings({**VALID, "country": "AU"}, CURRENT)["country"], "AU")
        # A stored country outside the list stays selectable.
        self.assertEqual(validate_settings({**VALID, "country": "CA"}, {**CURRENT, "country": "CA"})["country"], "CA")
        self.assertIs(validate_settings({**VALID, "dhcp": False}, CURRENT)["dhcp"], False)

    def test_public_settings_hide_the_passphrases(self):
        spare = {"ssid": "orangepi4pro-halow0", "passphrase": "placeholder_spare"}
        public = public_settings({**CURRENT, "fallback": spare})
        self.assertEqual(public, {"ssid": "pizero-halow0", "fallback_ssid": "orangepi4pro-halow0",
                                  "passphrase_set": True, "country": "US", "dhcp": True, "route_metric": 700})
        self.assertFalse(public_settings({})["passphrase_set"])
        for unusable in (None, "orangepi4pro-halow0", {}, {"ssid": 5}):
            self.assertEqual(public_settings({**CURRENT, "fallback": unusable})["fallback_ssid"], "")

    def test_saving_the_form_keeps_the_fallback(self):
        spare = {"ssid": "orangepi4pro-halow0", "passphrase": "placeholder_spare"}
        self.assertEqual(validate_settings(VALID, {**CURRENT, "fallback": spare})["fallback"], spare)


class HalowStateTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        path = lambda name: os.path.join(self.dir.name, name)  # noqa: E731
        self.runner = FakeRunner(apply_command=path("apply"))
        self.halow = Halow(self.runner, Services(self.runner), state_path=path("state.json"),
                           settings_path=path("settings.json"), apply_command=path("apply"),
                           wpa_cli=path("wpa_cli"), sys_root=path("sys"), clock=lambda: 2000)
        self.state_path = path("state.json")

    def test_missing_state_file_means_not_set_up(self):
        self.assertEqual(self.halow.summary(), {"setup": False, "state": None, "error": ""})
        full = self.halow.state()
        self.assertFalse(full["setup"])
        self.assertIsNone(full["settings"])
        self.assertEqual(full["settings_error"], "")

    def test_malformed_state_file_is_reported(self):
        with open(self.state_path, "w") as handle:
            handle.write("{half")
        summary = self.halow.summary()
        self.assertTrue(summary["setup"])
        self.assertIsNone(summary["state"])
        self.assertIn("malformed", summary["error"])

    def test_live_state(self):
        with open(self.state_path, "w") as handle:
            json.dump({"associated": True, "updated": 1998}, handle)
        summary = self.halow.summary()
        self.assertEqual((summary["state"]["associated"], summary["state"]["age_s"]), (True, 2))


if __name__ == "__main__":
    unittest.main()


class RadioTest(unittest.TestCase):
    def test_parse_radio_uses_only_real_figures(self):
        from fakes import MORSE_CHANNEL, MORSE_STATS, SIGNAL_POLL
        from altapanel.halow import parse_radio
        radio = parse_radio(MORSE_STATS, MORSE_CHANNEL, SIGNAL_POLL)
        self.assertEqual((radio["rssi_dbm"], radio["avg_rssi_dbm"], radio["noise_dbm"], radio["snr_db"]), (-25, -27, -90, 63))
        self.assertEqual((radio["frequency_mhz"], radio["bandwidth_mhz"], radio["primary_bandwidth_mhz"]), (916.0, 8, 2))
        self.assertEqual(radio["tx_mcs"], [929, 34, 97, 109, 248, 659, 1517, 21136, 0, 0, 0, 0, 0])
        self.assertEqual((radio["rx_fcs_fail_pct"], radio["tx_success_pct"], radio["chip_temp_c"]), (1.18, 90, 39))
        self.assertNotIn(5640, radio.values())                 # wpa_cli's placeholder 5 GHz frequency
        empty = parse_radio("", "", "NOISE=9999\n")
        self.assertEqual((empty["noise_dbm"], empty["snr_db"], empty["tx_mcs"]), (None, None, []))

    def test_mcs_delta(self):
        from altapanel.halow import mcs_delta
        self.assertEqual(mcs_delta([1, 2, 3], [4, 2, 10]), [3, 0, 7])
        self.assertIsNone(mcs_delta([5, 5], [1, 9]))           # driver reloaded: counters restarted
        self.assertIsNone(mcs_delta(None, [1]))

    def test_watchdog_events(self):
        from altapanel.halow import watchdog_events
        lines = [
            "2026-12-07T03:16:51+0000 ubuntu-22 halow-watchdog[743]: association lost (wpa_state=SCANNING)",
            "2026-12-07T03:17:51+0000 ubuntu-22 halow-watchdog[743]: reassociate: not associated for 60 s",
            "2026-12-07T03:18:21+0000 ubuntu-22 halow-watchdog[743]: restart halow-client: not associated for 90 s",
            "2026-12-07T03:19:06+0000 ubuntu-22 halow-watchdog[743]: driver reload #2: not associated for 135 s",
            "2026-12-07T03:19:06+0000 ubuntu-22 halow-watchdog[743]: kernel: morse_spi spi1.0: Morse SPI device removed",
            "2026-12-07T03:21:15+0000 ubuntu-22 halow-watchdog[743]: gateway reachable over halow0",
            "2026-12-07T03:21:15+0000 ubuntu-22 halow-watchdog[743]: link healthy again",
        ]
        result = watchdog_events(lines)
        self.assertEqual(result["counts"], {"reassociate": 1, "client restart": 1, "driver reload": 1})
        self.assertTrue(result["lines"][0].endswith("link healthy again"))
        self.assertEqual(len(result["lines"]), 5)              # no kernel line, no routine gateway line
