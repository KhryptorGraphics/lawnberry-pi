import unittest

from fakes import (
    CHECKPOINT_PREFIX,
    HOME_UUID,
    HOTSPOT_UUID,
    JOINED_UUID,
    OFFICE_UUID,
    OTHER_UUID,
    WIRED_UUID,
    WLAN0_MAC,
    FakeClock,
    FakeRunner,
    FakeScheduler,
    error,
    ok,
)

from netpanel import nm
from netpanel.errors import CommandError, ConflictError, ValidationError

SECRET = "bench_wifi_passphrase"
# NetworkManager's own timer: the panel's 90 s window plus the grace period.
CREATE = ["busctl", "--json=short", "call", "org.freedesktop.NetworkManager",
          "/org/freedesktop/NetworkManager", "org.freedesktop.NetworkManager",
          "CheckpointCreate", "aouu", "0", "105", "7"]


def checkpoint_call(method: str, number: int = 1) -> list[str]:
    return CREATE[:6] + [method, "o", f"{CHECKPOINT_PREFIX}{number}"]


class TerseParsingTest(unittest.TestCase):
    def test_split_unescapes_colons_and_backslashes(self):
        self.assertEqual(nm.split_terse(r"*:CA\:C5\:99\:0C\:20\:D1:Binky:8"),
                         ["*", "CA:C5:99:0C:20:D1", "Binky", "8"])
        self.assertEqual(nm.split_terse(r"a\\b:c\:d\\:"), ["a\\b", "c:d\\", ""])
        self.assertEqual(nm.split_terse(""), [""])
        self.assertEqual(nm.split_terse("trailing\\"), ["trailing\\"])

    def test_table_keeps_ssids_with_colons_intact(self):
        text = (r" :AA\:BB\:CC\:DD\:EE\:02:Home\: 5G:1:2412 MHz:60:WPA2" "\n"
                r"*:AA\:BB\:CC\:DD\:EE\:01:a\\b\:c:36:5180 MHz:80:" "\n"
                "garbage line\n")
        rows = nm.parse_table(text, ("IN-USE", "BSSID", "SSID", "CHAN", "FREQ", "SIGNAL", "SECURITY"))
        self.assertEqual(len(rows), 2)  # the malformed line is dropped
        self.assertEqual(rows[0]["SSID"], "Home: 5G")
        self.assertEqual(rows[0]["BSSID"], "AA:BB:CC:DD:EE:02")
        self.assertEqual(rows[1]["SSID"], "a\\b:c")
        self.assertEqual(rows[1]["SECURITY"], "")

    def test_records_take_values_verbatim_and_collect_indexed_keys(self):
        text = ("GENERAL.DEVICE:end0\nGENERAL.HWADDR:02:81:AA:A8:54:CB\nGENERAL.STATE:100 (connected)\n"
                "IP4.ADDRESS[1]:192.168.1.59/24\nIP4.ADDRESS[2]:10.0.0.2/8\nIP6.ADDRESS[1]:fe80::1/64\n"
                "IP4.GATEWAY:\n\n"
                "GENERAL.DEVICE:wlan0\nGENERAL.CONNECTION:Caf\\e: net\n")
        first, second = nm.parse_records(text)
        self.assertEqual(first["GENERAL.HWADDR"], ["02:81:AA:A8:54:CB"])
        self.assertEqual(first["IP4.ADDRESS"], ["192.168.1.59/24", "10.0.0.2/8"])
        self.assertEqual(first["IP6.ADDRESS"], ["fe80::1/64"])
        self.assertEqual(first["IP4.GATEWAY"], [""])
        self.assertEqual(second["GENERAL.CONNECTION"], ["Caf\\e: net"])


class QueryTest(unittest.TestCase):
    def setUp(self):
        self.runner = FakeRunner()
        self.nm = nm.NetworkManager(self.runner)

    def test_devices_hide_loopback_and_p2p_and_flag_unmanaged(self):
        devices = {d["name"]: d for d in self.nm.devices()}
        self.assertEqual(list(devices), ["end0", "wlan0", "wlan1"])
        self.assertEqual(devices["end0"]["mac"], "AA:BB:CC:00:00:01")
        self.assertEqual(devices["end0"]["state"], "connected")
        self.assertEqual(devices["end0"]["state_code"], 100)
        self.assertEqual(devices["end0"]["uuid"], WIRED_UUID)
        self.assertEqual(devices["end0"]["ipv4"],
                         {"addresses": ["192.168.1.59/24"], "gateway": "192.168.1.1",
                          "dns": ["192.168.1.1", "9.9.9.9"]})
        self.assertEqual(devices["end0"]["ipv6"]["addresses"], ["fd00::59/64", "fe80::1/64"])
        self.assertTrue(devices["wlan0"]["managed"])
        self.assertFalse(devices["wlan1"]["managed"])
        self.assertEqual(devices["wlan0"]["connection"], "Home: 5G")

    def test_status_reports_wifi_link_routes_and_no_pending_change(self):
        status = self.nm.status()
        wlan0 = next(d for d in status["devices"] if d["name"] == "wlan0")
        self.assertEqual(wlan0["wifi"], {"ssid": "Home: 5G", "signal": 80})
        self.assertEqual([(r["device"], r["metric"]) for r in status["routes"]], [("end0", 100), ("wlan0", 600)])
        self.assertEqual(status["routes"][0]["source"], "192.168.1.59")
        self.assertIsNone(status["pending"])
        self.assertEqual(self.runner.mutations(), [])

    def test_scan_rescans_merges_bssids_and_survives_hostile_ssids(self):
        result = self.nm.wifi_scan("wlan0")
        self.assertEqual(self.runner.argvs("--rescan")[-1][-6:], ["wifi", "list", "ifname", "wlan0", "--rescan", "yes"])
        self.assertEqual([n["ssid"] for n in result["networks"]],
                         ["Home: 5G", "<img src=x onerror=alert(1)>", "back\\slash"])  # hidden one dropped
        home = result["networks"][0]
        self.assertTrue(home["in_use"])
        self.assertEqual((home["signal"], home["frequency"], home["bssid"]), (80, 5180, "AA:BB:CC:DD:EE:01"))
        self.assertEqual(result["networks"][2]["security"], "")
        self.assertEqual(result["warning"], "")

    def test_scan_falls_back_to_cached_results_when_rescan_is_refused(self):
        self.runner.fail_when(lambda argv: argv[-2:] == ["--rescan", "yes"], "Error: Scanning not allowed.")
        result = self.nm.wifi_scan("wlan0")
        self.assertEqual(len(result["networks"]), 3)
        self.assertIn("Scanning not allowed", result["warning"])

    def test_saved_wifi_lists_client_profiles_only(self):
        saved = {p["uuid"]: p for p in self.nm.saved_wifi()}
        self.assertEqual(set(saved), {HOME_UUID, OFFICE_UUID, OTHER_UUID})  # no ethernet, no AP profile
        self.assertEqual(saved[HOME_UUID]["name"], "Home: 5G")
        self.assertEqual(saved[HOME_UUID]["device"], "wlan0")
        self.assertEqual(saved[HOME_UUID]["mac"], WLAN0_MAC)
        self.assertFalse(saved[OFFICE_UUID]["autoconnect"])

    def test_interface_lists_profiles_usable_on_the_device(self):
        info = self.nm.interface("wlan0")
        # Active first; the AP profile and the one bound to another adapter are left out.
        self.assertEqual([p["uuid"] for p in info["profiles"]], [HOME_UUID, OFFICE_UUID])
        home = info["profiles"][0]
        self.assertEqual((home["method"], home["address"], home["prefix"], home["extra_addresses"]),
                         ("manual", "192.168.1.61", 24, 1))
        self.assertEqual((home["gateway"], home["dns"], home["metric"], home["autoconnect"], home["active"]),
                         ("192.168.1.1", ["192.168.1.1", "9.9.9.9"], 600, True, True))
        wired = self.nm.interface("end0")["profiles"]
        self.assertEqual([p["uuid"] for p in wired], [WIRED_UUID])
        self.assertEqual((wired[0]["method"], wired[0]["address"], wired[0]["prefix"], wired[0]["metric"]),
                         ("auto", "", None, None))


class ValidationTest(unittest.TestCase):
    def setUp(self):
        self.runner = FakeRunner()
        self.nm = nm.NetworkManager(self.runner)

    def assert_rejected(self, call, *args, **kwargs):
        with self.assertRaises(ValidationError):
            call(*args, **kwargs)
        self.assertEqual(self.runner.mutations(), [], "a rejected request must not change anything")
        self.assertIsNone(self.nm.checkpoints.pending())

    def test_device_names_must_be_discovered_managed_and_of_the_right_kind(self):
        for device in ("nope0", "", None, 7, "lo", "p2p-dev-wlan0", "wlan0; reboot", "--help"):
            self.assert_rejected(self.nm.device_disconnect, device)
        self.assert_rejected(self.nm.device_connect, "wlan1")           # unmanaged: read-only
        self.assert_rejected(self.nm.wifi_join, "end0", "Net", "")      # not Wi-Fi
        self.assert_rejected(self.nm.wifi_scan, "wlan1")
        self.assert_rejected(self.nm.interface, "lo")

    def test_ssid_must_be_1_to_32_bytes(self):
        for ssid in ("", "x" * 33, "é" * 17, "a\x00b", None, 5, "\ud800"):
            self.assert_rejected(self.nm.wifi_join, "wlan0", ssid, "")
        self.assertEqual(nm.validate_ssid("é" * 16), "é" * 16)  # 32 bytes exactly

    def test_passphrase_must_be_8_to_63_printable_ascii(self):
        for passphrase in ("short", "x" * 64, "new\nline-pass", "pässword-long", 12345678, ["x" * 8]):
            self.assert_rejected(self.nm.wifi_join, "wlan0", "Net", passphrase)
        self.assert_rejected(self.nm.wifi_join, "wlan0", "Net", "", hidden="yes")
        self.assertEqual(nm.validate_passphrase("x" * 63), "x" * 63)
        self.assertEqual(nm.validate_passphrase(None), "")

    def test_ipv4_settings_are_checked(self):
        good = {"method": "manual", "address": "192.168.1.50", "prefix": 24, "gateway": "192.168.1.1",
                "dns": ["1.1.1.1"], "metric": None, "autoconnect": True}
        self.assertEqual(nm.validate_ipv4_config(good)["address"], "192.168.1.50/24")
        bad = [
            {"method": "shared"}, {"method": None},
            {"autoconnect": "yes"},
            {"address": "192.168.1.256"}, {"address": "192.168.1"}, {"address": "fe80::1"}, {"address": ""},
            {"address": 3232235826}, {"address": "192.168.1.50/24"}, {"address": "127.0.0.1"},
            {"address": "224.0.0.5"}, {"address": "0.0.0.0"}, {"address": "192.168.1.0"},
            {"address": "192.168.1.255"},
            {"prefix": 0}, {"prefix": 33}, {"prefix": "24"}, {"prefix": True}, {"prefix": 24.5}, {"prefix": None},
            {"gateway": "192.168.2.1"}, {"gateway": "192.168.1.50"}, {"gateway": "gw.local"},
            {"dns": "1.1.1.1"}, {"dns": ["one.one.one.one"]}, {"dns": ["1.1.1.1"] * 9}, {"dns": [None]},
            {"metric": -1}, {"metric": 2 ** 32}, {"metric": "10"}, {"metric": 1.5}, {"metric": True},
        ]
        for change in bad:
            with self.subTest(change=change):
                self.assert_rejected(self.nm.set_ipv4, "end0", WIRED_UUID, {**good, **change})
        self.assert_rejected(self.nm.set_ipv4, "end0", WIRED_UUID, "not an object")

    def test_profile_must_be_a_uuid_that_belongs_to_the_device(self):
        dhcp = {"method": "auto", "autoconnect": True}
        for uuid in ("", None, "not-a-uuid", WIRED_UUID.replace("1", "A"), "00000000-0000-4000-8000-000000000000",
                     HOME_UUID,       # a Wi-Fi profile, not end0's
                     ):
            self.assert_rejected(self.nm.set_ipv4, "end0", uuid, dhcp)
        self.assert_rejected(self.nm.set_ipv4, "wlan0", HOTSPOT_UUID, dhcp)
        for uuid in ("", "id; rm -rf /", WIRED_UUID, HOTSPOT_UUID, "00000000-0000-4000-8000-000000000000"):
            self.assert_rejected(self.nm.wifi_forget, uuid)


class MutationTest(unittest.TestCase):
    def setUp(self):
        self.runner = FakeRunner()
        self.clock = FakeClock()
        self.timers = FakeScheduler()
        self.nm = nm.NetworkManager(self.runner, clock=self.clock, schedule=self.timers)

    def test_join_runs_inside_a_checkpoint_and_binds_the_profile(self):
        pending = self.nm.wifi_join("wlan0", "Cafe: Net", SECRET, True)
        changing = self.runner.mutations()
        self.assertEqual(changing[0], CREATE)
        self.assertEqual(changing[1], ["nmcli", "--wait", "30", "--ask", "device", "wifi", "connect",
                                       "Cafe: Net", "ifname", "wlan0", "hidden", "yes"])
        self.assertEqual(changing[2], ["nmcli", "connection", "modify", "uuid", JOINED_UUID,
                                       "connection.autoconnect", "yes",
                                       "connection.autoconnect-retries", "0",
                                       "802-11-wireless.mac-address", WLAN0_MAC,
                                       "connection.interface-name", ""])
        self.assertEqual(len(changing), 3)
        self.assertEqual(pending["state"], "pending")
        self.assertEqual(pending["seconds_remaining"], 90)
        self.assertIn("Cafe: Net", pending["description"])
        self.assertEqual(self.nm.status()["pending"], pending)
        self.assertEqual(self.runner.rollbacks, [])

    def test_passphrase_travels_on_stdin_and_never_in_argv(self):
        self.nm.wifi_join("wlan0", "Cafe", SECRET)
        connect = [(argv, stdin) for argv, stdin in self.runner.calls if "connect" in argv]
        self.assertEqual(len(connect), 1)
        self.assertIn("--ask", connect[0][0])
        self.assertEqual(connect[0][1], SECRET + "\n")
        for argv, stdin in self.runner.calls:
            self.assertFalse(any(SECRET in arg for arg in argv), argv)
            if "connect" not in argv:
                self.assertIsNone(stdin)

    def test_open_network_join_does_not_prompt(self):
        self.nm.wifi_join("wlan0", "Free WiFi")
        (argv, stdin), = [(argv, stdin) for argv, stdin in self.runner.calls if "connect" in argv]
        self.assertEqual(argv, ["nmcli", "--wait", "30", "device", "wifi", "connect", "Free WiFi", "ifname", "wlan0"])
        self.assertIsNone(stdin)

    def test_failed_join_is_rolled_back_at_once(self):
        self.runner.fail_when(lambda argv: "connect" in argv,
                              "Error: Connection activation failed: Secrets were required, but not provided.")
        with self.assertRaises(CommandError) as caught:
            self.nm.wifi_join("wlan0", "Cafe", SECRET)
        self.assertIn("Secrets were required", str(caught.exception))
        self.assertIn("rolled back", str(caught.exception))
        self.assertNotIn(SECRET, str(caught.exception))
        self.assertEqual(self.runner.mutations()[-1], checkpoint_call("CheckpointRollback"))
        self.assertEqual(self.runner.argvs("modify"), [])
        self.assertIsNone(self.nm.checkpoints.pending())
        # Nothing is left pending, so the next change may start.
        self.runner.failures.clear()
        self.assertEqual(self.nm.device_disconnect("end0")["state"], "pending")

    def test_join_that_ends_on_another_network_is_rolled_back(self):
        # nmcli reports success but the device is still on its old profile.
        original = self.runner._nmcli

        def stubborn(args, stdin):
            return ok() if "connect" in args else original(args, stdin)

        self.runner._nmcli = stubborn
        with self.assertRaises(CommandError):
            self.nm.wifi_join("wlan0", "Cafe", SECRET)
        self.assertEqual(self.runner.rollbacks, [f"{CHECKPOINT_PREFIX}1"])
        self.assertEqual(self.runner.argvs("modify"), [])

    def test_no_checkpoint_means_no_change(self):
        self.runner.fail_when(lambda argv: "CheckpointCreate" in argv, "Call failed: Not authorized")
        with self.assertRaises(CommandError) as caught:
            self.nm.device_disconnect("end0")
        self.assertIn("nothing was changed", str(caught.exception))
        self.assertEqual(self.runner.argvs("disconnect"), [])
        self.assertIsNone(self.nm.checkpoints.pending())

    def test_second_change_is_refused_until_the_first_is_confirmed(self):
        self.nm.device_disconnect("wlan0")
        with self.assertRaises(ConflictError):
            self.nm.device_connect("wlan0")
        with self.assertRaises(ConflictError):
            self.nm.wifi_forget(OFFICE_UUID)
        self.assertEqual(len(self.runner.argvs("CheckpointCreate")), 1)
        self.assertEqual(self.runner.argvs("delete"), [])

        self.nm.checkpoints.confirm()
        self.assertEqual(self.runner.mutations()[-1], checkpoint_call("CheckpointDestroy"))
        self.assertEqual(self.runner.rollbacks, [])
        self.assertIsNone(self.nm.checkpoints.pending())

        self.nm.device_connect("wlan0")
        self.assertEqual(self.runner.mutations()[-2:],
                         [CREATE, ["nmcli", "--wait", "30", "device", "connect", "wlan0"]])

    def test_revert_rolls_the_checkpoint_back(self):
        self.nm.device_disconnect("wlan0")
        self.assertEqual(self.nm.checkpoints.revert(), "")
        self.assertEqual(self.runner.mutations()[-1], checkpoint_call("CheckpointRollback"))
        self.assertIsNone(self.nm.checkpoints.pending())
        with self.assertRaises(ConflictError):
            self.nm.checkpoints.revert()
        with self.assertRaises(ConflictError):
            self.nm.checkpoints.confirm()

    def test_window_end_rolls_back_from_the_panel(self):
        self.nm.device_disconnect("wlan0")
        (timer,) = self.timers.live()
        self.assertEqual(timer["delay"], 90)
        self.clock.now += 89
        self.assertEqual(self.nm.checkpoints.pending()["seconds_remaining"], 1)
        self.clock.now += 1
        self.timers.fire()
        self.assertEqual(self.runner.rollbacks, [f"{CHECKPOINT_PREFIX}1"])
        self.assertIsNone(self.nm.checkpoints.pending())
        with self.assertRaises(ConflictError):
            self.nm.checkpoints.confirm()
        self.assertEqual(self.nm.device_connect("wlan0")["state"], "pending")

    def test_finished_change_cancels_its_timer(self):
        self.nm.device_disconnect("wlan0")
        self.nm.checkpoints.confirm()
        self.assertEqual(self.timers.live(), [])
        self.nm.device_connect("wlan0")
        self.nm.checkpoints.revert()
        self.assertEqual(self.timers.live(), [])

    def test_confirm_that_fails_after_the_window_ended_rolls_back(self):
        # The timer fired while the confirmation was in flight and skipped the record.
        self.nm.set_ipv4("wlan0", OFFICE_UUID, {"method": "manual", "address": "10.0.0.5", "prefix": 8,
                                                "autoconnect": True})
        original = self.runner._busctl

        def late(argv):
            if "CheckpointDestroy" in argv:
                self.clock.now += 120
                self.timers.fire()  # finds the record being confirmed and leaves it
                return error("Call failed: Connection timed out", 1)
            return original(argv)

        self.runner._busctl = late
        with self.assertRaises(CommandError) as caught:
            self.nm.checkpoints.confirm()
        self.assertIn("reverted", str(caught.exception))
        self.assertEqual(self.runner.rollbacks, [f"{CHECKPOINT_PREFIX}1"])
        self.assertEqual(self.runner.profiles[OFFICE_UUID]["method"], "auto")
        self.assertIsNone(self.nm.checkpoints.pending())

    def test_change_that_outlasts_the_window_is_reverted(self):
        original = self.runner._nmcli

        def slow(args, stdin):
            if "modify" in args and "10.0.0.5/8" in args:
                self.clock.now += 91
            return original(args, stdin)

        self.runner._nmcli = slow
        with self.assertRaises(CommandError) as caught:
            self.nm.set_ipv4("wlan0", OFFICE_UUID, {"method": "manual", "address": "10.0.0.5", "prefix": 8,
                                                    "autoconnect": True})
        self.assertIn("reverted", str(caught.exception))
        self.assertEqual(self.runner.rollbacks, [f"{CHECKPOINT_PREFIX}1"])
        self.assertEqual(self.runner.profiles[OFFICE_UUID]["addresses"], "")
        self.assertIsNone(self.nm.checkpoints.pending())
        self.assertEqual(self.timers.live(), [])

    def test_confirm_can_be_retried_after_a_transient_failure(self):
        self.nm.device_disconnect("wlan0")
        self.runner.fail_when(lambda argv: "CheckpointDestroy" in argv, "Call failed: Connection timed out")
        with self.assertRaises(CommandError):
            self.nm.checkpoints.confirm()
        self.assertEqual(self.nm.checkpoints.pending()["state"], "pending")
        self.runner.failures.clear()
        self.nm.checkpoints.confirm()
        self.assertIsNone(self.nm.checkpoints.pending())

    def test_confirming_a_checkpoint_that_is_gone_reverts_what_it_does_not_cover(self):
        self.nm.set_ipv4("wlan0", OFFICE_UUID, {"method": "auto", "metric": 700, "autoconnect": True})
        self.runner.live_checkpoint = None  # NetworkManager already rolled back
        with self.assertRaises(CommandError):
            self.nm.checkpoints.confirm()
        self.assertEqual(self.runner.profiles[OFFICE_UUID]["metric"], "-1")
        self.assertIsNone(self.nm.checkpoints.pending())

    def test_static_ipv4_is_modified_then_reapplied(self):
        self.nm.set_ipv4("end0", WIRED_UUID, {
            "method": "manual", "address": " 192.168.1.50 ", "prefix": 24, "gateway": "192.168.1.1",
            "dns": ["192.168.1.1", "9.9.9.9"], "metric": 50, "autoconnect": True})
        self.assertEqual(self.runner.mutations(), [
            CREATE,
            ["nmcli", "connection", "modify", "uuid", WIRED_UUID,
             "ipv4.method", "manual", "ipv4.addresses", "192.168.1.50/24", "ipv4.gateway", "192.168.1.1",
             "ipv4.dns", "192.168.1.1,9.9.9.9", "ipv4.route-metric", "50", "connection.autoconnect", "yes"],
            ["nmcli", "device", "reapply", "end0"],
        ])

    def test_switching_to_dhcp_clears_address_gateway_and_dns(self):
        self.nm.set_ipv4("wlan0", HOME_UUID, {
            "method": "auto", "address": "192.168.1.61", "prefix": 24, "gateway": "192.168.1.1",
            "dns": ["192.168.1.1"], "metric": None, "autoconnect": False})
        self.assertEqual(self.runner.argvs("modify"), [
            ["nmcli", "connection", "modify", "uuid", HOME_UUID,
             "ipv4.method", "auto", "ipv4.addresses", "", "ipv4.gateway", "", "ipv4.dns", "",
             "ipv4.route-metric", "", "connection.autoconnect", "no"]])

    def test_reapply_failure_falls_back_to_reactivating_the_profile(self):
        self.runner.fail_when(lambda argv: "reapply" in argv, "Error: Reapplying connection to device failed.")
        pending = self.nm.set_ipv4("end0", WIRED_UUID, {"method": "auto", "autoconnect": True})
        self.assertEqual(self.runner.mutations()[-1],
                         ["nmcli", "--wait", "30", "connection", "up", "uuid", WIRED_UUID, "ifname", "end0"])
        self.assertEqual(pending["state"], "pending")
        self.assertEqual(self.runner.rollbacks, [])

    def test_failed_ipv4_change_is_rolled_back(self):
        self.runner.fail_when(lambda argv: "reapply" in argv or "up" in argv, "Error: activation failed.")
        with self.assertRaises(CommandError):
            self.nm.set_ipv4("end0", WIRED_UUID, {"method": "auto", "autoconnect": True})
        self.assertEqual(self.runner.rollbacks, [f"{CHECKPOINT_PREFIX}1"])
        self.assertIsNone(self.nm.checkpoints.pending())

    def test_inactive_profile_is_saved_without_touching_the_device(self):
        self.nm.set_ipv4("wlan0", OFFICE_UUID, {"method": "auto", "autoconnect": True})
        self.assertEqual(len(self.runner.argvs("modify", OFFICE_UUID)), 1)
        self.assertEqual(self.runner.argvs("reapply") + self.runner.argvs("up"), [])

    def test_revert_restores_an_inactive_profile(self):
        # Checkpoints only cover active profiles; the panel restores the rest itself.
        office = dict(self.runner.profiles[OFFICE_UUID], dns="9.9.9.9,1.1.1.1", metric="300")
        self.runner.profiles[OFFICE_UUID] = dict(office)
        self.nm.set_ipv4("wlan0", OFFICE_UUID, {
            "method": "manual", "address": "192.168.1.250", "prefix": 24, "gateway": "192.168.1.1",
            "dns": ["1.1.1.1"], "metric": 600, "autoconnect": True})
        self.assertEqual(self.runner.profiles[OFFICE_UUID]["addresses"], "192.168.1.250/24")
        self.assertEqual(self.nm.checkpoints.revert(), "")
        self.assertEqual(self.runner.profiles[OFFICE_UUID], office)
        # Undo first, then the checkpoint, so no autoconnect can race the restore.
        self.assertEqual([argv[6] if argv[0] == "busctl" else argv[2] for argv in self.runner.mutations()[-2:]],
                         ["modify", "CheckpointRollback"])

    def test_failed_restore_is_reported_by_revert(self):
        self.nm.set_ipv4("wlan0", OFFICE_UUID, {"method": "auto", "autoconnect": True})
        self.runner.fail_when(lambda argv: "modify" in argv, "Error: failed to modify connection.")
        self.assertIn("could not be restored", self.nm.checkpoints.revert())
        self.assertEqual(self.runner.rollbacks, [f"{CHECKPOINT_PREFIX}1"])

    def test_rejoining_a_saved_network_restores_its_binding_on_revert(self):
        self.runner.profiles[JOINED_UUID] = {
            "name": "Cafe", "type": "802-11-wireless", "ifname": "wlan0", "autoconnect": "no",
            "retries": "-1", "method": "auto", "addresses": "", "gateway": "", "dns": "", "metric": "-1",
            "ssid": "Cafe", "mode": "infrastructure", "wifi_mac": ""}
        saved = dict(self.runner.profiles[JOINED_UUID])
        self.nm.wifi_join("wlan0", "Cafe", SECRET)
        self.assertEqual(self.runner.profiles[JOINED_UUID]["wifi_mac"], WLAN0_MAC)
        self.nm.checkpoints.revert()
        self.assertEqual(self.runner.profiles[JOINED_UUID], saved)

    def test_forgetting_an_inactive_profile_waits_for_confirmation(self):
        self.nm.wifi_forget(OFFICE_UUID)
        self.assertEqual(self.runner.mutations(), [CREATE])
        self.nm.checkpoints.revert()
        self.assertIn(OFFICE_UUID, self.runner.profiles)
        self.nm.wifi_forget(OFFICE_UUID)
        self.nm.checkpoints.confirm()
        self.assertEqual(self.runner.mutations()[-2:], [checkpoint_call("CheckpointDestroy", 2),
                                                        ["nmcli", "connection", "delete", "uuid", OFFICE_UUID]])
        self.assertNotIn(OFFICE_UUID, [p["uuid"] for p in self.nm.saved_wifi()])

    def test_forgetting_the_active_profile_happens_inside_the_checkpoint(self):
        self.nm.wifi_forget(HOME_UUID)
        self.assertEqual(self.runner.mutations(), [CREATE, ["nmcli", "connection", "delete", "uuid", HOME_UUID]])

    def test_disconnect_command(self):
        self.nm.device_disconnect("end0")
        self.assertEqual(self.runner.mutations(), [CREATE, ["nmcli", "device", "disconnect", "end0"]])

    def test_external_blocker_refuses_changes(self):
        self.nm.checkpoints.blocker = lambda: "An access-point change is being applied."
        with self.assertRaises(ConflictError):
            self.nm.device_disconnect("end0")
        self.assertEqual(self.runner.mutations(), [])


if __name__ == "__main__":
    unittest.main()
