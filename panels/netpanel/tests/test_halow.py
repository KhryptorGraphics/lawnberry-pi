import json
import os
import unittest

from netpanel import halow
from netpanel.runner import CommandResult

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
ALTA, PI5 = "a8:dd:9f:4d:c6:17", "76:3a:08:7f:1d:22"


def fixture(name: str) -> str:
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as source:
        return source.read()


# Captured on the Orange Pi together with the fixtures above.
IP = {
    ("rule", "show"): [{"priority": 0, "src": "all", "table": "local"},
                       {"priority": 4737, "src": "all", "iif": "lo", "ipproto": "udp", "sport": 67, "dport": 68,
                        "table": "4737"},
                       {"priority": 32766, "src": "all", "table": "main"}],
    ("route", "show", "table", "4737"): [{"dst": "192.168.1.0/24", "dev": "br-ap", "scope": "link", "flags": []}],
    ("route", "show", "dev", "br-ap"): [{"dst": "192.168.1.93", "scope": "link", "flags": []},
                                        {"dst": "192.168.1.184", "scope": "link", "flags": []}],
    ("neigh", "show", "proxy"): [{"dst": "192.168.1.93", "dev": "wlan0", "proxy": None},
                                 {"dst": "192.168.1.184", "dev": "wlan0", "proxy": None}],
    ("neigh", "show", "dev", "br-ap"): [{"dst": "192.168.1.184", "lladdr": PI5, "state": ["STALE"]},
                                        {"dst": "192.168.1.93", "lladdr": ALTA, "state": ["REACHABLE"]}],
}


class FakeAp:
    """Answers the monitor's commands and file reads from the captured samples."""

    def __init__(self):
        self.stats = "morse-stats-1.json"
        self.mmrc = "mmrc-table-1.csv"
        self.ip = dict(IP)
        self.failing = lambda argv: False
        self.files = {
            f"{halow.RUN_DIR}/relay.json": '{"uplink": "wlan0", "address": "192.168.1.61/24"}',
            f"{halow.RUN_DIR}/dhcp-helper.pid": "21008\n",
            "/proc/21008/comm": "dhcp-helper\n",
            "/proc/sys/net/ipv4/conf/br-ap/proxy_arp": "1\n",
            "/proc/sys/net/ipv4/ip_forward": "1\n",
            "/etc/netpanel/ap/halow0.json": '{"enabled": true, "tx_power": 26}',
        }

    def __call__(self, argv, input=None, timeout=30):
        if self.failing(argv):
            return CommandResult(1, "", "Operation not permitted")
        if argv[0] == halow.HOSTAPD_CLI:
            name = "hostapd-all-sta.txt" if argv[-1] == "all_sta" else "hostapd-status.txt"
            return CommandResult(0, fixture(name), "")
        if argv[0] == halow.MORSE_CLI:
            return CommandResult(0, fixture(self.stats if "stats" in argv else "morse-channel.txt"), "")
        if argv[:2] == ["iw", "dev"]:
            return CommandResult(0, fixture("iw-station-dump.txt"), "")
        if argv[0] == "journalctl":
            return CommandResult(0, fixture("ap-journal.jsonl"), "")
        if argv[0] == "systemctl":
            return CommandResult(0, "", "")
        if argv[:3] == ["ip", "-j", "-4"]:
            return CommandResult(0, json.dumps(self.ip[tuple(argv[3:])]), "")
        raise AssertionError(f"unexpected command {argv}")

    def read(self, path):
        if path == f"{halow.DEBUGFS}/phy1/morse/mmrc_table_csv":
            return fixture(self.mmrc)
        if path in self.files:
            return self.files[path]
        raise FileNotFoundError(path)


class ParserTest(unittest.TestCase):
    def test_all_sta_keeps_real_rssi_and_drops_the_placeholder_zero(self):
        stations = {s["mac"]: s for s in halow.parse_all_sta(fixture("hostapd-all-sta.txt"))}
        self.assertEqual(set(stations), {ALTA, PI5})
        self.assertEqual(stations[ALTA]["rssi_dbm"], -17)
        self.assertIsNone(stations[PI5]["rssi_dbm"])          # hostapd reports signal=0
        self.assertEqual((stations[PI5]["aid"], stations[PI5]["connected_s"], stations[PI5]["rx_bytes"]),
                         (2, 2023, 34043943))
        self.assertTrue(stations[ALTA]["authorized"])

    def test_morse_stats(self):
        stats = halow.parse_morse_stats(fixture("morse-stats-1.json"))
        self.assertEqual(stats["tx_mcs"], [21047, 780, 1163, 1298, 2833, 2787, 4977, 29376, 0, 0, 0, 0, 0])
        self.assertEqual(len(stats["retries"]), 13)
        self.assertEqual(stats["retries"][12], 834)
        self.assertEqual((stats["noise_dbm"], stats["temperature_c"]), (-85, 26))
        self.assertEqual((stats["rx_total"], stats["rx_fcs_fail"]), (69738, 1853))
        self.assertEqual((stats["frequency_hz"], stats["bw_mhz"]), (916000000, 8))

    def test_morse_stats_error_output_is_rejected(self):
        # What morse_cli prints without the needed privileges.
        for text in ("{\nCommand 'morse_cli -i halow0 stats -j' failed with error code -1", "{}", "[]"):
            with self.assertRaises(ValueError):
                halow.parse_morse_stats(text)

    def test_channel(self):
        self.assertEqual(halow.parse_channel(fixture("morse-channel.txt")),
                         {"frequency_mhz": 916.0, "bw_mhz": 8, "primary_bw_mhz": 2, "primary_index": 7})
        self.assertIsNone(halow.parse_channel(""))

    def test_rate_control_table_sums_bandwidths_and_guard_intervals_per_mcs(self):
        table = halow.parse_mmrc_csv(fixture("mmrc-table-1.csv"))
        self.assertEqual(set(table), {ALTA, PI5})
        self.assertEqual(len(table[ALTA]), 11)                 # MCS 0-10
        self.assertEqual(table[PI5][7], [23329, 28300])
        self.assertEqual(table[PI5][1], [0, 0])
        self.assertEqual(table[PI5][10], [0, 0])

    def test_iw_dump_yields_only_retry_counters(self):
        counters = halow.parse_iw_counters(fixture("iw-station-dump.txt"))
        self.assertEqual(counters[PI5], {"tx_retries": 16639, "tx_failed": 17})
        self.assertEqual(counters[ALTA], {"tx_retries": 21891, "tx_failed": 1})

    def test_ap_events_are_deduplicated_and_newest_first(self):
        events = halow.parse_ap_events(fixture("ap-journal.jsonl"))
        self.assertEqual(events[0]["kind"], "associated")
        self.assertEqual(events[0]["mac"], ALTA)
        kinds = [event["kind"] for event in events]
        for kind in ("connected", "disconnected", "ap-enabled", "ap-disabled", "service-started", "service-stopped"):
            self.assertIn(kind, kinds)
        times = [event["at"] for event in events]
        self.assertEqual(times, sorted(times, reverse=True))
        # hostapd logs every line twice; each association appears once.
        self.assertEqual(len([e for e in events if e["at"] == events[0]["at"]]), 1)
        self.assertLessEqual(len(events), halow.EVENT_LIMIT)

    def test_counter_delta_detects_resets(self):
        self.assertEqual(halow.counter_delta([5, 7], [2, 3]), [3, 4])
        self.assertEqual(halow.counter_delta([[5, 6], [1, 1]], [[4, 4]]), [[1, 2], [1, 1]])
        self.assertIsNone(halow.counter_delta([1, 7], [2, 3]))
        self.assertIsNone(halow.counter_delta(None, 3))


class RelayHealthTest(unittest.TestCase):
    def evaluate(self, **changes):
        values = dict(active=True, state={"uplink": "wlan0", "address": "192.168.1.61/24"},
                      rules=IP[("rule", "show")], offer_routes=IP[("route", "show", "table", "4737")], helper=True,
                      proxy_arp="1", forwarding="1", host_routes=IP[("route", "show", "dev", "br-ap")],
                      proxies=IP[("neigh", "show", "proxy")],
                      clients=[{"mac": PI5, "ip": "192.168.1.184", "name": "Raspberry Pi 5"},
                               {"mac": ALTA, "ip": "192.168.1.93", "name": "Libre Computer Alta"}])
        values.update(changes)
        return halow.evaluate_relay(**values)

    def test_healthy(self):
        relay = self.evaluate()
        self.assertEqual(relay["badge"]["kind"], "ok")
        self.assertEqual(relay["proxy_entries"], ["192.168.1.184", "192.168.1.93"])

    def test_missing_host_route_names_the_client(self):
        relay = self.evaluate(host_routes=[{"dst": "192.168.1.93"}])
        self.assertEqual(relay["badge"]["kind"], "warn")
        self.assertIn("no /32 route for 192.168.1.184", relay["badge"]["reason"])

    def test_missing_policy_rule_or_helper_is_an_error(self):
        relay = self.evaluate(rules=[{"priority": 32766, "table": "main"}], helper=False)
        self.assertEqual(relay["badge"]["kind"], "error")
        self.assertIn("pref 4737", relay["badge"]["reason"])
        self.assertIn("dhcp-helper", relay["badge"]["reason"])


class MonitorTest(unittest.TestCase):
    def setUp(self):
        self.ap = FakeAp()
        self.now = 1000.0
        names = {"192.168.1.184": "Raspberry Pi 5", "192.168.1.93": "Libre Computer Alta"}
        self.monitor = halow.HalowMonitor(self.ap, config_path="/etc/netpanel/ap/halow0.json", names=lambda: names,
                                          read=self.ap.read, clock=lambda: self.now, wall=lambda: 1796624000.0)

    def test_first_sample(self):
        status = self.monitor.status()
        self.assertEqual(status["badge"]["kind"], "ok")
        self.assertEqual(status["channel"]["frequency_mhz"], 916.0)
        self.assertEqual(status["tx_power_dbm"], 26)
        self.assertEqual(status["radio"]["noise_dbm"], -85)
        self.assertIsNone(status["window_s"])
        self.assertIsNone(status["tx_mcs"]["window"])
        stations = {s["mac"]: s for s in status["stations"]}
        self.assertEqual((stations[PI5]["ip"], stations[PI5]["name"]), ("192.168.1.184", "Raspberry Pi 5"))
        self.assertIsNone(stations[PI5]["rssi_dbm"])
        self.assertEqual(stations[ALTA]["tx_retries"], 21891)
        self.assertEqual(status["relay"]["badge"]["kind"], "ok")
        self.assertEqual(status["events"][0]["mac"], ALTA)

    def test_a_station_is_shown_at_the_address_the_relay_serves(self):
        # As on the Orange Pi on 2026-12-26: a controller answers over the radio for its end of the
        # cable to the other controller too, and that entry can come last.
        table = ("neigh", "show", "dev", "br-ap")
        self.ap.ip[table] = [{"dst": "10.73.56.2", "lladdr": ALTA, "state": ["STALE"]}, *IP[table],
                             {"dst": "10.73.56.1", "lladdr": PI5, "state": ["STALE"]},
                             {"dst": "192.168.1.94", "state": ["FAILED"]}]
        status = self.monitor.status()
        self.assertEqual({s["mac"]: (s["ip"], s["name"]) for s in status["stations"]},
                         {PI5: ("192.168.1.184", "Raspberry Pi 5"), ALTA: ("192.168.1.93", "Libre Computer Alta")})
        self.assertEqual(status["relay"]["badge"]["kind"], "ok")

        self.now += halow.SAMPLE_INTERVAL_S                   # with only that address it has no lease yet
        self.ap.ip[table] = [{"dst": "10.73.56.1", "lladdr": PI5, "state": ["REACHABLE"]}, IP[table][1]]
        self.assertIn(f"{PI5} has no IPv4 address on br-ap yet", self.monitor.status()["relay"]["badge"]["reason"])

    def test_snapshots_are_reused_briefly(self):
        self.monitor.status()
        self.ap.failing = lambda argv: argv[0] == halow.MORSE_CLI   # a new sample would report an error
        self.now += halow.SAMPLE_INTERVAL_S - 1
        self.assertEqual(self.monitor.status()["error"], "")

    def test_histograms_become_deltas_between_samples(self):
        self.monitor.status()
        self.now += 20
        self.ap.stats, self.ap.mmrc = "morse-stats-2.json", "mmrc-table-2.csv"
        status = self.monitor.status()
        self.assertEqual(status["window_s"], 20)
        self.assertEqual(status["tx_mcs"]["window"], [40, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0])
        stations = {s["mac"]: s for s in status["stations"]}
        self.assertEqual(stations[ALTA]["tx_mcs_window"][7], [5, 5])
        self.assertEqual(stations[PI5]["tx_mcs_window"][7], [0, 0])
        self.assertEqual(stations[ALTA]["rx_bps"], 0)   # same all_sta sample twice

    def test_unreadable_stats_are_reported_not_invented(self):
        self.ap.failing = lambda argv: argv[0] == halow.MORSE_CLI and "stats" in argv
        status = self.monitor.status()
        self.assertIsNone(status["radio"])
        self.assertIsNone(status["tx_mcs"])
        self.assertEqual(status["badge"]["kind"], "warn")
        self.assertIn("morse_cli stats", status["error"])

    def test_hostapd_not_answering_is_an_error(self):
        self.ap.failing = lambda argv: argv[0] == halow.HOSTAPD_CLI
        status = self.monitor.status()
        self.assertEqual(status["badge"]["kind"], "error")
        self.assertEqual(status["stations"], [])


if __name__ == "__main__":
    unittest.main()
