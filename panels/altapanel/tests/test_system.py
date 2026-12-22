import os
import tempfile
import unittest

from fakes import IW_LINK, FakeRunner
from altapanel.network import Network, parse_iw_link, parse_networkctl
from altapanel.services import Services, parse_show, unit_status
from altapanel.system import SystemInfo, parse_meminfo, parse_os_release


class BrokenRunner(FakeRunner):
    def __call__(self, argv, input=None, timeout=30):
        return super().__call__(argv, input, timeout)._replace(stdout="{not json")


class NetworkParseTest(unittest.TestCase):
    def test_iw_link(self):
        link = parse_iw_link(IW_LINK)
        self.assertEqual(link, {"connected": True, "bssid": "ca:c5:99:0c:20:d1", "ssid": "Binky <b>",
                                "freq_mhz": 2422.0, "signal_dbm": -41, "rx_bitrate": "65.0 MBit/s MCS 7",
                                "tx_bitrate": "72.2 MBit/s MCS 7 short GI"})
        self.assertFalse(parse_iw_link("Not connected.\n")["connected"])

    def test_networkctl(self):
        links = parse_networkctl("  2 eth0            ether    routable configured\n"
                                 "  4 halow0          wlan     off      configuring\n\n3 links listed.\n")
        self.assertEqual(links["halow0"], {"type": "wlan", "operational": "off", "setup": "configuring"})
        self.assertEqual(set(links), {"eth0", "halow0"})

    def test_interfaces_routes_and_owner(self):
        runner = FakeRunner()
        runner.halow_addresses = ["192.168.1.184/24"]
        network = Network(runner, sys_root="/nonexistent")
        state = network.state("::ffff:192.168.1.184")
        self.assertEqual([r["metric"] for r in state["routes"]], [100, 600])
        self.assertEqual(state["via"], "halow0")
        kinds = {i["name"]: i["kind"] for i in state["interfaces"]}
        self.assertEqual(kinds, {"eth0": "ethernet", "wlx3c330000831e": "ethernet", "halow0": "halow"})
        self.assertEqual(Network.owner_of(state["interfaces"], "192.168.1.80"), "eth0")
        self.assertEqual(Network.owner_of(state["interfaces"], "10.0.0.1"), "")

    def test_broken_tool_output_gives_empty_lists(self):
        network = Network(BrokenRunner(), sys_root="/nonexistent")
        self.assertEqual(network.state(""), {"interfaces": [], "routes": [], "policy": {"rules": [], "tables": {}},
                                             "via": ""})

    def test_policy_routing(self):
        policy = Network(FakeRunner(), sys_root="/nonexistent").policy()
        self.assertEqual(policy["rules"][1], {"priority": 915, "from": "192.168.1.93", "table": "915"})
        self.assertEqual(list(policy["tables"]), ["915"])
        self.assertEqual(policy["tables"]["915"][0]["device"], "halow0")


class ServicesTest(unittest.TestCase):
    def test_parse_show_blocks_and_status(self):
        text = ("Id=halow-client.service\nLoadState=loaded\nActiveState=failed\nSubState=failed\n"
                "Result=exit-code\nNRestarts=4\nStateChangeTimestampMonotonic=60000000\n\n"
                "Id=nope.service\nLoadState=not-found\nActiveState=inactive\nStateChangeTimestampMonotonic=0\n")
        blocks = parse_show(text)
        self.assertEqual(len(blocks), 2)
        status = unit_status(blocks[0], now=10_000, monotonic=100)
        self.assertEqual((status["state"], status["restarts"], status["since"], status["restartable"]),
                         ("failed", 4, 9_960, True))
        missing = unit_status(blocks[1], now=10_000, monotonic=100)
        self.assertEqual((missing["installed"], missing["since"]), (False, None))

    def test_units_list_core_first_then_present_extras(self):
        units = Services(FakeRunner()).units()
        self.assertEqual(units[:3], ["altapanel.service", "halow-client.service", "halow-watchdog.service"])
        self.assertIn("wpa_supplicant@wlx3c330000831e.service", units)
        self.assertEqual(len(units), len(set(units)))


class SystemInfoTest(unittest.TestCase):
    def test_overview_from_a_fixture_tree(self):
        with tempfile.TemporaryDirectory() as root:
            def put(path, text):
                full = os.path.join(root, path)
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "w") as handle:
                    handle.write(text)
            put("proc/device-tree/model", "Libre Computer AML-A311D-CC Alta\x00")
            put("proc/uptime", "4321.5 1000.0\n")
            put("proc/loadavg", "0.50 0.40 0.30 1/200 999\n")
            put("proc/stat", "cpu  100 0 100 800 0 0 0 0 0 0\n")
            put("proc/meminfo", "MemTotal: 4000 kB\nMemFree: 1000 kB\nMemAvailable: 3000 kB\n"
                                "SwapTotal: 1000 kB\nSwapFree: 1000 kB\n")
            put("sys/class/thermal/thermal_zone0/type", "cpu-thermal\n")
            put("sys/class/thermal/thermal_zone0/temp", "48500\n")
            put("sys/devices/system/cpu/cpufreq/policy2/scaling_cur_freq", "1800000\n")
            put("sys/devices/system/cpu/cpufreq/policy2/cpuinfo_max_freq", "2208000\n")
            put("sys/devices/system/cpu/cpufreq/policy2/related_cpus", "2 3 4 5\n")
            put("etc/os-release", 'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 22.04.5 LTS"\n')
            info = SystemInfo(root)
            overview = info.overview()
            self.assertEqual(overview["model"], "Libre Computer AML-A311D-CC Alta")
            self.assertEqual(overview["os"], "Ubuntu 22.04.5 LTS")
            self.assertEqual((overview["uptime_s"], overview["load"]), (4321, [0.5, 0.4, 0.3]))
            self.assertEqual(overview["cpu_percent"], 20.0)
            self.assertEqual(overview["temperatures"], [{"name": "cpu-thermal", "celsius": 48.5}])
            self.assertEqual(overview["cpu_clusters"], [{"cpus": ["2", "3", "4", "5"], "mhz": 1800, "max_mhz": 2208}])
            self.assertEqual(overview["memory"]["used_percent"], 25.0)
            put("proc/stat", "cpu  200 0 100 900 0 0 0 0 0 0\n")     # +100 busy, +100 idle since last call
            self.assertEqual(info.overview()["cpu_percent"], 50.0)

    def test_parsers(self):
        self.assertEqual(parse_meminfo("MemTotal: 100 kB\nMemFree: 50 kB\n")["used_percent"], 50.0)
        self.assertIsNone(parse_meminfo("")["used_percent"])
        self.assertEqual(parse_os_release("ID=ubuntu\n"), "")


if __name__ == "__main__":
    unittest.main()
