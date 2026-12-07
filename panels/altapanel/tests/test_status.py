import unittest

from altapanel import status


def unit(name, state="active", installed=True):
    return {"unit": name, "state": state, "installed": installed}


class VerdictTest(unittest.TestCase):
    def test_halow(self):
        good = {"setup": True, "error": "", "state": {"stale": False, "associated": True, "ipv4": "192.168.1.93/24",
                                                     "gateway_reachable": True, "ssid": "ap", "signal_dbm": -60,
                                                     "last_event": ""}}
        self.assertEqual(status.halow_verdict(good)["level"], "ok")
        self.assertIn("-60 dBm", status.halow_verdict(good)["reason"])
        unreachable = {**good, "state": {**good["state"], "gateway_reachable": False}}
        self.assertEqual(status.halow_verdict(unreachable)["level"], "warn")
        down = {**good, "state": {**good["state"], "associated": False, "last_event": "association lost"}}
        self.assertEqual(status.halow_verdict(down)["reason"], "association lost")
        self.assertEqual(status.halow_verdict({"setup": False})["level"], "error")
        stale = {**good, "state": {**good["state"], "stale": True}}
        self.assertEqual(status.halow_verdict(stale)["level"], "warn")

    def test_imu(self):
        base = {"state": "running", "error": "", "heading_state": {"level": "ok", "text": ""},
                "rate": {"measured_hz": 119.5, "nominal_hz": 119, "dropped": 0}}
        self.assertEqual(status.imu_verdict(base)["level"], "ok")
        self.assertEqual(status.imu_verdict({**base, "rate": {**base["rate"], "dropped": 3}})["level"], "warn")
        self.assertEqual(status.imu_verdict({**base, "rate": {**base["rate"], "measured_hz": 80}})["level"], "warn")
        self.assertEqual(status.imu_verdict({**base, "state": "error", "error": "I2C error"})["reason"], "I2C error")
        self.assertEqual(status.imu_verdict(None)["level"], "error")

    def test_services(self):
        self.assertEqual(status.services_verdict([unit("a"), unit("b")])["level"], "ok")
        result = status.services_verdict([unit("a", "failed"), unit("b", "inactive")])
        self.assertEqual((result["level"], result["reason"]), ("error", "failed: a"))
        self.assertEqual(status.services_verdict([unit("a", installed=False)])["level"], "warn")

    def test_network_and_health(self):
        self.assertEqual(status.network_verdict([])["level"], "error")
        self.assertIn("eth0", status.network_verdict([{"device": "eth0", "metric": 100}])["reason"])
        hot = {"temperatures": [{"name": "cpu", "celsius": 88}], "memory": {"used_percent": 20}, "disks": []}
        self.assertEqual(status.health_verdict(hot)["level"], "error")
        full = {"temperatures": [{"name": "cpu", "celsius": 40}], "memory": {"used_percent": 20},
                "disks": [{"mount": "/", "used_percent": 90}]}
        self.assertEqual(status.health_verdict(full), {"name": "System health", "level": "warn",
                                                        "reason": "disk / 90 % used", "tab": "overview"})


if __name__ == "__main__":
    unittest.main()
