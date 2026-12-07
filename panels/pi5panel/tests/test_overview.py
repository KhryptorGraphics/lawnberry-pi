"""The Overview rows: every subsystem says ok, warn, fault, absent or unknown, in one sentence."""

import unittest

from pi5panel import overview as o


def station(**kw):
    return {
        "available": True,
        "state": "COMPLETED",
        "ssid": "orangepi4pro-halow0",
        "bssid": "aa",
        **kw,
    }


class HalowRowTests(unittest.TestCase):
    def test_not_fitted(self):
        row = o.halow_row({"present": False, "driver_loaded": False})
        self.assertEqual(row["level"], o.ABSENT)
        self.assertIn("Not fitted", row["summary"])

    def test_driver_without_interface_is_a_fault(self):
        self.assertEqual(o.halow_row({"present": False, "driver_loaded": True})["level"], o.FAULT)

    def test_supplicant_not_answering(self):
        row = o.halow_row(
            {"present": True, "station": {"available": False, "error": "wpa_cli: no socket"}}
        )
        self.assertEqual((row["level"], row["summary"]), (o.FAULT, "wpa_cli: no socket"))

    def test_not_associated(self):
        row = o.halow_row({"present": True, "station": station(state="SCANNING")})
        self.assertEqual(row["level"], o.FAULT)
        self.assertIn("SCANNING", row["summary"])

    def test_associated_without_an_address_is_a_warning(self):
        row = o.halow_row({"present": True, "station": station(), "ipv4": []})
        self.assertEqual(row["level"], o.WARN)

    def test_wrong_access_point_is_a_warning_with_the_reason(self):
        row = o.halow_row(
            {
                "present": True,
                "station": station(),
                "ipv4": ["192.168.1.184/24"],
                "expected": {"match": False, "detail": "Associated to X, not Y."},
            }
        )
        self.assertEqual((row["level"], row["summary"]), (o.WARN, "Associated to X, not Y."))

    def test_ok(self):
        row = o.halow_row(
            {
                "present": True,
                "station": station(),
                "ipv4": ["192.168.1.184/24"],
                "expected": {"match": True},
            }
        )
        self.assertEqual(row["level"], o.OK)
        self.assertIn("orangepi4pro-halow0", row["summary"])


class LinkRowTests(unittest.TestCase):
    def test_absent_and_no_carrier(self):
        self.assertEqual(o.link_row({"present": False})["level"], o.ABSENT)
        row = o.link_row({"present": True, "carrier": False})
        self.assertEqual(row["level"], o.FAULT)
        self.assertIn("No carrier", row["summary"])

    def test_first_ping_still_running(self):
        self.assertEqual(
            o.link_row({"present": True, "carrier": True, "ping": {"measuring": True}})["level"],
            o.UNKNOWN,
        )

    def test_no_answer(self):
        row = o.link_row(
            {"present": True, "carrier": True, "ping": {"ok": False, "error": "no reply"}}
        )
        self.assertEqual(row["level"], o.FAULT)

    def test_ok_with_the_round_trip(self):
        row = o.link_row(
            {
                "present": True,
                "carrier": True,
                "ping": {"ok": True, "rtt_ms": 0.6},
                "controllers": {"ok": True, "peer": "ok"},
            }
        )
        self.assertEqual(row["level"], o.OK)
        self.assertIn("0.6 ms", row["summary"])

    def test_loss_or_a_bad_heartbeat_warns(self):
        loss = o.link_row(
            {"present": True, "carrier": True, "ping": {"ok": True, "rtt_ms": 0.6, "loss_pct": 20}}
        )
        self.assertEqual(loss["level"], o.WARN)
        beat = o.link_row(
            {
                "present": True,
                "carrier": True,
                "ping": {"ok": True, "rtt_ms": 0.6},
                "controllers": {"ok": True, "peer": "lost"},
            }
        )
        self.assertEqual(beat["level"], o.WARN)
        self.assertIn("lost", beat["summary"])


class WifiRowTests(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(o.wifi_row({"present": False})["level"], o.ABSENT)
        self.assertEqual(
            o.wifi_row({"present": True, "link": {"connected": False}})["level"], o.FAULT
        )
        link = {"connected": True, "ssid": "Binky", "signal_dbm": -50}
        self.assertEqual(o.wifi_row({"present": True, "link": link, "ipv4": []})["level"], o.WARN)
        self.assertEqual(
            o.wifi_row({"present": True, "link": link, "ipv4": ["192.168.1.60/24"]})["level"], o.OK
        )
        weak = {**link, "signal_dbm": -80}
        self.assertEqual(
            o.wifi_row({"present": True, "link": weak, "ipv4": ["x/24"]})["level"], o.WARN
        )


class GnssRowTests(unittest.TestCase):
    def fix(self, **kw):
        return {"quality": 4, "quality_name": "RTK fixed", "sats_used": 24, "age": 1.0, **kw}

    def test_bridge_down(self):
        row = o.gnss_row({"connected": False, "error": "connection refused"})
        self.assertEqual(row["level"], o.FAULT)
        self.assertIn("connection refused", row["summary"])

    def test_connected_but_no_epoch(self):
        self.assertEqual(
            o.gnss_row({"connected": True, "fix": None, "fix_age_s": None})["level"], o.WARN
        )

    def test_a_silent_receiver(self):
        row = o.gnss_row({"connected": True, "fix": self.fix(), "fix_age_s": 30.0})
        self.assertEqual(row["level"], o.FAULT)
        self.assertEqual(row["age_s"], 30.0)

    def test_rtk_fixed_is_ok_and_names_satellites_and_corrections(self):
        row = o.gnss_row({"connected": True, "fix": self.fix(), "fix_age_s": 0.4})
        self.assertEqual(row["level"], o.OK)
        self.assertIn("24 satellites", row["summary"])
        self.assertIn("corrections 1 s old", row["summary"])

    def test_float_and_plain_gps_warn_and_no_fix_faults(self):
        for quality, level in ((5, o.WARN), (1, o.WARN), (2, o.WARN), (0, o.FAULT), (6, o.FAULT)):
            row = o.gnss_row(
                {
                    "connected": True,
                    "fix": self.fix(quality=quality, quality_name=None),
                    "fix_age_s": 0.4,
                }
            )
            self.assertEqual(row["level"], level, quality)

    def test_a_source_switch_on_trial_is_a_warning_with_progress(self):
        row = o.gnss_row(
            {
                "connected": True,
                "fix": self.fix(),
                "fix_age_s": 0.4,
                "cutover": {"state": "watching", "consecutive": 12, "needed": 300},
            }
        )
        self.assertEqual(row["level"], o.WARN)
        self.assertIn("12/300", row["summary"])


class ImuRowTests(unittest.TestCase):
    def test_backend_down_is_unknown_not_a_fault(self):
        self.assertEqual(o.imu_row({"ok": False, "error": "no answer"})["level"], o.UNKNOWN)

    def test_no_reading_is_a_fault_with_the_backends_detail(self):
        row = o.imu_row(
            {"ok": True, "data": {"reading": None, "detail": "no datagram from the Alta IMU node"}}
        )
        self.assertEqual(
            (row["level"], row["summary"]), (o.FAULT, "no datagram from the Alta IMU node")
        )

    def test_stale_reading(self):
        row = o.imu_row(
            {"ok": True, "data": {"reading": {"roll": 1.0, "pitch": 2.0}, "last_read_age_s": 2.0}}
        )
        self.assertEqual(row["level"], o.FAULT)

    def test_fresh_reading(self):
        row = o.imu_row(
            {
                "ok": True,
                "data": {"reading": {"roll": -3.46, "pitch": 0.76}, "last_read_age_s": 0.015},
            }
        )
        self.assertEqual(row["level"], o.OK)
        self.assertIn("-3.5", row["summary"])
        self.assertIn("15 ms", row["summary"])


class CameraAndDetectorRowTests(unittest.TestCase):
    def test_camera(self):
        self.assertEqual(o.camera_row({"ok": False})["level"], o.UNKNOWN)
        self.assertEqual(
            o.camera_row({"ok": True, "data": {"error_message": "device lost"}})["level"], o.FAULT
        )
        self.assertEqual(
            o.camera_row({"ok": True, "data": {"is_active": False, "mode": "stopped"}})["level"],
            o.FAULT,
        )
        row = o.camera_row(
            {"ok": True, "data": {"is_active": True, "statistics": {"current_fps": 19.5}}}
        )
        self.assertEqual((row["level"], row["summary"]), (o.OK, "Streaming, 20 fps."))

    def test_the_missing_detectors_route_is_not_configured_not_an_error(self):
        row = o.detectors_row(
            {
                "ok": False,
                "status": 404,
                "available": False,
                "error": "detectors route not available on this backend",
            }
        )
        self.assertEqual(row["level"], o.ABSENT)
        self.assertIn("detectors route not available", row["summary"])

    def test_detectors(self):
        self.assertEqual(
            o.detectors_row({"ok": False, "status": None, "error": "down"})["level"], o.UNKNOWN
        )
        self.assertEqual(
            o.detectors_row({"ok": True, "data": {"detectors": []}})["level"], o.ABSENT
        )
        both = {
            "ok": True,
            "data": {
                "detectors": [{"id": "hailo", "online": True}, {"id": "alta_npu", "online": True}]
            },
        }
        self.assertEqual(o.detectors_row(both)["level"], o.OK)
        one = {
            "ok": True,
            "data": {
                "detectors": [{"id": "hailo", "online": True}, {"id": "alta_npu", "online": False}]
            },
        }
        row = o.detectors_row(one)
        self.assertEqual(row["level"], o.WARN)
        self.assertIn("offline: alta_npu", row["summary"])
        none = {"ok": True, "data": {"detectors": [{"id": "hailo", "online": False}]}}
        self.assertEqual(o.detectors_row(none)["level"], o.FAULT)


class BackendRowTests(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(o.backend_row({"ok": False, "error": "down"})["level"], o.FAULT)
        self.assertEqual(
            o.backend_row({"ok": True, "data": {"overall_status": "healthy"}})["level"], o.OK
        )
        degraded = {"ok": True, "data": {"overall_status": "degraded"}}
        self.assertEqual(o.backend_row(degraded)["level"], o.WARN)

    def test_critical_names_the_sensors_that_are_down_but_not_the_unfitted(self):
        health = {
            "ok": True,
            "data": {
                "overall_status": "critical",
                "sensor_health": {
                    "components": {
                        "tof": {"status": "offline"},
                        "imu": {"status": "online"},
                        "power": {"status": "not_fitted"},
                    }
                },
            },
        }
        row = o.backend_row(health)
        self.assertEqual(row["level"], o.FAULT)
        self.assertIn("offline: tof", row["summary"])
        self.assertNotIn("power", row["summary"])


class SystemAlertTests(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(o.system_alerts({"soc_celsius": 79.9}), [])
        self.assertEqual(o.system_alerts({"soc_celsius": 80.0})[0]["id"], "soc")
        self.assertEqual(
            o.system_alerts({"throttled": {"under_voltage_now": True}})[0]["level"], o.FAULT
        )
        self.assertEqual(
            o.system_alerts({"throttled": {"throttled_now": True}})[0]["level"], o.WARN
        )
        self.assertEqual(
            o.system_alerts({"disks": [{"mount": "/", "used_percent": 91}]})[0]["id"], "disk"
        )
        self.assertEqual(o.system_alerts({"memory": {"used_percent": 95}})[0]["id"], "memory")
        self.assertEqual(
            o.system_alerts(
                {"disks": [{"mount": "/", "used_percent": 50}], "memory": {"used_percent": 50}}
            ),
            [],
        )


class BuildTests(unittest.TestCase):
    def test_rows_in_a_fixed_order_and_faults_lead_the_alerts(self):
        built = o.build(
            system={"soc_celsius": 85},
            halow={"present": False, "driver_loaded": False},
            link={"present": True, "carrier": False},
            wifi={
                "present": True,
                "link": {"connected": True, "ssid": "x", "signal_dbm": -50},
                "ipv4": ["a/24"],
            },
            rtk={"connected": True, "fix": {"quality": 5}, "fix_age_s": 0.2},
            imu={"ok": True, "data": {"reading": {"roll": 0, "pitch": 0}, "last_read_age_s": 0.01}},
            camera={"ok": True, "data": {"is_active": True}},
            detectors={"ok": False, "status": 404, "available": False, "error": "gone"},
            health={"ok": True, "data": {"overall_status": "healthy"}},
        )
        self.assertEqual(
            [r["id"] for r in built["rows"]],
            ["halow", "link", "wifi", "gnss", "imu", "camera", "detectors", "backend"],
        )
        self.assertEqual(
            [a["id"] for a in built["alerts"]], ["link", "gnss", "soc"]
        )  # fault first, then warnings
        self.assertEqual({r["level"] for r in built["rows"] if r["id"] == "halow"}, {o.ABSENT})


if __name__ == "__main__":
    unittest.main()
