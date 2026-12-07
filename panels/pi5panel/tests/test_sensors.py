"""The IMU, Vision and Mower tabs: what the backend reports, trimmed, and honest when it does not answer."""

import base64
import unittest

from fakes import FakeBackend, backend_fixture, fixture_bytes

from pi5panel import sensors
from pi5panel.backend import Backend
from pi5panel.errors import UnavailableError


class TrimTests(unittest.TestCase):
    def test_trim_imu_keeps_the_reading_and_drops_the_rest(self):
        trimmed = sensors.trim_imu(backend_fixture("imu.json"))
        self.assertTrue(trimmed["running"])
        self.assertIn("roll", trimmed["reading"])
        self.assertNotIn("gyro_x", trimmed["reading"])

    def test_trim_imu_without_a_reading(self):
        self.assertIsNone(sensors.trim_imu({"running": False, "last_reading": None})["reading"])
        self.assertIsNone(sensors.trim_imu("nonsense"))

    def test_trim_camera_drops_the_embedded_frame(self):
        raw = backend_fixture("camera-status.json")
        trimmed = sensors.trim_camera(raw)
        self.assertNotIn("data", trimmed["frame"])
        self.assertLess(len(str(trimmed)), 2000)
        self.assertIn("current_fps", trimmed["statistics"])

    def test_trim_tractor_and_health(self):
        tractor = sensors.trim_tractor(backend_fixture("tractor.json"))
        self.assertIn("emergency_stop_active", tractor)
        self.assertNotIn("left_lever", tractor)  # no control surfaces in a read-only tab
        health = sensors.trim_health(backend_fixture("health.json"))
        self.assertEqual(health["overall_status"], "critical")
        self.assertIn("components", health["sensor_health"])
        self.assertIsNone(sensors.trim_tractor(None))
        self.assertIsNone(sensors.trim_health([]))


class SensorsTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeBackend()
        self.backend = Backend(
            "http://b", fetch=self.fake, wall=lambda: 10.0, monotonic=lambda: 0.0
        )
        self.sensors = sensors.Sensors(self.backend, wall=lambda: 10.0)

    def test_imu(self):
        data = self.sensors.imu()
        self.assertTrue(data["imu"]["ok"])
        self.assertTrue(data["tilt"]["ok"])
        self.assertEqual(data["read_at"], 10.0)

    def test_imu_with_the_backend_down(self):
        self.fake.down = True
        data = self.sensors.imu()
        self.assertFalse(data["imu"]["ok"])
        self.assertIsNone(data["imu"]["data"])
        self.assertIn("does not answer", data["imu"]["error"])

    def test_vision_with_detectors(self):
        data = self.sensors.vision()
        self.assertTrue(data["camera"]["ok"])
        ids = [d["id"] for d in data["detectors"]["data"]["detectors"]]
        self.assertEqual(ids, ["hailo", "alta_npu"])
        self.assertTrue(data["detectors"]["available"])

    def test_the_missing_detectors_route_is_reported_in_the_panels_words(self):
        self.fake.statuses["/api/v2/ai/detectors"] = 404
        detectors = self.sensors.vision()["detectors"]
        self.assertFalse(detectors["available"])
        self.assertEqual(detectors["error"], "detectors route not available on this backend")
        self.assertEqual(detectors["status"], 404)
        self.assertIsNone(detectors["data"])

    def test_a_detectors_error_other_than_404_is_not_called_missing(self):
        self.fake.statuses["/api/v2/ai/detectors"] = 500
        detectors = self.sensors.vision()["detectors"]
        self.assertFalse(detectors["available"])
        self.assertIn("500", detectors["error"])

    def test_mower_is_read_only_and_trimmed(self):
        data = self.sensors.mower()
        self.assertEqual(set(data), {"health", "sensors", "tractor", "controllers", "read_at"})
        self.assertEqual(data["health"]["data"]["overall_status"], "critical")
        self.assertIn("estop_latched", data["controllers"]["data"])
        self.assertIn("state", data["controllers"]["data"]["failover"])

    def test_mower_when_one_route_fails_keeps_the_others(self):
        self.fake.statuses["/api/v2/tractor/state"] = 500
        data = self.sensors.mower()
        self.assertFalse(data["tractor"]["ok"])
        self.assertTrue(data["health"]["ok"])

    def test_frame(self):
        body, headers = self.sensors.frame()
        self.assertEqual(body, fixture_bytes("frame.jpg"))
        self.assertEqual(headers["X-Frame-Id"], "frame_000381")
        self.assertEqual(headers["X-Frame-Width"], "640")

    def test_frame_failures_are_unavailable_errors_with_a_reason(self):
        self.fake.down = True
        with self.assertRaises(UnavailableError) as raised:
            self.sensors.frame()
        self.assertIn("does not answer", str(raised.exception))
        fake = FakeBackend()
        fake.statuses["/api/v2/camera/frame"] = 503
        local = sensors.Sensors(Backend("http://b", fetch=fake, monotonic=lambda: 0.0))
        with self.assertRaises(UnavailableError) as raised:
            local.frame()
        self.assertIn("503", str(raised.exception))

    def test_frame_payload_checks(self):
        def frame_with(data=None, fmt="jpeg"):
            fake = FakeBackend()
            fake.overrides["/api/v2/camera/frame"] = {
                "data": {"metadata": {"format": fmt}, "data": data}
            }
            return sensors.Sensors(Backend("http://b", fetch=fake, monotonic=lambda: 0.0))

        with self.assertRaises(UnavailableError):
            frame_with(None).frame()
        with self.assertRaises(UnavailableError) as raised:
            frame_with("@@@not base64@@@").frame()
        self.assertIn("base64", str(raised.exception))
        with self.assertRaises(UnavailableError) as raised:
            frame_with(base64.b64encode(b"GIF89a....").decode()).frame()
        self.assertIn("not a JPEG", str(raised.exception))
        with self.assertRaises(UnavailableError) as raised:
            frame_with(base64.b64encode(b"\xff\xd8\xff").decode(), fmt="png").frame()
        self.assertIn("png", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
