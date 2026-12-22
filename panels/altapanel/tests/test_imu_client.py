"""The panel talks to lawnberry-imu over the Unix socket; this is that link, end to end.

A real sampler on a fake bus behind the real socket server, with the panel's own
client on the other end: the JSON shapes the page renders are the ones asserted.
"""

import os
import tempfile
import threading
import unittest

from fakes import FakeClock, FakeSenseHatBus

from alta_imu import api
from alta_imu.sampler import SenseHat

from altapanel.imu_client import ImuClient, ImuNotRunning


class ImuSocketCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "api.sock")
        self.bus = FakeSenseHatBus()
        self.clock = FakeClock(100.0)
        self.wall = FakeClock(1_800_000_000.0)
        self.sampler = SenseHat(
            open_bus=lambda: self.bus,
            settings_path=os.path.join(self.dir.name, "imu.json"),
            wall=self.wall,
            monotonic=self.clock,
        )
        for _ in range(30):
            self.bus.push((0, 0, 0), (0, 0, 16393), count=12)
            self.clock.now += 0.1
            self.wall.now += 0.1
            self.sampler.step()
        self.server = api.serve(self.sampler, None, self.path)
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}
        )
        self.thread.start()
        self.addCleanup(self._stop)
        self.client = ImuClient(self.path)

    def _stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_status_carries_what_the_tab_renders(self):
        status = self.client.status()
        self.assertEqual(status["state"], "running")
        self.assertEqual(status["rate"]["samples"], 360)
        self.assertAlmostEqual(status["latest"]["accel_g"][2], 1.0, places=3)
        self.assertIn("tilt", status)
        self.assertIsNone(status["stream"])  # no sender in this test

    def test_analysis_is_served(self):
        analysis = self.client.analysis()
        self.assertEqual(analysis["window_1s"]["samples"], 119)

    def test_samples_are_strided(self):
        body = self.client.samples(0, 10, 2)
        self.assertEqual(body["stride"], 12)
        self.assertEqual(len(body["rows"][0]), 10)

    def test_csv_is_text(self):
        body = self.client.csv(2)
        self.assertTrue(body.startswith(b"time_unix_s,ax_g"))

    def test_a_refused_change_keeps_its_status(self):
        with self.assertRaises(ImuNotRunning) as caught:
            self.client.configure({"odr": 1000})
        self.assertIn("refused", str(caught.exception))

    def test_a_change_applies(self):
        body = self.client.configure({"shock_g": 2.0})
        self.assertEqual(body["config"]["shock_g"], 2.0)

    def test_a_missing_socket_is_not_an_error_for_reading(self):
        client = ImuClient(os.path.join(self.dir.name, "absent.sock"))
        self.assertIsNone(client.status())
        self.assertIsNone(client.analysis())

    def test_a_missing_socket_raises_for_changes(self):
        client = ImuClient(os.path.join(self.dir.name, "absent.sock"))
        for call in (lambda: client.samples(0, 10, 2), lambda: client.csv(2),
                     lambda: client.calibrate("gyro"), lambda: client.clear_events()):
            with self.assertRaises(ImuNotRunning):
                call()

    def test_events_clear(self):
        self.assertEqual(self.client.clear_events(), {"ok": True})
