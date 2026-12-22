import json
import math
import os
import stat
import tempfile
import threading
import time
import unittest

from alta_imu import imu_math as m
from alta_imu.errors import ImuError, ValidationError
from alta_imu.sampler import BUFFER_SECONDS, DEFAULTS, Ring, SenseHat, check_still, validate_config
from tests.unit.alta_imu_fakes import FakeClock, FakeSenseHatBus

FLAT = ((0, 0, 0), (0, 0, 16393))  # still, 1 g on z at +-2 g


class SamplerCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "imu.json")
        self.bus = FakeSenseHatBus()
        self.clock = FakeClock(100.0)
        self.wall = FakeClock(1_800_000_000.0)
        self.hat = SenseHat(
            open_bus=lambda: self.bus, settings_path=self.path, wall=self.wall, monotonic=self.clock
        )

    def run_for(self, seconds, gyro=(0, 0, 0), accel=(0, 0, 16393), step=0.1):
        """Feed `seconds` of identical samples at the configured rate, draining every `step` s."""
        odr = self.hat.config["odr"]
        fed = 0.0
        while fed < seconds - 1e-9:
            self.owed = getattr(self, "owed", 0.0) + odr * step
            count = int(self.owed + 1e-9)
            self.owed -= count
            self.bus.push(gyro, accel, count=count)
            self.clock.now += step
            self.wall.now += step
            fed += step
            self.hat.step()


class SamplerTest(SamplerCase):
    def test_configuration_writes_only_the_sensors(self):
        self.hat.step()
        self.assertEqual(self.hat.state, "running")
        writes = {(a, r): v for a, r, v in self.bus.writes}
        self.assertEqual(writes[(0x6A, 0x10)], 0b011 << 5)  # 119 Hz, 245 dps
        self.assertEqual(writes[(0x6A, 0x20)], 0b011 << 5)  # 119 Hz, 2 g
        self.assertEqual(writes[(0x6A, 0x23)], 0x02)  # FIFO on
        self.assertEqual(writes[(0x6A, 0x2E)], 0xC0)  # continuous
        self.assertEqual(writes[(0x1C, 0x22)], 0x00)  # magnetometer continuous
        self.assertEqual(writes[(0x5C, 0x20)], 0x94)
        self.assertEqual(writes[(0x5F, 0x20)], 0x85)
        self.assertNotIn(0x46, self.bus.addressed)  # LED controller: never touched
        self.assertEqual({a for a, _, _ in self.bus.writes}, {0x6A, 0x1C, 0x5C, 0x5F})

    def test_samples_rate_and_environment(self):
        self.run_for(6)
        status = self.hat.status()
        self.assertEqual(status["rate"]["samples"], 714)  # 6 s at 119 Hz
        self.assertAlmostEqual(status["rate"]["measured_hz"], 119, delta=0.5)
        self.assertEqual((status["rate"]["dropped"], status["rate"]["fifo_overruns"]), (0, 0))
        latest = status["latest"]
        self.assertAlmostEqual(latest["accel_g"][2], 1.0, places=3)
        self.assertAlmostEqual(latest["accel_ms2"][2], 9.807, places=2)
        self.assertEqual((latest["roll_deg"], latest["pitch_deg"]), (0.0, -0.0))
        self.assertEqual(latest["mag_raw_ut"], [72.14, 20.79, 17.53])  # (x, -y, -z) * 0.014
        self.assertIsNotNone(latest["heading_deg"])
        self.assertEqual(status["heading_state"]["level"], "warn")  # not calibrated
        env = status["env"]
        self.assertEqual(
            (env["imu_temp_c"], env["pressure_hpa"], env["baro_temp_c"]), (30.0, 1013.0, 42.5)
        )
        self.assertEqual((env["humidity_pct"], env["humid_temp_c"]), (50.0, 20.0))

    def test_fifo_overrun_counts_dropped_samples(self):
        self.run_for(1)
        self.bus.push(*FLAT, count=60)  # 0.5 s worth arrives in the FIFO, but only 32 fit
        self.clock.now += 0.5
        self.wall.now += 0.5
        self.hat.step()
        rate = self.hat.status()["rate"]
        self.assertEqual(rate["fifo_overruns"], 1)
        self.assertEqual(rate["dropped"], round(0.5 * 119) - 32)

    def test_chart_rows_are_thinned_and_incremental(self):
        self.run_for(10)
        first = self.hat.samples(0, 25, 4)
        self.assertEqual(first["stride"], 5)
        self.assertAlmostEqual(len(first["rows"]), 4 * 119 / 5, delta=2)
        self.assertEqual(len(first["rows"][0]), 10)
        self.run_for(1)
        more = self.hat.samples(first["seq"], 25, 60)
        self.assertAlmostEqual(len(more["rows"]), 119 / 5, delta=1)
        self.assertGreater(more["rows"][0][0], first["rows"][-1][0])
        with self.assertRaises(ValidationError):
            self.hat.samples("x", 25, 10)

    def test_csv(self):
        self.run_for(3)
        lines = self.hat.csv(2).decode().splitlines()
        self.assertEqual(lines[0].split(",")[:4], ["time_unix_s", "ax_g", "ay_g", "az_g"])
        self.assertAlmostEqual(len(lines) - 1, 239, delta=1)
        self.assertEqual(lines[-1].split(",")[3], "0.99997")  # 16393 * 0.061 mg
        for bad in ("0", "61", "x", None):
            with self.assertRaises(ValidationError):
                self.hat.csv(bad)

    def test_vibration_and_spectrum_from_the_buffer(self):
        odr = 119
        for i in range(odr * 10):
            az = 16393 + int(1639 * math.sin(2 * math.pi * 15 * i / odr))  # 0.1 g at 15 Hz
            self.bus.push((0, 0, 0), (0, 0, az))
            if len(self.bus.fifo) >= 12:
                self.clock.now += 0.1
                self.wall.now += 0.1
                self.hat.step()
        result = self.hat.analysis()
        self.assertAlmostEqual(result["window_10s"]["z"]["rms_g"], 0.1 / math.sqrt(2), delta=0.003)
        self.assertAlmostEqual(result["window_1s"]["z"]["crest"], math.sqrt(2), delta=0.1)
        self.assertAlmostEqual(result["spectrum"]["peak"]["hz"], 15, delta=0.15)
        self.assertEqual(result["spectrum"]["nyquist_hz"], 59.5)

    def test_shock_and_tilt_events(self):
        self.run_for(1)
        self.bus.push((0, 0, 0), (25000, 25000, 25000))  # |a| 2.6 g knock (+-2 g per axis)
        self.run_for(2)
        tilted = (
            0,
            int(16393 * math.sin(math.radians(40))),
            int(16393 * math.cos(math.radians(40))),
        )
        self.run_for(10, accel=tilted)
        kinds = [e["kind"] for e in self.hat.status()["events"]]
        self.assertEqual(kinds, ["tilt", "shock"])
        self.hat.clear_events()
        self.assertEqual(self.hat.status()["events"], [])

    def test_configure_changes_rate_and_persists(self):
        self.run_for(1)
        result = self.hat.configure(
            {"accel_range": 8, "gyro_range": 2000, "odr": 238, "shock_g": 2.5, "tilt_deg": 30}
        )
        self.assertEqual(result["config"]["odr"], 238)
        writes = [(a, r, v) for a, r, v in self.bus.writes if a == 0x6A and r in (0x10, 0x20)][-2:]
        self.assertEqual(
            writes, [(0x6A, 0x10, 0b100 << 5 | 0b11 << 3), (0x6A, 0x20, 0b100 << 5 | 0b11 << 3)]
        )
        self.assertEqual(self.hat.ring.capacity, 238 * BUFFER_SECONDS + 1)  # new rate: fresh buffer
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)
        with open(self.path) as handle:
            self.assertEqual(json.load(handle)["config"]["accel_range"], 8)
        self.run_for(1, accel=(0, 0, 4098))  # 1 g at 0.244 mg/LSB
        self.assertAlmostEqual(self.hat.status()["latest"]["accel_g"][2], 1.0, places=3)
        again = SenseHat(open_bus=lambda: self.bus, settings_path=self.path)
        self.assertEqual((again.config["odr"], again.config["shock_g"]), (238, 2.5))

    def test_config_validation(self):
        for bad in (
            {"accel_range": 3},
            {"gyro_range": 1000},
            {"odr": 952},
            {"odr": True},
            {"shock_g": 0},
            {"tilt_deg": 95},
            {"filter_tau_s": "1"},
            "odr",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                validate_config(bad, DEFAULTS)
        self.assertEqual(validate_config({"odr": 59.5}, DEFAULTS)["odr"], 59.5)

    def test_missing_hat(self):
        hat = SenseHat(open_bus=lambda: FakeSenseHatBus(present=()), settings_path=self.path)
        hat.step()
        self.assertEqual(hat.state, "unavailable")
        self.assertIn("Sense HAT", hat.error)
        self.assertEqual(hat.status()["rate"]["samples"], 0)


class CalibrationFlowTest(SamplerCase):
    """Calibrations wait for fresh samples, so a feeder thread plays the FIFO."""

    def feed(self, gyro, accel, seconds):
        stop = threading.Event()

        def run():
            while not stop.is_set():
                self.bus.push(gyro, accel, count=12)
                self.clock.now += 0.1
                self.wall.now += 0.1
                self.hat.step()
                time.sleep(0.002)

        thread = threading.Thread(target=run)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(stop.set)

    def test_gyro_zero_and_level(self):
        self.hat.step()
        tilted = (int(16393 * math.sin(math.radians(3))), 0, int(16393 * math.cos(math.radians(3))))
        self.feed((411, 503, -233), tilted, 10)  # 3.6 / 4.4 / -2.0 dps of bias
        self.hat.calibrate("gyro", seconds=0.5)
        bias = self.hat.calibration["gyro_bias"]
        self.assertAlmostEqual(bias[0], 411 * 0.00875, places=3)
        self.hat.calibrate("level", seconds=0.5)
        time.sleep(0.05)
        latest = self.hat.status()["latest"]
        self.assertAlmostEqual(latest["accel_pitch_deg"], 0, delta=0.2)
        self.assertAlmostEqual(latest["gyro_dps"][1], 0, delta=0.01)
        with open(self.path) as handle:
            stored = json.load(handle)["calibration"]
        self.assertIsNotNone(stored["gyro_at"])
        self.assertIsNotNone(stored["level_at"])
        self.hat.calibrate("clear_level")
        self.assertEqual(self.hat.calibration["level"], m.IDENTITY)

    def test_moving_sensor_is_refused(self):
        with self.assertRaises(ValidationError):
            check_still([(0, 0, 1.0), (0, 0, 1.2)] * 20, [(0, 0, 0)] * 40)
        with self.assertRaises(ValidationError):
            check_still([(0, 0, 1.0)] * 40, [(0, 0, 0), (20, 0, 0)] * 20)
        check_still([(0, 0, 1.0)] * 40, [(1, 1, 1)] * 40)

    def test_magnetometer_flow(self):
        self.hat.step()
        self.hat.calibrate("mag_start")
        # Turn flat through a full circle: the raw field turns around a hard-iron offset.
        for i in range(400):
            angle = 2 * math.pi * i / 400
            self.bus.mag = (
                int((70 + 25 * math.cos(angle)) / 0.014),
                int(-(20 + 25 * math.sin(angle)) / 0.014),
                1250,
            )
            self.clock.now += 0.03
            self.hat.step()
        status = self.hat.status()["calibration"]["mag_collecting"]
        self.assertGreater(status["points"], 300)
        self.assertEqual(status["planar_coverage"], 1.0)
        result = self.hat.calibrate("mag_finish")
        self.assertIn("2D", result["message"])
        cal = self.hat.calibration["mag"]
        self.assertAlmostEqual(cal["offset"][0], 70, delta=0.5)
        self.assertAlmostEqual(cal["offset"][1], 20, delta=0.5)
        self.assertEqual(self.hat.status()["heading_state"]["level"], "ok")
        self.assertIn("2D", self.hat.status()["heading_state"]["text"])
        with self.assertRaises(ImuError):
            self.hat.calibrate("mag_finish")  # nothing collecting any more

    def test_magnetometer_without_turning_fails(self):
        self.hat.step()
        self.hat.calibrate("mag_start")
        for _ in range(200):
            self.clock.now += 0.03
            self.hat.step()
        with self.assertRaises(ValidationError):
            self.hat.calibrate("mag_finish")
        self.assertIsNotNone(
            self.hat.status()["calibration"]["mag_collecting"]
        )  # still collecting: keep turning


class RingTest(unittest.TestCase):
    def test_wraps_and_finds_times(self):
        ring = Ring(10)
        for i in range(25):
            ring.append((float(i),) + (0.0,) * 11)
        self.assertEqual(ring.first, 15)
        self.assertEqual(ring.seq_after(20.5), 21)
        self.assertEqual(ring.seq_after(0), 15)
        self.assertEqual([r[0] for r in ring.rows(0, 25, 4)], [16.0, 20.0, 24.0])


if __name__ == "__main__":
    unittest.main()
