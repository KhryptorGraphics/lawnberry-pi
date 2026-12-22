import math
import random
import unittest

from alta_imu import imu_math as m
from alta_imu.sampler import gyro_bias_after, humidity_from, level_after


def rot_x(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[1, 0, 0], [0, c, -s], [0, s, c]]


def rot_y(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[c, 0, s], [0, 1, 0], [-s, 0, c]]


def rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]]


def body(world_vector, attitude):
    """A world-fixed vector as seen in a body turned by `attitude`."""
    return m.mat_vec(m.transpose(attitude), world_vector)


# World frame: x = magnetic north, y = west, z = up (right-handed). Field
# pointing north and down at 60 degrees inclination, 50 uT.
FIELD = (50 * math.cos(math.radians(60)), 0.0, -50 * math.sin(math.radians(60)))
UP = (0.0, 0.0, 1.0)


def slot(gyro, accel):
    return b"".join(int(v).to_bytes(2, "little", signed=True) for v in (*gyro, *accel))


class ConversionTest(unittest.TestCase):
    def test_fifo_slot_scales(self):
        a, g = m.convert_slot(slot((114, -229, 0), (16393, 0, -8197)), 2, 245)
        self.assertAlmostEqual(a[0], 1.0, places=3)  # 16393 * 0.061 mg
        self.assertAlmostEqual(a[2], -0.5, places=3)
        self.assertAlmostEqual(g[0], 0.99750, places=4)  # 114 * 8.75 mdps
        self.assertAlmostEqual(g[1], -2.00375, places=4)
        a, g = m.convert_slot(slot((1000, 0, 0), (1366, 0, 0)), 16, 2000)
        self.assertAlmostEqual(a[0], 1.0, places=2)  # 1366 * 0.732 mg
        self.assertAlmostEqual(g[0], 70.0)  # 1000 * 70 mdps
        a, _ = m.convert_slot(slot((0, 0, 0), (4098, 0, 0)), 8, 500)
        self.assertAlmostEqual(a[0], 1.0, places=3)  # 4098 * 0.244 mg
        self.assertAlmostEqual(
            m.convert_slot(slot((0, 0, 0), (8197, 0, 0)), 4, 245)[0][0], 1.0, places=3
        )

    def test_magnetometer_axes_and_scale(self):
        self.assertEqual(m.mag_to_body((1000, 1000, 1000)), (14.0, -14.0, -14.0))

    def test_little_endian(self):
        self.assertEqual(m.le16(bytes([0xFF, 0xFF, 0x00, 0x80, 0x34, 0x12])), [-1, -32768, 0x1234])


class OrientationTest(unittest.TestCase):
    def test_accel_angles_follow_the_rotation(self):
        for roll in (-60, -10, 0, 25, 80):
            r, p = m.accel_angles(body(UP, rot_x(roll)))
            self.assertAlmostEqual(r, roll, places=6)
            self.assertAlmostEqual(p, 0, places=6)
        for pitch in (-45, 15, 70):
            r, p = m.accel_angles(body(UP, rot_y(pitch)))
            self.assertAlmostEqual((r, p)[1], pitch, places=6)

    def test_heading_flat_and_tilted(self):
        for heading in (0, 45, 90, 180, 270, 359):
            # Clockwise seen from above (towards east) = negative rotation about up.
            yaw = rot_z(-heading)
            self.assertAlmostEqual(
                m.tilt_heading(body(UP, yaw), body(FIELD, yaw)), heading % 360, places=6
            )
            for tilt in (rot_x(25), rot_y(-30), m.mat_mul(rot_x(15), rot_y(20))):
                attitude = m.mat_mul(yaw, tilt)
                got = m.tilt_heading(body(UP, attitude), body(FIELD, attitude))
                forward = m.mat_vec(attitude, (1, 0, 0))  # where body X points in the world
                want = math.degrees(math.atan2(-forward[1], forward[0])) % 360
                self.assertAlmostEqual((got - want + 180) % 360 - 180, 0, places=6)

    def test_heading_degenerate(self):
        self.assertIsNone(m.tilt_heading((0, 0, 0), FIELD))
        self.assertIsNone(m.tilt_heading(UP, (0, 0, -40)))  # field straight down

    def test_complementary_filter_rejects_noise_and_tracks_rotation(self):
        filt = m.ComplementaryFilter(1.0)
        rng = random.Random(1)
        dt = 1 / 119
        roll = 0.0
        for _ in range(119 * 5):  # roll at 10 deg/s for 5 s with noisy accel
            roll += 10 * dt
            a = body(UP, rot_x(roll))
            noisy = (
                a[0] + rng.gauss(0, 0.05),
                a[1] + rng.gauss(0, 0.05),
                a[2] + rng.gauss(0, 0.05),
            )
            r, p = filt.update(noisy, (10.0, 0.0, 0.0), dt)
        self.assertAlmostEqual(r, roll, delta=1.0)
        self.assertAlmostEqual(p, 0, delta=1.0)

    def test_complementary_filter_bounds_gyro_bias(self):
        filt = m.ComplementaryFilter(1.0)
        for _ in range(119 * 30):
            r, _ = filt.update(UP, (2.0, 0.0, 0.0), 1 / 119)
        self.assertAlmostEqual(r, 2.0, delta=0.1)  # steady error = bias * tau, not drift

    def test_complementary_filter_wraps_at_180(self):
        filt = m.ComplementaryFilter(1.0)
        filt.update(body(UP, rot_x(179)), (0, 0, 0), 0.01)
        r, _ = filt.update(body(UP, rot_x(-179)), (200.0, 0, 0), 0.01)
        self.assertGreater(abs(r), 178)


class CalibrationMathTest(unittest.TestCase):
    def test_rotation_between(self):
        for a in ((0.1, -0.2, 0.97), (1, 0, 0), (0, 0, -1), (0.3, 0.4, -0.2)):
            r = m.rotation_between(a, (0, 0, 1))
            v = m.mat_vec(r, a)
            self.assertAlmostEqual(v[2], m.norm(a), places=9)
            self.assertAlmostEqual(abs(v[0]) + abs(v[1]), 0, places=9)

    def test_level_makes_the_mounting_tilt_read_zero(self):
        mounted = body(UP, m.mat_mul(rot_x(4), rot_y(-3)))
        level = level_after(mounted, m.IDENTITY)
        r, p = m.accel_angles(m.mat_vec(level, mounted))
        self.assertAlmostEqual(r, 0, places=9)
        self.assertAlmostEqual(p, 0, places=9)
        # Applied again on top of an existing level (re-levelling after moving the HAT).
        again = level_after(m.mat_vec(level, body(UP, rot_x(2))), level)
        self.assertAlmostEqual(m.accel_angles(m.mat_vec(again, body(UP, rot_x(2))))[0], 0, places=9)

    def test_gyro_bias_with_and_without_level(self):
        raw_bias = (3.6, 4.4, -2.0)
        self.assertEqual(gyro_bias_after(raw_bias, m.IDENTITY, [0, 0, 0]), list(raw_bias))
        level = rot_x(10)
        old = [1.0, 1.0, 1.0]
        processed = m.mat_vec(level, [raw_bias[i] - old[i] for i in range(3)])
        for got, want in zip(gyro_bias_after(processed, level, old), raw_bias, strict=True):
            self.assertAlmostEqual(got, want, places=9)

    def _sphere(self, offset, radii, n=600, planar=False, noise=0.0, seed=2):
        rng = random.Random(seed)
        points = []
        for i in range(n):
            if planar:
                theta, z = 2 * math.pi * i / n, -40.0
                v = (math.cos(theta), math.sin(theta), 0)
                points.append(
                    (
                        offset[0] + radii[0] * v[0] + rng.gauss(0, noise),
                        offset[1] + radii[1] * v[1] + rng.gauss(0, noise),
                        offset[2] + z + rng.gauss(0, noise),
                    )
                )
            else:
                z = 2 * rng.random() - 1
                phi = 2 * math.pi * rng.random()
                v = (math.sqrt(1 - z * z) * math.cos(phi), math.sqrt(1 - z * z) * math.sin(phi), z)
                points.append(
                    tuple(offset[k] + radii[k] * v[k] + rng.gauss(0, noise) for k in range(3))
                )
        return points

    def test_3d_hard_and_soft_iron(self):
        fit = m.fit_magnetometer(self._sphere((55.0, -12.0, 8.0), (48.0, 52.0, 50.0), noise=0.3))
        self.assertEqual(fit["mode"], "3d")
        for got, want in zip(fit["offset"], (55.0, -12.0, 8.0), strict=True):
            self.assertAlmostEqual(got, want, delta=0.3)
        self.assertAlmostEqual(fit["scale"][0] / fit["scale"][1], 52 / 48, delta=0.01)
        self.assertAlmostEqual(fit["field_ut"], 50.0, delta=0.5)
        self.assertLess(fit["residual_pct"], 2)
        self.assertGreater(fit["coverage"], 0.9)

    def test_2d_when_only_turned_flat(self):
        fit = m.fit_magnetometer(
            self._sphere((72.0, 20.0, 0.0), (25.0, 23.0, 1.0), planar=True, noise=0.2)
        )
        self.assertEqual(fit["mode"], "2d")
        self.assertAlmostEqual(fit["offset"][0], 72.0, delta=0.3)
        self.assertAlmostEqual(fit["offset"][1], 20.0, delta=0.3)
        self.assertEqual((fit["offset"][2], fit["scale"][2]), (0.0, 1.0))
        self.assertAlmostEqual(fit["coverage"], 1.0)

    def test_refuses_too_little_rotation(self):
        with self.assertRaises(ValueError):
            m.fit_magnetometer([(70.0 + i * 0.001, 20.0, 17.0) for i in range(200)])
        with self.assertRaises(ValueError):
            m.fit_magnetometer(self._sphere((0, 0, 0), (50, 50, 50), n=10))

    def test_calibrated_heading_is_right_again(self):
        offset, radii = (60.0, -30.0, 10.0), (1.1, 0.9, 1.0)

        def distort(v):
            return tuple(v[i] * radii[i] + offset[i] for i in range(3))

        points = []
        rng = random.Random(4)
        for _ in range(800):
            att = m.mat_mul(
                rot_z(rng.uniform(0, 360)),
                m.mat_mul(rot_x(rng.uniform(-90, 90)), rot_y(rng.uniform(-90, 90))),
            )
            points.append(distort(body(FIELD, att)))
        fit = m.fit_magnetometer(points)
        yaw = rot_z(-120)
        raw = distort(body(FIELD, yaw))
        heading = m.tilt_heading(
            body(UP, yaw), m.apply_mag_calibration(raw, fit["offset"], fit["scale"])
        )
        self.assertAlmostEqual(heading, 120, delta=1.0)


class VibrationTest(unittest.TestCase):
    def test_sine_rms_peak_crest(self):
        rate, n = 119.0, 1190
        x = [0.2 * math.sin(2 * math.pi * 7 * i / rate) for i in range(n)]
        result = m.vibration([x, [0.0] * n, [1.0] * n])
        self.assertAlmostEqual(result["x"]["rms_g"], 0.2 / math.sqrt(2), delta=0.002)
        self.assertAlmostEqual(result["x"]["peak_g"], 0.2, delta=0.002)
        self.assertAlmostEqual(result["x"]["crest"], math.sqrt(2), delta=0.02)
        self.assertEqual(result["y"]["rms_g"], 0)
        self.assertIsNone(result["y"]["crest"])
        self.assertAlmostEqual(result["z"]["peak_g"], 0)  # constant gravity is not vibration

    def test_knock_has_a_high_crest_factor(self):
        values = [0.0] * 1000
        values[500] = 2.0
        self.assertGreater(m.vibration([values, values, values])["x"]["crest"], 20)

    def test_too_few_samples(self):
        self.assertEqual(m.vibration([[1.0], [0.0], [0.0]]), {"samples": 1})


class FftTest(unittest.TestCase):
    def test_fft_against_direct_dft(self):
        rng = random.Random(3)
        values = [complex(rng.uniform(-1, 1), 0) for _ in range(64)]
        fast = m.fft(values)
        for k in (0, 1, 7, 31, 63):
            direct = sum(
                values[n]
                * complex(math.cos(-2 * math.pi * k * n / 64), math.sin(-2 * math.pi * k * n / 64))
                for n in range(64)
            )
            self.assertAlmostEqual(abs(fast[k] - direct), 0, places=9)
        with self.assertRaises(ValueError):
            m.fft([0j] * 48)

    def test_dominant_frequency_and_amplitude(self):
        rate = 119.0
        signal = [
            1.0
            + 0.05 * math.sin(2 * math.pi * 23.4 * i / rate)
            + 0.01 * math.sin(2 * math.pi * 5 * i / rate)
            for i in range(1500)
        ]
        result = m.spectrum(signal, rate)
        self.assertEqual(result["n"], 1024)
        self.assertAlmostEqual(result["peak"]["hz"], 23.4, delta=result["resolution_hz"] / 2)
        self.assertAlmostEqual(
            result["peak"]["amplitude_g"], 0.05, delta=0.008
        )  # Hann scalloping < 16 %
        self.assertEqual(len(result["amplitudes_g"]), 513)

    def test_slow_tilt_is_not_the_peak(self):
        rate = 119.0
        signal = [
            0.3 * math.sin(2 * math.pi * 0.2 * i / rate)
            + 0.02 * math.sin(2 * math.pi * 12 * i / rate)
            for i in range(1024)
        ]
        self.assertAlmostEqual(m.spectrum(signal, rate)["peak"]["hz"], 12, delta=0.2)

    def test_short_input(self):
        self.assertIsNone(m.spectrum([1.0] * 10, 119))

    def test_downsample_keeps_peaks(self):
        values = [0.0] * 513
        values[300] = 5.0
        small = m.downsample_max(values, 64)
        self.assertEqual(len(small), 64)
        self.assertEqual(max(small), 5.0)


class EventTest(unittest.TestCase):
    def test_shock_burst_is_one_event_with_its_peak(self):
        detector = m.EventDetector(shock_g=1.0, tilt_deg=25)
        events = []
        for i, az in enumerate([1.0, 2.5, 3.2, 1.8, 1.0, 1.0]):
            events += detector.feed(i * 0.01, (0, 0, az), 0, 0)
        self.assertEqual(len(events), 1)
        self.assertEqual((events[0]["kind"], events[0]["value"]), ("shock", 2.2))
        events += detector.feed(1.0, (0, 0, 2.6), 0, 0)  # after the hold-off: a new event
        self.assertEqual(len(events), 2)
        self.assertEqual(detector.feed(1.1, (0, 0, -0.1), 0, 0), [])  # 1.1 g dynamic, but merged

    def test_tilt_start_and_end_with_hysteresis(self):
        detector = m.EventDetector(shock_g=5, tilt_deg=20)
        kinds = []
        for t, roll in enumerate([0, 19, 21, 30, 19, 18.5, 17.9, 10]):
            kinds += [(e["kind"], e["value"]) for e in detector.feed(t, (0, 0, 1), roll, 0)]
        self.assertEqual(kinds, [("tilt", 21), ("tilt-end", 30)])


class HumidityTest(unittest.TestCase):
    def test_hts221_interpolation(self):
        # H0 20 %, H1 80 % at outputs 0 / 6000; T0 10 C, T1 30 C at outputs 0 / 1000
        cal = bytes([40, 160, 80, 240, 0, 0, 0, 0, 0, 0, 0x70, 0x17, 0, 0, 0xE8, 0x03])
        out = (3000).to_bytes(2, "little", signed=True) + (500).to_bytes(2, "little", signed=True)
        self.assertEqual(humidity_from(cal, out), {"humidity_pct": 50.0, "humid_temp_c": 20.0})
        out = (9000).to_bytes(2, "little", signed=True) + (500).to_bytes(2, "little", signed=True)
        self.assertEqual(humidity_from(cal, out)["humidity_pct"], 100.0)  # clamped


if __name__ == "__main__":
    unittest.main()
