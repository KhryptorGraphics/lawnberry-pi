"""WGS84 geodesy used for baselines and scatter; the coordinates here are invented."""

import math
import unittest

from pi5panel import geo

POINT = (12.0, 34.0, 100.0)  # not a real place the mower works


class GeoTests(unittest.TestCase):
    def test_ecef_round_trip(self):
        for lat, lon, height in ((12.0, 34.0, 100.0), (-45.5, 170.25, 2.0), (89.0, -120.0, 3000.0)):
            back = geo.ecef_to_geodetic(*geo.geodetic_to_ecef(lat, lon, height))
            self.assertAlmostEqual(back[0], lat, places=7)
            self.assertAlmostEqual(back[1], lon, places=7)
            self.assertAlmostEqual(back[2], height, places=3)

    def test_the_equator_prime_meridian_is_one_earth_radius_away(self):
        x, y, z = geo.geodetic_to_ecef(0.0, 0.0, 0.0)
        self.assertAlmostEqual(x, geo.A, places=3)
        self.assertAlmostEqual(y, 0.0, places=6)
        self.assertAlmostEqual(z, 0.0, places=6)

    def test_distance_between_points_a_known_offset_apart(self):
        north, east = geo.metres_per_degree(POINT[0], POINT[2])
        other = (POINT[0] + 100 / north, POINT[1] + 100 / east, POINT[2])
        self.assertAlmostEqual(geo.distance(POINT, other), math.hypot(100, 100), delta=0.05)
        self.assertEqual(geo.distance(POINT, POINT), 0.0)

    def test_enu_of_a_point_east_and_north_and_up(self):
        north, east = geo.metres_per_degree(POINT[0], POINT[2])
        other = (POINT[0] + 30 / north, POINT[1] + 40 / east, POINT[2] + 5)
        e, n, u = geo.enu(POINT, other)
        self.assertAlmostEqual(e, 40, delta=0.05)
        self.assertAlmostEqual(n, 30, delta=0.05)
        self.assertAlmostEqual(u, 5, delta=0.05)

    def test_enu_conversion_round_trip(self):
        d = (12.3, -4.5, 6.7)
        back = geo.enu_to_ecef(POINT[0], POINT[1], geo.ecef_to_enu(POINT[0], POINT[1], d))
        for a, b in zip(back, d, strict=True):
            self.assertAlmostEqual(a, b, places=9)

    def test_metres_per_degree_shrinks_with_latitude(self):
        _, east_equator = geo.metres_per_degree(0.0, 0.0)
        _, east_60 = geo.metres_per_degree(60.0, 0.0)
        self.assertAlmostEqual(east_60 / east_equator, 0.5, delta=0.01)


if __name__ == "__main__":
    unittest.main()
