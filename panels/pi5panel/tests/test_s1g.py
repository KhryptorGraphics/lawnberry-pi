"""The US S1G (HaLow) channel plan as the Morse driver exposes it."""

import unittest

from pi5panel import s1g


class S1gTests(unittest.TestCase):
    def test_alias_frequency_to_channel(self):
        self.assertEqual(
            s1g.from_alias_mhz(5640), {"channel": 35, "mhz": 919.5, "bw_mhz": 1, "alias_mhz": 5640}
        )

    def test_unknown_or_missing_alias(self):
        for value in (None, 0, 2412, 5001):
            self.assertIsNone(s1g.from_alias_mhz(value))

    def test_operating_channel_by_centre_and_width(self):
        found = s1g.from_operating(916.0, 8)
        self.assertEqual((found["channel"], found["bw_mhz"], found["alias_mhz"]), (28, 8, 5570))
        self.assertEqual(s1g.from_operating(916, 8.0)["channel"], 28)

    def test_operating_channel_needs_both_matching(self):
        self.assertIsNone(s1g.from_operating(916.0, 4))
        self.assertIsNone(s1g.from_operating(None, 8))
        self.assertIsNone(s1g.from_operating(916.0, None))

    def test_operating_channel_from_the_vht_operation_element(self):
        # element 192, length 5: width 0, first centre index 114 (alias channel 114 -> 5570 MHz)
        ies = bytes([0x00, 0x00]) + bytes([192, 5, 0x00, 114, 0, 0, 0])
        self.assertEqual(s1g.operating_channel(ies)["channel"], 28)

    def test_operating_channel_skips_other_elements_and_survives_truncation(self):
        ies = bytes([0, 3, 65, 66, 67]) + bytes([192, 5, 0x00, 114, 0, 0, 0])
        self.assertEqual(s1g.operating_channel(ies)["channel"], 28)
        self.assertIsNone(s1g.operating_channel(b""))
        self.assertIsNone(s1g.operating_channel(bytes([192, 9, 0x00])))

    def test_every_channel_has_a_unique_alias(self):
        aliases = [alias for _, _, alias in s1g.CHANNELS.values()]
        self.assertEqual(len(aliases), len(set(aliases)))


if __name__ == "__main__":
    unittest.main()
