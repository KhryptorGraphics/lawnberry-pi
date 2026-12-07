import unittest

from netpanel import ap


def _primaries(width: int, channel: int) -> tuple[int, int]:
    """(1 MHz primary, 2 MHz primary) as hostapd_s1g derives them from the index."""
    index = ap._halow_primary_index(width, channel)
    return channel - (width - 1) + 2 * index, channel - (width - 2) + 4 * (index // 2)


class HalowPrimaryChannelTest(unittest.TestCase):
    def test_outermost_8mhz_channels_keep_primaries_at_the_outer_edges(self):
        # 904-912 MHz: primary at the bottom (1 MHz ch 5, 2 MHz ch 6).
        self.assertEqual(ap._halow_primary_index(8, 12), 0)
        # 920-928 MHz: as high as possible without the flagged ch 50/51.
        self.assertEqual(ap._halow_primary_index(8, 44), 5)
        self.assertEqual(_primaries(8, 44), (47, 46))

    def test_no_offered_channel_puts_its_primary_on_a_flagged_edge_channel(self):
        for width, channels in ap.HALOW_CHANNELS.items():
            for channel in channels:
                one, two = _primaries(width, channel)
                self.assertLess(abs(one - channel), width, (width, channel))
                self.assertNotIn(one, ap.HALOW_EDGE_CHANNELS[1], (width, channel))
                if width >= 2:
                    self.assertNotIn(two, ap.HALOW_EDGE_CHANNELS[2], (width, channel))


if __name__ == "__main__":
    unittest.main()
