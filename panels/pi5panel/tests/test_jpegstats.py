"""The mean brightness of a JPEG without an image library, against what an image library measures."""

import json
import os
import unittest

from fakes import FIXTURES, fixture_bytes

from pi5panel import jpegstats
from pi5panel.jpegstats import JpegError, jpeg_stats

# `expected.json` holds, per file, the mean luma Pillow measures after decoding it fully. The
# DC-only mean matches it to within quantisation; a picture whose size is not a multiple of
# its blocks has partial edge blocks that the encoder padded, which move the mean a little.
EXPECTED = json.load(open(os.path.join(FIXTURES, "jpeg", "expected.json")))
PARTIAL_EDGE = {"odd-size-420.jpg"}


def sample(name):
    return fixture_bytes(os.path.join("jpeg", name))


class MeanLumaTests(unittest.TestCase):
    def test_every_baseline_layout_matches_the_full_decode(self):
        for name, expected in EXPECTED.items():
            if expected["mean"] is None or name == "progressive.jpg":
                continue
            stats = jpeg_stats(sample(name))
            tolerance = 2.0 if name in PARTIAL_EDGE else 0.3
            self.assertAlmostEqual(stats.mean_luma, expected["mean"], delta=tolerance, msg=name)
            self.assertEqual((stats.width, stats.height), (expected["width"], expected["height"]))

    def test_the_layouts_are_the_ones_cameras_write(self):
        # 4:4:4, 4:2:2, 4:2:0 (with a partial last MCU row), grey, and restart intervals
        names = {
            "bright-444.jpg",
            "bright-422.jpg",
            "bright-420.jpg",
            "gray.jpg",
            "restart-420.jpg",
        }
        self.assertTrue(names <= set(EXPECTED))
        self.assertIn(b"\xff\xdd", sample("restart-420.jpg"))  # DRI: restart markers are present

    def test_black_reads_zero_and_dark_reads_near_it(self):
        self.assertEqual(jpeg_stats(sample("black.jpg")).mean_luma, 0.0)
        self.assertLess(jpeg_stats(sample("dark-420.jpg")).mean_luma, 12)
        self.assertGreater(jpeg_stats(sample("bright-420.jpg")).mean_luma, 100)

    def test_the_repository_frames(self):
        self.assertAlmostEqual(jpeg_stats(fixture_bytes("frame.jpg")).mean_luma, 97.9, delta=1)
        self.assertLess(jpeg_stats(fixture_bytes("frame-dark.jpg")).mean_luma, 3)

    def test_a_progressive_file_has_a_size_and_no_brightness(self):
        stats = jpeg_stats(sample("progressive.jpg"))
        self.assertEqual((stats.width, stats.height, stats.mean_luma), (96, 72, None))


class RefusalTests(unittest.TestCase):
    def test_not_a_jpeg(self):
        for data in (b"", b"GIF89a", b"\x89PNG\r\n\x1a\n", b"\xff"):
            with self.assertRaises(JpegError, msg=data):
                jpeg_stats(data)

    def test_truncated_files_are_refused_not_guessed(self):
        data = sample("bright-420.jpg")
        for cut in (10, 60, 200, len(data) // 2, len(data) - 400):
            with self.assertRaises(JpegError, msg=cut):
                jpeg_stats(data[:cut])

    def test_a_header_without_a_scan_has_a_size_and_no_brightness(self):
        header = sample("bright-420.jpg")
        stats = jpeg_stats(header[: header.index(b"\xff\xda")])
        self.assertEqual((stats.width, stats.height, stats.mean_luma), (96, 72, None))
        with self.assertRaises(JpegError):  # no frame header at all
            jpeg_stats(header[: header.index(b"\xff\xc0")])

    def test_garbage_picture_data_is_refused(self):
        data = bytearray(sample("bright-444.jpg"))
        start = data.index(b"\xff\xda") + 14
        data[start:-2] = bytes((0xFF, 0x00) * ((len(data) - 2 - start) // 2))
        with self.assertRaises(JpegError):
            jpeg_stats(bytes(data))

    def test_a_scan_that_needs_a_missing_huffman_table(self):
        data = sample("bright-420.jpg")
        # turn every DHT marker into a comment so no table is defined
        broken = data.replace(b"\xff\xc4", b"\xff\xfe")
        with self.assertRaises(JpegError):
            jpeg_stats(broken)

    def test_a_cut_huffman_table(self):
        data = sample("gray.jpg")
        at = data.index(b"\xff\xc4")
        cut = data[: at + 4] + data[at + 4 : at + 12] + data[data.index(b"\xff\xda") :]
        with self.assertRaises(JpegError):
            jpeg_stats(cut)

    def test_hostile_input_never_raises_anything_else(self):
        data = sample("restart-420.jpg")
        for at in range(0, len(data), 7):
            mutated = bytearray(data)
            mutated[at] ^= 0xA5
            try:
                jpeg_stats(bytes(mutated))
            except JpegError:
                pass


class HuffmanTableTests(unittest.TestCase):
    def test_a_table_lists_its_codes_by_length(self):
        table = jpegstats._huffman(bytes([1, 1] + [0] * 14), bytes([5, 9]))
        self.assertEqual(table[0b0000_0000_0000_0000] >> 8, 1)  # code 0, length 1
        self.assertEqual(table[0b0000_0000_0000_0000] & 255, 5)
        self.assertEqual(table[0b1000_0000_0000_0000] >> 8, 2)  # code 10, length 2
        self.assertEqual(table[0b1000_0000_0000_0000] & 255, 9)
        self.assertEqual(table[0b1100_0000_0000_0000], 0)  # 11... is not a code

    def test_an_oversubscribed_table_is_refused(self):
        with self.assertRaises(JpegError):
            jpegstats._huffman(bytes([3] + [0] * 15), bytes([1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
