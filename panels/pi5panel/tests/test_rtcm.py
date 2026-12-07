"""RTCM 3 framing and the summary of what a correction stream carries (invented base position)."""

import unittest

from fakes import BASE, bits, message_1006, message_1033, message_msm

from pi5panel import rtcm


class FramesTests(unittest.TestCase):
    def test_encode_and_extract(self):
        payload = message_1006()
        frames = rtcm.Frames()
        self.assertEqual(frames.feed(rtcm.encode(payload)), [payload])
        self.assertEqual(frames.crc_errors, 0)

    def test_frames_split_across_reads(self):
        stream = rtcm.encode(b"\x3e\xd0\x00\x01") + rtcm.encode(b"\x3e\xe0\x00\x02")
        frames, out = rtcm.Frames(), []
        for i in range(0, len(stream), 3):
            out += frames.feed(stream[i : i + 3])
        self.assertEqual(out, [b"\x3e\xd0\x00\x01", b"\x3e\xe0\x00\x02"])

    def test_a_corrupted_frame_after_a_good_one_is_counted_once(self):
        good = rtcm.encode(b"\x3e\xd0\x00\x01")
        bad = bytearray(rtcm.encode(b"\x3e\xe0\x00\x02"))
        bad[4] ^= 0xFF
        frames = rtcm.Frames()
        out = frames.feed(good + bytes(bad) + good)
        self.assertEqual(out, [b"\x3e\xd0\x00\x01", b"\x3e\xd0\x00\x01"])
        self.assertEqual(frames.crc_errors, 1)

    def test_joining_mid_frame_is_not_an_error(self):
        frame = rtcm.encode(b"\x3e\xd0\x00\x01" + bytes(range(20)))
        frames = rtcm.Frames()
        out = frames.feed(frame[7:] + frame)  # the tail of a frame, then a whole one
        self.assertEqual(len(out), 1)
        self.assertEqual(frames.crc_errors, 0)

    def test_noise_without_a_sync_byte_is_dropped(self):
        frames = rtcm.Frames()
        self.assertEqual(frames.feed(b"\x00\x01\x02\x03" * 50), [])
        self.assertEqual(frames.feed(rtcm.encode(b"\x3e\xd0\x00\x01")), [b"\x3e\xd0\x00\x01"])

    def test_crc24q_of_a_known_message(self):
        self.assertEqual(rtcm.crc24q(b""), 0)
        head = bytes((0xD3, 0, 4)) + b"\x3e\xd0\x00\x01"
        self.assertEqual(
            rtcm.encode(b"\x3e\xd0\x00\x01")[-3:], rtcm.crc24q(head).to_bytes(3, "big")
        )


class SummaryTests(unittest.TestCase):
    def test_station_position_and_antenna_height(self):
        summary = rtcm.Summary()
        summary.add(message_1006())
        station = summary.result()["station"]
        self.assertEqual(station["id"], 1234)
        self.assertAlmostEqual(station["lat"], BASE[0], places=6)
        self.assertAlmostEqual(station["lon"], BASE[1], places=6)
        self.assertAlmostEqual(station["height"], BASE[2], places=3)
        self.assertAlmostEqual(station["antenna_height"], 1.5, places=4)

    def test_msm_systems_signals_and_common_bands(self):
        summary = rtcm.Summary()
        summary.add(message_msm(1074, 9, (2, 23)))  # GPS MSM4: L1 C/A and L5 Q
        summary.add(message_msm(1124, 12, (2, 22)))  # BeiDou MSM4: B1 and B2a
        result = summary.result()
        gps = result["systems"]["GPS"]
        self.assertEqual((gps["msm"], gps["sats"], gps["signals"]), (4, 9, ["1C", "5Q"]))
        self.assertEqual(gps["common_bands"], ["1", "5"])
        beidou = result["systems"]["BeiDou"]
        self.assertEqual(beidou["signals"], ["2I", "5D"])
        self.assertEqual(beidou["common_bands"], ["2", "5"])
        self.assertEqual(result["messages"], {1074: 1, 1124: 1})

    def test_message_counts_and_unknown_types(self):
        summary = rtcm.Summary()
        for _ in range(3):
            summary.add(message_msm(1074, 4, (2,)))
        summary.add(bits((1230, 12), (0, 12)))  # a GLONASS bias message: counted, not decoded
        self.assertEqual(summary.result()["messages"], {1074: 3, 1230: 1})

    def test_receiver_and_antenna_descriptors(self):
        summary = rtcm.Summary()
        summary.add(message_1033())
        result = summary.result()
        self.assertEqual(result["antenna"], "ANT123")
        self.assertEqual(result["receiver"], "LC29H 1.2")

    def test_a_truncated_message_is_counted_but_does_not_raise(self):
        summary = rtcm.Summary()
        summary.add(message_1006()[:10])
        summary.add(b"\x00")
        self.assertEqual(summary.result()["messages"], {1006: 1})
        self.assertIsNone(summary.result()["station"])


if __name__ == "__main__":
    unittest.main()
