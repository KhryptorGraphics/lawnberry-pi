"""NMEA framing and the receiver state built from the sentence stream (invented positions)."""

import time
import unittest

from fakes import nmea_epoch

from pi5panel import nmea


def feed_epoch(state, *args, **kwargs):
    for line in nmea_epoch(*args, **kwargs).split(b"\n"):
        fields = nmea.parse(line.strip())
        if fields is not None:
            state.feed(fields)
    return state.flush()


class FramingTests(unittest.TestCase):
    def test_frame_and_parse_round_trip(self):
        line = nmea.frame(
            "GNGGA,071200.00,3028.0000,N,09108.0000,W,4,24,0.8,25.0,M,-26.0,M,1.0,0000"
        )
        self.assertTrue(line.endswith(b"\r\n"))
        fields = nmea.parse(line.strip())
        self.assertEqual(fields[0], "GNGGA")
        self.assertEqual(fields[6], "4")

    def test_a_known_checksum(self):
        self.assertEqual(nmea.checksum(b"GPGLL,4916.45,N,12311.12,W,225444,A"), 0x31)

    def test_corrupt_or_malformed_sentences_are_rejected(self):
        good = nmea.frame("GNRMC,1,2,3").strip()
        self.assertIsNotNone(nmea.parse(good))
        self.assertIsNone(nmea.parse(good[:-2] + b"00"))  # wrong checksum
        self.assertIsNone(nmea.parse(good[1:]))  # no leading $
        self.assertIsNone(nmea.parse(b"$GP*1"))
        self.assertIsNone(nmea.parse(b""))
        self.assertIsNone(nmea.parse(b"$GNRMC,1*ZZ"))

    def test_gga_for_an_ntrip_uplink_parses_back_to_the_position(self):
        sentence = nmea.gga(12.34567, -56.78901, 123.4)
        fields = nmea.parse(sentence.strip())
        self.assertEqual(fields[0], "GPGGA")
        self.assertAlmostEqual(nmea._degrees(fields[2], fields[3]), 12.34567, places=4)
        self.assertAlmostEqual(nmea._degrees(fields[4], fields[5]), -56.78901, places=4)
        self.assertEqual(fields[9], "123.4")

    def test_degrees(self):
        self.assertAlmostEqual(nmea._degrees("3030.0000", "N"), 30.5)
        self.assertAlmostEqual(nmea._degrees("09130.0000", "W"), -91.5)
        self.assertIsNone(nmea._degrees("", "N"))


class ReceiverStateTests(unittest.TestCase):
    def test_a_fixed_epoch(self):
        state = nmea.ReceiverState()
        self.assertTrue(feed_epoch(state, 3, quality=4, sats=24, age=1.0))
        snapshot = state.snapshot()
        fix = snapshot["fix"]
        self.assertEqual(fix["quality"], 4)
        self.assertEqual(fix["quality_name"], "RTK fixed")
        self.assertEqual(fix["sats_used"], 24)
        self.assertEqual(fix["hdop"], 0.8)
        self.assertEqual(fix["pdop"], 1.2)
        self.assertEqual(fix["age"], 1.0)
        self.assertEqual(fix["utc"], "07:12:03")
        self.assertEqual(fix["date"], "2026-12-07")
        self.assertAlmostEqual(fix["speed"], 0.05 * 0.514444, places=4)
        self.assertAlmostEqual(fix["alt_hae"], 25.0 - 26.0)
        self.assertEqual(fix["epe"]["h"], 0.016)

    def test_satellites_in_view_and_in_use(self):
        state = nmea.ReceiverState()
        feed_epoch(state, 1)
        sats = {(s["sys"], s["prn"]): s for s in state.snapshot()["sats"]}
        self.assertTrue(sats[("GPS", 3)]["used"])
        self.assertEqual(sats[("GPS", 3)]["snr"], {"L1": 44})
        self.assertEqual(sats[("GPS", 3)]["el"], 45)
        self.assertFalse(sats[("Galileo", 2)]["used"])
        self.assertEqual(sats[("Galileo", 2)]["snr"], {"E1": 42})

    def test_an_epoch_is_closed_by_the_next_gga_or_a_flush(self):
        state = nmea.ReceiverState()
        self.assertFalse(state.flush())  # nothing pending
        lines = [nmea.parse(x.strip()) for x in nmea_epoch(5).split(b"\n") if x.strip()]
        self.assertFalse(state.feed(lines[0]))  # the first GGA closes nothing
        self.assertTrue(state.feed(lines[0]))  # the second closes the first
        self.assertIsNotNone(state.snapshot()["fix"])

    def test_a_malformed_sentence_never_raises(self):
        state = nmea.ReceiverState()
        self.assertFalse(state.feed(["GNGGA", "1"]))
        self.assertFalse(state.feed(["GNGSV"]))
        self.assertIsNone(state.snapshot()["fix"])

    def test_quality_since_and_whether_it_predates_the_start(self):
        state = nmea.ReceiverState()
        feed_epoch(state, 1, quality=5)
        first = state.snapshot()["fix"]
        self.assertTrue(first["quality_since_start"])  # in this quality since before we looked
        time.sleep(0.01)
        feed_epoch(state, 2, quality=4)
        second = state.snapshot()["fix"]
        self.assertFalse(second["quality_since_start"])
        self.assertGreater(second["quality_since"], first["quality_since"])
        feed_epoch(state, 3, quality=4)
        self.assertEqual(state.snapshot()["fix"]["quality_since"], second["quality_since"])

    def test_statistics_over_the_window(self):
        state = nmea.ReceiverState()
        for second, quality in enumerate((5, 4, 4, 4)):
            feed_epoch(state, second, quality=quality)
        stats = state.snapshot()["stats"]
        self.assertEqual(stats["epochs"], 4)
        self.assertEqual(stats["by_quality"], {5: 1, 4: 3})
        self.assertEqual(stats["fixed_pct"], 75.0)
        self.assertEqual(stats["scatter"]["n"], 3)
        self.assertAlmostEqual(stats["scatter"]["drms"], 0.0, places=3)  # the same invented point

    def test_mean_fixed_ignores_non_fixed_epochs_and_old_ones(self):
        state = nmea.ReceiverState()
        feed_epoch(state, 1, quality=1)
        self.assertIsNone(state.mean_fixed(60))
        feed_epoch(state, 2, quality=4)
        mean = state.mean_fixed(60)
        self.assertEqual(mean["n"], 1)
        self.assertAlmostEqual(mean["lat"], 30.46666, places=3)
        self.assertIsNone(state.mean_fixed(60, since=time.time() + 100))

    def test_history_is_bounded(self):
        state = nmea.ReceiverState(history=3)
        for second in range(6):
            feed_epoch(state, second)
        self.assertEqual(len(state.history(3600)), 3)


if __name__ == "__main__":
    unittest.main()
