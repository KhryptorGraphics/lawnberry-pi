"""The stereo camera on the Vision tab: the camera service's state, a still of each eye, and an honest brightness."""

import unittest

from fakes import FakeBackend, fixture_bytes

from pi5panel import stereo
from pi5panel.backend import Backend
from pi5panel.errors import UnavailableError, ValidationError


class StereoCase(unittest.TestCase):
    def setUp(self):
        self.fake = FakeBackend()
        self.backend = Backend(
            "http://b",
            fetch=self.fake,
            fetch_raw=self.fake.raw,
            wall=lambda: 10.0,
            monotonic=lambda: 0.0,
        )
        self.stereo = stereo.Stereo(self.backend, wall=lambda: 10.0)


class TrimStatusTests(unittest.TestCase):
    def test_the_service_status_is_kept_whole(self):
        data = stereo.trim_status(
            {
                "state": "active",
                "error": None,
                "frame_count": 7,
                "width": 2560,
                "height": 960,
                "eye_width": 1280,
                "last_frame_age_s": 0.2,
                "pid": 4242,
            }
        )
        self.assertEqual(data["state"], "active")
        self.assertEqual(data["eye_width"], 1280)
        self.assertNotIn("pid", data)

    def test_an_unreachable_camera_service(self):
        self.assertEqual(stereo.trim_status({"status": "unavailable"})["state"], "unavailable")
        self.assertEqual(
            stereo.trim_status({"status": "unavailable", "reason": "socket missing"})["error"],
            "socket missing",
        )

    def test_a_status_wrapped_in_data_and_nonsense(self):
        self.assertEqual(stereo.trim_status({"data": {"state": "failed"}})["state"], "failed")
        self.assertEqual(stereo.trim_status("nonsense")["state"], "unknown")
        self.assertEqual(stereo.trim_status({})["state"], "unknown")


class StateTests(StereoCase):
    def test_an_active_camera_gives_both_eyes_with_brightness(self):
        data = self.stereo.state()
        self.assertTrue(data["stereo"]["ok"])
        self.assertEqual(data["stereo"]["data"]["frame_count"], 4821)
        self.assertEqual(data["read_at"], 10.0)
        left, right = data["eyes"]["left"], data["eyes"]["right"]
        self.assertTrue(left["ok"] and right["ok"])
        self.assertEqual(
            (left["frame_id"], right["frame_id"]), ("stereo_left_000042", "stereo_right_000042")
        )
        self.assertEqual((left["width"], left["height"]), (640, 360))
        self.assertAlmostEqual(left["brightness"], 97.9, delta=1)
        self.assertAlmostEqual(right["brightness"], 156.5, delta=0.5)
        self.assertEqual((left["age_s"], left["fresh"], left["dark"]), (0.12, True, False))
        self.assertGreater(left["bytes"], 1000)

    def test_a_dark_scene_is_dark_but_fresh(self):
        self.fake.dark = True
        eyes = self.stereo.state()["eyes"]
        for eye in ("left", "right"):
            self.assertTrue(eyes[eye]["dark"], eye)
            self.assertTrue(eyes[eye]["fresh"], eye)
            self.assertLess(eyes[eye]["brightness"], stereo.DARK_BELOW)
        self.assertTrue(eyes["left"]["ok"])  # a dark frame is a frame, not an error

    def test_a_stale_frame_is_marked_stale(self):
        self.fake.stereo_age = 2.6
        left = self.stereo.state()["eyes"]["left"]
        self.assertEqual((left["age_s"], left["fresh"]), (2.6, False))

    def test_a_frame_without_an_age_header_has_no_freshness_claim(self):
        self.fake.stereo_headers = {"x-frame-age-s": "n/a"}
        left = self.stereo.state()["eyes"]["left"]
        self.assertIsNone(left["age_s"])
        self.assertIsNone(left["fresh"])

    def test_a_failed_camera_gives_its_error_and_no_pictures(self):
        self.fake.stereo_status = {"state": "failed", "error": "/dev/video2 did not open"}
        data = self.stereo.state()
        self.assertTrue(data["stereo"]["ok"])
        self.assertEqual(data["stereo"]["data"]["state"], "failed")
        self.assertEqual(data["stereo"]["data"]["error"], "/dev/video2 did not open")
        self.assertIsNone(data["eyes"])
        self.assertEqual(self.fake.raw_requests, [])  # no frame is asked for

    def test_a_disabled_camera_asks_for_no_pictures(self):
        self.fake.stereo_status = {"state": "disabled", "error": None}
        data = self.stereo.state()
        self.assertEqual(data["stereo"]["data"]["state"], "disabled")
        self.assertIsNone(data["eyes"])
        self.assertEqual(self.fake.raw_requests, [])

    def test_an_unreachable_camera_service(self):
        self.fake.stereo_status = {"status": "unavailable"}
        data = self.stereo.state()
        self.assertEqual(data["stereo"]["data"]["state"], "unavailable")
        self.assertIsNone(data["eyes"])

    def test_the_missing_route_is_reported_in_the_panels_words(self):
        self.fake.statuses["/api/v2/camera/stereo/status"] = 404
        data = self.stereo.state()
        self.assertFalse(data["stereo"]["available"])
        self.assertEqual(data["stereo"]["error"], "stereo route not available on this backend")
        self.assertEqual(data["stereo"]["status"], 404)
        self.assertIsNone(data["stereo"]["data"])
        self.assertIsNone(data["eyes"])

    def test_an_error_other_than_404_is_not_called_missing(self):
        self.fake.statuses["/api/v2/camera/stereo/status"] = 500
        data = self.stereo.state()
        self.assertNotIn("not available", data["stereo"]["error"])
        self.assertIn("500", data["stereo"]["error"])
        self.assertIsNone(data["eyes"])

    def test_the_backend_down(self):
        self.fake.down = True
        data = self.stereo.state()
        self.assertFalse(data["stereo"]["ok"])
        self.assertIsNone(data["stereo"]["status"])
        self.assertIn("does not answer", data["stereo"]["error"])
        self.assertIsNone(data["eyes"])

    def test_one_eye_refused_does_not_hide_the_other(self):
        real = self.fake.raw

        def raw(url, timeout):
            if "eye=right" in url:
                return 503, {}, b'{"reason": "right eye has no frame"}'
            return real(url, timeout)

        backend = Backend("http://b", fetch=self.fake, fetch_raw=raw, wall=lambda: 10.0)
        eyes = stereo.Stereo(backend).state()["eyes"]
        self.assertTrue(eyes["left"]["ok"])
        self.assertFalse(eyes["right"]["ok"])
        self.assertIn("right eye has no frame", eyes["right"]["error"])

    def test_a_frame_that_is_not_a_readable_jpeg_has_no_brightness(self):
        self.fake.stereo_body = b"\xff\xd8\xff\xe0 not really a picture"
        left = self.stereo.state()["eyes"]["left"]
        self.assertTrue(left["ok"])
        self.assertIsNone(left["brightness"])
        self.assertIsNone(left["dark"])
        self.assertIsNone(left["width"])


class FrameTests(StereoCase):
    def test_the_frame_is_the_backends_jpeg_with_headers_describing_it(self):
        body, headers = self.stereo.frame("left")
        self.assertEqual(body, fixture_bytes("frame.jpg"))
        self.assertEqual(headers["X-Frame-Eye"], "left")
        self.assertEqual(headers["X-Frame-Id"], "stereo_left_000042")
        self.assertEqual(headers["X-Frame-Age-S"], "0.12")
        self.assertEqual((headers["X-Frame-Width"], headers["X-Frame-Height"]), ("640", "360"))
        self.assertAlmostEqual(float(headers["X-Frame-Brightness"]), 97.9, delta=1)
        self.assertEqual(self.fake.raw_requests, ["/api/v2/camera/stereo/frame?eye=left"])

    def test_the_eye_is_checked_before_the_backend_is_asked(self):
        for eye in (None, "", "middle", "Left", "left&eye=right", "../status"):
            with self.assertRaises(ValidationError, msg=repr(eye)):
                self.stereo.frame(eye)
        self.assertEqual(self.fake.raw_requests, [])

    def test_a_refusal_keeps_the_backends_reason(self):
        self.fake.stereo_refusal = "camera not active (state: failed)"
        with self.assertRaises(UnavailableError) as raised:
            self.stereo.frame("left")
        self.assertIn("503", str(raised.exception))
        self.assertIn("camera not active (state: failed)", str(raised.exception))

    def test_a_404_is_the_missing_route(self):
        self.fake.statuses["/api/v2/camera/stereo/frame"] = 404
        with self.assertRaises(UnavailableError) as raised:
            self.stereo.frame("right")
        self.assertEqual(str(raised.exception), "stereo route not available on this backend")

    def test_a_backend_down(self):
        self.fake.down = True
        with self.assertRaises(UnavailableError) as raised:
            self.stereo.frame("left")
        self.assertIn("does not answer", str(raised.exception))

    def test_an_answer_that_is_not_a_jpeg(self):
        self.fake.stereo_body = b"<html>oops</html>"
        with self.assertRaises(UnavailableError) as raised:
            self.stereo.frame("left")
        self.assertIn("not a JPEG", str(raised.exception))

    def test_a_frame_is_measured_once_however_often_it_is_asked_for(self):
        calls = []
        real = stereo.jpeg_stats
        stereo.jpeg_stats = lambda payload: calls.append(1) or real(payload)
        self.addCleanup(setattr, stereo, "jpeg_stats", real)
        for _ in range(3):
            self.stereo.frame("left")
            self.stereo.state()
        self.assertEqual(len(calls), 2)  # one per eye: the frame id did not change
        self.fake.stereo_headers = {"x-frame-id": "stereo_left_000043"}
        self.backend._raw_cache.clear()
        self.stereo.frame("left")
        self.assertEqual(len(calls), 3)  # a new frame is measured again

    def test_backend_requests_for_a_frame_are_shared_within_half_a_second(self):
        self.stereo.frame("left")
        self.stereo.frame("left")
        self.stereo.state()
        self.assertEqual(
            sorted(self.fake.raw_requests),
            ["/api/v2/camera/stereo/frame?eye=left", "/api/v2/camera/stereo/frame?eye=right"],
        )


if __name__ == "__main__":
    unittest.main()


class DepthViewTests(StereoCase):
    """The depth map is the tab's picture; only what is shown is fetched."""

    def frame_requests(self):
        return [r for r in self.fake.raw_requests if r.startswith("/api/v2/camera/stereo/frame")]

    def test_the_depth_view_asks_the_backend_for_the_depth_map_and_nothing_else(self):
        result = self.stereo.state("depth")
        self.assertEqual(
            self.frame_requests(), ["/api/v2/camera/stereo/frame?eye=depth&quality=70"]
        )
        self.assertEqual(result["view"], "depth")
        self.assertIsNone(result["eyes"])
        depth = result["depth"]
        self.assertTrue(depth["ok"])
        self.assertEqual(depth["valid_fraction"], 0.41)
        self.assertEqual(depth["frame_id"], "depth_000007")
        self.assertTrue(depth["fresh"])

    def test_the_eyes_view_asks_for_the_eyes_and_not_the_depth_map(self):
        result = self.stereo.state("eyes")
        self.assertEqual(
            self.frame_requests(),
            ["/api/v2/camera/stereo/frame?eye=left", "/api/v2/camera/stereo/frame?eye=right"],
        )
        self.assertIsNone(result["depth"])
        self.assertTrue(result["eyes"]["left"]["ok"] and result["eyes"]["right"]["ok"])

    def test_the_default_is_still_the_eyes(self):
        self.assertIsNotNone(self.stereo.state()["eyes"])

    def test_a_backend_without_the_depth_view_is_said_to_predate_it(self):
        for status in (400, 404, 422):
            with self.subTest(status=status):
                self.fake.depth_status = status
                depth = self.stereo.state("depth")["depth"]
                self.assertFalse(depth["ok"])
                self.assertTrue(depth["predates"])
                self.assertEqual(depth["error"], stereo.DEPTH_PREDATES)

    def test_the_backends_own_reason_is_passed_on_and_is_not_called_old(self):
        self.fake.depth_status = 503
        depth = self.stereo.state("depth")["depth"]
        self.assertFalse(depth["ok"])
        self.assertFalse(depth["predates"])
        self.assertIn("OpenCV is not available", depth["error"])

    def test_a_camera_service_that_says_it_cannot_make_depth_is_not_asked(self):
        self.fake.stereo_status["depth"] = {"available": False, "error": "No OpenCV here"}
        depth = self.stereo.state("depth")["depth"]
        self.assertEqual(
            (depth["ok"], depth["predates"], depth["error"]), (False, False, "No OpenCV here")
        )
        self.assertEqual(self.frame_requests(), [])

    def test_the_depth_frame_carries_its_matched_share_and_no_brightness(self):
        payload, headers = self.stereo.frame("depth")
        self.assertTrue(payload.startswith(b"\xff\xd8"))
        self.assertEqual(headers["X-Frame-Eye"], "depth")
        self.assertEqual(headers["X-Depth-Valid-Fraction"], "0.41")
        self.assertEqual(headers["X-Frame-Brightness"], "")

    def test_an_unknown_view_or_eye_is_refused(self):
        with self.assertRaises(ValidationError):
            self.stereo.state("both")
        with self.assertRaises(ValidationError):
            self.stereo.frame("up")

    def test_the_status_keeps_the_depth_block_and_a_service_without_one_has_none(self):
        data = stereo.trim_status(
            {"state": "active", "depth": {"available": True, "valid_fraction": 0.3, "pid": 1}}
        )
        self.assertEqual(data["depth"]["valid_fraction"], 0.3)
        self.assertNotIn("pid", data["depth"])
        self.assertIsNone(stereo.trim_status({"state": "active"})["depth"])
