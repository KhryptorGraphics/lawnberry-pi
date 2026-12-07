"""The backend client: cached GETs, honest errors, and the section shape the tabs use."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from pi5panel.backend import (
    MAX_REPLY_BYTES,
    Backend,
    RawReply,
    Reply,
    section,
    urllib_fetch,
    urllib_fetch_raw,
)


class Clock:
    def __init__(self):
        self.now = 50.0

    def __call__(self):
        return self.now


def make(responses, clock=None):
    """A Backend whose transport pops (status, body) or raises from `responses`."""
    calls = []
    clock = clock or Clock()

    def fetch(method, url, body, timeout):
        calls.append((method, url, body, timeout))
        item = responses.pop(0) if len(responses) > 1 else responses[0]
        if isinstance(item, Exception):
            raise item
        return item

    return (
        Backend("http://backend.test:8081/", fetch=fetch, wall=lambda: 1000.0, monotonic=clock),
        calls,
        clock,
    )


def ok(data):
    return 200, json.dumps(data).encode()


class BackendGetTests(unittest.TestCase):
    def test_ok_reply(self):
        backend, calls, _ = make([ok({"a": 1})])
        reply = backend.get("/x")
        self.assertTrue(reply.ok)
        self.assertEqual(reply.data, {"a": 1})
        self.assertEqual(reply.error, "")
        self.assertEqual(reply.fetched_at, 1000.0)
        self.assertEqual(calls[0][:2], ("GET", "http://backend.test:8081/x"))

    def test_replies_are_cached_per_path_for_max_age(self):
        backend, calls, clock = make([ok({"n": 1}), ok({"n": 2})])
        self.assertEqual(backend.get("/x", max_age=1.0).data, {"n": 1})
        clock.now += 0.5
        self.assertEqual(backend.get("/x", max_age=1.0).data, {"n": 1})
        clock.now += 0.6
        self.assertEqual(backend.get("/x", max_age=1.0).data, {"n": 2})
        self.assertEqual(len(calls), 2)

    def test_paths_are_cached_separately(self):
        backend, calls, _ = make([ok({"a": 1})])
        backend.get("/a")
        backend.get("/b")
        self.assertEqual(len(calls), 2)

    def test_an_error_status_carries_the_backends_detail(self):
        backend, _, _ = make([(404, json.dumps({"detail": "Not Found"}).encode())])
        reply = backend.get("/api/v2/ai/detectors")
        self.assertFalse(reply.ok)
        self.assertEqual(reply.status, 404)
        self.assertEqual(
            reply.error, "The backend answered /api/v2/ai/detectors with 404: Not Found"
        )

    def test_validation_errors_are_summarised(self):
        body = json.dumps({"detail": [{"msg": "field required"}, {"msg": "bad value"}]}).encode()
        backend, _, _ = make([(422, body)])
        self.assertIn("field required; bad value", backend.get("/x").error)

    def test_an_error_without_a_body_names_the_status(self):
        backend, _, _ = make([(500, b"")])
        self.assertEqual(backend.get("/x").error, "The backend answered /x with 500: HTTP 500")

    def test_unreachable_backend(self):
        backend, _, _ = make([OSError("Connection refused")])
        reply = backend.get("/x")
        self.assertIsNone(reply.status)
        self.assertFalse(reply.ok)
        self.assertIn("does not answer at http://backend.test:8081", reply.error)
        self.assertIn("Connection refused", reply.error)

    def test_a_2xx_that_is_not_json_is_an_error(self):
        backend, _, _ = make([(200, b"<html>")])
        reply = backend.get("/x")
        self.assertFalse(reply.ok is False and reply.status is None)
        self.assertIn("is not JSON", reply.error)

    def test_a_huge_reply_is_refused(self):
        backend, _, _ = make([(200, b"x" * (MAX_REPLY_BYTES + 1))])
        self.assertIn("too large", backend.get("/x").error)

    def test_post_sends_json_and_clears_the_cache(self):
        backend, calls, _ = make([ok({"a": 1})])
        backend.get("/x")
        backend.post("/y", {"operator_confirmed": True})
        backend.get("/x")
        posts = [c for c in calls if c[0] == "POST"]
        self.assertEqual(json.loads(posts[0][2]), {"operator_confirmed": True})
        self.assertEqual(len([c for c in calls if c[0] == "GET"]), 2)


class SectionTests(unittest.TestCase):
    def test_section_of_an_ok_reply(self):
        reply = Reply(200, {"a": 1}, "", 990.0)
        self.assertEqual(
            section(reply, 1000.0, data={"a": 1}),
            {"ok": True, "status": 200, "error": "", "age_s": 10.0, "data": {"a": 1}},
        )

    def test_section_of_a_failure_and_a_clock_step_back(self):
        reply = Reply(None, None, "no answer", 1005.0)
        result = section(reply, 1000.0)
        self.assertFalse(result["ok"])
        self.assertEqual(result["age_s"], 0.0)  # never negative
        self.assertEqual(result["error"], "no answer")


def make_raw(responses, clock=None):
    """A Backend whose image transport pops (status, headers, body) or raises from `responses`."""
    calls = []
    clock = clock or Clock()

    def fetch_raw(url, timeout):
        calls.append((url, timeout))
        item = responses.pop(0) if len(responses) > 1 else responses[0]
        if isinstance(item, Exception):
            raise item
        return item

    backend = Backend(
        "http://backend.test:8081/", fetch_raw=fetch_raw, wall=lambda: 1000.0, monotonic=clock
    )
    return backend, calls, clock


class BackendImageTests(unittest.TestCase):
    def test_an_image_reply(self):
        backend, calls, _ = make_raw([(200, {"x-frame-id": "a"}, b"\xff\xd8abc")])
        reply = backend.get_image("/frame?eye=left")
        self.assertIsInstance(reply, RawReply)
        self.assertTrue(reply.ok)
        self.assertEqual(
            (reply.body, reply.headers, reply.error), (b"\xff\xd8abc", {"x-frame-id": "a"}, "")
        )
        self.assertEqual(calls[0][0], "http://backend.test:8081/frame?eye=left")
        self.assertEqual(reply.fetched_at, 1000.0)

    def test_images_are_cached_per_path_and_query_for_max_age(self):
        backend, calls, clock = make_raw([(200, {}, b"1"), (200, {}, b"2")])
        self.assertEqual(backend.get_image("/f?eye=left", max_age=1.0).body, b"1")
        self.assertEqual(backend.get_image("/f?eye=right", max_age=1.0).body, b"2")  # another key
        self.assertEqual(backend.get_image("/f?eye=left", max_age=1.0).body, b"1")
        clock.now += 1.1
        self.assertEqual(backend.get_image("/f?eye=left", max_age=1.0).body, b"2")
        self.assertEqual(len(calls), 3)

    def test_a_refusal_reads_reason_detail_or_error(self):
        for body, text in (
            (b'{"reason": "frame too old"}', "frame too old"),
            (b'{"detail": "camera off"}', "camera off"),
            (b'{"error": "no device"}', "no device"),
            (b"<html>bad gateway</html>", "HTTP 503"),
            (b"", "HTTP 503"),
        ):
            backend, _, _ = make_raw([(503, {}, body)])
            reply = backend.get_image("/f")
            self.assertFalse(reply.ok)
            self.assertEqual(reply.status, 503)
            self.assertIn(text, reply.error)
            self.assertIn("with 503", reply.error)

    def test_nothing_answering(self):
        backend, _, _ = make_raw([OSError("Connection refused")])
        reply = backend.get_image("/f")
        self.assertIsNone(reply.status)
        self.assertFalse(reply.ok)
        self.assertIn("does not answer at http://backend.test:8081", reply.error)

    def test_a_reply_over_the_size_limit_is_refused(self):
        from pi5panel.backend import MAX_IMAGE_BYTES

        backend, _, _ = make_raw([(200, {}, b"\xff" * (MAX_IMAGE_BYTES + 1))])
        reply = backend.get_image("/f")
        self.assertEqual(reply.body, b"")
        self.assertIn("too large", reply.error)

    def test_a_post_forgets_what_was_read_before(self):
        backend, calls, _ = make_raw([(200, {}, b"1"), (200, {}, b"2")])
        backend._fetch = lambda *args: (200, b"{}")
        backend.get_image("/f")
        backend.post("/x", {})
        self.assertEqual(backend.get_image("/f").body, b"2")
        self.assertEqual(len(calls), 2)


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path == "/image":
            body = b"\xff\xd8jpegbytes"
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("X-Frame-Id", "f1")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/refused":
            body, status = json.dumps({"reason": "camera not active"}).encode(), 503
        elif self.path == "/missing":
            body, status = json.dumps({"detail": "Not Found"}).encode(), 404
        else:
            body, status = json.dumps({"path": self.path}).encode(), 200
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class UrllibFetchTests(unittest.TestCase):
    """The real transport against a real local HTTP server."""

    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_200_and_an_http_error_status_both_return(self):
        self.assertEqual(urllib_fetch("GET", self.base + "/a", None, 3), (200, b'{"path": "/a"}'))
        status, body = urllib_fetch("GET", self.base + "/missing", None, 3)
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body), {"detail": "Not Found"})

    def test_no_listener_raises_oserror(self):
        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        server.server_close()
        with self.assertRaises(OSError):
            urllib_fetch("GET", f"http://127.0.0.1:{port}/", None, 2)

    def test_raw_fetch_returns_status_lowercase_headers_and_bytes(self):
        status, headers, body = urllib_fetch_raw(self.base + "/image", 3)
        self.assertEqual((status, body), (200, b"\xff\xd8jpegbytes"))
        self.assertEqual(headers["x-frame-id"], "f1")
        self.assertEqual(headers["content-type"], "image/jpeg")
        status, headers, body = urllib_fetch_raw(self.base + "/refused", 3)
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body), {"reason": "camera not active"})

    def test_raw_fetch_with_no_listener_raises_oserror(self):
        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        server.server_close()
        with self.assertRaises(OSError):
            urllib_fetch_raw(f"http://127.0.0.1:{port}/image", 2)

    def test_images_through_the_backend_class(self):
        backend = Backend(self.base)
        reply = backend.get_image("/image")
        self.assertEqual(
            (reply.ok, reply.body[:2], reply.headers["x-frame-id"]), (True, b"\xff\xd8", "f1")
        )
        refused = backend.get_image("/refused")
        self.assertEqual(refused.status, 503)
        self.assertIn("camera not active", refused.error)
        self.assertEqual(refused.body, b"")

    def test_through_the_backend_class(self):
        backend = Backend(self.base)
        self.assertEqual(backend.get("/hello").data, {"path": "/hello"})
        self.assertEqual(backend.get("/missing").status, 404)


if __name__ == "__main__":
    unittest.main()
