"""The HTTP server on fakes: sessions, the first-run setup, throttling, CSRF, the route table and guarded actions."""

import http.client
import json
import os
import tempfile
import unittest

from fakes import FakeBackend, FakeRunner, read, write
from harness import Fakes, start_server

from pi5panel import rtk
from pi5panel.errors import ConflictError
from pi5panel.runner import CommandResult
from pi5panel.server import PUBLIC_ROUTES, SESSION_COOKIE, App, Binary, OwnLinkError, _json_safe

PW = "-".join(("garden", "path", "42"))
OTHER_PW = "-".join(("hedge", "trim", "17"))
WRONG_PW = "-".join(("wrong", "guess", "01"))
NEEDS_QUERY = {"/api/vision/stereo/frame": "?eye=left"}  # read routes that need a parameter


class Client:
    def __init__(self, base_url):
        host, port = base_url.removeprefix("http://").split(":")
        self.host, self.port = host, int(port)
        self.cookie = None

    def request(self, method, path, body=None, headers=None, raw=None):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            h = dict(headers or {})
            if self.cookie:
                h["Cookie"] = f"{SESSION_COOKIE}={self.cookie}"
            payload = raw
            if body is not None:
                payload = json.dumps(body).encode()
                h.setdefault("Content-Type", "application/json")
            conn.request(method, path, body=payload, headers=h)
            response = conn.getresponse()
            data = response.read()
            set_cookie = response.getheader("Set-Cookie")
            if set_cookie and set_cookie.startswith(SESSION_COOKIE + "="):
                value = set_cookie.split(";", 1)[0].split("=", 1)[1]
                self.cookie = value or None
            return response.status, dict(response.getheaders()), data
        finally:
            conn.close()

    def json(self, method, path, body=None, **kw):
        status, headers, data = self.request(method, path, body, **kw)
        return status, (
            json.loads(data) if data and "json" in headers.get("Content-Type", "") else data
        )


class ServerCase(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.fakes = Fakes(self._dir.name)
        self.addCleanup(self.fakes.close)
        self.server, url = start_server(self.fakes)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.app = self.server.app
        self.client = Client(url)

    def sign_in(self):
        self.app.passwords.set(PW)
        status, _ = self.client.json("POST", "/api/login", {"password": PW})
        self.assertEqual(status, 200)


class StaticTests(ServerCase):
    def test_index_and_assets(self):
        for path, kind in (
            ("/", "text/html"),
            ("/static/app.js", "text/javascript"),
            ("/static/style.css", "text/css"),
            ("/static/favicon.svg", "image/svg+xml"),
            ("/static/fonts/atkinson-hyperlegible-next-400.woff2", "font/woff2"),
        ):
            status, headers, body = self.client.request("GET", path)
            self.assertEqual(status, 200, path)
            self.assertTrue(headers["Content-Type"].startswith(kind), path)
            self.assertTrue(body)

    def test_the_page_loads_its_script_as_a_module(self):
        # the views use import statements; a classic script tag is a blank page
        _, _, body = self.client.request("GET", "/")
        self.assertIn(b'<script type="module" src="/static/app.js">', body)

    def test_security_headers(self):
        _, headers, _ = self.client.request("GET", "/")
        self.assertEqual(headers["X-Frame-Options"], "DENY")
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])

    def test_nothing_outside_the_static_table_is_served(self):
        for path in (
            "/static/../server.py",
            "/static/%2e%2e/server.py",
            "/server.py",
            "/etc/passwd",
            "/static/",
            "/static/nope.js",
        ):
            status, _, _ = self.client.request("GET", path)
            self.assertEqual(status, 404, path)

    def test_static_files_refuse_post(self):
        status, headers, _ = self.client.request("POST", "/", {})
        self.assertEqual(status, 405)
        self.assertEqual(headers["Allow"], "GET")


class SetupAndLoginTests(ServerCase):
    def test_session_says_setup_is_required_until_a_password_exists(self):
        status, data = self.client.json("GET", "/api/session")
        self.assertEqual(
            (status, data["authenticated"], data["setup_required"]), (200, False, True)
        )
        self.app.passwords.set(PW)
        self.assertFalse(self.client.json("GET", "/api/session")[1]["setup_required"])

    def test_login_before_a_password_exists_points_at_setup(self):
        self.assertEqual(self.client.json("POST", "/api/login", {"password": PW})[0], 409)

    def test_setup_with_the_code_sets_the_password_and_signs_in(self):
        self.app.setup_code.ensure()
        code = read(self.app.setup_code.path).strip()
        self.assertEqual(
            self.client.json("POST", "/api/setup", {"code": "WRONGCODE1", "password": PW})[0], 401
        )
        self.assertEqual(
            self.client.json("POST", "/api/setup", {"code": code, "password": "short"})[0], 400
        )
        self.assertEqual(
            self.client.json("POST", "/api/setup", {"code": code, "password": PW})[0], 200
        )
        self.assertTrue(self.app.passwords.verify(PW))
        self.assertFalse(os.path.exists(self.app.setup_code.path))
        self.assertEqual(
            self.client.json("GET", "/api/overview")[0], 200
        )  # the setup started a session
        # and the page cannot be used again to take the panel over
        other = Client(f"http://127.0.0.1:{self.server.server_address[1]}")
        self.assertEqual(
            other.json("POST", "/api/setup", {"code": code, "password": OTHER_PW})[0], 409
        )

    def test_login_wrong_then_right(self):
        self.app.passwords.set(PW)
        self.assertEqual(self.client.json("POST", "/api/login", {"password": WRONG_PW})[0], 401)
        self.assertEqual(self.client.json("POST", "/api/login", {"password": ""})[0], 400)
        self.assertEqual(self.client.json("POST", "/api/login", {})[0], 400)
        status, headers, _ = self.client.request("POST", "/api/login", {"password": PW})
        self.assertEqual(status, 200)
        self.assertIn("HttpOnly", headers["Set-Cookie"])
        self.assertIn("SameSite=Strict", headers["Set-Cookie"])
        self.assertTrue(self.client.json("GET", "/api/session")[1]["authenticated"])

    def test_the_throttle_locks_a_client_after_five_failures(self):
        self.app.passwords.set(PW)
        for _ in range(5):
            self.assertEqual(self.client.json("POST", "/api/login", {"password": WRONG_PW})[0], 401)
        status, headers, _ = self.client.request("POST", "/api/login", {"password": PW})
        self.assertEqual(status, 429)
        self.assertGreater(int(headers["Retry-After"]), 0)

    def test_logout_ends_the_session(self):
        self.sign_in()
        self.assertEqual(self.client.json("POST", "/api/logout", {})[0], 200)
        self.assertEqual(self.client.json("GET", "/api/overview")[0], 401)

    def test_a_new_password_ends_existing_sessions(self):
        self.sign_in()
        self.app.passwords.set("-".join(("hedge", "trim", "17")))
        self.assertEqual(self.client.json("GET", "/api/overview")[0], 401)


class RouteTableTests(ServerCase):
    def test_every_api_route_needs_a_session(self):
        self.app.passwords.set(PW)
        for path, methods in self.app.routes.items():
            for method in methods:
                status, _ = self.client.json(method, path, {} if method == "POST" else None)
                self.assertEqual(status, 401, f"{method} {path}")
        for path in ("/api/logout", "/api/nothing"):
            self.assertEqual(self.client.json("POST", path, {})[0], 401, path)

    def test_only_the_three_public_routes_answer_without_a_session(self):
        self.assertEqual(PUBLIC_ROUTES, ("/api/login", "/api/session", "/api/setup"))
        self.assertEqual(self.client.json("GET", "/api/session")[0], 200)
        self.assertNotIn("/api/session", self.app.routes)

    def test_every_read_route_answers_for_a_signed_in_browser(self):
        self.sign_in()
        for path, methods in self.app.routes.items():
            if "GET" not in methods or path == "/api/services/log":
                continue
            status, headers, body = self.client.request("GET", path + NEEDS_QUERY.get(path, ""))
            self.assertEqual(status, 200, path)
            self.assertEqual(headers["Cache-Control"], "no-store")
            if "json" in headers["Content-Type"]:
                json.loads(body)

    def test_unknown_routes_and_wrong_methods(self):
        self.sign_in()
        self.assertEqual(self.client.json("GET", "/api/nope")[0], 404)
        self.assertEqual(self.client.json("POST", "/api/overview", {})[0], 405)
        status, headers, _ = self.client.request("GET", "/api/halow/reconnect")
        self.assertEqual((status, headers["Allow"]), (405, "POST"))

    def test_the_overview_has_a_row_per_subsystem(self):
        self.sign_in()
        data = self.client.json("GET", "/api/overview")[1]
        self.assertEqual(
            [r["id"] for r in data["rows"]],
            ["halow", "link", "wifi", "gnss", "imu", "camera", "detectors", "backend"],
        )
        self.assertIn("system", data)

    def test_the_services_log_checks_the_unit(self):
        self.sign_in()
        self.assertEqual(self.client.json("GET", "/api/services/log?unit=bogus.service")[0], 400)
        status, data = self.client.json("GET", "/api/services/log?unit=ssh.service")
        self.assertEqual((status, data["unit"]), (200, "ssh.service"))

    def test_no_secret_is_in_any_read_route(self):
        self.sign_in()
        for path, methods in self.app.routes.items():
            if "GET" in methods and path != "/api/services/log":
                _, _, body = self.client.request("GET", path + NEEDS_QUERY.get(path, ""))
                for secret in ("test-psk-phrase-1", "test-sae-phrase-1"):
                    self.assertNotIn(secret.encode(), body, path)


def moved(text: str) -> str:
    """The same kit at a property on 192.168.0.0/24 with its own access point."""
    return text.replace("192.168.1.", "192.168.0.").replace("orangepi4pro-halow0", "porch-halow")


class SecondRunner(FakeRunner):
    def __call__(self, argv, input=None, timeout=30.0):
        result = super().__call__(argv, input, timeout)
        return CommandResult(result.returncode, moved(result.stdout), result.stderr)


class SecondBackend(FakeBackend):
    def __call__(self, method, url, body, timeout):
        status, answer = super().__call__(method, url, body, timeout)
        return status, moved(answer.decode()).encode()


class SecondPropertyTests(unittest.TestCase):
    def test_no_answer_or_page_names_the_first_property(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        fakes = Fakes(directory.name)
        self.addCleanup(fakes.close)
        fakes.runner = SecondRunner(morse_cli=fakes.runner.morse_cli)
        fakes.runner.supplicant["halow0"] = ("COMPLETED", "porch-halow")
        fakes.backend = SecondBackend()
        write(fakes.wpa, moved(read(fakes.wpa)), 0o600)
        fakes.halow_args = {"access_point": "Porch AP"}
        fakes.rtk_args = {
            "own_base": ("192.168.0.16", 5017),
            "own_base_name": rtk.own_base_name("Shed AP"),
        }
        server, url = start_server(fakes)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        server.app.passwords.set(PW)
        client = Client(url)
        self.assertEqual(client.json("POST", "/api/login", {"password": PW})[0], 200)
        paths = [
            path + NEEDS_QUERY.get(path, "")
            for path, methods in server.app.routes.items()
            if "GET" in methods and path != "/api/services/log"
        ]
        for path in [*paths, *server.app.static]:
            status, _, body = client.request("GET", path)
            self.assertEqual(status, 200, path)
            for first in (b"192.168.1.", b"Pi Zero", b"pizero", b"Orange Pi", b"orangepi"):
                with self.subTest(path=path, first=first):
                    self.assertNotIn(first, body)


class CsrfAndBodyTests(ServerCase):
    def test_posts_must_be_json(self):
        self.sign_in()
        status, _, _ = self.client.request(
            "POST",
            "/api/halow/reconnect",
            raw=b"a=b",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 403)
        status, _, _ = self.client.request("POST", "/api/halow/reconnect", raw=b"{}")
        self.assertEqual(status, 403)

    def test_a_cross_origin_post_is_refused_and_a_same_origin_one_passes(self):
        self.sign_in()
        host = f"127.0.0.1:{self.client.port}"
        status, _, _ = self.client.request(
            "POST", "/api/halow/reconnect", {}, headers={"Origin": "http://evil.example"}
        )
        self.assertEqual(status, 403)
        status, _, _ = self.client.request(
            "POST", "/api/halow/reconnect", {}, headers={"Origin": f"http://{host}"}
        )
        self.assertEqual(status, 200)

    def test_csrf_is_checked_even_for_the_login_route(self):
        self.app.passwords.set(PW)
        status, _, _ = self.client.request(
            "POST", "/api/login", raw=b'{"password":"x"}', headers={"Content-Type": "text/plain"}
        )
        self.assertEqual(status, 403)

    def test_body_limits_and_bad_json(self):
        self.sign_in()
        self.assertEqual(
            self.client.request(
                "POST",
                "/api/halow/reconnect",
                raw=b"x" * (64 * 1024 + 1),
                headers={"Content-Type": "application/json"},
            )[0],
            413,
        )
        self.assertEqual(
            self.client.request(
                "POST",
                "/api/halow/reconnect",
                raw=b"{not json",
                headers={"Content-Type": "application/json"},
            )[0],
            400,
        )
        self.assertEqual(
            self.client.request(
                "POST",
                "/api/halow/reconnect",
                raw=b"[1]",
                headers={"Content-Type": "application/json"},
            )[0],
            400,
        )


class ActionTests(ServerCase):
    def test_reboot_needs_the_word(self):
        self.sign_in()
        self.assertEqual(
            self.client.json("POST", "/api/system/reboot", {"confirm_text": "no"})[0], 400
        )
        self.assertEqual(self.runner_calls("systemctl", "reboot"), [])
        self.assertEqual(
            self.client.json("POST", "/api/system/reboot", {"confirm_text": "reboot"})[0], 200
        )
        self.assertEqual(len(self.runner_calls("systemctl", "reboot")), 1)

    def runner_calls(self, *prefix):
        return self.fakes.runner.commands(*prefix)

    def test_shutdown(self):
        self.sign_in()
        self.assertEqual(
            self.client.json("POST", "/api/system/shutdown", {"confirm_text": "shutdown"})[0], 200
        )
        self.assertEqual(len(self.runner_calls("systemctl", "poweroff")), 1)

    def test_restart_a_unit(self):
        self.sign_in()
        self.assertEqual(
            self.client.json("POST", "/api/services/restart", {"unit": "gpsd.service"})[0], 200
        )
        self.assertEqual(
            self.client.json("POST", "/api/services/restart", {"unit": "ssh.service"})[0], 400
        )
        self.assertEqual(self.client.json("POST", "/api/services/restart", {})[0], 400)

    def test_rearm_is_proxied_to_the_backend(self):
        self.sign_in()
        self.assertEqual(self.client.json("POST", "/api/link/rearm", {})[0], 200)
        self.assertEqual(
            self.fakes.backend.posts, [("/api/v2/controllers/rearm", {"operator_confirmed": True})]
        )
        self.fakes.backend.post_status = 409
        status, data = self.client.json("POST", "/api/link/rearm", {})
        self.assertEqual(status, 502)
        self.assertIn("peer is lost", data["error"])

    def test_vision_frame_is_a_jpeg_and_unavailable_without_the_backend(self):
        self.sign_in()
        status, headers, body = self.client.request("GET", "/api/vision/frame")
        self.assertEqual(
            (status, headers["Content-Type"], body[:2]), (200, "image/jpeg", b"\xff\xd8")
        )
        self.assertEqual(headers["X-Frame-Id"], "frame_000381")
        self.fakes.backend.down = True
        self.app.backend._cache.clear()
        status, data = self.client.json("GET", "/api/vision/frame")
        self.assertEqual(status, 503)
        self.assertIn("does not answer", data["error"])

    def test_the_stereo_routes_need_a_session_and_are_in_the_route_table(self):
        self.app.passwords.set(PW)
        for path in ("/api/vision/stereo", "/api/vision/stereo/frame?eye=left"):
            self.assertEqual(self.client.json("GET", path)[0], 401, path)
        self.assertEqual(
            sorted(p for p in self.app.routes if p.startswith("/api/vision/stereo")),
            ["/api/vision/stereo", "/api/vision/stereo/frame"],
        )
        for path in ("/api/vision/stereo", "/api/vision/stereo/frame"):
            self.assertEqual(list(self.app.routes[path]), ["GET"], path)

    def test_the_stereo_state_route(self):
        self.sign_in()
        status, data = self.client.json("GET", "/api/vision/stereo")
        self.assertEqual(status, 200)
        self.assertEqual(data["stereo"]["data"]["state"], "active")
        self.assertEqual(sorted(data["eyes"]), ["left", "right"])
        self.assertTrue(data["eyes"]["left"]["ok"])
        self.assertIsInstance(data["eyes"]["left"]["brightness"], float)

    def test_a_stereo_frame_is_a_jpeg_with_its_age_id_and_brightness(self):
        self.sign_in()
        status, headers, body = self.client.request("GET", "/api/vision/stereo/frame?eye=right")
        self.assertEqual(
            (status, headers["Content-Type"], body[:2]), (200, "image/jpeg", b"\xff\xd8")
        )
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(headers["X-Frame-Id"], "stereo_right_000042")
        self.assertEqual(headers["X-Frame-Age-S"], "0.12")
        self.assertEqual(headers["X-Frame-Eye"], "right")
        self.assertEqual((headers["X-Frame-Width"], headers["X-Frame-Height"]), ("96", "72"))
        self.assertGreater(float(headers["X-Frame-Brightness"]), 100)

    def test_a_stereo_frame_needs_a_known_eye(self):
        self.sign_in()
        for query in ("", "?eye=", "?eye=middle", "?eye=LEFT", "?eye=left%00"):
            status, data = self.client.json("GET", "/api/vision/stereo/frame" + query)
            self.assertEqual(status, 400, query)
            self.assertIn("left, right or depth", data["error"])
        self.assertEqual(self.fakes.backend.raw_requests, [])  # nothing was asked of the backend

    def test_a_refused_stereo_frame_carries_the_backends_reason(self):
        self.sign_in()
        self.fakes.backend.stereo_refusal = "newest frame is 3.4 s old"
        status, data = self.client.json("GET", "/api/vision/stereo/frame?eye=left")
        self.assertEqual(status, 503)
        self.assertIn("newest frame is 3.4 s old", data["error"])

    def test_the_stereo_routes_missing_on_the_backend_are_reported(self):
        self.sign_in()
        self.fakes.backend.statuses["/api/v2/camera/stereo/status"] = 404
        self.fakes.backend.statuses["/api/v2/camera/stereo/frame"] = 404
        data = self.client.json("GET", "/api/vision/stereo")[1]
        self.assertFalse(data["stereo"]["available"])
        self.assertEqual(data["stereo"]["error"], "stereo route not available on this backend")
        self.assertIsNone(data["eyes"])
        status, data = self.client.json("GET", "/api/vision/stereo/frame?eye=left")
        self.assertEqual(status, 503)
        self.assertEqual(data["error"], "stereo route not available on this backend")

    def test_the_stereo_routes_with_the_backend_down(self):
        self.sign_in()
        self.fakes.backend.down = True
        self.app.backend._cache.clear()
        data = self.client.json("GET", "/api/vision/stereo")[1]
        self.assertFalse(data["stereo"]["ok"])
        self.assertIn("does not answer", data["stereo"]["error"])
        status, data = self.client.json("GET", "/api/vision/stereo/frame?eye=left")
        self.assertEqual(status, 503)
        self.assertIn("does not answer", data["error"])

    def test_the_detectors_route_missing_is_reported(self):
        self.sign_in()
        self.fakes.backend.statuses["/api/v2/ai/detectors"] = 404
        data = self.client.json("GET", "/api/vision")[1]
        self.assertEqual(
            data["detectors"]["error"], "detectors route not available on this backend"
        )


class FakeRequest:
    def __init__(self, local_address):
        self.local_address = local_address


class GuardedTests(ServerCase):
    """An action that interrupts the link the browser is using is refused until confirmed."""

    def test_over_the_interface_the_action_interrupts_it_needs_the_confirmation(self):
        ran = []
        request = FakeRequest("192.168.1.184")  # an address of halow0
        with self.assertRaises(OwnLinkError) as raised:
            self.app._guarded({}, request, ("halow0",), lambda: ran.append(1))
        self.assertEqual(raised.exception.extra, {"own_link": True, "interface": "halow0"})
        self.assertIsInstance(raised.exception, ConflictError)
        self.assertEqual(ran, [])
        with self.assertRaises(OwnLinkError):  # only the boolean true confirms
            self.app._guarded(
                {"confirm_own_link": "yes"}, request, ("halow0",), lambda: ran.append(1)
            )
        self.assertEqual(ran, [])
        self.app._guarded({"confirm_own_link": True}, request, ("halow0",), lambda: ran.append(1))
        self.assertEqual(ran, [1])

    def test_another_interface_or_no_interrupt_runs_straight_away(self):
        ran = []
        self.app._guarded({}, FakeRequest("192.168.1.60"), ("halow0",), lambda: ran.append("wifi"))
        self.app._guarded({}, FakeRequest("192.168.1.184"), (), lambda: ran.append("none"))
        self.app._guarded(
            {}, FakeRequest("127.0.0.1"), ("halow0", "wlan0"), lambda: ran.append("local")
        )
        self.assertEqual(ran, ["wifi", "none", "local"])

    def test_the_wifi_routes_guard_wlan0_and_the_halow_routes_guard_halow0(self):
        self.sign_in()
        # through the real handler the request arrives on loopback, which no interface interrupts
        self.assertEqual(self.client.json("POST", "/api/halow/reconnect", {})[0], 200)
        request = FakeRequest("192.168.1.60")
        with self.assertRaises(OwnLinkError) as raised:
            self.app.routes["/api/wifi/forget"]["POST"]({"ssid": "x"}, request)
        self.assertEqual(raised.exception.extra["interface"], "wlan0")
        with self.assertRaises(OwnLinkError):
            self.app.routes["/api/halow/restart"]["POST"]({}, FakeRequest("192.168.1.184"))
        with self.assertRaises(OwnLinkError) as raised:
            self.app.routes["/api/services/restart"]["POST"](
                {"unit": "wpa_supplicant@halow0.service"}, FakeRequest("192.168.1.184")
            )
        self.assertEqual(raised.exception.extra["interface"], "halow0")

    def test_the_refusal_is_a_409_with_the_flag_the_page_looks_for(self):
        error = OwnLinkError("x", "halow0")
        self.assertEqual(error.status, 409)
        self.assertTrue(error.extra["own_link"])


class MiscTests(unittest.TestCase):
    def test_json_safe_maps_non_finite_floats_to_null(self):
        self.assertEqual(
            _json_safe({"a": float("nan"), "b": [float("inf"), 1.5], "c": (float("-inf"),)}),
            {"a": None, "b": [None, 1.5], "c": [None]},
        )

    def test_binary_and_app_are_importable_types(self):
        self.assertTrue(issubclass(Binary, tuple))
        self.assertTrue(callable(App))


if __name__ == "__main__":
    unittest.main()
