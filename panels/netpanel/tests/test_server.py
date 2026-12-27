import contextlib
import http.client
import io
import json
import shutil
import tempfile
import threading
import time
import unittest

from fakes import CHECKPOINT_PREFIX, OFFICE_UUID, WIRED_UUID, FakeApBackend, FakeRunner

from netpanel.auth import PasswordStore
from netpanel.server import create_server

PASSWORD = "correct horse battery"
SECRET = "bench_wifi_passphrase"
JSON = {"Content-Type": "application/json"}


class ServerCase(unittest.TestCase):
    """Runs the real HTTP server on an ephemeral loopback port with a fake
    command runner and a fake access-point backend."""

    runner_class = FakeRunner
    network_only = False

    @classmethod
    def setUpClass(cls):
        cls.state_dir = tempfile.mkdtemp(prefix="netpanel-test-")
        PasswordStore(cls.state_dir).set(PASSWORD)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.state_dir)

    def new_backend(self):
        return FakeApBackend()

    def new_rtk_backend(self):
        return None

    def setUp(self):
        self.runner = self.runner_class()
        self.backend = self.new_backend()
        self.server = create_server("127.0.0.1", 0, state_dir=self.state_dir, runner=self.runner,
                                    ap_backend=self.backend, ap_unavailable="The backend could not be loaded.",
                                    rtk_backend=self.new_rtk_backend(),
                                    rtk_unavailable="The base-station backend could not be loaded.",
                                    network_only=self.network_only, quiet=True)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01})
        self.thread.start()
        self.cookie = None

    def tearDown(self):
        if self.backend:
            self.backend.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def capture_stderr(self) -> io.StringIO:
        """Collect what the server logs (tracebacks of contained failures)."""
        log = io.StringIO()
        redirect = contextlib.redirect_stderr(log)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)
        return log

    def request(self, method, path, body=None, headers=None, raw=None):
        """Returns (status, decoded JSON or text, response headers)."""
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            sent = dict(headers or {})
            data = raw
            if body is not None:
                data = json.dumps(body).encode()
                sent.setdefault("Content-Type", "application/json")
            if self.cookie:
                sent.setdefault("Cookie", self.cookie)
            connection.request(method, path, body=data, headers=sent)
            response = connection.getresponse()
            text = response.read().decode()
            if response.getheader("Content-Type", "").startswith("application/json"):
                return response.status, json.loads(text), response.headers
            return response.status, text, response.headers
        finally:
            connection.close()

    def get(self, path):
        return self.request("GET", path)

    def post(self, path, body=None, **kwargs):
        return self.request("POST", path, {} if body is None else body, **kwargs)

    def login(self):
        status, _, headers = self.post("/api/login", {"password": PASSWORD})
        self.assertEqual(status, 200)
        self.cookie = headers["Set-Cookie"].split(";")[0]

    def wait_for_job(self, radio):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            job = self.get("/api/ap")[1]["jobs"].get(radio)
            if job and job["state"] != "running":
                return job
            time.sleep(0.02)
        self.fail("the access-point job did not finish")


class AuthTest(ServerCase):
    def test_page_and_assets_load_without_a_session(self):
        status, page, headers = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn('id="login-form"', page)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
        for path, kind in (("/static/app.js", "javascript"), ("/static/style.css", "text/css")):
            status, _, headers = self.get(path)
            self.assertEqual(status, 200)
            self.assertIn(kind, headers["Content-Type"])

    def test_static_files_cannot_escape_the_static_directory(self):
        for path in ("/static/../server.py", "/static/..%2fserver.py", "/static/%2e%2e/nm.py",
                     "/../../../etc/passwd", "/static//etc/passwd", "/static/", "/static/app.js/",
                     "/netpanel/server.py", "/static/index.html%00.js"):
            with self.subTest(path=path):
                self.assertEqual(self.get(path)[0], 404)

    def test_api_requires_a_session(self):
        for path in ("/api/status", "/api/wifi/saved", "/api/interface?device=end0", "/api/ap", "/api/nope"):
            status, body, _ = self.get(path)
            self.assertEqual((status, set(body)), (401, {"error"}), path)
        for path in ("/api/wifi/join", "/api/confirm", "/api/revert", "/api/ap/apply", "/api/logout",
                     "/api/device/disconnect"):
            self.assertEqual(self.post(path, {"device": "end0"})[0], 401, path)
        self.cookie = "netpanel_session=forged-token"
        self.assertEqual(self.get("/api/status")[0], 401)
        self.assertEqual(self.runner.calls, [])
        self.assertEqual(self.backend.applied, [])

    def test_wrong_password_is_refused(self):
        status, body, headers = self.post("/api/login", {"password": "wrong password"})
        self.assertEqual(status, 401)
        self.assertEqual(body, {"error": "Wrong password."})
        self.assertNotIn("Set-Cookie", headers)
        for payload in ({}, {"password": ""}, {"password": 12345678}, {"password": ["x"]}):
            self.assertEqual(self.post("/api/login", payload)[0], 400)

    def test_login_sets_a_strict_http_only_cookie_and_logout_ends_the_session(self):
        status, body, headers = self.post("/api/login", {"password": PASSWORD})
        self.assertEqual((status, body), (200, {"ok": True}))
        cookie = headers["Set-Cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Strict", cookie)
        self.cookie = cookie.split(";")[0]
        # Other cookies sent to this host (even malformed ones) do not get in the way.
        self.cookie = "theme=dark; bad cookie; " + self.cookie
        status, body, headers = self.get("/api/status")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual([d["name"] for d in body["devices"]], ["end0", "wlan0", "wlan1"])
        self.assertEqual(self.post("/api/logout")[0], 200)
        self.assertEqual(self.get("/api/status")[0], 401)

    def test_repeated_failures_lock_the_client_out(self):
        for _ in range(5):
            self.assertEqual(self.post("/api/login", {"password": "wrong password"})[0], 401)
        status, body, headers = self.post("/api/login", {"password": PASSWORD})  # even the right one
        self.assertEqual(status, 429)
        self.assertIn("Too many failed attempts", body["error"])
        self.assertGreater(int(headers["Retry-After"]), 0)

    def test_changing_the_password_ends_existing_sessions(self):
        self.login()
        self.assertEqual(self.get("/api/status")[0], 200)
        store = PasswordStore(self.state_dir)
        try:
            store.set("a completely new password")
            self.assertEqual(self.get("/api/status")[0], 401)
        finally:
            store.set(PASSWORD)


class RequestCheckTest(ServerCase):
    def setUp(self):
        super().setUp()
        self.login()

    def test_state_changes_must_be_json_posts(self):
        body = json.dumps({"device": "end0"}).encode()
        for content_type in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data", None):
            headers = {"Content-Type": content_type} if content_type else {}
            status, reply, _ = self.request("POST", "/api/device/disconnect", raw=body, headers=headers)
            self.assertEqual(status, 403, content_type)
            self.assertIn("error", reply)
        # The login endpoint is covered too.
        status, _, _ = self.request("POST", "/api/login", raw=json.dumps({"password": PASSWORD}).encode(),
                                    headers={"Content-Type": "text/plain"})
        self.assertEqual(status, 403)
        # A charset parameter is fine.
        status, _, _ = self.request("POST", "/api/device/disconnect", raw=body,
                                    headers={"Content-Type": "application/json; charset=utf-8"})
        self.assertEqual(status, 200)
        self.assertEqual(len(self.runner.argvs("disconnect")), 1)

    def test_cross_origin_posts_are_refused(self):
        host = f"127.0.0.1:{self.port}"
        for origin in ("http://evil.example", f"http://127.0.0.1:{self.port + 1}", "null",
                       f"http://{host}.evil.example", "http://["):
            status, reply, _ = self.post("/api/device/disconnect", {"device": "end0"}, headers={"Origin": origin})
            self.assertEqual(status, 403, origin)
            self.assertIn("error", reply)
        self.assertEqual(self.runner.mutations(), [])
        status, _, _ = self.post("/api/device/disconnect", {"device": "end0"},
                                 headers={"Origin": f"http://{host}"})
        self.assertEqual(status, 200)

    def test_changes_cannot_be_made_with_get(self):
        for path in ("/api/device/disconnect?device=end0", "/api/wifi/join?device=wlan0&ssid=x",
                     "/api/confirm", "/api/revert", "/api/ap/apply", "/api/logout", "/api/login"):
            status, reply, _ = self.get(path)
            self.assertEqual(status, 405, path)
            self.assertIn("error", reply)
        self.assertEqual(self.runner.mutations(), [])
        self.assertEqual(self.post("/api/status")[0], 405)
        self.assertEqual(self.get("/api/unknown")[0], 404)

    def test_bodies_must_be_small_json_objects(self):
        for raw in (b"{not json", b"[1, 2]", b'"text"', b"", b"\xff\xfe", b"[" * 5000):
            status, reply, _ = self.request("POST", "/api/device/disconnect", raw=raw, headers=JSON)
            self.assertEqual(status, 400, raw[:20])
            self.assertIn("error", reply)
        # Refused on the declared length alone, before any of the body is read.
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        self.addCleanup(connection.close)
        connection.putrequest("POST", "/api/device/disconnect")
        connection.putheader("Content-Type", "application/json")
        connection.putheader("Cookie", self.cookie)
        connection.putheader("Content-Length", str(64 * 1024 + 1))
        connection.endheaders()
        response = connection.getresponse()
        self.assertEqual(response.status, 413)
        self.assertIn("error", json.loads(response.read()))
        # Exactly at the limit is accepted (and then fails validation, not size).
        padded = json.dumps({"device": "nope", "pad": ""}).encode()
        padded = padded[:-2] + b"x" * (64 * 1024 - len(padded)) + b'"}'
        self.assertEqual(len(padded), 64 * 1024)
        self.assertEqual(self.request("POST", "/api/device/disconnect", raw=padded, headers=JSON)[0], 400)
        self.assertEqual(self.runner.mutations(), [])

    def test_invalid_input_is_rejected_with_a_json_error(self):
        cases = [
            ("/api/device/disconnect", {"device": "eth7"}),
            ("/api/device/connect", {"device": "wlan1"}),
            ("/api/device/connect", {}),
            ("/api/wifi/scan", {"device": "end0"}),
            ("/api/wifi/join", {"device": "wlan0", "ssid": "x" * 33}),
            ("/api/wifi/join", {"device": "wlan0", "ssid": "Net", "passphrase": "short"}),
            ("/api/wifi/join", {"device": "wlan0", "ssid": "Net", "hidden": "yes"}),
            ("/api/wifi/forget", {"uuid": WIRED_UUID}),
            ("/api/interface", {"device": "end0", "uuid": WIRED_UUID, "method": "manual",
                                "address": "300.1.1.1", "prefix": 24, "autoconnect": True}),
            ("/api/interface", {"device": "end0", "uuid": WIRED_UUID, "method": "manual",
                                "address": "192.168.1.5", "prefix": 40, "autoconnect": True}),
            ("/api/interface", {"device": "end0", "uuid": OFFICE_UUID, "method": "auto", "autoconnect": True}),
            ("/api/ap/apply", {"radio": "wlan9", "values": {}}),
            ("/api/ap/apply", {"radio": "wlan1", "values": "enabled"}),
            ("/api/ap/apply", {"radio": "wlan1", "values": {"ssid": ["nested"]}}),
        ]
        for path, body in cases:
            with self.subTest(path=path, body=body):
                status, reply, _ = self.post(path, body)
                self.assertEqual(status, 400)
                self.assertEqual(set(reply), {"error"})
                self.assertTrue(reply["error"])
        self.assertEqual(self.get("/api/interface")[0], 400)
        self.assertEqual(self.get("/api/interface?device=nope")[0], 400)
        self.assertEqual(self.runner.mutations(), [])
        self.assertEqual(self.backend.applied, [])


class NetworkApiTest(ServerCase):
    def setUp(self):
        super().setUp()
        self.login()

    def test_read_only_routes(self):
        status, body, _ = self.get("/api/status")
        self.assertEqual(status, 200)
        self.assertEqual(set(body), {"devices", "routes", "pending", "hostname"})
        self.assertEqual(body["routes"][0]["device"], "end0")
        self.assertFalse(next(d for d in body["devices"] if d["name"] == "wlan1")["managed"])
        status, body, _ = self.get("/api/wifi/saved")
        self.assertEqual(status, 200)
        self.assertIn("Home: 5G", [p["name"] for p in body["profiles"]])
        status, body, _ = self.get("/api/interface?device=wlan0")
        self.assertEqual((status, body["profiles"][0]["address"]), (200, "192.168.1.61"))
        status, body, _ = self.post("/api/wifi/scan", {"device": "wlan0"})
        self.assertEqual(status, 200)
        self.assertIn("<img src=x onerror=alert(1)>", [n["ssid"] for n in body["networks"]])
        self.assertEqual(self.runner.mutations(), [])

    def test_change_then_confirm(self):
        status, body, _ = self.post("/api/interface", {
            "device": "end0", "uuid": WIRED_UUID, "method": "manual", "address": "192.168.1.50",
            "prefix": 24, "gateway": "192.168.1.1", "dns": ["192.168.1.1"], "metric": None,
            "autoconnect": True})
        self.assertEqual(status, 200)
        self.assertEqual(body["pending"]["state"], "pending")
        self.assertTrue(0 < body["pending"]["seconds_remaining"] <= 90)
        order = [argv[6] if argv[0] == "busctl" else argv[2] for argv in self.runner.mutations()]
        self.assertEqual(order, ["CheckpointCreate", "modify", "reapply"])
        self.assertEqual(self.get("/api/status")[1]["pending"]["description"], body["pending"]["description"])

        # Only one change at a time.
        for path, payload in (("/api/device/disconnect", {"device": "wlan0"}),
                              ("/api/wifi/join", {"device": "wlan0", "ssid": "Net"}),
                              ("/api/wifi/forget", {"uuid": OFFICE_UUID}),
                              ("/api/ap/apply", {"radio": "wlan1", "values": {"enabled": False}})):
            status, reply, _ = self.post(path, payload)
            self.assertEqual(status, 409, path)
            self.assertIn("error", reply)
        self.assertEqual(len(self.runner.mutations()), 3)
        self.assertEqual(self.backend.applied, [])

        status, body, _ = self.post("/api/confirm")
        self.assertEqual((status, body["pending"]), (200, None))
        self.assertEqual(self.runner.destroyed, [f"{CHECKPOINT_PREFIX}1"])
        self.assertEqual(self.runner.rollbacks, [])
        self.assertIsNone(self.get("/api/status")[1]["pending"])
        self.assertEqual(self.post("/api/confirm")[0], 409)
        self.assertEqual(self.post("/api/device/disconnect", {"device": "wlan0"})[0], 200)

    def test_change_then_revert(self):
        self.assertEqual(self.post("/api/device/disconnect", {"device": "wlan0"})[0], 200)
        status, body, _ = self.post("/api/revert")
        self.assertEqual((status, body["pending"]), (200, None))
        self.assertEqual(self.runner.rollbacks, [f"{CHECKPOINT_PREFIX}1"])
        self.assertEqual(self.runner.destroyed, [])
        self.assertIsNone(self.get("/api/status")[1]["pending"])
        self.assertEqual(self.post("/api/revert")[0], 409)

    def test_failed_change_is_rolled_back_and_reported(self):
        self.runner.fail_when(lambda argv: "disconnect" in argv, "Error: Device 'wlan0' is busy.")
        status, body, _ = self.post("/api/device/disconnect", {"device": "wlan0"})
        self.assertEqual(status, 502)
        self.assertIn("Device 'wlan0' is busy", body["error"])
        self.assertEqual(self.runner.rollbacks, [f"{CHECKPOINT_PREFIX}1"])
        self.assertIsNone(self.get("/api/status")[1]["pending"])

    def test_wifi_join_keeps_the_passphrase_out_of_every_command_line(self):
        status, body, _ = self.post("/api/wifi/join", {"device": "wlan0", "ssid": "Cafe", "passphrase": SECRET})
        self.assertEqual(status, 200)
        self.assertNotIn(SECRET, json.dumps(body))
        self.assertEqual(self.post("/api/confirm")[0], 200)
        self.get("/api/status")
        self.get("/api/wifi/saved")
        self.assertEqual([stdin for _, stdin in self.runner.calls if stdin is not None], [SECRET + "\n"])
        for argv, _ in self.runner.calls:
            for secret in (SECRET, PASSWORD):
                self.assertFalse(any(secret in arg for arg in argv), argv)


class AccessPointApiTest(ServerCase):
    def setUp(self):
        super().setUp()
        self.login()

    def test_radios_and_relay_are_listed(self):
        status, body, _ = self.get("/api/ap")
        self.assertEqual(status, 200)
        self.assertTrue(body["available"])
        self.assertEqual([r["id"] for r in body["radios"]], ["wlan1", "halow0"])
        self.assertEqual(body["radios"][0]["fields"], FakeApBackend.FIELDS)
        self.assertEqual(body["radios"][0]["values"]["ssid"], "Pi-AP")
        self.assertEqual(body["radios"][0]["state"]["clients"][0]["mac"], "de:ad:be:ef:00:01")
        self.assertEqual(body["radios"][1]["note"], "Radio not plugged in.")
        self.assertEqual(body["relay"]["uplink"], "wlan0")
        self.assertEqual((body["jobs"], body["busy"], body["error"]), ({}, False, ""))

    def test_form_submit_reaches_the_backend(self):
        values = {"enabled": True, "ssid": "New-AP", "passphrase": "bench_ap_passphrase",
                  "channel": "1", "tx_power": 17.5}
        status, body, _ = self.post("/api/ap/apply", {"radio": "wlan1", "values": values})
        self.assertEqual(status, 202)
        self.assertEqual(body["job"]["radio"], "wlan1")
        job = self.wait_for_job("wlan1")
        self.assertEqual((job["id"], job["state"], job["error"]), (body["job"]["id"], "done", ""))
        self.assertEqual(self.backend.applied, [("wlan1", values)])
        self.assertEqual(self.get("/api/ap")[1]["radios"][0]["values"], values)
        # Access-point changes are not NetworkManager changes: no checkpoint, no commands.
        self.assertEqual(self.runner.calls, [])

    def test_ap_error_text_is_passed_on_verbatim(self):
        values = {"enabled": True, "ssid": "New-AP", "passphrase": "short", "channel": "1", "tx_power": 20}
        self.assertEqual(self.post("/api/ap/apply", {"radio": "wlan1", "values": values})[0], 202)
        job = self.wait_for_job("wlan1")
        self.assertEqual((job["state"], job["error"]), ("error", "The passphrase must be at least 8 characters."))
        self.assertEqual(self.backend.applied, [])
        self.assertEqual(self.get("/api/ap")[1]["radios"][0]["values"]["ssid"], "Pi-AP")

    def test_backend_crash_in_apply_is_contained(self):
        log = self.capture_stderr()
        self.post("/api/ap/apply", {"radio": "wlan1", "values": {"ssid": "crash"}})
        job = self.wait_for_job("wlan1")
        self.assertEqual(job["state"], "error")
        self.assertIn("ZeroDivisionError", job["error"])
        self.assertIn("Traceback", log.getvalue())  # the service log gets the details
        self.assertEqual(self.get("/api/status")[0], 200)
        self.assertEqual(self.post("/api/ap/apply", {"radio": "wlan1", "values": {"ssid": "ok"}})[0], 202)
        self.assertEqual(self.wait_for_job("wlan1")["state"], "done")

    def test_slow_apply_does_not_block_the_panel_and_excludes_other_changes(self):
        self.get("/api/ap")
        self.backend.release.clear()
        self.assertEqual(self.post("/api/ap/apply", {"radio": "wlan1", "values": {"ssid": "Slow"}})[0], 202)
        self.assertTrue(self.backend.started.wait(5))

        status, body, _ = self.get("/api/ap")  # answers at once with the last known radios
        self.assertEqual(status, 200)
        self.assertTrue(body["busy"])
        self.assertEqual(body["jobs"]["wlan1"]["state"], "running")
        self.assertEqual(body["radios"][0]["values"]["ssid"], "Pi-AP")
        self.assertEqual(self.get("/api/status")[0], 200)
        # Neither a second apply nor a NetworkManager change may overlap it.
        self.assertEqual(self.post("/api/ap/apply", {"radio": "wlan1", "values": {"ssid": "Again"}})[0], 409)
        status, reply, _ = self.post("/api/device/disconnect", {"device": "wlan0"})
        self.assertEqual(status, 409)
        self.assertIn("access-point", reply["error"])
        self.assertEqual(self.runner.mutations(), [])

        self.backend.release.set()
        self.assertEqual(self.wait_for_job("wlan1")["state"], "done")
        self.assertEqual(self.backend.applied, [("wlan1", {"ssid": "Slow"})])
        self.assertEqual(self.post("/api/device/disconnect", {"device": "wlan0"})[0], 200)

    def test_broken_backend_does_not_break_the_rest(self):
        log = self.capture_stderr()
        self.backend.broken = True
        status, body, _ = self.get("/api/ap")
        self.assertEqual(status, 200)
        self.assertEqual((body["radios"], body["relay"]), ([], None))
        self.assertIn("radio driver exploded", body["error"])
        self.assertIn("relay exploded", body["error"])
        self.assertIn("Traceback", log.getvalue())
        self.assertEqual(self.get("/api/status")[0], 200)
        self.assertEqual(self.post("/api/device/disconnect", {"device": "wlan0"})[0], 200)


class NoBackendTest(ServerCase):
    def new_backend(self):
        return None

    def test_panel_works_without_an_access_point_backend(self):
        self.login()
        status, body, _ = self.get("/api/ap")
        self.assertEqual((status, body["available"], body["radios"]), (200, False, []))
        self.assertEqual(body["error"], "The backend could not be loaded.")
        status, body, _ = self.post("/api/ap/apply", {"radio": "wlan1", "values": {}})
        self.assertEqual((status, body), (503, {"error": "The backend could not be loaded."}))
        self.assertEqual(self.get("/api/status")[0], 200)
        self.assertEqual(self.post("/api/device/disconnect", {"device": "wlan0"})[0], 200)


if __name__ == "__main__":
    unittest.main()
