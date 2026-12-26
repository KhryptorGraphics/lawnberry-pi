import contextlib
import http.client
import io
import json
import os
import shutil
import stat
import tempfile
import threading
import time
import unittest
from unittest import mock

from fakes import I2CDETECT_MPU, FakeClock, FakeI2c, FakeRunner, FakeSenseHatBus
from altapanel.auth import PasswordStore
from altapanel.devices import Devices
from altapanel.halow import Halow
from altapanel.imu import Imu
from altapanel.network import Network
from altapanel.runner import CommandResult
from alta_imu.sampler import SenseHat
from altapanel.server import create_server
from altapanel.services import Services

PASSWORD = "correct horse battery"
JSON = {"Content-Type": "application/json"}
GOOD_SETTINGS = {"ssid": "pizero-halow0", "passphrase": None, "country": "US", "dhcp": True, "route_metric": 700}


class ServerCase(unittest.TestCase):
    """Runs the real HTTP server on an ephemeral loopback port with a fake
    command runner, a fake I2C bus and HaLow files in a temporary directory."""

    host = "127.0.0.1"
    runner_class = FakeRunner

    @classmethod
    def setUpClass(cls):
        cls.state_dir = tempfile.mkdtemp(prefix="altapanel-test-")
        PasswordStore(cls.state_dir).set(PASSWORD)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.state_dir)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="altapanel-files-")
        self.addCleanup(shutil.rmtree, self.tmp)
        self.paths = {name: os.path.join(self.tmp, name) for name in ("state.json", "settings.json", "apply", "wpa_cli")}
        self.sys_root = os.path.join(self.tmp, "sys")
        os.makedirs(os.path.join(self.sys_root, "bus/i2c/devices/i2c-1"))
        with open(os.path.join(self.sys_root, "bus/i2c/devices/i2c-1/name"), "w") as handle:
            handle.write("ffd1c000.i2c\n")
        self.runner = self.runner_class(apply_command=self.paths["apply"])
        self.runner.WPA_CLI = self.paths["wpa_cli"]
        self.runner.i2c = {1: I2CDETECT_MPU}
        services = Services(self.runner)
        self.halow = Halow(self.runner, services, state_path=self.paths["state.json"],
                           settings_path=self.paths["settings.json"], apply_command=self.paths["apply"],
                           wpa_cli=self.paths["wpa_cli"], morse_cli=self.runner.MORSE_CLI, sys_root=self.sys_root)
        self.sensehat = self.new_sensehat()
        self.i2c = FakeI2c({(1, 0x68): {0x75: 0x68, 0x6B: 0x00, 0x3C: 0x00, 0x3D: 0x40}})
        network = Network(self.runner, self.sys_root)
        self.server = create_server(self.host, 0, state_dir=self.state_dir, runner=self.runner, quiet=True,
                                    network=network, services=services,
                                    devices=Devices(self.runner, network, ask=lambda host: ["192.168.1.245"]),
                                    halow=self.halow, imu=Imu(self.runner, i2c=self.i2c, sys_root=self.sys_root,
                                                              dev_root=self.tmp), sensehat=self.sensehat)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01})
        self.thread.start()
        self.cookie = None

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def new_sensehat(self):
        """A sampler on a fake bus with 3 s of samples (not running a thread)."""
        bus = FakeSenseHatBus()
        clock, wall = FakeClock(100.0), FakeClock(1_800_000_000.0)
        hat = SenseHat(open_bus=lambda: bus, settings_path=os.path.join(self.tmp, "imu.json"), wall=wall,
                       monotonic=clock)
        for _ in range(30):
            bus.push((0, 0, 0), (0, 0, 16393), count=12)
            clock.now += 0.1
            wall.now += 0.1
            hat.step()
        return hat

    def install_halow(self, state=None, settings=None):
        """Simulate the HaLow client install: helper, CLI, settings, state."""
        for name in ("apply", "wpa_cli"):
            with open(self.paths[name], "w") as handle:
                handle.write("#!/bin/sh\n")
            os.chmod(self.paths[name], 0o755)
        with open(self.paths["settings.json"], "w") as handle:
            json.dump(settings or {"ssid": "pizero-halow0", "passphrase": "placeholder_passphrase", "country": "US",
                                   "dhcp": True, "route_metric": 700}, handle)
        os.chmod(self.paths["settings.json"], 0o600)
        with open(self.paths["state.json"], "w") as handle:
            json.dump(state or {"interface": "halow0", "driver_loaded": True, "associated": True,
                                "ssid": "pizero-halow0", "bssid": "0c:bf:74:00:00:aa", "signal_dbm": -61,
                                "freq_mhz": 916.0, "ipv4": "192.168.1.197/24", "gateway_reachable": True,
                                "since": 100, "reconnects": 2, "driver_reloads": 0,
                                "last_event": "associated", "updated": 4102444800}, handle)

    def read_settings(self) -> str:
        with open(self.paths["settings.json"]) as handle:
            return handle.read()

    def capture_stderr(self) -> io.StringIO:
        log = io.StringIO()
        redirect = contextlib.redirect_stderr(log)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)
        return log

    def request(self, method, path, body=None, headers=None, raw=None):
        """Returns (status, decoded JSON or text, response headers)."""
        connection = http.client.HTTPConnection(self.host, self.port, timeout=15)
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


GET_ROUTES = ("/api/overview", "/api/network", "/api/halow", "/api/imu", "/api/imu/samples", "/api/imu/csv?seconds=2",
              "/api/devices", "/api/services", "/api/services/log?unit=ssh.service")
POST_ROUTES = ("/api/halow/reconnect", "/api/halow/restart", "/api/halow/settings", "/api/imu/rescan",
               "/api/imu/config", "/api/imu/calibrate", "/api/imu/events/clear", "/api/services/restart", "/api/logout")


class AuthTest(ServerCase):
    def test_page_and_assets_load_without_a_session(self):
        status, page, headers = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn('id="login-form"', page)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
        self.assertEqual(headers["X-Frame-Options"], "DENY")
        for path, kind in (("/static/app.js", "javascript"), ("/static/style.css", "text/css"),
                           ("/static/favicon.svg", "image/svg+xml")):
            status, _, headers = self.get(path)
            self.assertEqual(status, 200)
            self.assertIn(kind, headers["Content-Type"])

    def test_static_files_cannot_escape_the_static_directory(self):
        for path in ("/static/../server.py", "/static/..%2fserver.py", "/static/%2e%2e/halow.py",
                     "/../../../etc/passwd", "/static//etc/passwd", "/static/", "/static/app.js/",
                     "/altapanel/server.py", "/static/index.html%00.js"):
            with self.subTest(path=path):
                self.assertEqual(self.get(path)[0], 404)

    def test_api_requires_a_session(self):
        for path in GET_ROUTES + ("/api/nope",):
            status, body, _ = self.get(path)
            self.assertEqual((status, set(body)), (401, {"error"}), path)
        for path in POST_ROUTES:
            self.assertEqual(self.post(path, {"unit": "halow-client.service"})[0], 401, path)
        self.cookie = "altapanel_session=forged-token"
        self.assertEqual(self.get("/api/overview")[0], 401)
        self.assertEqual(self.runner.calls, [])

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
        # Other cookies sent to this host (even malformed ones) do not get in the way.
        self.cookie = "theme=dark; bad cookie; " + cookie.split(";")[0]
        status, body, headers = self.get("/api/overview")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(self.post("/api/logout")[0], 200)
        self.assertEqual(self.get("/api/overview")[0], 401)

    def test_repeated_failures_lock_the_client_out(self):
        for _ in range(5):
            self.assertEqual(self.post("/api/login", {"password": "wrong password"})[0], 401)
        status, body, headers = self.post("/api/login", {"password": PASSWORD})  # even the right one
        self.assertEqual(status, 429)
        self.assertIn("Too many failed attempts", body["error"])
        self.assertGreater(int(headers["Retry-After"]), 0)

    def test_changing_the_password_ends_existing_sessions(self):
        self.login()
        self.assertEqual(self.get("/api/overview")[0], 200)
        store = PasswordStore(self.state_dir)
        try:
            store.set("a completely new password")
            self.assertEqual(self.get("/api/overview")[0], 401)
        finally:
            store.set(PASSWORD)


class RequestCheckTest(ServerCase):
    def setUp(self):
        super().setUp()
        self.login()
        self.install_halow()

    def test_state_changes_must_be_json_posts(self):
        body = json.dumps({}).encode()
        for content_type in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data", None):
            headers = {"Content-Type": content_type} if content_type else {}
            status, reply, _ = self.request("POST", "/api/halow/reconnect", raw=body, headers=headers)
            self.assertEqual(status, 403, content_type)
            self.assertIn("error", reply)
        status, _, _ = self.request("POST", "/api/login", raw=json.dumps({"password": PASSWORD}).encode(),
                                    headers={"Content-Type": "text/plain"})
        self.assertEqual(status, 403)
        self.assertEqual(self.runner.mutations(), [])
        status, _, _ = self.request("POST", "/api/halow/reconnect", raw=body,
                                    headers={"Content-Type": "application/json; charset=utf-8"})
        self.assertEqual(status, 200)

    def test_cross_origin_posts_are_refused(self):
        host = f"127.0.0.1:{self.port}"
        for origin in ("http://evil.example", f"http://127.0.0.1:{self.port + 1}", "null",
                       f"http://{host}.evil.example", "http://["):
            status, reply, _ = self.post("/api/halow/restart", {}, headers={"Origin": origin})
            self.assertEqual(status, 403, origin)
            self.assertIn("error", reply)
        self.assertEqual(self.runner.mutations(), [])
        self.assertEqual(self.post("/api/halow/restart", {}, headers={"Origin": f"http://{host}"})[0], 200)

    def test_changes_cannot_be_made_with_get(self):
        for path in ("/api/halow/reconnect", "/api/halow/restart", "/api/halow/settings",
                     "/api/services/restart?unit=halow-client.service", "/api/logout", "/api/login"):
            status, reply, _ = self.get(path)
            self.assertEqual(status, 405, path)
            self.assertIn("error", reply)
        self.assertEqual(self.runner.mutations(), [])
        self.assertEqual(self.post("/api/overview")[0], 405)
        self.assertEqual(self.get("/api/unknown")[0], 404)

    def test_bodies_must_be_small_json_objects(self):
        for raw in (b"{not json", b"[1, 2]", b'"text"', b"", b"\xff\xfe", b"[" * 5000):
            status, reply, _ = self.request("POST", "/api/halow/settings", raw=raw, headers=JSON)
            self.assertEqual(status, 400, raw[:20])
            self.assertIn("error", reply)
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        self.addCleanup(connection.close)
        connection.putrequest("POST", "/api/halow/settings")
        connection.putheader("Content-Type", "application/json")
        connection.putheader("Cookie", self.cookie)
        connection.putheader("Content-Length", str(64 * 1024 + 1))
        connection.endheaders()
        response = connection.getresponse()
        self.assertEqual(response.status, 413)
        self.assertEqual(self.runner.mutations(), [])

    def test_invalid_input_is_rejected_with_a_json_error(self):
        cases = [
            ("/api/halow/settings", {"values": "x"}),
            ("/api/halow/settings", {"values": {**GOOD_SETTINGS, "ssid": "x" * 33}}),
            ("/api/halow/settings", {"values": {**GOOD_SETTINGS, "passphrase": "short"}}),
            ("/api/halow/settings", {"values": {**GOOD_SETTINGS, "route_metric": 100}}),
            ("/api/halow/settings", {"values": {**GOOD_SETTINGS, "dhcp": "yes"}}),
            ("/api/halow/settings", {"values": {**GOOD_SETTINGS, "country": "us"}}),
            ("/api/services/restart", {"unit": "ssh.service"}),
            ("/api/services/restart", {"unit": "systemd-networkd.service"}),
            ("/api/services/restart", {}),
        ]
        for path, body in cases:
            with self.subTest(path=path, body=body):
                status, reply, _ = self.post(path, body)
                self.assertEqual(status, 400)
                self.assertEqual(set(reply), {"error"})
        self.assertEqual(self.get("/api/services/log?unit=../../etc/shadow")[0], 400)
        self.assertEqual(self.get("/api/services/log")[0], 400)
        self.assertEqual(self.runner.mutations(), [])


class AnotherProperty(FakeRunner):
    """The same kit at a second property: its house network and its USB Wi-Fi."""

    def __call__(self, argv, input=None, timeout=30):
        result = super().__call__(argv, input, timeout)
        out = result.stdout.replace("192.168.1.", "192.168.0.").replace("wlx3c330000831e", "wlx00c0ca000001")
        return CommandResult(result.returncode, out, result.stderr)


class AnotherPropertyTest(ServerCase):
    runner_class = AnotherProperty

    def setUp(self):
        with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False, encoding="utf-8") as site:
            site.write('PI_ADDRESS=192.168.0.60\nALTA_ADDRESS=192.168.0.63\n'
                       'PI_ACCESS_POINT="Porch AP,192.168.0.36,porch-halow"\n'
                       'ALTA_ACCESS_POINT="Shed AP,192.168.0.16,shed-halow"\n')
        self.addCleanup(os.unlink, site.name)
        patcher = mock.patch.dict(os.environ, {"LAWNBERRY_SITE_FILE": site.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        super().setUp()
        self.runner.halow_addresses = ["192.168.0.94/24"]
        self.login()

    def test_no_answer_or_page_names_the_first_property(self):
        deadline = time.monotonic() + 5
        while self.get("/api/devices")[1]["measuring"] and time.monotonic() < deadline:
            time.sleep(0.01)
        devices = self.get("/api/devices")[1]
        self.assertEqual(devices["lan_interface"], "wlx00c0ca000001")
        self.assertEqual([m["label"] for m in devices["machines"]], ["Shed AP", "Raspberry Pi 5",
                                                                     "Libre Computer Alta"])
        self.assertEqual(devices["machines"][2]["halow"], "192.168.0.94")
        for route in (*GET_ROUTES, "/", "/static/app.js"):
            status, body, _ = self.get(route)
            self.assertEqual(status, 200, route)
            text = body if isinstance(body, str) else json.dumps(body)
            for first in ("192.168.1.", "Pi Zero", "pizero", "Orange Pi", "orangepi", "wlx3c330000831e"):
                with self.subTest(route=route, first=first):
                    self.assertNotIn(first, text)


class ReadApiTest(ServerCase):
    def setUp(self):
        super().setUp()
        self.login()

    def test_overview(self):
        status, body, _ = self.get("/api/overview")
        self.assertEqual(status, 200)
        verdicts = {v["name"]: v for v in body["subsystems"]}
        self.assertEqual(verdicts["HaLow link"]["level"], "error")            # not set up in this test
        self.assertEqual(verdicts["Network"]["level"], "ok")
        self.assertEqual([m["name"] for m in body["devices"]["machines"]], ["pizero", "pi5", "ubuntu-22"])
        self.assertEqual(body["imu"]["state"], "running")
        self.assertTrue(body["hostname"])
        self.assertEqual([r["device"] for r in body["routes"]], ["eth0", "wlx3c330000831e"])
        self.assertEqual([i["name"] for i in body["interfaces"]], ["eth0", "wlx3c330000831e"])
        self.assertEqual(body["halow"], {"setup": False, "state": None, "error": ""})
        units = {u["unit"]: u for u in body["services"]}
        self.assertFalse(units["halow-client.service"]["installed"])
        self.assertTrue(units["ssh.service"]["installed"])
        self.assertEqual(list(units)[:3], ["altapanel.service", "halow-client.service", "halow-watchdog.service"])
        self.assertNotIn("glances.service", units)          # the full list is on the Services tab
        self.assertEqual(self.runner.mutations(), [])

    def test_network_marks_wifi_details(self):
        status, body, _ = self.get("/api/network")
        self.assertEqual(status, 200)
        wifi = next(i for i in body["interfaces"] if i["name"] == "wlx3c330000831e")
        self.assertEqual(wifi["networkd"]["setup"], "configured")
        self.assertEqual(body["via"], "")    # loopback is not a listed interface

    def test_halow_not_set_up(self):
        status, body, _ = self.get("/api/halow")
        self.assertEqual(status, 200)
        self.assertFalse(body["setup"])
        self.assertIsNone(body["state"])
        self.assertIsNone(body["settings"])
        self.assertFalse(body["can_apply"])
        self.assertFalse(body["interface_present"])
        self.assertEqual([u["installed"] for u in body["units"]], [False, False])
        self.assertEqual(self.post("/api/halow/reconnect")[0], 503)
        self.assertEqual(self.post("/api/halow/settings", {"values": GOOD_SETTINGS})[0], 503)

    def test_radio_figures_when_halow0_exists(self):
        self.install_halow()
        os.makedirs(os.path.join(self.sys_root, "class/net/halow0"))
        radio = self.get("/api/halow")[1]["radio"]
        self.assertEqual((radio["avg_rssi_dbm"], radio["noise_dbm"], radio["frequency_mhz"]), (-27, -90, 916.0))
        self.assertIsNone(self.get("/api/halow")[1]["radio"]["tx_mcs_recent"])   # cached, not re-read
        self.assertEqual(self.runner.mutations(), [])

    def test_halow_installed_never_reveals_the_passphrase(self):
        self.install_halow()
        status, body, _ = self.get("/api/halow")
        self.assertEqual(status, 200)
        self.assertTrue(body["state"]["associated"])
        self.assertEqual(body["state"]["signal_dbm"], -61)
        self.assertEqual(body["settings"]["passphrase_set"], True)
        self.assertNotIn("placeholder_passphrase", json.dumps(body))
        self.assertFalse(body["via_halow"])

    def test_imu_and_services(self):
        status, body, _ = self.get("/api/imu")
        self.assertEqual(status, 200)
        self.assertEqual(body["detection"]["detected"][0]["chip"], "MPU-6050")
        sampler = body["sampler"]
        self.assertEqual((sampler["state"], sampler["rate"]["samples"]), ("running", 360))
        self.assertAlmostEqual(sampler["latest"]["accel_g"][2], 1.0, places=3)
        self.assertEqual(body["analysis"]["window_1s"]["samples"], 119)
        self.assertEqual(self.post("/api/imu/rescan")[0], 200)
        self.assertEqual(len(self.runner.argvs("i2cdetect")), 2)
        status, body, _ = self.get("/api/imu/samples?since=0&rate=10&window=2")
        self.assertEqual((status, body["stride"]), (200, 12))
        self.assertEqual(len(body["rows"][0]), 10)
        status, text, headers = self.get("/api/imu/csv?seconds=2")
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("text/csv"))
        self.assertIn('attachment; filename="alta-imu-', headers["Content-Disposition"])
        self.assertTrue(text.startswith("time_unix_s,ax_g"))
        self.assertEqual(self.get("/api/imu/csv?seconds=600")[0], 400)
        self.assertEqual(self.post("/api/imu/config", {"values": {"odr": 1000}})[0], 400)
        self.assertEqual(self.post("/api/imu/calibrate", {"action": "explode"})[0], 400)
        status, body, _ = self.post("/api/imu/config", {"values": {"shock_g": 2.0}})
        self.assertEqual((status, body["config"]["shock_g"]), (200, 2.0))
        status, body, _ = self.get("/api/services")
        self.assertEqual(status, 200)
        self.assertEqual(body["restartable"], ["halow-client.service", "halow-watchdog.service"])
        status, body, _ = self.get("/api/services/log?unit=ssh.service")
        self.assertEqual(status, 200)
        self.assertIn("<script>", body["log"][0])     # served as JSON data, rendered as text
        self.assertEqual(self.runner.mutations(), [])

    def test_a_crashing_backend_is_contained(self):
        log = self.capture_stderr()

        class Broken:
            def state(self, rescan=False):
                raise RuntimeError("secret detail")

        self.server.app.imu = Broken()
        status, body, _ = self.get("/api/imu")
        self.assertEqual((status, body), (500, {"error": "Internal server error."}))
        self.assertIn("secret detail", log.getvalue())
        self.assertEqual(self.get("/api/overview")[0], 200)


class NoSamplerTest(ServerCase):
    def new_sensehat(self):
        return None

    def test_imu_routes_report_the_missing_sampler(self):
        self.login()
        status, body, _ = self.get("/api/imu")
        self.assertEqual((status, body["sampler"]), (200, None))
        self.assertEqual(self.get("/api/imu/samples")[0], 503)
        self.assertEqual(self.post("/api/imu/calibrate", {"action": "gyro"})[0], 503)
        verdicts = {v["name"]: v["level"] for v in self.get("/api/overview")[1]["subsystems"]}
        self.assertEqual(verdicts["IMU"], "error")


class HalowActionTest(ServerCase):
    def setUp(self):
        super().setUp()
        self.login()
        self.install_halow()

    def test_reconnect_and_restart(self):
        status, body, _ = self.post("/api/halow/reconnect")
        self.assertEqual(status, 200, body)
        self.assertIn([self.paths["wpa_cli"], "-p", "/run/wpa_supplicant_s1g", "-i", "halow0", "reassociate"],
                      self.runner.calls)
        status, body, _ = self.post("/api/halow/restart")
        self.assertEqual(status, 200, body)
        self.assertIn(["systemctl", "restart", "halow-client.service"], self.runner.calls)
        self.runner.wpa_result = self.runner.wpa_result._replace(stdout="FAIL\n")
        status, body, _ = self.post("/api/halow/reconnect")
        self.assertEqual((status, body["error"]), (502, "FAIL"))

    def test_settings_apply_keeps_passphrase_and_file_private(self):
        status, body, _ = self.post("/api/halow/settings", {"values": {**GOOD_SETTINGS, "route_metric": 800}})
        self.assertEqual(status, 200, body)
        self.assertIn("applied", body["message"])
        self.assertEqual(stat.S_IMODE(os.stat(self.paths["settings.json"]).st_mode), 0o600)
        with open(self.paths["settings.json"]) as handle:
            saved = json.load(handle)
        self.assertEqual((saved["passphrase"], saved["route_metric"]), ("placeholder_passphrase", 800))
        self.assertIn([self.paths["apply"]], self.runner.calls)
        self.assertNotIn("placeholder_passphrase", json.dumps(self.runner.calls))

    def test_failed_apply_restores_the_previous_settings(self):
        self.runner.apply_result = self.runner.apply_result._replace(
            returncode=1, stdout="", stderr="halow-client-apply: country EU does not match the driver\n")
        before = self.read_settings()
        status, body, _ = self.post("/api/halow/settings", {"values": {**GOOD_SETTINGS, "country": "EU"}})
        self.assertEqual((status, body["error"]), (502, "halow-client-apply: country EU does not match the driver"))
        self.assertEqual(self.read_settings(), before)

    def test_services_restart_is_limited_to_halow_units(self):
        self.assertEqual(self.post("/api/services/restart", {"unit": "halow-watchdog.service"})[0], 200)
        self.assertEqual(self.post("/api/services/restart", {"unit": "altapanel.service"})[0], 400)
        self.assertEqual(self.runner.argvs("restart"), [["systemctl", "restart", "halow-watchdog.service"]])


class OwnLinkTest(ServerCase):
    """The browser reaches the panel through halow0 (127.0.0.2 stands in for
    halow0's address): interrupting actions need an explicit confirmation."""

    host = "127.0.0.2"

    def setUp(self):
        super().setUp()
        self.runner.halow_addresses = ["127.0.0.2/8"]
        self.login()
        self.install_halow()

    def test_actions_over_halow_need_confirmation(self):
        self.assertTrue(self.get("/api/halow")[1]["via_halow"])
        for path, body in (("/api/halow/reconnect", {}), ("/api/halow/restart", {}),
                           ("/api/halow/settings", {"values": GOOD_SETTINGS}),
                           ("/api/services/restart", {"unit": "halow-client.service"})):
            status, reply, _ = self.post(path, body)
            self.assertEqual(status, 409, path)
            self.assertTrue(reply["own_link"])
            self.assertIn("halow0", reply["error"])
        self.assertEqual(self.runner.mutations(), [])
        self.assertEqual(self.post("/api/halow/reconnect", {"confirm_own_link": True})[0], 200)
        self.assertEqual(self.post("/api/services/restart", {"unit": "halow-watchdog.service"})[0], 200)


if __name__ == "__main__":
    unittest.main()


class NonFiniteJsonTest(ServerCase):
    """A non-finite float must never reach the browser: `response.json()` would
    throw and the tab would render nothing, with no message at all."""

    def test_json_safe_maps_non_finite_floats_to_null(self):
        from altapanel.server import _json_safe

        self.assertEqual(_json_safe(float("nan")), None)
        self.assertEqual(_json_safe(float("inf")), None)
        self.assertEqual(_json_safe(-float("inf")), None)
        self.assertEqual(_json_safe([1.5, float("nan")]), [1.5, None])
        self.assertEqual(_json_safe({"a": {"b": float("inf")}, "c": (1.0, "x")}),
                         {"a": {"b": None}, "c": [1.0, "x"]})
        self.assertEqual(_json_safe("text"), "text")

    def test_status_with_a_non_finite_sample_is_valid_json(self):
        self.login()
        sampler = self.sensehat
        original = sampler.status

        def nan_status():
            payload = original()
            payload["rate"]["measured_hz"] = float("nan")
            payload["latest"] = dict(payload.get("latest") or {}, roll_deg=float("inf"))
            return payload

        sampler.status = nan_status
        try:
            status, body, _ = self.get("/api/imu")
        finally:
            sampler.status = original
        self.assertEqual(status, 200)
        self.assertIsNone(body["sampler"]["rate"]["measured_hz"])
        self.assertIsNone(body["sampler"]["latest"]["roll_deg"])
