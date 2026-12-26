"""The command line: setting the admin password from stdin, and refusing to serve with a broken password file."""

import contextlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from unittest import mock

from fakes import FakeRunner, read, write

from pi5panel import __main__ as cli
from pi5panel.auth import AUTH_FILE, PasswordStore, SetupCode

PW = "-".join(("garden", "path", "42"))


def run(argv, stdin=""):
    out, err = io.StringIO(), io.StringIO()
    fake_in = io.StringIO(stdin)
    with (
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
        mock.patch.object(sys, "stdin", fake_in),
    ):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


class PasswdTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.state = os.path.join(self._dir.name, "state")

    def test_the_password_is_read_from_stdin_and_saved_privately(self):
        code, out, _ = run(["passwd", "--state-dir", self.state], PW + "\n")
        self.assertEqual(code, 0)
        store = PasswordStore(self.state)
        self.assertTrue(store.verify(PW))
        self.assertEqual(stat.S_IMODE(os.stat(store.path).st_mode), 0o600)
        self.assertNotIn(PW, out)
        self.assertNotIn(PW, read(store.path))

    def test_the_setup_code_is_discarded(self):
        SetupCode(self.state).ensure()
        run(["passwd", "--state-dir", self.state], PW + "\n")
        self.assertFalse(os.path.exists(SetupCode(self.state).path))

    def test_a_short_password_is_refused_and_nothing_is_written(self):
        code, _, err = run(["passwd", "--state-dir", self.state], "short\n")
        self.assertEqual(code, 1)
        self.assertIn("characters long", err)
        self.assertFalse(os.path.exists(os.path.join(self.state, AUTH_FILE)))

    def test_an_unwritable_state_directory(self):
        blocker = os.path.join(self._dir.name, "file")
        write(blocker, "x")
        code, _, err = run(["passwd", "--state-dir", os.path.join(blocker, "state")], PW + "\n")
        self.assertEqual(code, 1)
        self.assertIn("cannot write", err)


class ServeTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.state = os.path.join(self._dir.name, "state")
        self.client = os.path.join(self._dir.name, "run")

    def test_a_malformed_password_file_stops_the_panel_before_it_listens(self):
        write(os.path.join(self.state, AUTH_FILE), "not json", 0o600)
        with mock.patch("pi5panel.server.create_server") as create:
            code, _, err = run(["serve", "--state-dir", self.state, "--client-dir", self.client])
        self.assertEqual(code, 1)
        self.assertIn("cannot use", err)
        create.assert_not_called()

    def test_without_a_password_it_writes_a_setup_code_and_says_where(self):
        with mock.patch(
            "pi5panel.server.create_server", side_effect=OSError(98, "Address already in use")
        ):
            code, _, err = run(
                ["serve", "--state-dir", self.state, "--client-dir", self.client, "--port", "0"]
            )
        self.assertEqual(code, 1)  # the listen failed (mocked); the code was made first
        self.assertTrue(os.path.exists(os.path.join(self.state, "setup-code")))
        self.assertIn("setup code", err)
        self.assertIn("Address already in use", err)

    def test_defaults(self):
        captured = {}
        with mock.patch.object(
            cli, "_serve", side_effect=lambda args: captured.update(vars(args)) or 0
        ):
            cli.main(["serve"])
        self.assertEqual((captured["host"], captured["port"]), ("0.0.0.0", 1337))
        self.assertEqual(captured["state_dir"], "/etc/pi5panel")
        self.assertEqual(captured["alta_address"], "10.73.56.2")
        self.assertEqual((captured["nmea_host"], captured["nmea_port"]), ("127.0.0.1", 5015))
        self.assertEqual((captured["base_address"], captured["base_port"]), ("192.168.1.16", 5017))
        self.assertEqual(captured["backend_url"], "http://127.0.0.1:8081")

    def test_a_command_is_required(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main([])


class SiteFileTests(unittest.TestCase):
    """At another property the panel names that property's base station and access point."""

    def test_the_site_file_gives_the_own_base_and_the_access_point_name(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = directory.name
        site = os.path.join(base, "site.env")
        write(site, 'PI_ACCESS_POINT="Porch AP,192.168.0.36,porch-halow"  # serves the Pi\n'
                    'ALTA_ACCESS_POINT="Shed AP,192.168.0.16,shed-halow"\n')  # fmt: skip
        panel = {}

        def server(host, port, **components):
            panel.update(components)
            return mock.Mock()  # serve_forever returns at once

        with (
            mock.patch.dict(os.environ, {"LAWNBERRY_SITE_FILE": site}),
            mock.patch("pi5panel.server.create_server", server),
            mock.patch("pi5panel.runner.run_command", FakeRunner()),
            mock.patch.object(cli.signal, "signal"),
        ):
            code, _, _ = run(
                [
                    "serve",
                    "--state-dir", os.path.join(base, "state"),
                    "--client-dir", os.path.join(base, "run"),
                    "--rtk-env", os.path.join(base, "rtk-ntrip"),
                    "--nmea-port", "1",  # nothing listens there
                ]
            )  # fmt: skip
        self.assertEqual(code, 0)
        panel["rtk"].reader.stop()
        sources = panel["rtk"].sources()
        self.assertEqual(
            [(p["name"], p["target"]) for p in sources["profiles"] if p["own_base"]],
            [("Own base station (Shed AP, raw RTCM over TCP)", "192.168.0.16:5017")],
        )
        self.assertNotIn("192.168.1.", json.dumps(sources))
        self.assertEqual(panel["halow"].state()["access_point"], "Porch AP")


if __name__ == "__main__":
    unittest.main()
