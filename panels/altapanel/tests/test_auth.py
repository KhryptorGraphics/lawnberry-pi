import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest

from fakes import FakeClock
from altapanel.auth import LoginThrottle, PasswordStore, SessionTable

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASSWORD = "correct horse battery"


class PasswordStoreTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.store = PasswordStore(os.path.join(self.dir.name, "state"))

    def test_hash_is_salted_scrypt_in_a_private_file(self):
        self.store.set(PASSWORD)
        self.assertEqual(stat.S_IMODE(os.stat(self.store.path).st_mode), 0o600)
        with open(self.store.path) as handle:
            text = handle.read()
        first = json.loads(text)
        self.assertEqual(first["algorithm"], "scrypt")
        self.assertNotIn(PASSWORD, text)
        self.assertEqual(os.listdir(self.store.state_dir), ["auth.json"])  # no temporary file left behind
        self.store.set(PASSWORD)
        with open(self.store.path) as handle:
            second = json.load(handle)
        self.assertNotEqual(first["salt"], second["salt"])
        self.assertNotEqual(first["hash"], second["hash"])

    def test_verify(self):
        self.assertFalse(self.store.verify(PASSWORD))  # no file yet
        self.store.set(PASSWORD)
        self.assertTrue(self.store.verify(PASSWORD))
        self.assertFalse(self.store.verify(PASSWORD + " "))
        self.assertFalse(self.store.verify(""))
        with open(self.store.path, "w") as handle:
            handle.write("{broken")
        self.assertFalse(self.store.verify(PASSWORD))

    def test_short_password_is_refused(self):
        with self.assertRaises(ValueError):
            self.store.set("short")
        self.assertFalse(os.path.exists(self.store.path))

    def test_generation_changes_with_the_password(self):
        self.assertIsNone(self.store.generation())
        self.store.set(PASSWORD)
        before = self.store.generation()
        self.store.set(PASSWORD + "!")
        self.assertNotEqual(before, self.store.generation())


class SessionTableTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.sessions = SessionTable(clock=self.clock)

    def test_idle_expiry_is_sliding(self):
        token = self.sessions.create("gen")
        self.assertTrue(self.sessions.check(token, "gen"))
        self.clock.now += 11 * 3600
        self.assertTrue(self.sessions.check(token, "gen"))   # use refreshes the timer
        self.clock.now += 11 * 3600
        self.assertTrue(self.sessions.check(token, "gen"))
        self.clock.now += 12 * 3600
        self.assertFalse(self.sessions.check(token, "gen"))
        self.assertFalse(self.sessions.check(token, "gen"))

    def test_unknown_destroyed_and_stale_tokens(self):
        token = self.sessions.create("gen")
        self.assertNotEqual(token, self.sessions.create("gen"))
        self.assertGreaterEqual(len(token), 32)
        self.assertFalse(self.sessions.check(None, "gen"))
        self.assertFalse(self.sessions.check("", "gen"))
        self.assertFalse(self.sessions.check(token + "x", "gen"))
        self.assertFalse(self.sessions.check(token, None))      # password file gone
        self.assertTrue(self.sessions.check(token, "gen"))
        self.assertFalse(self.sessions.check(token, "new-gen"))  # password changed: signed out
        other = self.sessions.create("gen")
        self.sessions.destroy(other)
        self.assertFalse(self.sessions.check(other, "gen"))


class LoginThrottleTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.throttle = LoginThrottle(clock=self.clock)

    def test_lockout_grows_and_is_per_client(self):
        for _ in range(4):
            self.throttle.failure("10.0.0.5")
        self.assertEqual(self.throttle.retry_after("10.0.0.5"), 0)
        self.throttle.failure("10.0.0.5")
        self.assertEqual(self.throttle.retry_after("10.0.0.5"), 31)
        self.assertEqual(self.throttle.retry_after("10.0.0.6"), 0)
        self.clock.now += 30
        self.assertEqual(self.throttle.retry_after("10.0.0.5"), 0)
        self.throttle.failure("10.0.0.5")
        self.assertEqual(self.throttle.retry_after("10.0.0.5"), 61)
        for _ in range(20):
            self.throttle.failure("10.0.0.5")
        self.assertEqual(self.throttle.retry_after("10.0.0.5"), 901)

    def test_success_and_time_reset_the_count(self):
        for _ in range(4):
            self.throttle.failure("a")
        self.throttle.success("a")
        for _ in range(4):
            self.throttle.failure("a")
        self.assertEqual(self.throttle.retry_after("a"), 0)
        self.clock.now += 900
        self.throttle.failure("a")
        self.assertEqual(self.throttle.retry_after("a"), 0)


class CommandLineTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def run_cli(self, *args, stdin=""):
        return subprocess.run([sys.executable, "-m", "altapanel", *args], input=stdin, cwd=PROJECT,
                              capture_output=True, text=True, timeout=60)

    def test_passwd_reads_one_line_from_stdin(self):
        state = os.path.join(self.dir.name, "etc")
        result = self.run_cli("passwd", "--state-dir", state, stdin=PASSWORD + "\nignored second line\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(PASSWORD, result.stdout + result.stderr)
        store = PasswordStore(state)
        self.assertTrue(store.verify(PASSWORD))
        self.assertEqual(stat.S_IMODE(os.stat(store.path).st_mode), 0o600)

    def test_passwd_refuses_an_empty_password(self):
        result = self.run_cli("passwd", "--state-dir", self.dir.name, stdin="\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(os.path.exists(os.path.join(self.dir.name, "auth.json")))

    def test_serve_refuses_to_start_without_a_password(self):
        result = self.run_cli("serve", "--host", "127.0.0.1", "--port", "0", "--state-dir", self.dir.name)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("auth.json", result.stderr)
        self.assertIn("passwd", result.stderr)


if __name__ == "__main__":
    unittest.main()
