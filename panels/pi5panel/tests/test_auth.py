"""The admin password (scrypt, root-only file), the first-run setup code, sessions and throttling."""

import json
import os
import stat
import tempfile
import unittest

from fakes import read, write

from pi5panel.auth import (
    AUTH_FILE,
    SETUP_CODE_ALPHABET,
    SETUP_CODE_FILE,
    SETUP_CODE_LENGTH,
    LoginThrottle,
    PasswordStore,
    SessionTable,
    SetupCode,
)

# Built at run time so no password-shaped literal sits in the source.
GOOD = "-".join(("garden", "path", "42"))
OTHER = "-".join(("hedge", "trim", "17"))


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.state = os.path.join(self._dir.name, "state")


class PasswordStoreTests(TempDirCase):
    def test_set_then_verify(self):
        store = PasswordStore(self.state)
        self.assertFalse(store.exists())
        store.set(GOOD)
        self.assertTrue(store.exists())
        self.assertTrue(store.verify(GOOD))
        self.assertFalse(store.verify(OTHER))
        self.assertFalse(store.verify(""))

    def test_file_is_private_and_holds_no_plaintext(self):
        store = PasswordStore(self.state)
        store.set(GOOD)
        self.assertEqual(stat.S_IMODE(os.stat(store.path).st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(os.stat(self.state).st_mode), 0o700)
        text = read(store.path)
        self.assertNotIn(GOOD, text)
        record = json.loads(text)
        self.assertEqual(record["algorithm"], "scrypt")
        self.assertEqual(len(bytes.fromhex(record["hash"])), 32)

    def test_each_set_uses_a_new_salt(self):
        store = PasswordStore(self.state)
        store.set(GOOD)
        first = json.loads(read(store.path))["salt"]
        store.set(GOOD)
        self.assertNotEqual(first, json.loads(read(store.path))["salt"])

    def test_generation_changes_when_the_password_is_set_again(self):
        store = PasswordStore(self.state)
        self.assertIsNone(store.generation())
        store.set(GOOD)
        first = store.generation()
        store.set(OTHER)
        self.assertNotEqual(first, store.generation())

    def test_length_limits(self):
        store = PasswordStore(self.state)
        for bad in ("", "short", "x" * 1025):
            with self.assertRaises(ValueError):
                store.set(bad)
        self.assertFalse(store.exists())
        store.set("x" * 8)
        store.set("x" * 1024)

    def test_a_malformed_file_never_verifies_and_load_says_why(self):
        store = PasswordStore(self.state)
        os.makedirs(self.state)
        for text in (
            "not json",
            "{}",
            json.dumps({"algorithm": "md5"}),
            json.dumps({"algorithm": "scrypt", "n": 16384, "r": 8, "p": 1, "salt": "", "hash": ""}),
        ):
            write(store.path, text)
            self.assertFalse(store.verify(GOOD))
            with self.assertRaises(ValueError):
                store.load()

    def test_a_missing_file_does_not_verify(self):
        self.assertFalse(PasswordStore(self.state).verify(GOOD))

    def test_state_file_name(self):
        self.assertEqual(os.path.basename(PasswordStore(self.state).path), AUTH_FILE)


class SetupCodeTests(TempDirCase):
    def test_ensure_creates_a_private_code_and_keeps_it(self):
        setup = SetupCode(self.state)
        setup.ensure()
        code = read(setup.path).strip()
        self.assertEqual(len(code), SETUP_CODE_LENGTH)
        self.assertTrue(set(code) <= set(SETUP_CODE_ALPHABET))
        self.assertEqual(stat.S_IMODE(os.stat(setup.path).st_mode), 0o600)
        setup.ensure()
        self.assertEqual(read(setup.path).strip(), code)
        self.assertEqual(os.path.basename(setup.path), SETUP_CODE_FILE)

    def test_verify_ignores_case_and_spacing_but_not_content(self):
        setup = SetupCode(self.state)
        setup.ensure()
        code = read(setup.path).strip()
        self.assertTrue(setup.verify(code))
        self.assertTrue(setup.verify(" " + code.lower()[:5] + " " + code.lower()[5:]))
        self.assertFalse(setup.verify(code[:-1] + ("2" if code[-1] != "2" else "3")))
        self.assertFalse(setup.verify(""))

    def test_no_code_file_never_verifies(self):
        self.assertFalse(SetupCode(self.state).verify("ANYTHING"))

    def test_discard(self):
        setup = SetupCode(self.state)
        setup.ensure()
        setup.discard()
        self.assertFalse(os.path.exists(setup.path))
        setup.discard()  # already gone: no error

    def test_the_alphabet_has_no_lookalikes(self):
        for char in "01OIl":
            self.assertNotIn(char, SETUP_CODE_ALPHABET)


class SessionTableTests(unittest.TestCase):
    def test_create_and_check(self):
        sessions = SessionTable()
        token = sessions.create("g1")
        self.assertTrue(sessions.check(token, "g1"))
        self.assertFalse(sessions.check("not-a-token", "g1"))
        self.assertFalse(sessions.check(None, "g1"))
        self.assertFalse(sessions.check(token, None))

    def test_a_new_password_ends_old_sessions(self):
        sessions = SessionTable()
        token = sessions.create("g1")
        self.assertFalse(sessions.check(token, "g2"))
        self.assertFalse(sessions.check(token, "g1"))  # and it stays gone

    def test_idle_expiry_is_refreshed_by_use(self):
        clock = Clock()
        sessions = SessionTable(idle=100, clock=clock)
        token = sessions.create("g")
        clock.now += 90
        self.assertTrue(sessions.check(token, "g"))
        clock.now += 90
        self.assertTrue(sessions.check(token, "g"))
        clock.now += 100
        self.assertFalse(sessions.check(token, "g"))

    def test_destroy(self):
        sessions = SessionTable()
        token = sessions.create("g")
        sessions.destroy(token)
        self.assertFalse(sessions.check(token, "g"))
        sessions.destroy(None)
        sessions.destroy("unknown")

    def test_the_table_is_bounded_and_drops_the_idlest(self):
        clock = Clock()
        sessions = SessionTable(limit=2, clock=clock)
        first = sessions.create("g")
        clock.now += 1
        second = sessions.create("g")
        clock.now += 1
        third = sessions.create("g")
        self.assertFalse(sessions.check(first, "g"))
        self.assertTrue(sessions.check(second, "g"))
        self.assertTrue(sessions.check(third, "g"))

    def test_tokens_are_random_and_only_digests_are_kept(self):
        sessions = SessionTable()
        tokens = {sessions.create("g") for _ in range(20)}
        self.assertEqual(len(tokens), 20)
        for token in tokens:
            self.assertGreaterEqual(len(token), 40)
            self.assertNotIn(token, sessions._sessions)


class LoginThrottleTests(unittest.TestCase):
    def test_five_free_failures_then_a_thirty_second_lockout_that_doubles(self):
        # retry_after rounds up and adds a second, so a client told to wait never retries early.
        clock = Clock()
        throttle = LoginThrottle(clock=clock)
        for _ in range(4):
            throttle.failure("a")
            self.assertEqual(throttle.retry_after("a"), 0)
        throttle.failure("a")
        self.assertEqual(throttle.retry_after("a"), 31)
        clock.now += 31
        self.assertEqual(throttle.retry_after("a"), 0)
        throttle.failure("a")
        self.assertEqual(throttle.retry_after("a"), 61)

    def test_the_lockout_is_capped_at_fifteen_minutes(self):
        throttle = LoginThrottle(clock=Clock())
        for _ in range(40):
            throttle.failure("a")
        self.assertEqual(throttle.retry_after("a"), 901)

    def test_clients_are_independent_and_success_resets(self):
        throttle = LoginThrottle(clock=Clock())
        for _ in range(5):
            throttle.failure("a")
        self.assertGreater(throttle.retry_after("a"), 0)
        self.assertEqual(throttle.retry_after("b"), 0)
        throttle.success("a")
        self.assertEqual(throttle.retry_after("a"), 0)

    def test_old_failures_are_forgotten(self):
        clock = Clock()
        throttle = LoginThrottle(clock=clock)
        for _ in range(4):
            throttle.failure("a")
        clock.now += 901
        throttle.failure("a")  # counts as the first again
        self.assertEqual(throttle.retry_after("a"), 0)
        self.assertEqual(throttle._clients["a"][0], 1)

    def test_the_client_table_is_bounded(self):
        throttle = LoginThrottle(clock=Clock())
        throttle.MAX_CLIENTS = 3
        for name in "abcd":
            throttle.failure(name)
        self.assertLessEqual(len(throttle._clients), 3)


if __name__ == "__main__":
    unittest.main()
