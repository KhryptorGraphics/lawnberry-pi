"""The GPS / RTK tab: profiles, the environment file rtk-corrections reads, the revert rule, and source tests."""

import json
import os
import stat
import tempfile
import time
import unittest

from fakes import (
    BASE,
    FakeRunner,
    NmeaServer,
    StreamServer,
    fail,
    fixture,
    read,
    rtcm_stream,
    write,
)

from pi5panel import rtk
from pi5panel.errors import CommandError, ConflictError, ValidationError
from pi5panel.services import Services

CASTER = "caster.example.org"
# Built at run time so no password-shaped literal sits in the source.
PASS_ONE = "-".join(("caster", "pass", "1"))
PASS_TWO = "-".join(("caster", "pass", "2"))


def env_text(**overrides):
    values = {
        "RTK_SOURCE": "ntrip",
        "NTRIP_CASTER": CASTER,
        "NTRIP_PORT": "2101",
        "NTRIP_MOUNT": "MOUNT1",
        "NTRIP_USER": "someone@example.org",
        "NTRIP_PASS": PASS_ONE,
        "RTK_BASE_ADDR": "",
        "RTK_BASE_PORT": "",
        "RTK_LAT": "12.0",
        "RTK_LON": "34.0",
        "RTK_HGT": "100.0",
    }
    values.update(overrides)
    return "".join(f"{k}={v}\n" for k, v in values.items())


def ntrip_form(**kw):
    form = {
        "type": "ntrip",
        "name": "Second caster",
        "host": "other.example.org",
        "port": 2101,
        "mount": "M2",
        "user": "me@example.org",
        "password": PASS_TWO,
    }
    form.update(kw)
    return form


def keys_in(value, found=None):
    found = set() if found is None else found
    if isinstance(value, dict):
        for key, item in value.items():
            found.add(key)
            keys_in(item, found)
    elif isinstance(value, list):
        for item in value:
            keys_in(item, found)
    return found


class ProfileTests(unittest.TestCase):
    def test_a_valid_ntrip_profile(self):
        profile = rtk.clean_profile(ntrip_form())
        self.assertEqual(
            (profile["type"], profile["host"], profile["port"], profile["mount"]),
            ("ntrip", "other.example.org", 2101, "M2"),
        )
        self.assertEqual(len(profile["id"]), 8)

    def test_a_valid_tcp_profile_has_no_mount(self):
        profile = rtk.clean_profile(
            {"type": "tcp", "name": "Base", "host": "192.168.1.61", "port": "5017"}
        )
        self.assertEqual(profile["port"], 5017)
        self.assertNotIn("mount", profile)
        self.assertNotIn("password", profile)

    def test_an_absent_password_keeps_the_previous_one_but_an_empty_one_clears_it(self):
        previous = rtk.clean_profile(ntrip_form())
        edited = rtk.clean_profile({**ntrip_form(name="Renamed"), "password": None}, previous)
        self.assertEqual((edited["id"], edited["password"]), (previous["id"], PASS_TWO))
        cleared = rtk.clean_profile({**ntrip_form(), "password": ""}, previous)
        self.assertEqual(cleared["password"], "")

    def test_rejections(self):
        bad = (
            {"type": "serial"},
            ntrip_form(port=0),
            ntrip_form(port=70000),
            ntrip_form(port="abc"),
            ntrip_form(host="bad host"),
            ntrip_form(host="-leading.example"),
            ntrip_form(name=""),
            ntrip_form(name="x" * 61),
            ntrip_form(mount="a b"),
            ntrip_form(mount=""),
            ntrip_form(user="a;b"),
            ntrip_form(password="has space"),
            ntrip_form(password='quote"d'),
            ntrip_form(password="$(reboot)"),
        )
        for form in bad:
            with self.assertRaises(rtk.SourceError, msg=form):
                rtk.clean_profile(form)

    def test_values_that_could_break_a_shell_environment_file_are_refused(self):
        for bad in ("a`b", "a$b", "a\nb", "a'b", "a\\b"):
            with self.assertRaises(rtk.SourceError):
                rtk.clean_profile(ntrip_form(password=bad))

    def test_target(self):
        self.assertEqual(rtk.target(rtk.clean_profile(ntrip_form())), "other.example.org:2101/M2")
        self.assertEqual(rtk.target({"type": "tcp", "host": "h", "port": 5017}), "h:5017")

    def test_position_is_rounded_and_bounded(self):
        self.assertEqual(
            rtk.clean_position({"lat": "12.34567", "lon": 34, "hgt": "100.04"}),
            {"lat": 12.3457, "lon": 34.0, "hgt": 100.0},
        )
        for bad in (
            {"lat": 91, "lon": 0, "hgt": 0},
            {"lat": 0, "lon": 181, "hgt": 0},
            {"lat": 0, "lon": 0, "hgt": 10000},
            {"lat": "x", "lon": 0, "hgt": 0},
            {"lat": 0},
        ):
            with self.assertRaises(rtk.SourceError):
                rtk.clean_position(bad)


class EnvTests(unittest.TestCase):
    def test_read_env_skips_comments_and_blank_lines(self):
        self.assertEqual(rtk.read_env("# c\nA=1\n\nB = 2\nnoise\n"), {"A": "1", "B": "2"})

    def test_identity_of_an_ntrip_file_a_tcp_file_and_an_own_base_file(self):
        self.assertEqual(
            rtk.env_identity(rtk.read_env(env_text()))[:4], ("ntrip", CASTER, "2101", "MOUNT1")
        )
        self.assertEqual(
            rtk.env_identity({"RTK_SOURCE": "tcp", "RTK_TCP_HOST": "h", "RTK_TCP_PORT": "5017"}),
            ("tcp", "h", "5017"),
        )
        # the repository's unit: a non-empty RTK_BASE_ADDR selects the own base whatever RTK_SOURCE says
        self.assertEqual(
            rtk.env_identity({"RTK_SOURCE": "ntrip", "RTK_BASE_ADDR": "h", "RTK_BASE_PORT": ""}),
            ("tcp", "h", "5017"),
        )
        self.assertEqual(rtk.env_identity({}), ("ntrip", None, None, None, None, None))

    def test_a_profile_and_the_file_written_for_it_have_the_same_identity(self):
        position = {"lat": 12.0, "lon": 34.0, "hgt": 100.0}
        for profile in (
            rtk.clean_profile(ntrip_form()),
            rtk.clean_profile(
                {"type": "tcp", "name": "Base", "host": "192.168.1.61", "port": 5017}
            ),
        ):
            text = rtk.render_env(profile, position, {})
            self.assertEqual(
                rtk.env_identity(rtk.read_env(text)), rtk.identity(profile), profile["type"]
            )

    def test_an_ntrip_file_clears_the_own_base_keys(self):
        text = rtk.render_env(
            rtk.clean_profile(ntrip_form()), {"lat": 1.0, "lon": 2.0, "hgt": 3.0}, {}
        )
        env = rtk.read_env(text)
        self.assertEqual(
            (env["RTK_SOURCE"], env["RTK_BASE_ADDR"], env["RTK_BASE_PORT"]), ("ntrip", "", "")
        )
        self.assertEqual((env["RTK_LAT"], env["RTK_LON"], env["RTK_HGT"]), ("1.0", "2.0", "3.0"))

    def test_an_own_base_file_sets_both_unit_dialects_and_keeps_the_ntrip_fallback(self):
        current = rtk.read_env(env_text())
        env = rtk.read_env(
            rtk.render_env(
                rtk.clean_profile(
                    {"type": "tcp", "name": "Base", "host": "192.168.1.61", "port": 5017}
                ),
                {"lat": 1.0, "lon": 2.0, "hgt": 3.0},
                current,
            )
        )
        self.assertEqual(
            (env["RTK_SOURCE"], env["RTK_TCP_HOST"], env["RTK_TCP_PORT"]),
            ("tcp", "192.168.1.61", "5017"),
        )
        self.assertEqual((env["RTK_BASE_ADDR"], env["RTK_BASE_PORT"]), ("192.168.1.61", "5017"))
        self.assertEqual(
            env["NTRIP_CASTER"], CASTER
        )  # so clearing RTK_BASE_ADDR returns to the caster
        self.assertEqual(env["NTRIP_PASS"], PASS_ONE)

    def test_stream_status_line(self):
        text = fixture("rtk-journal.txt")
        stamp = float(text.splitlines()[-1].split(None, 1)[0])
        status = rtk.parse_stream_status(text, stamp + 3.0)
        self.assertEqual(
            status,
            {
                "input": "connected",
                "output": "connected",
                "bytes": 8906319,
                "bps": 5845,
                "age_s": 3.0,
            },
        )

    def test_a_stale_or_absent_status_line(self):
        text = fixture("rtk-journal.txt")
        stamp = float(text.splitlines()[-1].split(None, 1)[0])
        self.assertIsNone(rtk.parse_stream_status(text, stamp + 60))
        self.assertIsNone(rtk.parse_stream_status("no status here\n", stamp))
        error = "1796643234.0 pi5 sh[1]: [E-W--] 10 B 0 bps x"
        self.assertEqual(rtk.parse_stream_status(error, 1796643235.0)["input"], "error")


class CutoverTests(unittest.TestCase):
    def test_the_rule_needs_consecutive_fixed_epochs_with_fresh_corrections(self):
        cutover = rtk.Cutover({"name": "B"}, {"name": "A"}, b"old", wall=1000.0)
        for _ in range(rtk.CUTOVER_EPOCHS - 1):
            self.assertFalse(cutover.observe(4, 1.0))
        self.assertTrue(cutover.observe(4, 1.0))
        self.assertEqual((cutover.best, cutover.epochs), (rtk.CUTOVER_EPOCHS, rtk.CUTOVER_EPOCHS))

    def test_a_float_epoch_or_old_corrections_or_unknown_age_resets_the_run(self):
        for quality, age in ((5, 1.0), (4, 5.0), (4, 9.0), (4, None), (1, 1.0)):
            cutover = rtk.Cutover({"name": "B"}, {"name": "A"}, b"", wall=0.0)
            for _ in range(10):
                cutover.observe(4, 1.0)
            cutover.observe(quality, age)
            self.assertEqual(cutover.consecutive, 0, (quality, age))
            self.assertEqual(cutover.best, 10)

    def test_the_public_view_never_carries_the_previous_file(self):
        cutover = rtk.Cutover({"name": "B"}, {"name": "A"}, PASS_ONE.encode(), wall=1000.0)
        view = cutover.public(1100.0)
        self.assertNotIn(PASS_ONE, json.dumps(view))
        self.assertEqual(
            (view["seconds_left"], view["needed"], view["state"]),
            (rtk.CUTOVER_WINDOW_S - 100, rtk.CUTOVER_EPOCHS, "watching"),
        )

    def test_a_finished_cutover_stops_counting(self):
        cutover = rtk.Cutover({"name": "B"}, {"name": "A"}, b"", wall=0.0)
        cutover.state = "reverted"
        self.assertFalse(cutover.observe(4, 1.0))
        self.assertEqual(cutover.public(5.0)["seconds_left"], 0)


class RtkCase(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        base = self._dir.name
        self.state_dir = os.path.join(base, "state")
        self.env_file = os.path.join(base, "etc", "rtk-ntrip")
        write(self.env_file, env_text(), 0o600)
        self.legacy = os.path.join(base, "legacy-sources.json")
        self.runner = FakeRunner()
        self.now = [10_000.0]
        self.rtk = self.make()

    def make(self, **kw):
        services = Services(self.runner, wall=lambda: 100.0, monotonic=lambda: 10.0)
        args = dict(
            state_dir=self.state_dir,
            env_file=self.env_file,
            legacy_sources=self.legacy,
            own_base=("192.168.1.61", 5017),
            wall=lambda: self.now[0],
            start_threads=False,
        )
        args.update(kw)
        return rtk.Rtk(self.runner, services, **args)

    def profile_id(self, predicate):
        return next(p["id"] for p in self.rtk._data["profiles"] if predicate(p))

    @property
    def own_id(self):
        return self.profile_id(lambda p: p["type"] == "tcp")

    @property
    def caster_id(self):
        return self.profile_id(lambda p: p["type"] == "ntrip")

    def restarts(self):
        return self.runner.commands("systemctl", "restart", rtk.CORRECTIONS_UNIT)


class SourcesTests(RtkCase):
    def test_first_run_adopts_what_rtk_corrections_runs_and_adds_the_own_base(self):
        sources = self.rtk.sources()
        self.assertEqual(
            [p["name"] for p in sources["profiles"]], [f"{CASTER} / MOUNT1", rtk.OWN_BASE_NAME]
        )
        self.assertEqual(sources["active"], self.caster_id)
        self.assertEqual(sources["running"]["target"], f"{CASTER}:2101/MOUNT1")
        own = next(p for p in sources["profiles"] if p["id"] == self.own_id)
        self.assertTrue(own["own_base"])
        self.assertEqual(own["target"], "192.168.1.61:5017")

    def test_passwords_never_leave_the_module(self):
        sources = self.rtk.sources()
        self.assertNotIn(PASS_ONE, json.dumps(sources))
        caster = next(p for p in sources["profiles"] if p["id"] == self.caster_id)
        self.assertTrue(caster["has_password"])
        self.assertNotIn("password", caster)
        self.assertNotIn(PASS_ONE, json.dumps(self.rtk.state_view()))

    def test_the_profile_file_is_private_and_survives_a_restart_of_the_panel(self):
        path = os.path.join(self.state_dir, rtk.SOURCES_FILE)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        again = self.make()
        self.assertEqual(again._data["profiles"], self.rtk._data["profiles"])

    def test_gps_admins_profiles_are_adopted_when_it_has_some(self):
        legacy = {
            "profiles": [
                {
                    "id": "abc123",
                    "name": "Legacy caster",
                    "type": "ntrip",
                    "host": "legacy.example.org",
                    "port": 2101,
                    "mount": "L1",
                    "user": "u@example.org",
                    "password": PASS_TWO,
                },
                {"id": "bad", "name": "", "type": "ntrip", "host": "x", "port": 1},
            ],
            "position": {"lat": 1.5, "lon": 2.5, "hgt": 3.5},
        }
        write(self.legacy, json.dumps(legacy))
        os.unlink(os.path.join(self.state_dir, rtk.SOURCES_FILE))
        adopted = self.make()
        self.assertEqual(
            [p["name"] for p in adopted._data["profiles"]], ["Legacy caster", rtk.OWN_BASE_NAME]
        )
        self.assertEqual(adopted._data["profiles"][0]["id"], "abc123")
        self.assertEqual(adopted._data["position"], {"lat": 1.5, "lon": 2.5, "hgt": 3.5})
        self.assertIsNone(adopted.active_id())  # the file on disk is the other caster

    def test_a_source_set_outside_the_panel_is_named_as_such(self):
        write(self.env_file, env_text(NTRIP_CASTER="unlisted.example.org", NTRIP_MOUNT="X"))
        running = self.rtk.sources()["running"]
        self.assertEqual(
            (running["name"], running["target"]),
            ("Set outside this panel", "unlisted.example.org:2101/X"),
        )

    def test_no_environment_file(self):
        os.unlink(self.env_file)
        sources = self.rtk.sources()
        self.assertEqual(sources["running"]["name"], "Not configured")
        self.assertFalse(sources["env_present"])


class ActivateTests(RtkCase):
    def test_switching_to_the_own_base_rewrites_the_file_and_restarts_the_unit(self):
        result = self.rtk.activate({"id": self.own_id})
        self.assertTrue(result["ok"])
        env = rtk.read_env(read(self.env_file))
        self.assertEqual(
            (env["RTK_SOURCE"], env["RTK_BASE_ADDR"], env["RTK_BASE_PORT"]),
            ("tcp", "192.168.1.61", "5017"),
        )
        self.assertEqual(env["NTRIP_PASS"], PASS_ONE)
        self.assertEqual(stat.S_IMODE(os.stat(self.env_file).st_mode), 0o600)
        self.assertEqual(len(self.restarts()), 1)
        self.assertEqual(self.rtk.active_id(), self.own_id)
        cutover = result["cutover"]
        self.assertEqual(
            (cutover["state"], cutover["to"]["name"], cutover["previous"]["name"]),
            ("watching", rtk.OWN_BASE_NAME, f"{CASTER} / MOUNT1"),
        )
        self.assertNotIn(PASS_ONE, json.dumps(result))

    def test_the_active_source_cannot_be_activated_again(self):
        with self.assertRaises(ConflictError):
            self.rtk.activate({"id": self.caster_id})
        self.assertEqual(self.restarts(), [])

    def test_unknown_and_malformed_requests(self):
        for values in ({"id": "nope"}, {}, "x"):
            with self.assertRaises(ValidationError):
                self.rtk.activate(values)

    def test_a_failed_restart_puts_the_previous_file_back(self):
        before = read(self.env_file)
        self.runner.add(
            lambda argv: argv[:3] == ["systemctl", "restart", rtk.CORRECTIONS_UNIT],
            fail("Job failed"),
        )
        with self.assertRaises(CommandError) as raised:
            self.rtk.activate({"id": self.own_id})
        self.assertIn("previous source file is back", str(raised.exception))
        self.assertEqual(read(self.env_file), before)
        self.assertEqual(
            len(self.restarts()), 2
        )  # the failed one and the restart of the restored file
        self.assertIsNone(self.rtk.cutover)

    def test_a_failed_restart_without_a_previous_file_removes_the_new_one(self):
        os.unlink(self.env_file)
        self.runner.add(
            lambda argv: argv[:3] == ["systemctl", "restart", rtk.CORRECTIONS_UNIT],
            fail("Job failed"),
        )
        with self.assertRaises(CommandError):
            self.rtk.activate({"id": self.own_id})
        self.assertFalse(os.path.exists(self.env_file))


class RevertRuleTests(RtkCase):
    def fixed_epochs(self, count, age=1.0):
        for _ in range(count):
            self.rtk._on_epoch({"quality": 4, "age": age})

    def test_confirmed_after_enough_fixed_epochs_and_never_reverted_afterwards(self):
        self.rtk.activate({"id": self.own_id})
        self.fixed_epochs(rtk.CUTOVER_EPOCHS)
        self.assertEqual(self.rtk.cutover.state, "confirmed")
        self.assertEqual(
            self.rtk.cutover.previous_env, b""
        )  # the old password is dropped from memory
        self.now[0] += rtk.CUTOVER_WINDOW_S + 100
        self.rtk.tick()
        self.assertEqual(self.rtk.cutover.state, "confirmed")
        self.assertEqual(rtk.read_env(read(self.env_file))["RTK_BASE_ADDR"], "192.168.1.61")

    def test_nothing_happens_before_the_deadline(self):
        before = read(self.env_file)
        self.rtk.activate({"id": self.own_id})
        self.fixed_epochs(10)
        self.now[0] += rtk.CUTOVER_WINDOW_S - 1
        self.rtk.tick()
        self.assertEqual(self.rtk.cutover.state, "watching")
        self.assertNotEqual(read(self.env_file), before)

    def test_an_unproven_switch_is_reverted_byte_for_byte_when_the_window_runs_out(self):
        before = read(self.env_file)
        self.rtk.activate({"id": self.own_id})
        self.fixed_epochs(299)
        self.now[0] += rtk.CUTOVER_WINDOW_S
        self.rtk.tick()
        cutover = self.rtk.cutover
        self.assertEqual(cutover.state, "reverted")
        self.assertEqual(read(self.env_file), before)
        self.assertEqual(len(self.restarts()), 2)
        self.assertIn("best run 299", cutover.message)
        self.assertIn(f"Reverted to {CASTER} / MOUNT1", cutover.message)
        self.assertEqual(self.rtk.active_id(), self.caster_id)

    def test_a_revert_whose_restart_fails_says_so(self):
        self.rtk.activate({"id": self.own_id})
        self.runner.add(
            lambda argv: argv[:3] == ["systemctl", "restart", rtk.CORRECTIONS_UNIT],
            fail("Job failed"),
        )
        self.now[0] += rtk.CUTOVER_WINDOW_S
        self.rtk.tick()
        self.assertEqual(self.rtk.cutover.state, "revert_failed")
        self.assertIn("Job failed", self.rtk.cutover.message)

    def test_a_second_switch_while_the_first_is_unproven_reverts_to_the_last_proven_file(self):
        before = read(self.env_file)
        self.rtk.save_profile(ntrip_form())
        second = self.profile_id(lambda p: p["name"] == "Second caster")
        self.rtk.activate({"id": self.own_id})  # unproven
        self.rtk.activate({"id": second})  # a switch on top of it
        self.assertEqual(self.rtk.cutover.previous["name"], f"{CASTER} / MOUNT1")
        self.now[0] += rtk.CUTOVER_WINDOW_S
        self.rtk.tick()
        self.assertEqual(
            read(self.env_file), before
        )  # not the own-base file that never proved itself

    def test_poor_epochs_do_not_confirm(self):
        self.rtk.activate({"id": self.own_id})
        for index in range(rtk.CUTOVER_EPOCHS * 2):
            self.rtk._on_epoch({"quality": 4 if index % 100 else 5, "age": 1.0})
        self.assertEqual(self.rtk.cutover.state, "watching")


class ProfileEditTests(RtkCase):
    def test_a_new_profile_is_saved(self):
        result = self.rtk.save_profile(ntrip_form())
        self.assertIn("Second caster", result["message"])
        self.assertEqual(len(self.rtk._data["profiles"]), 3)
        self.assertEqual(self.restarts(), [])  # saving never touches the running source

    def test_editing_an_inactive_profile_keeps_its_password_when_none_is_sent(self):
        self.rtk.save_profile(ntrip_form())
        second = self.profile_id(lambda p: p["name"] == "Second caster")
        self.rtk.save_profile({**ntrip_form(name="Renamed"), "id": second, "password": None})
        edited = next(p for p in self.rtk._data["profiles"] if p["id"] == second)
        self.assertEqual((edited["name"], edited["password"]), ("Renamed", PASS_TWO))

    def test_editing_the_active_profile_so_that_its_identity_changes_switches_to_it(self):
        caster = next(p for p in self.rtk._data["profiles"] if p["id"] == self.caster_id)
        result = self.rtk.save_profile({**caster, "id": caster["id"], "mount": "MOUNT9"})
        self.assertIn("Switched to", result["message"])
        self.assertEqual(rtk.read_env(read(self.env_file))["NTRIP_MOUNT"], "MOUNT9")
        self.assertEqual(len(self.restarts()), 1)

    def test_renaming_the_active_profile_does_not_restart_anything(self):
        caster = next(p for p in self.rtk._data["profiles"] if p["id"] == self.caster_id)
        self.rtk.save_profile({**caster, "id": caster["id"], "name": "Better name"})
        self.assertEqual(self.restarts(), [])

    def test_invalid_input_changes_nothing(self):
        for values in (ntrip_form(port=0), "x", {"id": "nope", **ntrip_form()}):
            with self.assertRaises(ValidationError):
                self.rtk.save_profile(values)
        self.assertEqual(len(self.rtk._data["profiles"]), 2)

    def test_delete(self):
        self.rtk.save_profile(ntrip_form())
        second = self.profile_id(lambda p: p["name"] == "Second caster")
        self.assertIn("deleted", self.rtk.delete_profile({"id": second})["message"])
        with self.assertRaises(ConflictError):
            self.rtk.delete_profile({"id": self.caster_id})  # in use
        with self.assertRaises(ValidationError):
            self.rtk.delete_profile({"id": "nope"})
        with self.assertRaises(ValidationError):
            self.rtk.delete_profile("x")


class ReadingTests(RtkCase):
    def test_the_view_has_no_position_anywhere(self):
        for second in range(3):
            for line in __import__("fakes").nmea_epoch(second).split(b"\n"):
                fields = rtk.nmea.parse(line.strip())
                if fields:
                    self.rtk.state.feed(fields)
        self.rtk.state.flush()
        view = self.rtk.state_view()
        self.assertEqual(view["fix"]["quality_name"], "RTK fixed")
        self.assertTrue(view["satellites"])
        self.assertEqual(view["stats"]["scatter"]["n"], 3)
        self.assertFalse({"lat", "lon", "hae", "hgt", "alt_hae", "alt_msl"} & keys_in(view))
        self.assertNotIn("30.46", json.dumps(view))

    def test_stream_status_age_is_brought_up_to_now(self):
        stamp = float(fixture("rtk-journal.txt").splitlines()[-1].split(None, 1)[0])
        self.now[0] = stamp + 2.0
        first = self.rtk.corrections()
        self.assertEqual(first["status"]["age_s"], 2.0)
        self.now[0] += 3.0
        self.assertEqual(self.rtk.corrections()["status"]["age_s"], 5.0)  # cached read, older now

    def test_a_failing_journal_read(self):
        self.runner.add(lambda argv: argv[0] == "journalctl", fail("No journal files were found."))
        corrections = self.rtk.corrections()
        self.assertIsNone(corrections["status"])
        self.assertIn("No journal files", corrections["error"])

    def test_summary_without_a_reader_connection(self):
        summary = self.rtk.summary()
        self.assertFalse(summary["connected"])
        self.assertEqual(summary["error"], "not connected yet")
        self.assertIsNone(summary["fix"])
        self.assertIsNone(summary["fix_age_s"])

    def test_the_view_lists_the_units_and_the_rule(self):
        view = self.rtk.state_view()
        self.assertEqual([u["unit"] for u in view["units"]], list(rtk.UNITS))
        self.assertEqual(view["rule"], {"window_s": 1200, "epochs": 300, "max_age_s": 5.0})
        self.assertEqual(view["receiver"]["bridge"], "127.0.0.1:5015")


class ReaderTests(unittest.TestCase):
    def wait_for(self, predicate, seconds=5.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if predicate():
                return True
            time.sleep(0.02)
        return False

    def test_the_reader_follows_the_bridge(self):
        server = NmeaServer(quality=4, age=1.0, period=0.02)
        self.addCleanup(server.close)
        epochs = []
        state = rtk.nmea.ReceiverState()
        reader = rtk.Reader(server.address, state, epochs.append)
        reader.start()
        self.addCleanup(reader.join, 5)
        self.addCleanup(reader.stop)
        self.assertTrue(self.wait_for(lambda: len(epochs) >= 3))
        self.assertTrue(reader.connected)
        self.assertIsNone(reader.error)
        self.assertEqual(epochs[-1]["quality"], 4)
        self.assertGreater(reader.last_rx, 0)

    def test_an_absent_bridge_is_an_error_message_not_a_crash(self):
        server = NmeaServer()
        address = server.address
        server.close()
        reader = rtk.Reader(address, rtk.nmea.ReceiverState(), lambda fix: None)
        reader.start()
        self.addCleanup(reader.join, 5)
        self.addCleanup(reader.stop)
        self.assertTrue(self.wait_for(lambda: reader.error and "NMEA bridge" in reader.error))
        self.assertFalse(reader.connected)


class SourceTestTests(RtkCase):
    """`test` reads a source for a moment and judges what a rover would get from it."""

    def add_tcp(self, port):
        self.rtk.save_profile(
            {"type": "tcp", "name": "Local test base", "host": "127.0.0.1", "port": port}
        )
        return self.profile_id(lambda p: p["name"] == "Local test base")

    def test_a_healthy_base(self):
        server = StreamServer(burst=rtcm_stream())
        self.addCleanup(server.close)
        result = self.rtk.test({"id": self.add_tcp(server.port)}, seconds=0.6)
        self.assertEqual(result["verdict"], "ok", result["checks"])
        self.assertGreater(result["frames"], 5)
        self.assertEqual(result["crc_errors"], 0)
        self.assertEqual(result["station_id"], 1234)
        self.assertAlmostEqual(result["antenna_height_m"], 1.5, places=3)
        self.assertEqual(result["receiver"], "LC29H 1.2")
        self.assertEqual(set(result["systems"]), {"GPS", "Galileo", "BeiDou"})
        self.assertLess(result["baseline_km"], 1.0)  # the uplink position in the file is the base's
        self.assertEqual(result["messages"][1006] > 0, True)
        self.assertFalse(
            {"lat", "lon", "x", "y", "z", "height"} & keys_in(result)
        )  # the base's position is never returned

    def test_a_far_away_base_is_a_warning(self):
        server = StreamServer(burst=rtcm_stream())
        self.addCleanup(server.close)
        self.rtk._data["position"] = {
            "lat": BASE[0] + 1.0,
            "lon": BASE[1],
            "hgt": BASE[2],
        }  # about 110 km away
        result = self.rtk.test({"id": self.add_tcp(server.port)}, seconds=0.4)
        self.assertEqual(result["verdict"], "warn")
        self.assertGreater(result["baseline_km"], 100)

    def test_a_stream_that_is_not_rtcm(self):
        server = StreamServer(burst=b"hello, this is not rtcm\r\n" * 20)
        self.addCleanup(server.close)
        result = self.rtk.test({"id": self.add_tcp(server.port)}, seconds=0.4)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("not RTCM 3", result["checks"][0]["text"])

    def test_a_silent_source(self):
        server = StreamServer()
        self.addCleanup(server.close)
        result = self.rtk.test({"id": self.add_tcp(server.port)}, seconds=0.4)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("no data arrived", result["checks"][0]["text"])

    def test_a_stream_without_the_base_position_fails(self):
        from fakes import message_msm

        from pi5panel import rtcm

        server = StreamServer(burst=rtcm.encode(message_msm(1074, 9, (2, 23))))
        self.addCleanup(server.close)
        result = self.rtk.test({"id": self.add_tcp(server.port)}, seconds=0.4)
        self.assertEqual(result["verdict"], "fail")
        self.assertTrue(any("No base position" in c["text"] for c in result["checks"]))

    def test_connection_refused(self):
        server = StreamServer()
        port = server.port
        server.close()
        with self.assertRaises(rtk.SourceError) as raised:
            self.rtk.test({"id": self.add_tcp(port)}, seconds=0.2)
        self.assertIn(f"127.0.0.1:{port}", str(raised.exception))

    def test_an_ntrip_caster_login(self):
        server = StreamServer(burst=rtcm_stream(), reply=b"ICY 200 OK\r\n\r\n", read_request=True)
        self.addCleanup(server.close)
        self.rtk.save_profile(
            ntrip_form(host="127.0.0.1", port=server.port, mount="GOOD", name="Local caster")
        )
        profile_id = self.profile_id(lambda p: p["name"] == "Local caster")
        result = self.rtk.test({"id": profile_id}, seconds=0.5)
        self.assertEqual(result["verdict"], "ok", result["checks"])
        request = server.requests[0].decode()
        self.assertTrue(request.startswith("GET /GOOD HTTP/1.0"))
        self.assertIn("Authorization: Basic ", request)
        self.assertIn("User-Agent: NTRIP pi5panel", request)
        self.assertNotIn(PASS_TWO, request)  # only the base64 of user:password is sent

    def test_caster_refusals_are_explained(self):
        cases = {
            b"SOURCETABLE 200 OK\r\nServer: x\r\n\r\n": "no mountpoint",
            b"HTTP/1.0 401 Unauthorized\r\n\r\n": "refused the user name or password",
            b"HTTP/1.1 503 Busy\r\n\r\n": "The caster answered",
        }
        for reply, expected in cases.items():
            server = StreamServer(reply=reply, read_request=True)
            self.addCleanup(server.close)
            self.rtk.save_profile(
                ntrip_form(host="127.0.0.1", port=server.port, name=f"caster {len(reply)}")
            )
            name = f"caster {len(reply)}"
            profile_id = self.profile_id(lambda p, n=name: p["name"] == n)
            with self.assertRaises(rtk.SourceError) as raised:
                self.rtk.test({"id": profile_id}, seconds=0.2)
            self.assertIn(expected, str(raised.exception))

    def test_a_second_test_while_one_runs_is_refused(self):
        self.rtk._test_lock.acquire()
        self.addCleanup(self.rtk._test_lock.release)
        with self.assertRaises(ConflictError):
            self.rtk.test({"id": self.own_id})

    def test_unknown_profile_and_bad_request(self):
        with self.assertRaises(ValidationError):
            self.rtk.test({"id": "nope"})
        with self.assertRaises(ValidationError):
            self.rtk.test("x")


if __name__ == "__main__":
    unittest.main()
