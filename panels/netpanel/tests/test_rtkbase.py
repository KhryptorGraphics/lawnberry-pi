import json
import os
import shutil
import socket
import tempfile
import threading
import time
import unittest

from test_server import ServerCase

from netpanel import rtcm, rtkbase
from netpanel.runner import CommandResult

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "lc29h-msm7.rtcm")
CONFIGURE = "/usr/local/sbin/rtk-base-configure"
SURVEY_ECEF = ["-238237.5691", "-4510510.9654", "4488496.1410"]   # trailing zero must survive


def fixture_bytes() -> bytes:
    with open(FIXTURE, "rb") as source:
        return source.read()


def frame(payload: bytes) -> bytes:
    head = bytes([rtcm.PREAMBLE, len(payload) >> 8, len(payload) & 0xFF]) + payload
    return head + rtcm.crc24q(head).to_bytes(3, "big")


class BitWriter:
    def __init__(self):
        self.value = 0
        self.bits = 0

    def put(self, width: int, value: int) -> None:
        self.value = (self.value << width) | (value & ((1 << width) - 1))
        self.bits += width

    def payload(self) -> bytes:
        pad = -self.bits % 8
        return (self.value << pad).to_bytes((self.bits + pad) // 8, "big")


def msm4_from(msm7_payload: bytes, cnr_of) -> bytes:
    """An MSM4 message with the satellite, signal and cell masks of a real
    MSM7 message, carrying CNR `cnr_of(satellite, signal)` (dB-Hz, 0 = none)."""
    bits = rtcm.BitReader(msm7_payload)
    number, station, epoch = bits.u(12), bits.u(12), bits.u(30)
    flags = bits.u(1 + 3 + 7 + 2 + 2 + 1 + 3)
    sat_mask, sig_mask = bits.u(64), bits.u(32)
    sats = rtcm._mask_indices(sat_mask, 64)
    sigs = rtcm._mask_indices(sig_mask, 32)
    cell_mask = bits.u(len(sats) * len(sigs))
    width = len(sats) * len(sigs)
    cells = [(sats[i // len(sigs)], sigs[i % len(sigs)]) for i in range(width) if cell_mask >> (width - 1 - i) & 1]
    out = BitWriter()
    out.put(12, number - 3)                  # 1077 -> 1074
    out.put(12, station)
    out.put(30, epoch)
    out.put(19, flags)
    out.put(64, sat_mask)
    out.put(32, sig_mask)
    out.put(width, cell_mask)
    for field_width in (8, 10):              # rough range integer ms, modulo 1 ms
        for _ in sats:
            out.put(field_width, 0b1010101 & ((1 << field_width) - 1))
    for field_width in (15, 22, 4, 1):       # fine pseudorange, phase range, lock time, half-cycle
        for _ in cells:
            out.put(field_width, (1 << field_width) - 1)
    for sat, sig in cells:
        out.put(6, cnr_of(sat, sig))
    return out.payload()


class RtcmParserTest(unittest.TestCase):
    def setUp(self):
        self.data = fixture_bytes()
        self.payloads = rtcm.Framer().feed(self.data)

    def test_real_capture_splits_into_crc_checked_frames(self):
        framer = rtcm.Framer()
        payloads = framer.feed(self.data)
        self.assertEqual(framer.crc_errors, 0)
        self.assertEqual(framer.skipped_bytes, 0)
        self.assertEqual([rtcm.message_type(p) for p in payloads[:6]], [1005, 1077, 1087, 1097, 1127, 1117])
        self.assertEqual(sum(len(p) + 6 for p in payloads), len(self.data))

    def test_chunked_input_and_foreign_bytes_give_the_same_frames(self):
        nmea = b"$PQTMSVINSTATUS,1,2448,1,,01,600,43200,1,2,3,5.2*00\r\n"
        first = len(self.payloads[0]) + 6
        stream = nmea + self.data[:first] + nmea + self.data[first:]
        framer = rtcm.Framer()
        payloads = []
        for index in range(0, len(stream), 7):
            payloads += framer.feed(stream[index:index + 7])
        self.assertEqual(payloads, self.payloads)

    def test_a_corrupted_frame_is_dropped_and_the_next_one_still_parses(self):
        corrupt = bytearray(self.data)
        corrupt[10] ^= 0x01                  # inside the first (1005) frame
        framer = rtcm.Framer()
        payloads = framer.feed(bytes(corrupt))
        self.assertGreaterEqual(framer.crc_errors, 1)
        self.assertEqual(payloads, self.payloads[1:])

    def test_1005_reference_position(self):
        station = rtcm.decode_station(self.payloads[0])
        self.assertEqual(station["station_id"], 3335)
        self.assertEqual(station["systems"], ["GPS", "GLONASS", "Galileo"])
        self.assertTrue(station["reference_station"])
        for got, want in zip(station["ecef_m"], (-250911.3060, -5449617.0059, 3293382.2942), strict=False):
            self.assertAlmostEqual(got, want, places=4)

    def test_1006_adds_the_antenna_height(self):
        payload = bytearray(self.payloads[0])
        payload[0], payload[1] = 1006 >> 4, ((1006 & 0xF) << 4) | (payload[1] & 0x0F)
        payload += (15000).to_bytes(2, "big")   # 1.5 m
        station = rtcm.decode_station(bytes(payload))
        self.assertEqual(station["message"], 1006)
        self.assertEqual(station["antenna_height_m"], 1.5)

    def test_msm7_satellites_and_cnr(self):
        gps = rtcm.decode_msm(self.payloads[1])
        self.assertEqual((gps["constellation"], gps["level"], gps["station_id"]), ("GPS", 7, 3335))
        self.assertEqual(gps["satellites"], [1, 2, 4, 7, 8, 9, 14, 22, 27, 30])
        self.assertEqual(gps["signals"], [2, 23])          # L1 C/A and L5
        self.assertEqual(gps["cells"], 17)
        self.assertEqual(gps["cnr"][9], 51.0)
        self.assertEqual(gps["cnr"][22], 30.0)
        self.assertEqual(len(rtcm.decode_msm(self.payloads[3])["satellites"]), 9)   # Galileo
        self.assertEqual(rtcm.decode_msm(self.payloads[5])["satellites"], [])       # QZSS: none in view

    def test_msm4_satellite_counts_and_cnr(self):
        source = self.payloads[1]
        payload = msm4_from(source, lambda sat, sig: 0 if sat == 4 else (30 + sat if sig == 2 else 20))
        msm = rtcm.decode_msm(payload)
        self.assertEqual((msm["message"], msm["level"]), (1074, 4))
        self.assertEqual(msm["satellites"], rtcm.decode_msm(source)["satellites"])
        self.assertIsNone(msm["cnr"][4])                    # CNR 0 means not reported
        self.assertEqual(msm["cnr"][1], 31.0)               # best signal of the satellite
        self.assertEqual(msm["cnr"][30], 60.0)

    def test_stream_stats_rates_and_constellations(self):
        stats = rtcm.StreamStats()
        stats.reset(99.5)                    # connected half a second before the first epoch
        epochs = []
        start = 0
        for payload in self.payloads:
            end = start + len(payload) + 6
            if rtcm.message_type(payload) == 1005 and start:
                epochs.append(start)
            start = end
        cuts = [0, *epochs, len(self.data)]
        for second, (a, b) in enumerate(zip(cuts, cuts[1:], strict=False)):
            stats.feed(self.data[a:b], 100.0 + second)
        snap = stats.snapshot(102.5)         # 3 s after connecting: 1 Hz must read 1 Hz already
        names = {c["name"]: c for c in snap["constellations"]}
        self.assertEqual(names["GPS"]["satellites"], 10)
        self.assertEqual(names["GLONASS"]["satellites"], 9)
        self.assertEqual(snap["satellites_total"], 10 + 9 + 9 + 11)
        self.assertGreater(names["GPS"]["mean_cnr"], 30)
        rates = {m["type"]: m for m in snap["messages"]}
        self.assertEqual(rates[1005]["count"], 3)
        self.assertAlmostEqual(rates[1005]["rate_hz"], 1.0)
        self.assertEqual(snap["station"]["station_id"], 3335)
        self.assertEqual(snap["data_age_s"], 0.5)
        self.assertEqual(snap["bytes_per_s"], round(len(self.data) / 3))
        self.assertEqual(stats.snapshot(120.0)["messages"][0]["rate_hz"], 0.0)   # the window has moved on


class GeodesyTest(unittest.TestCase):
    def test_round_trip_is_sub_millimetre(self):
        for lat, lon, height in ((45.01234567, -93.02345678, 251.234), (0, 0, 0), (-45.5, 170.25, 1234.5),
                                 (89.9999, 12, 50), (-89.5, -179.9, -100)):
            xyz = rtcm.geodetic_to_ecef(lat, lon, height)
            back = rtcm.geodetic_to_ecef(*rtcm.ecef_to_geodetic(*xyz))
            for a, b in zip(xyz, back, strict=False):
                self.assertLess(abs(a - b), 1e-4)

    def test_known_points(self):
        self.assertEqual(rtcm.geodetic_to_ecef(0, 0, 0), (6378137.0, 0.0, 0.0))
        lat, lon, height = rtcm.ecef_to_geodetic(*map(float, SURVEY_ECEF))
        self.assertAlmostEqual(lat, 45.012346, places=5)
        self.assertAlmostEqual(lon, -93.023457, places=5)
        self.assertAlmostEqual(height, 251.23, delta=0.05)


class StreamConfigTest(unittest.TestCase):
    def valid(self, **changes):
        return rtkbase.validate_stream({**rtkbase.DEFAULT_STREAM, **changes})

    def test_defaults_are_the_agreed_setup(self):
        config = self.valid()
        self.assertEqual(rtkbase.str2str_outputs(config),
                         ["-out", "tcpsvr://:5017", "-out", "ntripc://:2101/GiggaDev-BASE"])
        self.assertEqual(rtkbase.render_env(config).splitlines()[-1],
                         "STR2STR_OUTPUTS=-out tcpsvr://:5017 -out ntripc://:2101/GiggaDev-BASE")

    def test_credentials_and_disabled_caster(self):
        config = self.valid(ntrip_user="rover", ntrip_password="bench_ntrip_password", ntrip_port=2102, mountpoint="M1")
        self.assertIn("-out ntripc://rover:bench_ntrip_password@:2102/M1", rtkbase.render_env(config))
        config = self.valid(ntrip_enabled=False)
        self.assertEqual(rtkbase.render_env(config).splitlines()[-1], "STR2STR_OUTPUTS=-out tcpsvr://:5017")

    def test_rejected_values(self):
        for changes in ({"mountpoint": "two words"}, {"mountpoint": 'a"b'}, {"mountpoint": ""},
                        {"mountpoint": "x" * 65},
                        {"ntrip_port": 1337}, {"ntrip_port": 5017}, {"ntrip_port": 80}, {"ntrip_port": 70000},
                        {"ntrip_port": "2101"}, {"ntrip_port": True}, {"ntrip_user": "rover"},
                        {"ntrip_user": "rover", "ntrip_password": "pa$$"}, {"ntrip_user": "a b", "ntrip_password": "x"},
                        {"access": "everyone"}, {"ntrip_enabled": "yes"}):
            with self.subTest(changes), self.assertRaises(rtkbase.RtkError):
                self.valid(**changes)

    def test_a_null_password_keeps_the_stored_one(self):
        stored = self.valid(ntrip_user="rover", ntrip_password="secret")
        kept = rtkbase.validate_stream({**stored, "ntrip_password": None}, stored)
        self.assertEqual(kept["ntrip_password"], "secret")
        cleared = rtkbase.validate_stream({**stored, "ntrip_user": "", "ntrip_password": None}, stored)
        self.assertEqual((cleared["ntrip_user"], cleared["ntrip_password"]), ("", ""))

    def rules(self, **changes):
        text = rtkbase.render_nft(self.valid(**changes))
        self.assertIn("add table inet lawnberry_rtk\nflush table inet lawnberry_rtk\ntable inet lawnberry_rtk {", text)
        return [line.strip() for line in text.splitlines() if line.strip().endswith(("accept", "drop"))]

    def test_firewall_rules_per_access_mode(self):
        self.assertEqual(self.rules(), [
            'iifname "lo" tcp dport { 5017, 2101 } accept',
            "ip saddr { 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16 } tcp dport { 5017, 2101 } accept",
            "tcp dport { 5017, 2101 } drop",
        ])
        self.assertEqual(self.rules(access="halow")[1], 'iifname "br-ap" tcp dport { 5017, 2101 } accept')
        self.assertEqual(self.rules(access="local"), [
            'iifname "lo" tcp dport { 5017, 2101 } accept', "tcp dport { 5017, 2101 } drop"])

    def test_disabled_outputs_stay_closed_to_the_network(self):
        self.assertEqual(self.rules(tcp_lan_enabled=False)[1:], [
            "ip saddr { 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16 } tcp dport { 2101 } accept",
            "tcp dport { 5017, 2101 } drop"])
        self.assertEqual(self.rules(tcp_lan_enabled=False, ntrip_enabled=False), [
            'iifname "lo" tcp dport { 5017, 2101 } accept', "tcp dport { 5017, 2101 } drop"])


NOW = 1796601384.0 + 3600             # 2026-12-07T00:56:24Z: one hour into the survey
BOOT = "boot-2"


def started(duration=43200):
    return {"started_at": "2026-12-06T23:56:24+00:00", "duration_s": duration, "sample_limit_m": 15.0}


def survey_status(valid, at="2026-12-07T00:46:24+00:00"):
    return {"valid": valid, "ecef_m": SURVEY_ECEF, "mean_accuracy_m": 1.8, "captured_at": at, "time_of_week": 1.0}


def accepted(boot="boot-1", verified=False):
    return {"ecef_m": SURVEY_ECEF, "coordinate_source": "survey", "accepted_at": "2026-12-07T12:10:00+00:00",
            "boot_id": boot, "cold_boot_verified": verified}


class StageTest(unittest.TestCase):
    def stage(self, **files):
        return rtkbase.derive_stage(files, NOW, BOOT)

    def test_nothing_yet(self):
        self.assertEqual(self.stage()["stage"], "no-position")

    def test_survey_progress(self):
        result = self.stage(survey_started=started(), survey_status=survey_status(1))
        self.assertEqual(result["stage"], "surveying")
        survey = result["survey"]
        self.assertEqual((survey["elapsed_s"], survey["remaining_s"], survey["percent"]), (3600, 39600, 8.3))
        self.assertEqual((survey["valid"], survey["mean_accuracy_m"], survey["refresh_age_s"]), (1, 1.8, 600))
        self.assertIn("11 h 00 min", result["next_step"])

    def test_a_status_from_before_the_survey_is_ignored(self):
        result = self.stage(survey_started=started(), survey_status=survey_status(2, "2026-12-06T20:00:00+00:00"))
        self.assertEqual(result["stage"], "surveying")
        self.assertIsNone(result["survey"]["valid"])

    def test_duration_passed_but_not_valid_yet(self):
        result = self.stage(survey_started=started(duration=1800), survey_status=survey_status(1))
        self.assertEqual((result["stage"], result["survey"]["remaining_s"], result["survey"]["percent"]),
                         ("surveying", 0, 100.0))
        self.assertIn("Refresh survey status", result["next_step"])

    def test_survey_without_a_fix_does_not_count_down(self):
        status = {"valid": 1, "ecef_m": None, "mean_accuracy_m": None, "time_of_week": None,
                  "observations": 0, "captured_at": "2026-12-07T00:46:24+00:00"}
        result = self.stage(survey_started=started(), survey_status=status)
        self.assertEqual((result["stage"], result["title"]), ("surveying", "Survey waiting for a satellite fix"))
        self.assertEqual((result["survey"]["has_fix"], result["survey"]["observations"]), (False, 0))
        self.assertIn("no position fix (0 observations so far)", result["next_step"])
        self.assertNotIn("Wait about", result["next_step"])

    def test_survey_complete(self):
        result = self.stage(survey_started=started(), survey_status=survey_status(2))
        self.assertEqual(result["stage"], "survey-complete")

    def test_locked_waits_for_a_power_cycle(self):
        result = self.stage(survey_started=started(), survey_status=survey_status(2), accepted=accepted(BOOT))
        self.assertEqual(result["stage"], "locked-awaiting-power-cycle")
        self.assertFalse(result["lock"]["boot_changed"])
        self.assertIn("Hard power-cycle the Orange Pi", result["next_step"])
        result = self.stage(survey_started=started(), accepted=accepted("boot-1"))
        self.assertTrue(result["lock"]["boot_changed"])
        self.assertIn("press Verify", result["next_step"])

    def test_verified(self):
        files = {"survey_started": started(), "accepted": accepted(verified=True), "fixed": {"ecef_m": SURVEY_ECEF}}
        self.assertEqual(rtkbase.derive_stage(files, NOW, BOOT, "active")["title"], "Streaming corrections")
        self.assertEqual(rtkbase.derive_stage(files, NOW, BOOT, "failed")["stage"], "verified")

    def test_old_failures_are_marked_stale(self):
        failure = {"operation": "survey-status", "result": "failed", "at": "2026-12-07T00:30:00+00:00", "error": "boom"}
        result = self.stage(survey_started=started(), survey_status=survey_status(1), last_operation=failure)
        self.assertTrue(result["last_error"]["stale"])        # a later survey status succeeded
        result = self.stage(survey_started=started(), last_operation=failure)
        self.assertEqual((result["last_error"]["error"], result["last_error"]["stale"]), ("boom", False))


class FakeSystem:
    """Answers the commands the backend runs; records every argv."""

    def __init__(self):
        self.calls = []
        self.results = {}                    # argv[0] basename or argv[1] -> CommandResult
        self.gate = None                     # threading.Event that configure calls wait on
        self.active = "inactive"

    def __call__(self, argv, input=None, timeout=30):
        assert isinstance(argv, list) and all(isinstance(arg, str) for arg in argv), argv
        self.calls.append(list(argv))
        if argv[0] == CONFIGURE:
            if self.gate is not None:
                self.gate.wait(10)
            return self.results.get(argv[1], CommandResult(0, "ok\n", ""))
        if argv[:2] == ["systemctl", "show"]:
            return CommandResult(0, f"LoadState=loaded\nActiveState={self.active}\nSubState=dead\nResult=success\n"
                                    "NRestarts=0\nStateChangeTimestamp=@1796601324\nUnitFileState=disabled\n", "")
        if argv[:2] == ["systemctl", "is-active"]:
            return CommandResult(0 if self.active == "active" else 3, self.active + "\n", "")
        if argv[0] == "ss":
            return CommandResult(0, "ESTAB 0 0 192.168.1.61:2101 192.168.1.60:40000\n"
                                    "LISTEN 0 5 0.0.0.0:2101 0.0.0.0:*\n", "")
        if argv[0] == "ip":
            return CommandResult(0, json.dumps([{"ifname": "lo", "addr_info": [
                {"family": "inet", "local": "127.0.0.1", "scope": "host"}]}, {"ifname": "wlan0", "addr_info": [
                {"family": "inet", "local": "192.168.1.61", "scope": "global"}]}]), "")
        if argv[0] == "journalctl":
            return CommandResult(0, "line 1\nline 2\n", "")
        return self.results.get(argv[0], CommandResult(0, "", ""))

    def configure_calls(self):
        return [call for call in self.calls if call[0] == CONFIGURE]


class BackendCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="netpanel-rtk-")
        self.addCleanup(shutil.rmtree, self.root)
        self.state_dir = os.path.join(self.root, "state")
        self.config_dir = os.path.join(self.root, "config")
        os.mkdir(self.state_dir)
        self.boot = os.path.join(self.root, "boot_id")
        self.write_boot(BOOT)
        self.system = FakeSystem()
        # Nothing listens on this address, so the monitor never starts.
        self.backend = rtkbase.RtkBase(runner=self.system, config_dir=self.config_dir, state_dir=self.state_dir,
                                       boot_id_path=self.boot, clock=lambda: NOW)

    def write_boot(self, boot):
        with open(self.boot, "w") as out:
            out.write(boot + "\n")

    def put(self, name, value):
        with open(os.path.join(self.state_dir, name), "w") as out:
            json.dump(value, out)


class ActionTest(BackendCase):
    def steps(self, action, **params):
        return [step.get("argv") for step in self.backend.plan(action, params)["steps"]]

    def test_read_only_actions(self):
        self.assertEqual(self.steps("survey_status"), [[CONFIGURE, "--survey-status"]])
        self.assertEqual(self.steps("receiver_status"), [[CONFIGURE, "--status"]])

    def test_start_survey_needs_a_duration_and_the_typed_confirmation(self):
        with self.assertRaises(rtkbase.RtkError):
            self.steps("start_survey", hours=12, confirm="survey")
        with self.assertRaises(rtkbase.RtkError):
            self.steps("start_survey", hours=3, confirm="SURVEY")
        self.assertEqual(self.steps("start_survey", hours=6, confirm="SURVEY"),
                         [[CONFIGURE, "--survey", "--duration", "21600"]])

    def test_lock_passes_the_survey_mean_exactly_and_only_after_valid_2(self):
        self.put("survey-started.json", started())
        self.put("survey-status.json", survey_status(1))
        with self.assertRaises(rtkbase.RtkError):
            self.steps("lock_survey")
        self.put("survey-status.json", survey_status(2))
        self.assertEqual(self.steps("lock_survey"), [[CONFIGURE, "--lock", *SURVEY_ECEF]])

    def test_lock_known_coordinates(self):
        steps = self.steps("lock_known", mode="geodetic", lat=45.01234567, lon=-93.02345678, height=251.234,
                           source="-- OPUS solution 2026-12-01")
        argv = steps[0]
        self.assertEqual(argv[:2], [CONFIGURE, "--lock-arp"])
        self.assertEqual(argv[5], "--arp-source=-- OPUS solution 2026-12-01")   # cannot be taken for an option
        for got, want in zip(argv[2:5], map(float, SURVEY_ECEF), strict=False):
            self.assertAlmostEqual(float(got), want, delta=0.01)
        self.assertEqual(self.steps("lock_known", mode="ecef", x=SURVEY_ECEF[0], y=SURVEY_ECEF[1], z=SURVEY_ECEF[2],
                                    source="report")[0][2:5], ["-238237.5691", "-4510510.9654", "4488496.1410"])
        for bad in ({"mode": "ecef", "x": 1, "y": 2, "z": 3, "source": "x"},
                    {"mode": "geodetic", "lat": 91, "lon": 0, "height": 0, "source": "x"},
                    {"mode": "geodetic", "lat": 30, "lon": 0, "height": 0, "source": " "},
                    {"mode": "geodetic", "lat": 30, "lon": 0, "height": 0, "source": "a\nb"}):
            with self.subTest(bad), self.assertRaises(rtkbase.RtkError):
                self.steps("lock_known", **bad)

    def test_verify_needs_the_attestation_and_a_new_boot(self):
        self.put("accepted-position.json", accepted(BOOT))
        with self.assertRaises(rtkbase.RtkError):
            self.steps("verify", attest=True)                 # same boot: not power-cycled yet
        self.write_boot("boot-3")
        with self.assertRaises(rtkbase.RtkError):
            self.steps("verify", attest=False)
        self.assertEqual(self.steps("verify", attest=True), [
            [CONFIGURE, "--verify-fixed", "--restore-rtcm", "--attest-receiver-cold-cycle"],
            ["systemctl", "reset-failed", "rtk-base.service"],
            ["systemctl", "start", "rtk-base.service"]])

    def test_service_start_needs_a_verified_position(self):
        with self.assertRaises(rtkbase.RtkError):
            self.steps("service", verb="start")
        self.assertEqual(self.steps("service", verb="stop"), [["systemctl", "stop", "rtk-base.service"]])
        self.put("fixed-verified", {"ecef_m": SURVEY_ECEF})
        self.assertEqual(self.steps("service", verb="restart")[-1], ["systemctl", "restart", "rtk-base.service"])

    def test_service_enable_and_disable_control_boot_start(self):
        with self.assertRaises(rtkbase.RtkError):
            self.steps("service", verb="enable")
        self.assertEqual(self.steps("service", verb="disable"), [["systemctl", "disable", "rtk-base.service"]])
        self.put("fixed-verified", {"ecef_m": SURVEY_ECEF})
        self.assertEqual(self.steps("service", verb="enable"), [["systemctl", "enable", "rtk-base.service"]])

    def test_failures_surface_the_command_message_verbatim(self):
        self.system.results["--survey-status"] = CommandResult(
            1, "", "rtk-base-configure: serial port is already owned: /dev/x\n")
        plan = self.backend.plan("survey_status", {})
        with self.assertRaisesRegex(rtkbase.RtkError, r"^rtk-base-configure: serial port is already owned: /dev/x$"):
            self.backend.execute(plan)

    def test_saving_stream_settings_writes_private_files_and_loads_the_rules(self):
        os.mkdir(self.config_dir, 0o700)
        self.system.active = "active"
        plan = self.backend.plan("stream", {"values": {**rtkbase.DEFAULT_STREAM, "access": "halow"}})
        self.backend.execute(plan)
        names = sorted(os.listdir(self.config_dir))
        self.assertEqual(names, ["lan.nft", "str2str.env", "stream.json"])
        for name in names:
            self.assertEqual(os.stat(os.path.join(self.config_dir, name)).st_mode & 0o777, 0o600)
        self.assertEqual(self.backend.load_stream()["access"], "halow")
        commands = [call[:2] for call in self.system.calls]
        self.assertEqual(commands, [["nft", "-c"], ["nft", "-f"], ["systemctl", "is-active"], ["systemctl", "restart"]])
        self.assertEqual(self.system.calls[1][2], os.path.join(self.config_dir, "lan.nft"))

    def test_a_rejected_rule_set_changes_nothing(self):
        os.mkdir(self.config_dir, 0o700)
        self.system.results["nft"] = CommandResult(1, "", "Error: syntax error\n")
        plan = self.backend.plan("stream", {"values": rtkbase.DEFAULT_STREAM})
        with self.assertRaisesRegex(rtkbase.RtkError, "syntax error"):
            self.backend.execute(plan)
        self.assertEqual(os.listdir(self.config_dir), [])


class StatusTest(BackendCase):
    def test_status_shows_stage_positions_clients_and_masks_the_password(self):
        os.mkdir(self.config_dir, 0o700)
        with open(os.path.join(self.config_dir, "stream.json"), "w") as out:
            json.dump({**rtkbase.DEFAULT_STREAM, "ntrip_user": "rover", "ntrip_password": "secret"}, out)
        self.put("survey-started.json", started())
        self.put("survey-status.json", survey_status(2))
        self.put("accepted-position.json", accepted(BOOT))
        status = self.backend.status()
        self.assertNotIn("secret", json.dumps(status))
        self.assertTrue(status["stream"]["ntrip_password_set"])
        self.assertEqual(status["workflow"]["stage"], "locked-awaiting-power-cycle")
        self.assertEqual([p["key"] for p in status["positions"]], ["survey", "locked"])
        self.assertEqual(status["distances"][0]["m"], 0.0)
        self.assertEqual(status["positions"][0]["lat"], round(status["positions"][0]["lat"], 8))
        self.assertEqual(status["clients"], [{"output": "ntrip", "port": 2101, "remote": "192.168.1.60:40000",
                                              "local": False}])
        self.assertIn({"kind": "ntrip", "url": "ntrip://rover:<password>@192.168.1.61:2101/GiggaDev-BASE"},
                      status["urls"])
        self.assertEqual(status["service"]["log"], ["line 1", "line 2"])
        self.assertFalse(status["live"]["listening"])


class MonitorTest(unittest.TestCase):
    def test_monitor_decodes_a_live_feed(self):
        data = fixture_bytes()
        server = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(server.close)
        stop = threading.Event()

        def serve():
            connection, _ = server.accept()
            with connection:
                while not stop.is_set():
                    connection.sendall(data)
                    stop.wait(0.2)

        threading.Thread(target=serve, daemon=True).start()
        monitor = rtkbase.StreamMonitor(server.getsockname())
        self.addCleanup(stop.set)
        monitor.IDLE_S = 1.0                 # the thread ends soon after the test stops asking
        monitor.want()
        deadline = time.monotonic() + 5
        snapshot = monitor.snapshot()
        while time.monotonic() < deadline and snapshot["satellites_total"] == 0:
            time.sleep(0.05)
            monitor.want()
            snapshot = monitor.snapshot()
        self.assertTrue(snapshot["connected"])
        self.assertEqual(snapshot["satellites_total"], 39)
        self.assertEqual(snapshot["station"]["station_id"], 3335)
        self.assertIsNotNone(monitor.local_port)


class RtkApiTest(ServerCase):
    def new_rtk_backend(self):
        self.rtk_root = tempfile.mkdtemp(prefix="netpanel-rtk-api-")
        self.addCleanup(shutil.rmtree, self.rtk_root)
        boot = os.path.join(self.rtk_root, "boot_id")
        with open(boot, "w") as out:
            out.write(BOOT)
        with open(os.path.join(self.rtk_root, "survey-started.json"), "w") as out:
            json.dump(started(), out)
        self.system = FakeSystem()
        self.system.gate = threading.Event()
        self.addCleanup(self.system.gate.set)
        return rtkbase.RtkBase(runner=self.system, config_dir=os.path.join(self.rtk_root, "etc"),
                               state_dir=self.rtk_root, boot_id_path=boot, clock=lambda: NOW)

    def wait_for_rtk_job(self):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            body = self.get("/api/rtk")[1]
            if body["job"] and body["job"]["state"] != "running":
                return body["job"]
            time.sleep(0.02)
        self.fail("the base-station job did not finish")

    def test_status_and_a_read_only_action(self):
        self.login()
        status, body, _ = self.get("/api/rtk")
        self.assertEqual((status, body["available"], body["workflow"]["stage"]), (200, True, "surveying"))
        status, body, _ = self.post("/api/rtk/action", {"action": "survey_status"})
        self.assertEqual((status, body["job"]["state"], body["job"]["label"]),
                         (202, "running", "Refresh survey status"))
        self.assertTrue(self.get("/api/rtk")[1]["busy"])
        # One receiver operation at a time.
        status, body, _ = self.post("/api/rtk/action", {"action": "receiver_status"})
        self.assertEqual(status, 409)
        self.system.gate.set()
        job = self.wait_for_rtk_job()
        self.assertEqual((job["state"], job["output"]), ("done", "ok"))
        self.assertEqual(self.system.configure_calls(), [[CONFIGURE, "--survey-status"]])

    def test_refusals_and_failures_are_reported_verbatim(self):
        self.login()
        status, body, _ = self.post("/api/rtk/action", {"action": "lock_survey"})
        self.assertEqual(status, 400)
        self.assertIn("valid=2", body["error"])
        self.system.gate.set()
        self.system.results["--status"] = CommandResult(1, "", "rtk-base-configure: no valid PQTMCFGSVIN readback\n")
        self.assertEqual(self.post("/api/rtk/action", {"action": "receiver_status"})[0], 202)
        job = self.wait_for_rtk_job()
        self.assertEqual((job["state"], job["error"]), ("error", "rtk-base-configure: no valid PQTMCFGSVIN readback"))
        status, body, _ = self.post("/api/rtk/stream", {"values": {"mountpoint": "bad mount"}})
        self.assertEqual(status, 400)

    def test_rtk_routes_need_a_session_and_json_posts(self):
        self.assertEqual(self.get("/api/rtk")[0], 401)
        self.login()
        status, _, _ = self.request("POST", "/api/rtk/action", raw=b"action=survey_status",
                                    headers={"Content-Type": "application/x-www-form-urlencoded"})
        self.assertEqual(status, 403)
        self.assertEqual(self.system.configure_calls(), [])

    def test_overview_rtk_summary_survives_an_unread_receiver(self):
        # Regression: _rtk_summary raised AttributeError on receiver.get when the
        # receiver had not been read yet (data["receiver"] is None) while a survey
        # dict existed; _guard then degraded the whole Overview rtk section to
        # {error, badge}. The receiver fields must be None-safe.
        self.login()
        status, body, _ = self.get("/api/overview")
        self.assertEqual(status, 200)
        rtk = body["rtk"]
        self.assertNotEqual(set(rtk), {"error", "badge"}, f"rtk summary crashed: {rtk}")
        self.assertIn("stream_health", rtk)
        self.assertIn("service_enabled", rtk)


class NoRtkBackendTest(ServerCase):
    def test_panel_works_without_a_base_station_backend(self):
        self.login()
        status, body, _ = self.get("/api/rtk")
        self.assertEqual((status, body["available"]), (200, False))
        status, body, _ = self.post("/api/rtk/action", {"action": "survey_status"})
        self.assertEqual((status, body), (503, {"error": "The base-station backend could not be loaded."}))


if __name__ == "__main__":
    unittest.main()
