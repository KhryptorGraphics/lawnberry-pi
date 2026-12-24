"""scripts/rtk_base_from_rover.py: the moved RTK base gets its position from the rover.

The rules are tested on sentences and state records, the command on stand-ins for ssh, sudo, the
receiver bridge and rtk-base-configure. Every position below is made up.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import math
import random
import re
import socket
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    spec = importlib.util.spec_from_file_location(
        "rtk_base_from_rover", SCRIPTS / "rtk_base_from_rover.py"
    )
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tool  # dataclasses look their module up
    spec.loader.exec_module(tool)
finally:
    sys.path.remove(str(SCRIPTS))

LAT, LON, HEIGHT = 47.86123456, -123.45678912, 137.25
PER_NORTH, PER_EAST = tool.metres_per_degree(LAT)
STATION = "rtk2go.com:2101/WardFontaine"
PUBLIC = f"ntrip://{STATION}"
NOW = datetime(2026, 12, 28, 15, 0, tzinfo=UTC)


def place(north: float = 0.0, east: float = 0.0, up: float = 0.0) -> tuple[float, float, float]:
    """A place in metres from the made-up one, as latitude, longitude and height."""
    return LAT + north / PER_NORTH, LON + east / PER_EAST, HEIGHT + up


def nmea(body: str) -> str:
    checksum = 0
    for char in body:
        checksum ^= ord(char)
    return f"${body}*{checksum:02X}"


def gga(
    second: int, north: float = 0.0, east: float = 0.0, *, quality=4, sats=30, age="1.0"
) -> str:
    lat, lon, _ = place(north, east)
    minutes = f"{(lat % 1) * 60:09.6f}", f"{(-lon % 1) * 60:09.6f}"
    stamp = f"{12 + second // 3600:02d}{second // 60 % 60:02d}{second % 60:02d}.000"
    return nmea(
        f"GNGGA,{stamp},{int(lat):02d}{minutes[0]},N,{int(-lon):03d}{minutes[1]},W,{quality},"
        f"{sats},0.6,150.0,M,-20.0,M,{age},"
    )


def standing(seconds: int, north: float = 0.0, east: float = 0.0, start: int = 0) -> list[str]:
    """One epoch a second with the few millimetres of noise of an RTK fix."""
    noise = random.Random(7)
    return [
        gga(start + s, north + noise.gauss(0, 0.005), east + noise.gauss(0, 0.005))
        for s in range(seconds + 1)
    ]


def look(lines: list[str], seconds: int = 120, source: str = PUBLIC, age_s: int = 9999):
    return tool.collect(
        [f"#source {age_s} {source}\n", *lines, "#end\n"], STATION, tool.Look(seconds, 12)
    )


def metres(position, north: float = 0.0, east: float = 0.0) -> float:
    return tool.distance_m(place(north, east), (position.lat, position.lon))


# ---- WGS84 --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("geodetic", "ecef"),
    [
        ((0.0, 0.0, 0.0), (6378137.0, 0.0, 0.0)),  # the ellipsoid's own axes, NGA TR8350.2
        ((90.0, 0.0, 0.0), (0.0, 0.0, 6356752.3142)),
        ((42.0, -82.0, 200.0), (660675.2518, -4700948.6832, 4245737.6622)),  # pymap3d
    ],
    ids=["equator", "pole", "pymap3d"],
)
def test_the_conversion_agrees_with_published_points(geodetic, ecef):
    assert tool.to_ecef(*geodetic) == pytest.approx(ecef, abs=1e-4)
    assert tool.to_geodetic(*ecef) == pytest.approx(geodetic, abs=2e-4)


def test_a_position_survives_the_way_there_and_back_and_metres_are_metres():
    here, there = place(), place(30.0, -40.0)
    assert tool.to_geodetic(*tool.to_ecef(*here)) == pytest.approx(here, abs=1e-9)
    assert tool.distance_m(here, there) == pytest.approx(50.0, abs=1e-6)
    level = tool.to_ecef(*here), tool.to_ecef(*there)
    assert math.dist(*level) == pytest.approx(50.0, abs=0.002), "the same metres in space"


# ---- which epochs count -------------------------------------------------------------------


def test_a_standing_rover_gives_its_mean_to_a_few_millimetres():
    lines = standing(300, 2.0, 3.0)
    lines[50] = gga(50, 2.0, 3.12)  # one wrong epoch of 12 cm
    found = look(lines, 300)
    assert metres(found, 2.0, 3.0) < 0.002
    assert (found.epochs, found.dropped >= 1, found.satellites) == (301, True, 30)
    assert 0.004 < found.scatter_m < 0.012 and found.largest_m == pytest.approx(0.12, abs=0.01)
    assert found.height == pytest.approx(130.0)


@pytest.mark.parametrize(
    "bad",
    [
        [gga(60, quality=5), gga(61), gga(62)],
        [gga(60, quality=1), gga(61), gga(62)],
        [gga(60, age=""), gga(61), gga(62)],
        [gga(60, age="5.0"), gga(61), gga(62)],
        [gga(60, sats=11), gga(61), gga(62)],
        [],
    ],
    ids=["float", "single", "age-missing", "age-stale", "few-satellites", "silence"],
)
def test_a_bad_epoch_starts_the_count_again(bad):
    lines = standing(200)
    lines[60:63] = bad
    with pytest.raises(tool.Refusal, match="not for 150 s in a row"):
        look(lines, 150)
    assert look(lines, 120).epochs == 121


def test_a_wrong_checksum_is_no_epoch():
    good = gga(1)
    assert tool.parse_gga(good) is not None
    assert tool.parse_gga(good.replace("GNGGA,120001", "GNGGA,120002")) is None
    lines = standing(130)
    broken = lines[40].replace(",4,30,", ",5,30,")
    assert look([*lines[:40], broken, *lines[40:]]).epochs == 121


def test_a_moving_rover_is_refused():
    walking = [gga(s, 0.01 * s) for s in range(400)]
    with pytest.raises(tool.Refusal, match="does not stand still"):
        look(walking)
    nudged = [gga(s, 0.0 if s < 60 else 0.15) for s in range(121)]
    with pytest.raises(tool.Refusal, match="does not stand still"):
        look(nudged)


def test_a_rover_that_came_to_rest_counts_from_then_on():
    arriving = [gga(s, 5.0 - 0.1 * s) for s in range(50)]
    found = look(arriving + standing(200, start=50))
    assert metres(found) < 0.02 and found.span_s == 120


def test_a_rover_without_a_fix_says_since_when_and_what_to_check_first():
    weak = nmea("GPGSV,1,1,03,02,40,100,23,05,30,200,17,07,20,300,,1")
    lines = []
    for second in range(400):
        lines += [gga(second, quality=0, sats=0, age=""), weak]
    with pytest.raises(tool.Refusal) as never:
        look(lines)
    text = str(never.value)
    assert "since before this look began at 12:00:00 UTC" in text
    assert "0 satellites, strongest signal 23 dB-Hz" in text and "plugged in" in text

    lost = standing(30) + [gga(s, quality=1, sats=7, age="") for s in range(31, 400)]
    with pytest.raises(tool.Refusal, match="since 12:00:30 UTC.*1 .*7 satellites"):
        look(lost)

    strong = nmea("GPGSV,1,1,01,02,40,100,47,1")
    waiting = [x for s in range(200) for x in (gga(s, quality=1, age=""), strong)]
    with pytest.raises(tool.Refusal, match="no corrections arrive"):
        look(waiting)


# ---- where the corrections come from ------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "tcpcli://192.168.1.16:5017",
        "ntrip://192.168.1.16:2101/BASE",
        "ntrip://rtk2go.com:2101/OTHER",
    ],
)
def test_corrections_from_anything_but_the_public_station_are_refused(source):
    with pytest.raises(tool.Refusal, match="not from the public station"):
        look(standing(300), source=source)


def test_a_source_that_was_only_just_switched_or_does_not_run_is_refused():
    with pytest.raises(tool.Refusal, match="switched 20 s ago"):
        look(standing(300), age_s=20)
    with pytest.raises(tool.Refusal, match="does not run"):
        look(standing(300), source="none")


# ---- the base's survey --------------------------------------------------------------------


def stamp(minutes: float) -> str:
    return (NOW + timedelta(minutes=minutes)).isoformat(timespec="seconds")


def ecef(*where: float) -> list[str]:
    return [f"{value:.4f}" for value in tool.to_ecef(*place(*where))]


def base_state(**changes) -> dict:
    """A base 25 minutes after the start of its survey at the new place, 4 m off and 2 m higher.

    The old place is 30 m south and 40 m west; only the receiver's settings still tell it.
    """
    receiver = {"svin": {"mode": 2, "ecef_m": ecef(-30.0, -40.0)}}
    state = {
        "now": NOW.timestamp(),
        "accepted-position": None,
        "fixed-verified": None,
        "survey-started": {"started_at": stamp(-25), "duration_s": 1200},
        "survey-status": {
            "captured_at": stamp(-1),
            "valid": 2,
            "observations": 1200,
            "mean_accuracy_m": 4.6,
            "ecef_m": ecef(4.0, 0.0, 2.0),
        },
        "receiver-state": receiver,
        "pre-write": receiver,
    }
    return {**state, **changes}


def test_a_finished_survey_after_the_move_is_accepted():
    assert tool.survey_fault(base_state(), "base") is None


@pytest.mark.parametrize(
    ("changes", "text", "read_again"),
    [
        (
            {"accepted-position": {"accepted_at": stamp(-9999), "ecef_m": ecef()}},
            "belongs to the old place.*--survey",
            False,
        ),
        ({"fixed-verified": {"ecef_m": ecef()}}, "belongs to the old place", False),
        ({"survey-started": None}, "no survey.*--survey", False),
        (
            {"survey-started": {"started_at": stamp(-5), "duration_s": 1200}},
            "needs 15 more minutes",
            False,
        ),
        ({"survey-status": None}, "not read yet", True),
        (
            {"survey-status": {"captured_at": stamp(-20000), "valid": 2, "ecef_m": ecef()}},
            "not read yet",
            True,
        ),
        (
            {"survey-status": {"captured_at": stamp(-1), "valid": 1, "observations": 700}},
            "700 of 1200 observations",
            True,
        ),
    ],
    ids=[
        "locked",
        "verified",
        "none",
        "running",
        "unread",
        "status-of-the-old-place",
        "unfinished",
    ],
)
def test_a_survey_that_is_not_from_the_new_place_is_refused(changes, text, read_again):
    fault = tool.survey_fault(base_state(**changes), "base")
    assert fault is not None and re.search(text, fault[0]) and fault[1] is read_again


def test_the_old_place_is_still_known_after_a_new_survey_deleted_its_record():
    old = place(-30.0, -40.0)
    locked = {"ecef_m": ecef(1.0, 1.0)}
    surveying = {"svin": {"mode": 1, "ecef_m": ["0", "0", "0"]}}
    assert tool.distance_m(old, tool.recorded(base_state())) < 0.001
    assert tool.recorded(base_state(**{"accepted-position": locked}))[0] > LAT
    assert tool.distance_m(old, tool.recorded(base_state(**{"receiver-state": surveying}))) < 0.001
    nothing = base_state(**{"receiver-state": surveying, "pre-write": None})
    assert tool.recorded(nothing) is None


# ---- the command on stand-ins -------------------------------------------------------------

SSH = """#!/bin/sh
echo "$@" >> "$STANDIN/ssh.log"
for word; do case "$word" in -fNM|-O) exit 0;; esac; done
exec sh -c "$word"
"""
SUDO = """#!/bin/sh
echo "$@" >> "$STANDIN/sudo.log"
shift
exec "$@"
"""
SYSTEMCTL = """#!/bin/sh
echo "MainPID=$CORRECTIONS_PID"
echo "ActiveEnterTimestampMonotonic=0"
"""
CONFIGURE = """#!/usr/bin/env python3
import json, os, sys
here = os.environ["STANDIN"]
with open(here + "/configure.log", "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
if sys.argv[1] == "--survey-status":
    os.replace(here + "/finished.json", here + "/state/survey-status.json")
    print("survey status valid=2; details stored privately")
elif os.path.exists(here + "/deaf"):
    print("rtk-base-configure: no reply about 4212345.6789", file=sys.stderr)
    sys.exit(1)
else:
    print("fixed ECEF read back and saved; cold-boot verification still required")
"""


class Site:
    """A rover, a base and the ssh between them, all in one directory."""

    def __init__(self, directory: Path, monkeypatch) -> None:
        self.directory, self.monkeypatch = directory, monkeypatch
        self.closers: list = []
        (directory / "state").mkdir()
        tools = {"ssh": SSH, "sudo": SUDO, "systemctl": SYSTEMCTL, "rtk-base-configure": CONFIGURE}
        for name, text in tools.items():
            (directory / name).write_text(text)
            (directory / name).chmod(0o755)
        monkeypatch.setenv("PATH", str(directory), prepend=":")
        monkeypatch.setenv("STANDIN", str(directory))
        monkeypatch.setattr(tool, "STATE_DIR", str(directory / "state"))
        monkeypatch.setattr(tool, "CONFIGURE", str(directory / "rtk-base-configure"))
        self.corrections(f"ntrip://owner:se@cret@{STATION}")

    def corrections(self, url: str) -> None:
        running = subprocess.Popen(
            [sys.executable, "-c", "input()", "-in", url], stdin=subprocess.PIPE
        )
        self.monkeypatch.setenv("CORRECTIONS_PID", str(running.pid))
        self.closers.append(lambda: (running.stdin.close(), running.wait()))

    def rover(self, lines: list[str]) -> None:
        server = socket.create_server(("127.0.0.1", 0))
        done = threading.Event()

        def serve() -> None:
            try:
                client, _ = server.accept()
            except OSError:
                return
            with client:
                client.sendall("".join(f"{line}\r\n" for line in lines).encode())
                done.wait(20)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        self.monkeypatch.setattr(tool, "NMEA", server.getsockname())
        self.closers.append(lambda: (done.set(), server.close(), thread.join(5)))

    def base(self, **changes) -> None:
        shift = time.time() - NOW.timestamp()  # the base's clock is the real one here
        for name, record in base_state(**changes).items():
            if name == "now" or record is None:
                continue
            record = dict(record)
            for key in ("started_at", "captured_at", "accepted_at"):
                if key in record:
                    moved = datetime.fromisoformat(record[key]) + timedelta(seconds=shift)
                    record[key] = moved.isoformat(timespec="seconds")
            file = name if name == "fixed-verified" else f"{name}.json"
            (self.directory / "state" / file).write_text(json.dumps(record))

    def files(self) -> dict[str, str]:
        return {path.name: path.read_text() for path in (self.directory / "state").iterdir()}

    def log(self, name: str) -> str:
        path = self.directory / f"{name}.log"
        return path.read_text() if path.exists() else ""

    def given(self) -> list[list[str]]:
        return [json.loads(line) for line in self.log("configure").splitlines()]


@pytest.fixture
def site(tmp_path, monkeypatch):
    made = Site(tmp_path, monkeypatch)
    yield made
    for close in made.closers:
        close()


def silent(text: str) -> bool:
    """No coordinate in degrees, degrees and minutes or earth-centred metres, and no login."""
    parts = ["47.8", "4751.", "123.4", "12327.", "se@cret", "owner"]
    parts += [value.split(".")[0].lstrip("-")[:5] for value in ecef()]
    return not any(part in text for part in parts) and not re.search(r"\d\.\d{4,}", text)


def test_the_dry_run_says_all_but_the_position_and_changes_nothing(site, capsys):
    site.rover(standing(320))
    site.base()
    before = site.files()
    assert tool.main([]) == 0
    out, err = capsys.readouterr()
    assert "301 epochs in 300 s" in out and re.search(r"Scatter [67]\.\d mm", out)
    assert re.search(r"position on record: (50\.00|49\.99)\d m", out)
    assert "1200 observations, accuracy 4.6 m, 4.0 m from the rover" in out
    assert "The rover's own height is -9.25 m off it; not used." in out
    assert "nothing was changed" in out
    assert silent(out + err)
    assert site.files() == before and site.given() == []


def test_the_lock_gives_the_base_the_rovers_place_and_the_surveys_height(site, capsys):
    site.rover(standing(320))
    site.base()
    assert tool.main(["--lock", "--offset-cm", "-20", "10", "0"]) == 0
    [arguments] = site.given()
    assert arguments[0] == "--lock-arp" and arguments[4] == "--arp-source"
    wanted = tool.to_ecef(*place(-0.20, 0.10, 2.0))
    assert math.dist([float(value) for value in arguments[1:4]], wanted) < 0.002
    assert STATION in arguments[5]
    out, err = capsys.readouterr()
    assert "cold-boot verification still required" in out
    assert "10 seconds" in out and "--attest-receiver-cold-cycle" in out
    for text in (out + err, site.log("ssh"), site.log("sudo"), arguments[5]):
        assert silent(text)


def test_the_real_configure_tool_understands_what_it_is_given(site, monkeypatch):
    monkeypatch.setenv("RTK_BASE_RECEIVER", "/dev/ttyUSB0")
    path = SCRIPTS.parent / "systemd" / "rtk-base" / "rtk-base-configure"
    loader = importlib.machinery.SourceFileLoader("rtk_base_configure_real", str(path))
    real = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(real)
    site.rover(standing(320))
    site.base()
    assert tool.main(["--lock"]) == 0
    options = real.build_parser().parse_args(site.given()[0])
    assert math.dist(real.parse_ecef(options.lock_arp), tool.to_ecef(*place(up=2.0))) < 0.002
    assert options.arp_source


def test_the_lock_reads_a_finished_survey_itself(site):
    site.rover(standing(320))
    site.base()
    status = site.directory / "state" / "survey-status.json"
    status.rename(site.directory / "finished.json")
    assert tool.main(["--lock"]) == 0
    assert [arguments[0] for arguments in site.given()] == ["--survey-status", "--lock-arp"]


def test_a_dry_run_with_an_old_survey_still_measures_but_ends_refused(site, capsys):
    site.rover(standing(320))
    site.base(**{"accepted-position": {"accepted_at": stamp(-9999), "ecef_m": ecef(0.0, 7.0)}})
    assert tool.main([]) == 1
    out, err = capsys.readouterr()
    assert re.search(r"position on record: (7\.00|6\.99)\d m", out)
    assert "belongs to the old place" in out and "REFUSED, nothing was locked" in err
    assert silent(out + err) and site.given() == []


def test_the_lock_with_an_old_survey_is_refused_before_the_rover_is_asked(site):
    site.base(**{"fixed-verified": {"ecef_m": ecef()}})
    assert tool.main(["--lock"]) == 1
    assert site.given() == [] and tool.ROVER_PROGRAM[:20] not in site.log("ssh")
    assert site.log("ssh").count(" -c ") == 1, "only the base's state was read"


def test_a_rover_on_the_own_base_locks_nothing(site, capsys):
    site.corrections("tcpcli://192.168.1.16:5017")
    site.rover(standing(320))
    site.base()
    assert tool.main(["--lock"]) == 1
    assert "tcpcli://192.168.1.16:5017, not from the public station" in capsys.readouterr().err
    assert site.given() == []


def test_a_survey_from_another_place_than_the_rovers_locks_nothing(site, capsys):
    site.rover(standing(320, north=40.0))
    site.base()
    assert tool.main(["--lock"]) == 1
    assert "36 m apart" in capsys.readouterr().err and site.given() == []


def test_a_refusal_of_the_base_is_passed_on_without_its_numbers(site, capsys):
    site.rover(standing(320))
    site.base()
    (site.directory / "deaf").touch()
    assert tool.main(["--lock"]) == 1
    out, err = capsys.readouterr()
    assert "no reply about <hidden>" in err and "Next:" not in out and silent(out + err)


def test_two_minutes_are_the_least(capsys):
    with pytest.raises(SystemExit):
        tool.main(["--seconds", "119"])
    assert "at least 120 seconds" in capsys.readouterr().err
