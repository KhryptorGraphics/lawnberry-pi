#!/usr/bin/env python3
"""Give the moved RTK base its new position from the mower's own RTK position.

The rover's GPS antenna is held still beside the base's antenna, RTK fixed on the public station
the map belongs to. Its position is then the base's position to centimetres, and the map stays
valid. The height comes from the base's own survey at the new place. The steps around this command
are in docs/runbooks/rtk-base.md, "When the base moves".

Run it on a machine that reaches both by ssh (by default the Pi and the board of the Alta's access
point, addresses from /etc/lawnberry/site.env). Without --lock it is a dry run: it reads the rover's
NMEA and the base's state files, says what it found and changes nothing. With --lock it hands the
position to rtk-base-configure --lock-arp on the base. A position goes from machine to machine
through standard input and output only: it is never printed and is in no shell history or sudo log.

Exit status: 0 done (dry run: --lock would work), 1 refused, 2 a machine could not be read.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import subprocess
import sys
import tempfile
from collections import deque
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import fmean, median

from rtk_cutover_check import DAY_S, GAP_S, checksum_ok, seconds_of_day

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.src.core.site import site  # noqa: E402 - standard library only

STATE_DIR = "/var/lib/rtk-base"
CONFIGURE = "/usr/local/sbin/rtk-base-configure"
NMEA = ("127.0.0.1", 5015)

MAX_AGE_S = 5.0  # correction age, the limit of rtk_cutover_check.py
MIN_SOURCE_S = 60  # the receiver needs a moment to forget the station it had before
NO_FIX_S = 180  # without any fixed epoch for this long there is no use in waiting
WEAK_DBHZ = 35  # an antenna under open sky has signals of 40 to 50 dB-Hz
MAX_SCATTER_M = 0.03  # a fixed antenna scatters by about a centimetre
MAX_DRIFT_M = 0.05  # first against last quarter of the epochs
MAX_SURVEY_M = 15.0  # a 20-minute survey was 6 m off on 2026-12-08; 15 m is its sample limit
SURVEY_S = 1200

SSH = ["ssh", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=5"]
# The program and its values arrive on standard input, so sudo's log shows this line only.
BOOTSTRAP = 'import json,sys;r=json.load(sys.stdin);exec(r["program"])'

ROVER_PROGRAM = r"""
import socket, subprocess, time

def source():
    # The running process says where the corrections come from; its login stays here.
    shown = subprocess.run(
        ["systemctl", "show", "rtk-corrections.service",
         "-p", "MainPID", "-p", "ActiveEnterTimestampMonotonic"],
        capture_output=True, text=True).stdout
    try:
        unit = dict(line.split("=", 1) for line in shown.splitlines())
        with open("/proc/" + unit["MainPID"] + "/cmdline") as command:
            arguments = command.read().split("\0")
        scheme, _, rest = arguments[arguments.index("-in") + 1].partition("://")
        age = time.monotonic() - int(unit["ActiveEnterTimestampMonotonic"]) / 1e6
    except (IndexError, KeyError, OSError, ValueError):
        return "#source 0 none"
    return "#source %d %s://%s" % (age, scheme, rest.rpartition("@")[2])

def follow():
    try:
        link = socket.create_connection(tuple(r["nmea"]), 5)
    except OSError as error:
        return "#error cannot read the receiver's NMEA: %s" % error
    end, check, rest = time.monotonic() + r["timeout_s"], 0.0, b""
    while time.monotonic() < end:
        if time.monotonic() >= check:
            print(source(), flush=True)
            check = time.monotonic() + 10
        try:
            data = link.recv(4096)
        except OSError:
            data = b""
        if not data:
            return "#error the receiver sends no NMEA"
        *lines, rest = (rest + data).split(b"\n")
        for line in lines:
            if line[3:7] in (b"GGA,", b"GSV,"):
                print(line.decode("ascii", "replace").strip(), flush=True)
        rest = rest[-8192:]
    return "#end"

print(follow(), flush=True)
"""

STATE_PROGRAM = r"""
import os, time
state = {"now": time.time()}
for name in r["names"]:
    try:
        with open(os.path.join(r["directory"], name + ".json" * (name != "fixed-verified"))) as f:
            state[name] = json.load(f)
    except (FileNotFoundError, ValueError):
        state[name] = None
print(json.dumps(state))
"""

CONFIGURE_PROGRAM = r"""
import subprocess
done = subprocess.run([r["tool"], *r["arguments"]], capture_output=True, text=True)
print(json.dumps({"exit": done.returncode, "output": done.stdout + done.stderr}))
"""

STATE_NAMES = (
    "accepted-position",
    "fixed-verified",
    "survey-started",
    "survey-status",
    "receiver-state",
    "pre-write",
)


class Refusal(Exception):
    """The base must not get a position from what was found."""


class Unreadable(Exception):
    """A machine could not be reached or read."""


# ---- WGS84 ----------------------------------------------------------------------------------

A = 6378137.0
F = 1 / 298.257223563
E2 = F * (2 - F)


def to_ecef(lat: float, lon: float, height: float) -> tuple[float, float, float]:
    """Degrees and metres above the ellipsoid to earth-centred metres."""
    phi, lam = math.radians(lat), math.radians(lon)
    n = A / math.sqrt(1 - E2 * math.sin(phi) ** 2)
    across = (n + height) * math.cos(phi)
    return (
        across * math.cos(lam),
        across * math.sin(lam),
        (n * (1 - E2) + height) * math.sin(phi),
    )


def to_geodetic(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Earth-centred metres to degrees and metres above the ellipsoid."""
    across = math.hypot(x, y)
    phi = math.atan2(z, across * (1 - E2))
    for _ in range(6):  # each round is about 150 times closer
        n = A / math.sqrt(1 - E2 * math.sin(phi) ** 2)
        phi = math.atan2(z + E2 * n * math.sin(phi), across)
    n = A / math.sqrt(1 - E2 * math.sin(phi) ** 2)
    height = across * math.cos(phi) + z * math.sin(phi) - A * A / n
    return math.degrees(phi), math.degrees(math.atan2(y, x)), height


def metres_per_degree(lat: float) -> tuple[float, float]:
    """Metres north per degree of latitude and east per degree of longitude, at the ellipsoid."""
    w = 1 - E2 * math.sin(math.radians(lat)) ** 2
    return (
        math.radians(A * (1 - E2) / w**1.5),
        math.radians(A / math.sqrt(w) * math.cos(math.radians(lat))),
    )


def distance_m(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Horizontal metres between two places in one yard, each (latitude, longitude, ...)."""
    north, east = metres_per_degree(a[0])
    return math.hypot((b[0] - a[0]) * north, (b[1] - a[1]) * east)


# ---- the rover ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Epoch:
    time_s: float
    quality: int
    satellites: int
    age_s: float | None
    lat: float
    lon: float
    height: float | None  # the receiver's own ellipsoidal height, for comparison only


@dataclass(frozen=True, slots=True)
class Position:
    lat: float
    lon: float
    height: float | None
    epochs: int
    dropped: int
    span_s: float
    satellites: int  # the fewest
    age_s: float  # the oldest correction
    scatter_m: float
    largest_m: float
    drift_m: float


def parse_gga(line: str) -> Epoch | None:
    """The epoch of a GGA sentence; None for anything else, or with a wrong checksum."""
    line = line.strip()
    if not checksum_ok(line):
        return None
    fields = line[1 : line.index("*")].split(",")
    if len(fields) < 14 or fields[0][-3:] != "GGA":
        return None
    time_s = seconds_of_day(fields[1])
    if time_s is None:
        return None
    try:
        quality = int(fields[6] or 0)
        satellites = int(fields[7] or 0)
        age_s = float(fields[13]) if fields[13] else None
        height = float(fields[9]) + float(fields[11]) if fields[9] and fields[11] else None
        lat = lon = math.nan
        if fields[2] and fields[4]:
            lat = int(fields[2][:2]) + float(fields[2][2:]) / 60
            lon = int(fields[4][:3]) + float(fields[4][3:]) / 60
            lat, lon = (-lat if fields[3] == "S" else lat), (-lon if fields[5] == "W" else lon)
    except ValueError:
        return None
    return Epoch(time_s, quality, satellites, age_s, lat, lon, height)


def average(epochs: list[Epoch]) -> Position:
    """The mean without outliers. Refuses epochs that scatter or drift: the antenna moved."""
    origin = epochs[0]
    per_north, per_east = metres_per_degree(origin.lat)
    points = [((e.lat - origin.lat) * per_north, (e.lon - origin.lon) * per_east) for e in epochs]
    centre = median(p[0] for p in points), median(p[1] for p in points)
    away = [math.dist(p, centre) for p in points]
    kept = [p for p, d in zip(points, away, strict=True) if d <= 3 * median(away)]
    north, east = fmean(p[0] for p in kept), fmean(p[1] for p in kept)
    away = [math.dist(p, (north, east)) for p in points]
    scatter = math.sqrt(fmean(d * d for d in away))
    quarter = max(1, len(points) // 4)
    first, last = points[:quarter], points[-quarter:]
    drift = math.dist(
        (fmean(p[0] for p in first), fmean(p[1] for p in first)),
        (fmean(p[0] for p in last), fmean(p[1] for p in last)),
    )
    if scatter > MAX_SCATTER_M or drift > MAX_DRIFT_M:
        raise Refusal(
            f"the rover's antenna does not stand still: scatter {scatter * 1000:.0f} mm (limit "
            f"{MAX_SCATTER_M * 1000:.0f}), drift {drift * 1000:.0f} mm (limit "
            f"{MAX_DRIFT_M * 1000:.0f}). Fix it beside the base's antenna and start again."
        )
    heights = [e.height for e in epochs if e.height is not None]
    return Position(
        lat=origin.lat + north / per_north,
        lon=origin.lon + east / per_east,
        height=median(heights) if heights else None,
        epochs=len(epochs),
        dropped=len(points) - len(kept),
        span_s=(epochs[-1].time_s - origin.time_s) % DAY_S,
        satellites=min(e.satellites for e in epochs),
        age_s=max(e.age_s or 0.0 for e in epochs),
        scatter_m=scatter,
        largest_m=max(away),
        drift_m=drift,
    )


def check_source(line: str, station: str) -> None:
    """Refuse a rover whose corrections (``#source AGE URL``) are not the public station's."""
    _, age_s, url = line.split(" ", 2)
    if url == "none":
        raise Refusal("rtk-corrections does not run on the rover, so it has no corrections.")
    if url != f"ntrip://{station}":
        raise Refusal(
            f"the rover takes its corrections from {url}, not from the public station {station}. "
            "On the own base it would only repeat that base's old position. Switch it over on the "
            "Pi 5's panel (GPS / RTK) and start again."
        )
    if int(age_s) < MIN_SOURCE_S:
        raise Refusal(
            f"the rover's corrections were switched {age_s} s ago. Start again in a minute."
        )


def signals(line: str) -> list[int]:
    """The carrier-to-noise values (dB-Hz) of a GSV sentence; empty for anything else."""
    line = line.strip()
    if line[3:7] != "GSV," or not checksum_ok(line):
        return []
    values = line[1 : line.index("*")].split(",")[7::4]
    return [int(value) for value in values if value.isdigit()]


def clock(time_s: float) -> str:
    minutes, seconds = divmod(int(time_s), 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}:{seconds:02d} UTC"


class Look:
    """What the rover's sentences say, and the good epochs in a row, fed one line at a time."""

    def __init__(self, seconds: int, min_satellites: int) -> None:
        self.seconds, self.min_satellites = seconds, min_satellites
        self.run: deque[Epoch] = deque()
        self.first: Epoch | None = None
        self.last: Epoch | None = None
        self.fixed_s: float | None = None  # time of the last epoch with quality 4
        self.epochs = 0
        self.strongest = 0
        self.moving = ""
        self._signals: list[int] = []

    def feed(self, line: str) -> Position | None:
        """Take a line; the position once ``seconds`` in a row were good and stood still."""
        self._signals += signals(line)
        epoch = parse_gga(line)
        if epoch is None:
            return None
        gap = 0.0
        if self.last is not None:
            gap = (epoch.time_s - self.last.time_s) % DAY_S
            if gap == 0 or gap > DAY_S / 2:
                return None  # the same epoch from another talker, or an old one
        self.first, self.last = self.first or epoch, epoch
        self.epochs += 1
        self.strongest, self._signals = max(self._signals, default=0), []
        if epoch.quality == 4:
            self.fixed_s = epoch.time_s
        good = (
            epoch.quality == 4
            and epoch.age_s is not None
            and epoch.age_s < MAX_AGE_S
            and epoch.satellites >= self.min_satellites
            and math.isfinite(epoch.lat)
        )
        if not good or gap > GAP_S:
            self.run.clear()
            self.moving = ""
        if not good:
            return None
        self.run.append(epoch)
        if (epoch.time_s - self.run[0].time_s) % DAY_S < self.seconds:
            return None
        try:
            return average(list(self.run))
        except Refusal as moving:
            self.moving = str(moving)
            self.run.popleft()
            return None

    def without_fix_s(self) -> float:
        """Seconds since the last fixed epoch, or since this look began when there was none."""
        if self.last is None:
            return 0.0
        since = self.first.time_s if self.fixed_s is None else self.fixed_s
        return (self.last.time_s - since) % DAY_S

    def now(self) -> str:
        if self.last is None:
            return "no epoch was read"
        age = "none" if self.last.age_s is None else f"{self.last.age_s:.1f} s"
        return (
            f"quality {self.last.quality} (4 is RTK fixed), {self.last.satellites} satellites, "
            f"strongest signal {self.strongest} dB-Hz, correction age {age}"
        )

    def trouble(self) -> str:
        """In plain words why there is no position, and what to check first."""
        if self.last is None:
            return "the rover's receiver sends no position sentences at all."
        if self.last.quality == 4:
            return self.moving or (
                f"the rover is RTK fixed, but not for {self.seconds} s in a row with fresh "
                f"corrections and {self.min_satellites} satellites. Now: {self.now()}."
            )
        since = (
            f"since {clock(self.fixed_s)}"
            if self.fixed_s is not None
            else f"since before this look began at {clock(self.first.time_s)}"
        )
        if self.strongest < WEAK_DBHZ:
            check = (
                "The signals are far too weak (open sky gives 40 dB-Hz and more). Check first: is "
                "the GPS antenna plugged in at the rover's receiver, and is it under open sky?"
            )
        elif self.last.age_s is None:
            check = (
                "The signals are good, but no corrections arrive. Check first: the correction "
                "source on the Pi 5's panel (GPS / RTK)."
            )
        else:
            check = (
                "Signals and corrections arrive. Check first: does the antenna see the whole sky? "
                "Then give it a few minutes."
            )
        return f"the rover is not RTK fixed, {since}. Now: {self.now()}. {check}"


def collect(lines: Iterable[str], station: str, look: Look) -> Position:
    """The rover's position from the lines of ROVER_PROGRAM."""
    source_seen = False
    for line in lines:
        if line.startswith("#source "):
            check_source(line.strip(), station)
            source_seen = True
        elif line.startswith("#error "):
            raise Unreadable(f"rover: {line[7:].strip()}")
        elif line.startswith("#end"):
            raise Refusal(look.trouble())
        elif source_seen:
            before = look.epochs
            found = look.feed(line)
            if found:
                return found
            if look.without_fix_s() >= NO_FIX_S:
                raise Refusal(look.trouble())
            if look.epochs != before and look.epochs % 30 == 0:
                print(
                    f"  {look.epochs:4} s: {len(look.run)} good in a row; {look.now()}", flush=True
                )
    raise Unreadable("the connection to the rover ended")


# ---- the base -------------------------------------------------------------------------------


def survey_fault(state: dict, base: str) -> tuple[str, bool] | None:
    """Why the survey on the base cannot give the height, and whether reading it again may help."""
    start = (
        f"With the base's antenna on its final place: ssh {base} sudo rtk-base-configure --survey "
        f"--duration {SURVEY_S}   (stops the base, deletes the old position, takes "
        f"{SURVEY_S // 60} minutes)"
    )
    accepted = state["accepted-position"]
    if accepted or state["fixed-verified"]:
        # A new survey deletes both records, so this survey is the one from before the lock. That
        # does not rest on the clock: the Pi Zero has none that runs without power.
        when = f" since {accepted['accepted_at']}" if accepted else ""
        return (
            f"the base has held a locked position{when} and no survey was started after it, so its "
            f"survey belongs to the old place. {start}",
            False,
        )
    started, status = state["survey-started"], state["survey-status"]
    if not started:
        return f"the base has no survey. {start}", False
    began = datetime.fromisoformat(started["started_at"])
    ready = began + timedelta(seconds=started["duration_s"])
    left = ready.timestamp() - state["now"]
    if left > 0:
        return f"the survey needs {math.ceil(left / 60)} more minutes. Do not move the base.", False
    # Ten seconds, because the start is written down a moment after the receiver began.
    if not status or datetime.fromisoformat(status["captured_at"]) < ready - timedelta(seconds=10):
        return "the result of the survey was not read yet; --lock reads it.", True
    if status["valid"] != 2:
        seen = f"{status['observations']} of {started['duration_s']} observations"
        return (
            f"the survey was not finished when it was last read ({seen}); --lock reads it again. "
            "If the number does not grow, check the base antenna's sky view, cable and plug.",
            True,
        )
    return None


def recorded(state: dict) -> tuple[float, float, float] | None:
    """The place the base last had a fixed position for, as latitude, longitude and height.

    A new survey deletes the locked record, but not the receiver's settings read before it.
    """
    for name in ("accepted-position", "fixed-verified", "receiver-state", "pre-write"):
        record = state[name]
        if record and "svin" in record:
            record = record["svin"] if record["svin"]["mode"] == 2 else None
        if record:
            return to_geodetic(*(float(value) for value in record["ecef_m"]))
    return None


def hide(text: str) -> str:
    """Text from another program without any number that could be a coordinate."""
    return re.sub(r"-?\d{2,}\.\d{3,}", "<hidden>", text).strip()


# ---- the machines ---------------------------------------------------------------------------


class Machine:
    """One ssh login that every command to this machine shares, so a password is asked once."""

    def __init__(self, host: str, socket: str, python: str) -> None:
        self.host, self.python = host, python
        self.ssh = [*SSH, "-S", socket]

    def connect(self) -> None:
        # An idle login ends by itself after 20 minutes, should this program be killed.
        if subprocess.run([*self.ssh, "-fNM", "-o", "ControlPersist=1200", self.host]).returncode:
            raise Unreadable(f"no ssh login on {self.host}")

    def start(self, program: str, **request) -> subprocess.Popen:
        command = f"{self.python} -c {shlex.quote(BOOTSTRAP)}"
        process = subprocess.Popen(
            [*self.ssh, self.host, command],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        with suppress(BrokenPipeError):  # a dead ssh shows in its answer
            process.stdin.write(json.dumps({"program": program, **request}))
            process.stdin.close()
        return process

    def call(self, program: str, **request) -> dict:
        with self.start(program, **request) as process:
            answer = process.stdout.read()
        if process.returncode:
            raise Unreadable(f"{self.host} gave no answer (exit {process.returncode})")
        return json.loads(answer)

    def close(self) -> None:
        subprocess.run(
            [*self.ssh, "-O", "exit", self.host],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def read_state(base: Machine) -> dict:
    return base.call(STATE_PROGRAM, directory=STATE_DIR, names=STATE_NAMES)


def read_rover(rover: Machine, args: argparse.Namespace) -> Position:
    process = rover.start(ROVER_PROGRAM, nmea=NMEA, timeout_s=args.timeout)
    try:
        return collect(process.stdout, args.station, Look(args.seconds, args.min_satellites))
    finally:
        process.terminate()
        process.stdout.close()
        process.wait()


# ---- the command ----------------------------------------------------------------------------


def seconds_option(text: str) -> int:
    value = int(text)
    if value < 120:
        raise argparse.ArgumentTypeError("at least 120 seconds")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--lock", action="store_true", help="give the base the position (without: a dry run)"
    )
    parser.add_argument(
        "--offset-cm",
        nargs=3,
        type=float,
        default=(0.0, 0.0, 0.0),
        metavar=("NORTH", "EAST", "UP"),
        help="where the base's antenna is, seen from the rover's, middle to middle (default "
        "0 0 0). UP is for the height comparison only: the height is the base's own",
    )
    parser.add_argument(
        "--seconds", type=seconds_option, default=300, help="good seconds in a row (default 300)"
    )
    parser.add_argument(
        "--timeout", type=int, default=900, help="seconds until the rover is given up (900)"
    )
    parser.add_argument(
        "--station",
        default="rtk2go.com:2101/WardFontaine",
        help="public station the map belongs to (default %(default)s)",
    )
    parser.add_argument("--min-satellites", type=int, default=12, help="default 12")
    here = site()
    parser.add_argument("--rover", default=f"kp@{here.pi_address}", help="ssh name (%(default)s)")
    parser.add_argument(
        "--base", default=f"kp@{here.alta_access_point_address}", help="ssh name (%(default)s)"
    )
    return parser


def configure(base: Machine, *arguments: str) -> str:
    """Run rtk-base-configure as root on the base and return what it said."""
    done = base.call(CONFIGURE_PROGRAM, tool=CONFIGURE, arguments=arguments)
    said = hide(done["output"])
    if done["exit"]:
        raise Refusal(f"rtk-base-configure on the base refused: {said}")
    return said


def run(args: argparse.Namespace, base: Machine, rover: Machine) -> int:
    base.connect()
    state = read_state(base)
    fault = survey_fault(state, args.base)
    if args.lock and fault and fault[1]:
        print(f"Base: {configure(base, '--survey-status')}")
        state = read_state(base)
        fault = survey_fault(state, args.base)
    if args.lock and fault:
        raise Refusal(fault[0])  # before anybody waits for the rover
    if fault:
        print(f"Base, --lock would be refused: {fault[0]}")

    rover.connect()
    print(f"Rover: waiting for {args.seconds} good seconds in a row.", flush=True)
    found = read_rover(rover, args)
    print(
        f"Rover: RTK fixed on {args.station}, {found.epochs} epochs in {found.span_s:.0f} s, at "
        f"least {found.satellites} satellites, correction age at most {found.age_s:.1f} s.\n"
        f"Scatter {found.scatter_m * 1000:.1f} mm (rms, horizontal), largest "
        f"{found.largest_m * 1000:.1f} mm, drift {found.drift_m * 1000:.1f} mm; "
        f"{found.dropped} outliers left out."
    )
    north, east, up = (value / 100 for value in args.offset_cm)
    per_north, per_east = metres_per_degree(found.lat)
    lat, lon = found.lat + north / per_north, found.lon + east / per_east
    if any(args.offset_cm):
        print(f"Offset of the base's antenna: {north:+.3f} m north, {east:+.3f} m east.")
    old = recorded(state)
    if old:
        moved = distance_m((lat, lon), old)
        print(f"Distance to the position on record: {moved:.3f} m horizontal.")
    else:
        print("The base has no earlier position to compare with.")

    if fault:
        raise Refusal("the base has no usable survey, see above.")
    status = state["survey-status"]
    survey = to_geodetic(*(float(value) for value in status["ecef_m"]))
    height = survey[2]
    apart = distance_m((lat, lon), survey)
    print(
        f"Survey of the base read {status['captured_at']}: {status['observations']} observations, "
        f"accuracy {status['mean_accuracy_m']} m, {apart:.1f} m from the rover's position."
    )
    if apart > MAX_SURVEY_M:
        raise Refusal(
            f"the base's survey and the rover are {apart:.0f} m apart (limit {MAX_SURVEY_M:.0f}): "
            "not the same place. Hold the rover's antenna beside the base's, or, if the base was "
            "moved after its survey, survey again."
        )
    if old:
        print(f"Height from the survey: {height - old[2]:+.2f} m against the position on record.")
    if found.height is not None:
        print(f"The rover's own height is {found.height + up - height:+.2f} m off it; not used.")

    if not args.lock:
        print("Dry run: nothing was changed. The same command with --lock gives it to the base.")
        return 0
    print("Locking; this takes about half a minute.", flush=True)
    reference = (
        f"rover RTK fixed on {args.station}, mean of {found.epochs} epochs, scatter "
        f"{found.scatter_m * 1000:.0f} mm, {datetime.now(UTC).isoformat(timespec='minutes')}; "
        "height from the base's own survey"
    )
    ecef = (f"{value:.4f}" for value in to_ecef(lat, lon, height))
    try:
        said = configure(base, "--lock-arp", *ecef, "--arp-source", reference)
    except Unreadable as lost:
        raise Unreadable(
            f"{lost}. The base may have the position all the same: start this again without "
            "--lock; a locked position with today's date means that it was done."
        ) from lost
    print(
        f"Base: {said}\n\n"
        "Next:\n"
        "1. Cut the power of the base once (Pi Zero and receiver) for 10 seconds.\n"
        "2. When it is up again:\n"
        f"   ssh {args.base} 'sudo systemctl stop rtk-base; sudo rtk-base-configure --verify-fixed "
        "--attest-receiver-cold-cycle && sudo systemctl enable --now rtk-base'\n"
        "   The receiver can stay deaf for minutes after a power cut. Then repeat it.\n"
        "3. Rover's antenna back on the mower, rover to the own base station on the Pi 5's panel\n"
        "   (GPS / RTK), then on the Pi 5: python3 /apps/lawnberry-pi/scripts/rtk_cutover_check.py"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="rtk-base-") as directory:
        base = Machine(args.base, f"{directory}/base", "sudo -n python3")
        rover = Machine(args.rover, f"{directory}/rover", "python3")
        try:
            return run(args, base, rover)
        except Refusal as refusal:
            print(f"REFUSED, nothing was locked: {refusal}", file=sys.stderr)
            return 1
        except Unreadable as problem:
            print(f"FAILED: {problem}", file=sys.stderr)
            return 2
        finally:
            base.close()
            rover.close()


if __name__ == "__main__":
    raise SystemExit(main())
