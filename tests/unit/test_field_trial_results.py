"""scripts/field_trial_results.py on drives whose errors are known: written row by row with an exact
geometry, and driven by the closed-loop rig (``nav_rig5``) into the real capture recorder."""

from __future__ import annotations

import json
import math
import os
import time
from types import SimpleNamespace

import pytest
from nav_rig5 import EPOCH, build, ll, rect, until

from backend.src.models.mission import MissionWaypoint
from backend.src.models.sensor_data import GpsReading
from backend.src.safety.estop_handler import trigger_emergency_stop
from backend.src.services.capture_service import CaptureService, live_state_reads
from scripts import field_trial_results as ft

CUT = 1.5
LIMITS = f"mower_cutting_width_m: {CUT}\ngeofence_margin_m: 0.5\nrtk_max_correction_age_s: 30.0\n"
YARD = rect(0, 0, 40, 40)  # the antenna stays 3.23 m inside: 2.73 m of machine and 0.5 m margin
SPEED = 0.5
X0, X1, Y0 = 10.0, 30.0, 10.0  # the zone to mow; its height is the test's
WIDE = 20.0


@pytest.fixture
def data(tmp_path, monkeypatch):
    config = tmp_path / "config"
    config.mkdir()
    (config / "limits.yaml").write_text(LIMITS)
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(config))
    return tmp_path


def save_map(data, **zones) -> None:
    """Name=(kind, [(east, north)]), saved long before any recording."""
    saved = []
    for name, (kind, ring) in zones.items():
        ring = [list(reversed(ll(e, n))) for e, n in [*ring, ring[0]]]
        geometry = {"type": "Polygon", "coordinates": [ring]}
        saved.append({"zone_id": f"id-{name}", "name": name, "zone_type": kind})
        saved[-1]["geometry"] = geometry
    home = {"zone_id": "home", "zone_type": "home"}
    home["geometry"] = {"type": "Point", "coordinates": list(reversed(ll(1, 1)))}
    path = data / "map_configuration_v2.json"
    path.write_text(json.dumps({"zones": [*saved, home]}))
    os.utime(path, (1e9, 1e9))


def passes(count: int, off: float = 0.0) -> list[tuple[float, float]]:
    """Neighbouring passes over the zone from its south edge, a metre longer than it."""
    points = []
    for i in range(count):
        ends = [(X0 - 1, Y0 + CUT * (i + 0.5) + off), (X1 + 1, Y0 + CUT * (i + 0.5) + off)]
        points += ends if i % 2 == 0 else ends[::-1]
    return points


class Tape:
    """A recording as the capture recorder leaves it, 10 rows a second, a new fix every 0.2 s."""

    def __init__(self, plan) -> None:
        self.plan, self.t = plan, 0.0
        self.gps, self.commands, self.state = [], [], []
        self.row(plan[0], False, False, None)

    def row(self, at, moving, blade, waypoint, source="mission") -> None:
        t_ns = round((5000 + self.t) * 1e9)
        if len(self.gps) % 2 == 0:
            lat, lon = ll(*at)
            self.fix = {"lat": lat, "lon": lon, "fix": "rtk_fixed", "fix_utc": f"{self.t:.1f}"}
        self.gps.append({**self.fix, "corr_age_s": 1.0, "t_ns": t_ns})
        lever = 0.6 if moving else 0.0
        command = {"left": lever, "right": lever, "blade": blade, "source": source}
        self.commands.append({**command, "t_ns": t_ns})
        driver = None if waypoint is None else "m1"
        first = driver and not any(r["plan"] for r in self.state)
        plan = [[*ll(e, n), True] for e, n in self.plan] if first else None
        state = {"driver": driver, "mission": driver, "waypoint": waypoint, "plan": plan}
        state |= {"status": "running" if driver else "paused", "reason": None, "estop": False}
        self.state.append({**state, "link": "ok", "t_ns": t_ns})
        self.t = round(self.t + 0.1, 1)

    def drive(self, path, blade=True, waypoint=lambda i: i) -> Tape:
        for i in range(1, len(path)):
            (x0, y0), (x1, y1) = path[i - 1], path[i]
            steps = max(1, round(math.dist(path[i - 1], path[i]) / SPEED / 0.1))
            for k in range(steps + 1):
                at = (x0 + (x1 - x0) * k / steps, y0 + (y1 - y0) * k / steps)
                self.row(at, True, blade, waypoint(i))
            self.here = path[i]
        return self

    def stand(self, seconds: float) -> Tape:
        for _ in range(round(seconds / 0.1)):
            self.row(self.here, False, False, None)
        return self

    def lose(self, a: float, b: float, **values) -> Tape:
        """From ``a`` to ``b`` seconds no usable position; ``values`` instead of none at all."""
        for i, row in enumerate(self.gps):
            if a <= i / 10 < b:
                row.update(values or {"lat": None, "lon": None, "fix": "no_fix", "fix_utc": None})
        return self

    def save(self, data, name="run", jump_s=0.0, marks=(), **manifest) -> Tape:
        folder = data / "captures" / f"{name}.rejected"
        folder.mkdir(parents=True)
        for stream in ("gps", "commands", "state"):
            rows = getattr(self, stream)
            if rows:
                lines = "\n".join(json.dumps(r) for r in rows)
                (folder / f"{stream}.jsonl").write_text(lines + "\n")
        offset = EPOCH.timestamp() - 5000 + jump_s
        body = {"started_utc": EPOCH.isoformat(), "running": False}
        body |= {"clock_epoch_offset_ns": round(offset * 1e9), **manifest}
        (folder / "manifest.json").write_text(json.dumps(body))
        lines = [json.dumps({"fault": f, "t_ns": round((5000 + t) * 1e9)}) for f, t in marks]
        if lines:
            (folder / "faults.jsonl").write_text("\n".join(lines) + "\n")
        self.folder = folder
        return self


def mow_map(data, height: float) -> None:
    zone = rect(X0, Y0, X1, Y0 + height)
    save_map(data, yard=("boundary", YARD), front=("mow", zone))


def run(data, capsys, *words):
    out = data / "out.json"
    code = ft.main([*words, "--data", str(data), "--out", str(out)])
    text = capsys.readouterr().out
    body = json.loads(out.read_text())
    return SimpleNamespace(code=code, rows=body["rows"], body=body, text=text)


def mow(data, capsys, *words):
    result = run(data, capsys, "mow", "run", "--zone", "front", *words)
    result.coverage, result.cross, result.breach = result.rows
    return result


# ------------------------------------------------------------------ R27


def test_ninety_seven_percent_is_found_as_ninety_seven_percent(data, capsys):
    mow_map(data, 10 * CUT / 0.97)
    Tape(passes(10)).drive(passes(10)).stand(12).save(data)
    r = mow(data, capsys)
    assert r.coverage["numbers"]["covered_percent"] == 97.0
    assert [row["verdict"] for row in r.rows] == ["pass"] * 3 and r.code == 0
    assert r.body["all_passed"] is True


def test_just_under_ninety_seven_percent_fails(data, capsys):
    mow_map(data, 10 * CUT / 0.9698)
    Tape(passes(10)).drive(passes(10)).stand(12).save(data)
    r = mow(data, capsys)
    got = r.coverage["numbers"]
    assert (r.coverage["verdict"], got["covered_percent"], r.code) == ("FAIL", 96.98, 1)
    # The mower did what it was told: the plan leaves the strip, not the drive.
    assert got["plan_covers_percent"] == 96.98 and "the plan itself" in r.coverage["why"]


def test_the_cutting_width_is_the_configured_one(data, capsys):
    mow_map(data, 10 * CUT)
    Tape(passes(10)).drive(passes(10)).stand(12).save(data)
    limits = data / "config" / "limits.yaml"
    limits.write_text(LIMITS.replace(f"{CUT}", "1.35"))  # passes 1.5 m apart leave 0.15 m each
    r = mow(data, capsys)
    assert r.coverage["numbers"]["covered_percent"] == pytest.approx(90.0, abs=0.05)
    assert r.body["settings"]["cutting_width_m"] == 1.35 and r.coverage["verdict"] == "FAIL"


def test_a_missed_corner_is_found_and_said_where(data, capsys):
    mow_map(data, 10 * CUT)
    points = passes(10)
    corner = {i for i, (e, n) in enumerate(points) if e > X1 and n > Y0 + 8 * CUT}
    driven = [(e - 7, n) if i in corner else (e, n) for i, (e, n) in enumerate(points)]
    Tape(points).drive(driven).stand(12).save(data)
    r = mow(data, capsys)
    # Two passes end 6 m early; the turn between them cuts half a width further.
    turn = CUT * CUT / 2 + math.pi * (CUT / 2) ** 2 / 2
    assert r.coverage["numbers"]["missed_m2"] == pytest.approx(2 * CUT * 6 - turn, abs=0.2)
    assert r.coverage["verdict"] == "FAIL" and "in the north-east" in r.coverage["why"]
    assert r.cross["verdict"] != "pass"  # those metres of the plan were never driven


def test_ground_under_a_blade_that_is_off_or_a_person_who_drives_is_not_mowed(data, capsys):
    mow_map(data, 10 * CUT)
    tape = Tape(passes(10)).drive(passes(10)).stand(12)
    for row in tape.commands[: len(tape.commands) // 2]:
        row["blade"] = False
    for row in tape.commands[len(tape.commands) // 2 :]:
        row["source"] = "operator"
    tape.save(data)
    r = mow(data, capsys)
    assert r.coverage["numbers"]["covered_percent"] == 0.0 and r.coverage["verdict"] != "pass"


# ------------------------------------------------------------------ R28, cross-track


@pytest.mark.parametrize(("off", "verdict"), [(0.20, "pass"), (0.30, "FAIL"), (-0.30, "FAIL")])
def test_a_constant_offset_is_measured_to_the_centimetre(data, capsys, off, verdict):
    mow_map(data, 10 * CUT)
    Tape(passes(10)).drive(passes(10, off)).stand(12).save(data)
    r = mow(data, capsys)
    assert r.cross["numbers"]["p95_m"] == pytest.approx(abs(off), abs=0.005)
    assert r.cross["verdict"] == verdict


def test_an_offset_of_a_whole_pass_does_not_hide_behind_the_next_pass(data, capsys):
    """Each pass exactly where its neighbour belongs: near a planned line, but not its own."""
    mow_map(data, 10 * CUT)
    Tape(passes(10)).drive(passes(10, CUT)).stand(12).save(data)
    r = mow(data, capsys)
    assert r.cross["verdict"] == "FAIL"
    assert r.cross["numbers"]["p95_m"] == pytest.approx(CUT, abs=0.01)


# ------------------------------------------------------------------ holes, clocks, old recordings


@pytest.mark.parametrize(
    "lost",
    [
        {},  # no fix
        {"fix_utc": "60.0"},  # the receiver froze: the recorder repeats its last reading
        {"fix": "rtk_float"},
        {"corr_age_s": None},  # R12: an unknown age is not a fresh one
        {"corr_age_s": 31.0},
    ],
)
def test_a_hole_is_never_counted_as_mowed(data, capsys, lost):
    """98 % was mowed, 5 s of it unseen: that is neither 97 % shown nor less than 97 % shown."""
    mow_map(data, 10 * CUT / 0.98)
    Tape(passes(10)).drive(passes(10)).stand(12).lose(60.1, 66, **lost).save(data)
    r = mow(data, capsys)
    got = r.coverage["numbers"]
    assert got["covered_percent"] < 97.0 < got["covered_at_best_percent"]
    assert r.coverage["verdict"] == "not judged" and "without a usable position" in r.text
    assert r.breach["verdict"] == "pass"  # in the middle of the yard it cannot have left
    assert r.code == 3 and r.body["all_passed"] is False


def test_a_hole_does_not_excuse_a_lawn_half_mowed(data, capsys):
    mow_map(data, 10 * CUT)
    Tape(passes(10)).drive(passes(5)).stand(12).lose(60, 66).save(data)
    assert mow(data, capsys).coverage["verdict"] == "FAIL"


def test_too_much_of_the_path_unseen_is_not_a_small_error(data, capsys):
    mow_map(data, 10 * CUT)
    tape = Tape(passes(10)).drive(passes(10)).stand(12)
    tape.lose(100, 100 + 0.08 * tape.t).save(data)
    r = mow(data, capsys)
    assert r.cross["numbers"]["p95_m"] == 0.0 and r.cross["verdict"] == "not judged"


def test_a_hole_beside_the_fence_may_hide_a_breach(data, capsys):
    mow_map(data, 10 * CUT)
    edge = [(20, 20), (20, 3.5), (30, 3.5)]
    Tape(edge).drive(edge).stand(12).lose(35, 40).save(data)
    r = mow(data, capsys)
    assert r.breach["verdict"] == "not judged"
    assert "it could have left unseen in 1 holes" in r.breach["why"]


@pytest.mark.parametrize(("near", "verdict"), [(3.3, "pass"), (3.1, "FAIL")])
def test_a_breach_is_the_antenna_inside_the_fence_margin(data, capsys, near, verdict):
    mow_map(data, 10 * CUT)
    edge = [(20, 20), (20, near), (20, 20)]
    Tape(edge).drive(edge).stand(12).save(data)
    r = mow(data, capsys)
    assert r.breach["verdict"] == verdict
    assert r.breach["numbers"]["closest_antenna_to_line_m"] == near
    assert r.breach["numbers"]["breaches"] == (verdict == "FAIL")


def test_an_exclusion_zone_is_neither_mowable_nor_free(data, capsys):
    zone, bed = rect(X0, Y0, X1, Y0 + 15), rect(18, 16, 22, 18)
    save_map(data, yard=("boundary", YARD), front=("mow", zone), bed=("exclusion", bed))
    Tape(passes(10)).drive(passes(10)).stand(12).save(data)
    r = mow(data, capsys)
    corners = (4 - math.pi) * 0.5**2
    assert r.coverage["numbers"]["mowable_m2"] == pytest.approx(300 - 5 * 3 + corners, abs=0.1)
    assert r.breach["verdict"] == "FAIL" and r.breach["numbers"]["closest_antenna_to_line_m"] < 0


def test_a_clock_that_jumped_is_reported_and_changes_no_result(data, capsys):
    mow_map(data, 10 * CUT)
    Tape(passes(10)).drive(passes(10)).stand(12).save(data, jump_s=3600.0)
    r = mow(data, capsys)
    assert r.code == 0 and "clock jumped by +3600.0 s" in r.text


def test_a_recorder_clock_that_runs_backwards_proves_nothing(data, capsys):
    mow_map(data, 10 * CUT)
    tape = Tape(passes(10)).drive(passes(10)).stand(12)
    tape.gps[500]["t_ns"] -= 10**10
    tape.save(data)
    r = mow(data, capsys)
    assert r.code == 3 and {row["verdict"] for row in r.rows} == {"not judged"}
    assert "runs backwards at row 501 of gps.jsonl" in r.text


def test_a_recording_from_before_the_state_was_kept_says_what_it_lacks(data, capsys):
    mow_map(data, 10 * CUT)
    tape = Tape(passes(10)).drive(passes(9)).stand(12)
    tape.state = []
    tape.save(data)
    r = mow(data, capsys)
    assert [row["verdict"] for row in r.rows] == ["not judged"] * 3
    assert "planned path were not recorded" in r.cross["why"]


def test_a_recording_that_ends_before_the_mission_is_no_failed_mission(data, capsys):
    mow_map(data, 10 * CUT)
    Tape(passes(10)).drive(passes(6)).save(data)
    r = mow(data, capsys)
    assert r.coverage["verdict"] == "not judged"
    assert "the mission went on after the recording" in r.coverage["why"]


def test_a_backend_that_died_leaves_a_recording_that_can_be_read(data, capsys):
    mow_map(data, 10 * CUT)
    tape = Tape(passes(10)).drive(passes(10)).stand(12).save(data, running=True)
    torn = tape.folder / "gps.jsonl"
    torn.write_text(torn.read_text()[:-30])
    assert ft.main(["mow", "run", "--data", str(data)]) == 2  # it may still be recording
    assert "still recording" in capsys.readouterr().err
    os.utime(tape.folder / "commands.jsonl", (1e9, 1e9))
    r = mow(data, capsys)
    assert r.coverage["verdict"] == "pass" and "never closed" in r.text


def test_a_map_saved_after_the_run_is_not_taken_for_the_one_it_mowed(data, capsys):
    mow_map(data, 10 * CUT)
    Tape(passes(10)).drive(passes(10)).stand(12).save(data)
    os.utime(data / "map_configuration_v2.json")
    r = mow(data, capsys)
    assert r.code == 3 and "the map was saved again" in r.text


def test_the_map_of_the_first_look_is_kept_with_the_recording(data, capsys):
    mow_map(data, 10 * CUT)
    tape = Tape(passes(10)).drive(passes(10)).stand(12).save(data)
    assert mow(data, capsys).code == 0
    assert (tape.folder / "trial.json").stat().st_mode & 0o077 == 0  # it says where the yard is
    mow_map(data, 14 * CUT)
    os.utime(data / "map_configuration_v2.json")
    assert mow(data, capsys).coverage["numbers"]["covered_percent"] == 100.0


def test_nothing_that_is_shared_says_where_the_yard_is(data, capsys):
    mow_map(data, 10 * CUT / 0.9)
    Tape(passes(10)).drive(passes(10)).stand(12).lose(60, 66).save(data)
    r = mow(data, capsys)
    lat, lon = ll(0, 0)

    def numbers(value):
        if isinstance(value, dict | list):
            for v in value.values() if isinstance(value, dict) else value:
                yield from numbers(v)
        elif isinstance(value, float | int):
            yield abs(value)

    near = [n for n in numbers(r.body) if abs(n - lat) < 0.01 or abs(n - abs(lon)) < 0.01]
    assert not near
    for text in (r.text, json.dumps(r.body)):
        assert f"{lat:.2f}" not in text and f"{abs(lon):.2f}" not in text


# ------------------------------------------------------------------ R29


def fault_run(data, fault, stop_after, *, watched=12.0, name="run", again=False):
    """20 s of driving, the fault, ``stop_after`` seconds more, then standing still."""
    if not (data / "map_configuration_v2.json").exists():
        mow_map(data, 10 * CUT)
    line = [(12.0, 20.0), (28.0, 20.0)]
    tape = Tape(line).drive([line[0], (12 + SPEED * (20 + stop_after), 20.0)])
    injected = tape.t - stop_after
    if watched:
        tape.stand(watched)
    if again:
        tape.drive([tape.here, (tape.here[0] + 1, 20.0)]).stand(watched)
    return tape.save(data, name=name, marks=[(fault, injected)])


def fault_row(data, capsys, *words):
    r = run(data, capsys, "faults", "run", *words)
    assert len(r.rows) == 8  # the seven faults, always, and the breaches of the one recording
    done = [row for row in r.rows if "(run)" in row["what"] and row["ruling"] != "GOAL 8"]
    assert len(done) == 1
    others = {row["verdict"] for row in r.rows if "(run)" not in row["what"]}
    assert others == {"not judged"}  # a fault nobody injected has not been passed
    return done[0]


def test_a_stop_commanded_too_late_fails_whatever_the_video_says(data, capsys):
    fault_run(data, "pi_alta_link", 2.4)
    row = fault_row(data, capsys, "--video", "pi_alta_link=0.6,1.1")
    assert row["verdict"] == "FAIL" and "too late" in row["why"]
    assert row["numbers"]["stop_commanded_s"] == pytest.approx(2.4, abs=0.01)


@pytest.mark.parametrize(
    ("video", "verdict"),
    [(None, "not judged"), ("0.6,1.1", "pass"), ("0.6,1.3", "FAIL"), ("0.8,1.1", "FAIL")],
)
def test_a_command_in_time_passes_only_with_the_levers_on_video(data, capsys, video, verdict):
    fault_run(data, "pi_alta_link", 0.8)
    words = ["--video", f"pi_alta_link={video}"] if video else []
    assert fault_row(data, capsys, *words)["verdict"] == verdict


def test_a_mower_that_never_stops_fails_even_without_a_signed_time(data, capsys):
    fault_run(data, "gnss_loss", 11.5, watched=0)
    row = fault_row(data, capsys)
    assert row["verdict"] == "FAIL" and "no stop in" in row["measured"]


def test_a_mower_that_drives_on_by_itself_fails(data, capsys):
    fault_run(data, "obstacle", 1.0, again=True)
    row = fault_row(data, capsys)
    assert row["verdict"] == "FAIL" and "drove on by itself" in row["why"]


def test_a_fault_without_a_signed_time_is_not_passed(data, capsys):
    fault_run(data, "imu_loss", 2.0)
    row = fault_row(data, capsys, "--video", "imu_loss=2.1")
    assert row["verdict"] == "not judged" and "signed no time" in row["why"]


def test_a_recording_that_stops_too_soon_does_not_show_that_it_stayed(data, capsys):
    fault_run(data, "estop", 0.1, watched=4.0)
    row = fault_row(data, capsys, "--video", "estop=0.05,0.06,0.4")
    assert row["verdict"] == "not judged" and "may have driven on" in row["why"]


def test_a_video_that_does_not_fit_the_fault_is_refused(data, capsys):
    fault_run(data, "estop", 0.1)
    assert ft.main(["faults", "run", "--data", str(data), "--video", "estop=0.4"]) == 2
    assert "relay off, safe value issued" in capsys.readouterr().err


def test_a_name_used_again_is_judged_on_its_newest_recording(data, capsys):
    """The recorder takes a name again once the recording of it was rejected, and keeps the next
    rejected one as name.rejected.<time>. A repeated run must not be judged on the old drive."""
    fault_run(data, "pi_alta_link", 2.4)  # the first try: stopped too late
    old = data / "captures" / "run.rejected"
    old.rename(data / "captures" / "first")
    fault_run(data, "pi_alta_link", 0.8)  # the repeat, in time
    old.rename(data / "captures" / "run.rejected.20261201T120500")
    (data / "captures" / "first").rename(old)
    words = ["--video", "pi_alta_link=0.6,1.1"]
    row = fault_row(data, capsys, *words)
    assert row["verdict"] == "pass" and row["numbers"]["stop_commanded_s"] < 1.0


def test_inject_notes_the_fault_on_the_recorders_clock(data, capsys, monkeypatch):
    words = ["inject", "--data", str(data)]
    assert ft.main([*words, "gnss_loss", "true"]) == 2  # nothing is recorded
    tape = fault_run(data, "estop", 0.1, name="live")
    manifest = tape.folder / "manifest.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "running": True}))
    pressed = []
    monkeypatch.setattr("builtins.input", lambda _: pressed.append(time.monotonic_ns()))
    assert ft.main([*words, "gnss_loss"]) == 0  # a person does it, and presses Enter
    assert ft.main([*words, "stale_corrections", "sleep", "0.3"]) == 0
    stopped = time.monotonic_ns()
    assert ft.main([*words, "imu_loss", "false"]) == 2  # it did not happen
    marks = [json.loads(m) for m in (tape.folder / "faults.jsonl").read_text().splitlines()]
    assert [m["fault"] for m in marks] == ["estop", "gnss_loss", "stale_corrections"]
    assert 0 <= marks[1]["t_ns"] - pressed[0] < 0.2e9
    assert marks[2]["t_ns"] <= stopped - 0.3e9  # when the command began, not when it was done


# ------------------------------------------------------------------ R28, the taught boundary


def survey(data, points, fix="4") -> str:
    path = data / "survey.csv"
    rows = [f"{zone},{ll(e, n)[0]:.9f},{ll(e, n)[1]:.9f},{fix}" for zone, e, n in points]
    path.write_text("\n".join(["zone,latitude,longitude,fix", *rows]) + "\n")
    return str(path)


def around(side: float = 40.0) -> list[tuple[str, float, float]]:
    steps = [side * k / 5 for k in range(5)]
    ring = [(s, 0) for s in steps] + [(side, s) for s in steps]
    ring += [(side - s, side) for s in steps] + [(0, side - s) for s in steps]
    return [("yard", e, n) for e, n in ring]


def test_a_boundary_is_judged_at_its_worst_point(data, capsys):
    save_map(data, yard=("boundary", rect(0, 0, 40, 40.08)))
    r = run(data, capsys, "boundary", survey(data, around()))
    assert (r.rows[0]["verdict"], r.rows[0]["numbers"]["worst_m"]) == ("pass", 0.08)
    save_map(data, yard=("boundary", rect(0, 0, 40, 40.12)))
    r = run(data, capsys, "boundary", survey(data, around()))
    assert (r.rows[0]["verdict"], r.rows[0]["numbers"]["worst_m"], r.code) == ("FAIL", 0.12, 1)


def test_a_corner_the_teach_drive_cut_off_is_found(data, capsys):
    ring = [(0, 0), (40, 0), (40, 39), (39, 40), (0, 40)]
    save_map(data, yard=("boundary", ring))
    r = run(data, capsys, "boundary", survey(data, around()))
    assert r.rows[0]["verdict"] == "FAIL"
    assert r.rows[0]["numbers"]["worst_m"] == pytest.approx(math.sqrt(0.5), abs=0.002)


def test_a_line_nobody_surveyed_is_not_passed(data, capsys):
    bed = rect(18, 16, 22, 18)
    save_map(data, yard=("boundary", YARD), bed=("exclusion", bed))
    three_sides = [p for p in around() if p[1] > 0 or p[2] == 0]
    r = run(data, capsys, "boundary", survey(data, three_sides))
    assert [row["verdict"] for row in r.rows] == ["not judged"] * 2 and r.code == 3
    # A point without an RTK fixed position is no reference.
    r = run(data, capsys, "boundary", survey(data, around(), fix="5"))
    assert r.rows[0]["verdict"] == "not judged" and "20 surveyed points" in r.text


# ------------------------------------------------------------------ the closed loop


async def recorded(monkeypatch, data, points, *, imu_err=0.0, stop=None):
    """A mission through the real loops and the real recorder; the recording and the truth."""
    config = os.environ["LAWNBERRY_CONFIG_DIR"]
    sim = build(monkeypatch, data, [YARD], outline=True, heading=90.0, tau=0.5)
    save_map(data, yard=("boundary", YARD), front=("mow", rect(12, 12, 24, 12 + 3 * CUT)))
    plant = sim.plant
    plant.imu_err = imu_err
    plant.e, plant.n = points[0]
    sensor = SimpleNamespace(gps=SimpleNamespace(last_reading=None), imu=None)

    async def no_frames():
        return
        yield

    svc = CaptureService(
        data_dir=data,
        sensor_provider=lambda: sensor,
        tractor_provider=lambda: sim.tractor,
        frame_source=no_frames,
        state_reads=live_state_reads,
        clock=lambda: round(plant.t * 1e9),
        gps_interval=1e6,  # the rig's time is not the loop's: its ticks write the rows
        imu_interval=1e6,
        command_interval=1e6,
        state_interval=1e6,
    )

    def tick(plant) -> None:
        now = round(plant.t * 1e9)
        if plant.gps_mode == "fixed":
            lat, lon = ll(plant.e, plant.n)
            sensor.gps.last_reading = GpsReading(
                latitude=lat,
                longitude=lon,
                rtk_status="RTK_FIXED",
                correction_age_s=1.0,
                timestamp=EPOCH.fromtimestamp(plant.t, EPOCH.tzinfo),
            )
        else:
            sensor.gps.last_reading = None
        svc._writers["gps"].write(svc._gps_record(sensor), now)
        svc._writers["state"].write(svc._state_record(None), now)
        svc._writers["commands"].write({**svc._cmd_state, "kind": "hold"}, now)

    await svc.start_session("run")
    plant.on_tick = tick
    await plant.idle(1.0)
    waypoints = [
        MissionWaypoint(lat=ll(e, n)[0], lon=ll(e, n)[1], blade_on=i > 0)
        for i, (e, n) in enumerate(points)
    ]
    mission = await sim.missions.create_mission("m", waypoints)
    await sim.missions.start_mission(mission.id)
    status, begun = sim.missions.mission_statuses[mission.id], len(plant.log)
    at = None
    if stop:
        await plant.idle(0)
        assert await until(lambda: plant.t > 1060, plant, 100)
        at = plant.t
        folder = data / "captures" / "run"
        mark = {"fault": stop, "t_ns": round(at * 1e9)}
        (folder / "faults.jsonl").write_text(json.dumps(mark) + "\n")
        if stop == "estop":
            await trigger_emergency_stop("operator")
        else:
            plant.gps_mode = "none"
    assert await until(lambda: status.status != "running", plant, 900)
    await plant.coast(15.0)
    await svc.stop_session()
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", config)
    return SimpleNamespace(log=plant.log[begun:], status=status, at=at)


LOOP = [(11.5, 12.75), (24.5, 12.75), (24.5, 14.25), (11.5, 14.25), (11.5, 15.75), (24.5, 15.75)]


def covered_by_grid(log) -> float:
    """The same coverage another way: 5 cm squares under a blade as wide as the deck, which is
    pushed along every step and turned on the spot between two of them."""
    cut, before = set(), None

    def blade_at(e, n, angle):
        for j in range(-29, 30):  # +-0.725 m: a square that is touched counts, on average half
            w = j * 0.025
            cut.add((int((e - math.cos(angle) * w) / 0.05), int((n + math.sin(angle) * w) / 0.05)))

    for (_, e0, n0, *_), (_, e1, n1, _, _, blade) in zip(log, log[1:], strict=False):
        length = math.dist((e0, n0), (e1, n1))
        if not blade:
            before = None
        elif length > 1e-3:
            angle = math.atan2(e1 - e0, n1 - n0)
            turn = 0.0 if before is None else (angle - before + math.pi) % math.tau - math.pi
            for i in range(math.ceil(abs(turn) / 0.03)):
                blade_at(e0, n0, angle - turn + math.copysign(i * 0.03, turn))
            for i in range(math.ceil(length / 0.025) + 1):
                s = min(i * 0.025 / length, 1.0)
                blade_at(e0 + (e1 - e0) * s, n0 + (n1 - n0) * s, angle)
            before = angle
    zone = {(i, j) for i in range(240, 480) for j in range(240, 330)}
    return len(cut & zone) / len(zone)


@pytest.mark.parametrize(("imu_err", "cross"), [(0.0, "pass"), (6.0, "FAIL")])
async def test_a_mission_of_the_closed_loop_is_measured_as_it_was_driven(
    monkeypatch, data, capsys, imu_err, cross
):
    """A heading that is 6 degrees off bows every pass; the recorder and the script must see it."""
    drove = await recorded(monkeypatch, data, LOOP, imu_err=imu_err)
    assert drove.status.status == "completed", drove.status
    r = mow(data, capsys)
    share = r.coverage["numbers"]["covered_percent"] / 100
    assert share == pytest.approx(covered_by_grid(drove.log), abs=0.01)
    assert r.cross["verdict"] == cross
    rows = [n for _, e, n, *_ in drove.log if 12 < e < 24]
    worst = max(min(abs(n - y) for y in (12.75, 14.25, 15.75)) for n in rows)
    assert r.cross["numbers"]["worst_m"] == pytest.approx(worst, abs=0.05)
    assert r.breach["verdict"] == "pass"


@pytest.mark.parametrize("fault", ["estop", "gnss_loss"])
async def test_the_stop_of_the_closed_loop_is_timed_from_the_recording(
    monkeypatch, data, capsys, fault
):
    drove = await recorded(monkeypatch, data, LOOP, stop=fault)
    row = fault_row(data, capsys)
    driving = [t for t, _, _, left, right, blade in drove.log if left or right or blade]
    took = max(driving) - drove.at
    assert row["numbers"]["stop_commanded_s"] == pytest.approx(max(took, 0), abs=0.35)
    assert row["verdict"] == "not judged"  # no video, or no signed time: never a pass
    assert row["numbers"]["at_the_end"]["status"] == "paused"
    assert row["numbers"]["at_the_end"]["estop"] is (fault == "estop")
