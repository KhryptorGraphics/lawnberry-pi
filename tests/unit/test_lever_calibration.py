"""The guided lever calibration: a person's dialogue, on the fake servo board (``lever_cal_rig``).

What has to hold whatever happens: no pulse outside ``config/tractor.yaml``, one servo at a time,
and every end leaves the servo at its last known neutral and then without a pulse.
"""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml
from lever_cal_rig import CHANNELS, Session, ticks

from backend.src.cli import lever_calibration as cli
from backend.src.services.tractor_service import TractorControlService

LIMITS = {"left_lever": (1000, 2000), "throttle": (1100, 1900), "right_lever": (1000, 2000)}
#: neutral, forward begins, full forward, reverse begins, full reverse.
LEFT = (1480, 1505, 1800, 1460, 1200)
RIGHT = (1530, 1510, 1210, 1550, 1810)  # the mirror-image mount: forward is the shorter pulse
OFF = [None, None, None]
STORED = {"measured_at": "2026-12-01T10:00:00-06:00", "measured_by": "kp"}
EARLIER = {
    "left_lever": {
        "us_min": 1190,
        "us_center": 1450,
        "us_max": 1790,
        "reversed": False,
        "dead_band_us": [1440, 1470],
        **STORED,
    },
    "right_lever": {
        "us_min": 1220,
        "us_center": 1540,
        "us_max": 1820,
        "reversed": True,
        "dead_band_us": [1530, 1560],
        **STORED,
    },
}


@pytest.fixture
def work(tmp_path) -> Path:
    (tmp_path / "config").mkdir()
    (tmp_path / "config/tractor.yaml").write_text(Path("config/tractor.yaml").read_text())
    (tmp_path / "proc/1").mkdir(parents=True)
    (tmp_path / "proc/1/cmdline").write_bytes(b"/sbin/init\0")
    (tmp_path / "i2c-3").touch()
    (tmp_path / "unit_state").write_text("inactive")
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin/systemctl"
    fake.write_text(f"#!/bin/sh\ncat {tmp_path}/unit_state\n")
    fake.chmod(0o755)
    return tmp_path


@pytest.fixture
def run(work):
    sessions: list[Session] = []

    def start(*args: str, **kw) -> Session:
        sessions.append(Session(work, *args, **kw))
        return sessions[-1]

    yield start
    for session in sessions:
        session.close()


def local(work: Path) -> Path:
    return work / "config/tractor.local.yaml"


def calibrated(work: Path) -> None:
    local(work).write_text(yaml.safe_dump({"actuators": EARLIER}))


def service(work: Path, monkeypatch) -> TractorControlService:
    """The backend's own service on the configuration the command left behind."""
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(work / "config"))
    return TractorControlService()


def assert_safe(session: Session, name: str, neutral: int) -> None:
    """Every pulse within the limits, one servo at a time, ending at ``neutral`` and then off."""
    log = session.pulses()
    for state in log:
        assert sum(count is not None for count in state) <= 1, "two servos had a pulse"
        for actuator, channel in CHANNELS.items():
            low, high = LIMITS[actuator]
            assert state[channel] is None or ticks(low) <= state[channel] <= ticks(high)
    assert log[-1] == OFF
    last = [state for state in log if state != OFF][-1]
    assert last[CHANNELS[name]] == ticks(neutral)


# --------------------------------------------------------------------- the whole dialogue


def test_the_whole_dialogue_ends_in_values_the_backend_uses(work, run, monkeypatch):
    session = run()
    session.conditions()
    session.lever("Left lever", 1500, LEFT)
    session.answer("stand forward of neutral?")
    session.answer("Is it back at neutral?")
    session.lever("Right lever", 1500, RIGHT)
    session.answer("stand forward of neutral?")
    session.answer("Is it back at neutral?")
    session.expect("=== Throttle")
    session.answer("Hands off")
    session.at(1100)
    session.take(1180)
    session.at(1180)
    session.take(1700)
    session.answer("stand between idle and full?")
    session.answer("Is it back at idle?")
    session.expect("Left lever")
    assert not local(work).exists(), "nothing is written before the yes"
    session.answer("Store these values")
    session.expect("Stored.")
    assert session.end() == 0
    assert_safe(session, "throttle", 1180)

    svc = service(work, monkeypatch)
    assert [svc.left_lever.microseconds(v) for v in (-1, 0, 1)] == [1200, 1480, 1800]
    assert [svc.right_lever.microseconds(v) for v in (-1, 0, 1)] == [1810, 1530, 1210]
    assert [svc.throttle.microseconds(v) for v in (0, 1)] == [1180, 1700]
    assert svc.settings.uncalibrated == () and svc.misconfigured is None
    assert svc.settings.left_lever.dead_band_us == (1460, 1505)
    assert svc.settings.right_lever.dead_band_us == (1510, 1550)
    for entry in yaml.safe_load(local(work).read_text())["actuators"].values():
        assert entry["measured_by"] == "kp" and entry["measured_at"][:2] == "20"
    assert local(work).stat().st_mode & 0o777 == 0o644
    assert (work / "config/tractor.yaml").read_text() == Path("config/tractor.yaml").read_text()


def test_one_actuator_alone_leaves_the_others_as_they_were(work, run, monkeypatch):
    calibrated(work)
    session = run("calibrate", "left_lever")
    session.conditions()
    session.lever("Left lever", 1450, LEFT)
    session.answer("stand forward")
    session.answer("back at neutral?")
    session.answer("Store these values")
    assert session.end() == 0
    svc = service(work, monkeypatch)
    assert svc.left_lever.us == 1480 and svc.right_lever.us == 1540
    assert svc.settings.uncalibrated == ("throttle",)


def test_pulses_left_over_from_the_backend_are_switched_off_first(work, run):
    (work / "held.json").write_text(json.dumps([ticks(1900), ticks(1700), ticks(1900)]))
    session = run()
    session.conditions()
    session.answer("Hands off")
    session.at(1500)
    log = session.pulses()
    first_move = log.index([ticks(1500), None, None])
    assert log[first_move - 1] == OFF
    session.send("q")
    assert session.end() == 1


# --------------------------------------------------------------------- the end points


def test_a_wrong_order_of_the_end_points_is_not_taken(work, run):
    session = run("calibrate", "left_lever")
    session.conditions()
    session.answer("Hands off")
    session.at(1500)
    session.send("\n")
    session.expect("1500 µs taken")
    session.at(1500)
    session.send("\n")
    session.expect("not taken: that is still the same place")
    session.take(1530)
    session.at(1530)
    session.send("\n")
    session.expect("not taken: that is not past the place where the lever begins to move")
    session.go(1590)
    session.send("\n")
    session.expect("not taken: only 90 µs of travel")
    session.go(1390)
    session.send("\n")
    session.expect("not taken: that is on the other side of neutral")
    session.take(1800)
    session.at(1500)
    session.go(1520)
    session.send("\n")
    session.expect("not taken: that is on the forward side of neutral")
    session.take(1480)
    session.at(1480)
    session.go(1700)
    session.send("\n")
    session.expect("not taken: that is on the forward side of neutral")
    session.send("q")
    assert session.end() == 1
    assert_safe(session, "left_lever", 1500)
    assert not local(work).exists()


def test_a_held_key_stops_at_the_limit_of_tractor_yaml(work, run):
    session = run("calibrate", "throttle")
    session.conditions()
    session.answer("Hands off")
    session.at(1100)
    session.send("<")
    session.at(1100)
    session.expect("the limit in tractor.yaml")
    session.go(1900)
    session.send(">")
    session.at(1900)
    session.expect("the limit in tractor.yaml")
    session.send("n")
    session.at(1100)
    session.take(1180)
    session.at(1180)
    session.go(1700)
    session.send("q")
    assert session.end() == 1
    assert_safe(session, "throttle", 1180)


def test_a_lever_that_went_the_wrong_way_is_measured_again(work, run):
    session = run("calibrate", "left_lever")
    session.conditions()
    session.lever("Left lever", 1500, LEFT)
    session.answer("stand forward of neutral?", "n")
    session.expect("Measure again")
    session.expect("1 of 5: NEUTRAL")
    session.send("q")
    assert session.end() == 1
    assert_safe(session, "left_lever", 1480)
    assert not local(work).exists()


# --------------------------------------------------------------------- every way it can end


def _to_neutral(s: Session) -> int:
    s.conditions()
    s.answer("Hands off")
    s.at(1500)
    s.go(1440)
    return 1500


def _to_forward_edge(s: Session) -> int:
    _to_neutral(s)
    s.take(1480)
    s.at(1480)
    s.go(1500)
    return 1480


def _to_forward(s: Session) -> int:
    _to_forward_edge(s)
    s.take(1505)
    s.at(1505)
    s.go(1800)
    return 1480


def _to_reverse_edge(s: Session) -> int:
    _to_forward(s)
    s.take(1800)
    s.at(1480)
    s.go(1460)
    return 1480


def _to_reverse(s: Session) -> int:
    _to_reverse_edge(s)
    s.take(1460)
    s.at(1460)
    s.go(1200)
    return 1480


def _to_check(s: Session) -> int:
    s.conditions()
    s.lever("Left lever", 1500, LEFT)
    s.expect("stand forward of neutral?")
    return 1480


STAGES = [_to_neutral, _to_forward_edge, _to_forward, _to_reverse_edge, _to_reverse, _to_check]


@pytest.mark.parametrize("stage", STAGES, ids=lambda f: f.__name__[4:])
def test_an_abort_at_any_stage_goes_to_the_last_known_neutral_then_off(work, run, stage):
    session = run("calibrate", "left_lever")
    neutral = stage(session)
    session.send("q")
    session.expect("Stopped: you pressed q. Nothing was stored.")
    assert session.end() == 1
    assert_safe(session, "left_lever", neutral)
    assert not local(work).exists()


@pytest.mark.parametrize(
    "how",
    [
        "ctrl_c",
        "ctrl_z",
        "term",
        "term_during_the_look_for_the_backend",
        "terminal_closed",
        "no_key",
        "backend_starts",
        "brownout",
    ],
)
def test_however_a_session_ends_the_lever_is_at_neutral_and_the_servo_off(work, run, how):
    session = run("calibrate", "left_lever", IDLE_S="2" if how == "no_key" else "60")
    neutral = _to_forward(session)
    if how == "ctrl_c":
        session.send("\x03")
    elif how == "ctrl_z":
        session.send("\x1a")
    elif how == "term":
        session.process.send_signal(signal.SIGTERM)
    elif how == "term_during_the_look_for_the_backend":
        (work / "end_now").touch()
    elif how == "terminal_closed":
        session.hang_up()
    elif how == "backend_starts":
        (work / "proc/77").mkdir()
        (work / "proc/77/cmdline").write_bytes(b"/x/uvicorn\0backend.src.main:app\0--port\0")
    elif how == "brownout":  # the board loses power and comes back with every register reset
        (work / "fault").write_text("brownout")
        session.send("+")
    assert session.end() == 1
    assert_safe(session, "left_lever", neutral)
    assert not local(work).exists()


def test_a_second_ctrl_c_does_not_cut_the_way_to_neutral_short(work, run):
    session = run("calibrate", "left_lever")
    neutral = _to_forward(session)
    for _ in range(20):
        session.process.send_signal(signal.SIGINT)
        time.sleep(0.002)
    assert session.end() == 1
    assert_safe(session, "left_lever", neutral)


def test_a_dead_bus_is_said_aloud(work, run):
    session = run("calibrate", "left_lever")
    _to_forward(session)
    (work / "fault").write_text("dead")
    session.send("+")
    session.expect("Cut the servo power now")
    assert session.end() == 3


def test_a_no_at_a_condition_or_before_the_first_pulse_moves_nothing(work, run):
    session = run()
    session.answer("engine is off", "n")
    assert session.end() == 1
    assert session.pulses() == []

    session = run()
    session.conditions()
    session.answer("Hands off", "n")
    assert session.end() == 1
    assert session.pulses() == []


def test_keys_typed_ahead_answer_nothing(work, run):
    session = run()
    session.expect("[y/n]")
    session.send("yyyyyyyyyyyyyyyy")
    session.answer("wheels are off", "n")
    assert session.end() == 1
    assert session.pulses() == []


def test_a_burst_of_keys_is_one_step_not_many(work, run):
    """A held key over a slow link arrives in one piece; the lever must not run on afterwards."""
    session = run("calibrate", "left_lever")
    session.conditions()
    session.answer("Hands off")
    session.at(1500)
    session.send(">" * 200)
    session.at(1520)
    session.send("q")
    assert session.end() == 1
    assert max(s[0] for s in session.pulses() if s[0]) <= ticks(1540)


# --------------------------------------------------------------------- storing


def _measured(session: Session) -> None:
    session.conditions()
    session.lever("Left lever", 1450, LEFT)
    session.answer("stand forward")
    session.answer("back at neutral?")


def test_a_no_at_the_end_stores_nothing(work, run):
    calibrated(work)
    before = local(work).read_text()
    session = run("calibrate", "left_lever")
    _measured(session)
    session.expect("1450")  # the old neutral beside the new one
    session.expect("1480")
    session.answer("Store these values", "n")
    assert session.end() == 1
    assert local(work).read_text() == before
    assert not (work / "config/tractor.local.yaml.bak").exists()


@pytest.mark.parametrize("how", ["kill", "full"])
def test_an_interrupted_write_leaves_the_values_before(work, run, monkeypatch, how):
    calibrated(work)
    before = local(work).read_text()
    session = run("calibrate", "left_lever", ON_REPLACE=how)
    _measured(session)
    session.answer("Store these values")
    if how == "full":
        session.expect("NOT STORED")
        session.expect("No space left on device")
    assert session.end() == (-signal.SIGKILL if how == "kill" else 1)
    assert local(work).read_text() == before
    assert service(work, monkeypatch).left_lever.us == 1450


def test_undo_goes_back_and_forth(work, run, monkeypatch):
    session = run("calibrate", "left_lever")
    session.conditions()
    session.lever("Left lever", 1500, LEFT)
    session.answer("stand forward")
    session.answer("back at neutral?")
    session.answer("Store these values")
    assert session.end() == 0

    session = run("undo")
    session.answer("Go back", "n")
    assert session.end() == 1
    assert service(work, monkeypatch).left_lever.us == 1480

    for neutral, calibrated_now in ((1500, False), (1480, True)):
        session = run("undo")
        session.answer("Go back")
        assert session.end() == 0
        svc = service(work, monkeypatch)
        assert svc.left_lever.us == neutral
        assert svc.settings.left_lever.calibrated is calibrated_now


def test_undo_gets_rid_of_a_broken_calibration(work, run, monkeypatch):
    calibrated(work)
    local(work).rename(work / "config/tractor.local.yaml.bak")
    local(work).write_text("actuators:\n  left_lever: {us_min: 12")
    session = run()
    session.expect("Not started")
    session.expect("undo")
    assert session.end() == 2 and session.pulses() == []

    session = run("undo")
    session.answer("Go back")
    assert session.end() == 0
    assert service(work, monkeypatch).left_lever.us == 1450


# --------------------------------------------------------------------- when it does not start


@pytest.mark.parametrize("how", ["process", "unit_active", "unit_restarting"])
@pytest.mark.parametrize("mode", ["calibrate", "verify"])
def test_it_refuses_beside_the_backend(work, run, mode, how):
    calibrated(work)
    if how == "process":
        (work / "proc/42").mkdir()
        (work / "proc/42/cmdline").write_bytes(b"/x/uvicorn\0backend.src.main:app\0")
    else:
        (work / "unit_state").write_text("active" if how == "unit_active" else "activating")
    session = run(mode)
    session.expect("Not started: ")
    session.expect("systemctl stop lawnberry-backend")
    assert session.end() == 2
    assert session.pulses() == []


def test_the_process_list_finds_a_real_backend_process():
    child = subprocess.Popen(
        [sys.executable, "-c", "input()", "backend.src.main:app"], stdin=subprocess.PIPE
    )
    try:
        assert cli.backend_running()
    finally:
        child.communicate(b"\n")


def test_two_calibrations_do_not_share_the_board(work, run):
    with open(work / "i2c-3") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        session = run()
        session.expect("another program holds the servo board")
        assert session.end() == 2
    assert session.pulses() == []


def test_a_missing_bus_and_a_missing_board_are_named(work, run):
    (work / "fault").write_text("dead")
    session = run()
    session.conditions()
    session.answer("Hands off")
    session.expect("did not answer")
    assert session.end() == 1

    (work / "i2c-3").unlink()
    session = run()
    session.expect("I2C bus 3 is not enabled on this computer")
    assert session.end() == 2


def test_it_needs_a_person_at_a_terminal_and_a_configuration(work, run):
    done = subprocess.run(
        [sys.executable, "-m", "backend.src.cli.lever_calibration"],
        input="y" * 50,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "SIM_MODE": "0"},
    )
    assert done.returncode == 2 and "needs a terminal" in done.stdout

    (work / "config/tractor.yaml").unlink()
    session = run()
    session.expect("Run this in the project folder")
    assert session.end() == 2


def test_a_folder_it_cannot_write_is_found_before_the_measuring(work, run):
    (work / "config").chmod(0o555)
    try:
        session = run()
        session.expect("you may not write in")
        assert session.end() == 2
        assert session.pulses() == []
    finally:
        (work / "config").chmod(0o755)


def test_it_does_not_play_through_in_simulation(run):
    session = run(SIM_MODE="1")
    session.expect("SIM_MODE=1")
    assert session.end() == 2


# --------------------------------------------------------------------- verify


@pytest.mark.parametrize("returns", ["y", "n"])
def test_verify_goes_to_the_stored_neutral_and_asks_for_self_centring(work, run, returns):
    calibrated(work)
    before = local(work).read_text()
    session = run("verify")
    session.conditions()
    for neutral in (1450, 1540):
        session.expect(f"stored neutral, {neutral} µs")
        session.answer("Hands off")
        session.answer("stand in its neutral?")
    session.answer("Is the servo power off?")
    assert session.pulses()[-1] == OFF
    for _ in range(3):
        session.answer("Does it return to neutral?")
    session.answer("Does it return to neutral?", returns)
    session.expect("yes  Left lever stands at neutral at 1450 µs")
    session.expect(
        "yes  " if returns == "y" else "NO   Right lever returns by itself from backward"
    )
    assert session.end() == (0 if returns == "y" else 1)
    assert_safe(session, "right_lever", 1540)
    moved = [state for state in session.pulses() if state != OFF]
    assert all(s in ([ticks(1450), None, None], [None, None, ticks(1540)]) for s in moved)
    assert local(work).read_text() == before


def test_verify_never_moves_to_a_neutral_nobody_measured(run):
    session = run("verify")
    session.expect("is not calibrated")
    assert session.end() == 2
    assert session.pulses() == []
