"""scripts/rtk_cutover_check.py: the rover's cutover rule for the own RTK base (plan WP7.7).

The rule: GGA quality 4 with a correction age under 5 s for 300 consecutive epochs within 20
minutes. The logic is tested on sentences; the program on a loopback server that plays the
receiver bridge. Every sentence below carries a made-up position.
"""

from __future__ import annotations

import importlib.util
import socket
import threading
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "rtk_cutover_check.py"
spec = importlib.util.spec_from_file_location("rtk_cutover_check", SCRIPT)
assert spec is not None and spec.loader is not None
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def nmea(body: str) -> str:
    checksum = 0
    for char in body:
        checksum ^= ord(char)
    return f"${body}*{checksum:02X}"


def gga(
    second: int, quality: int = 4, age: str = "1.0", talker: str = "GN", minute: int = 0
) -> str:
    stamp = f"12{minute:02d}{second:02d}.00"
    return nmea(
        f"{talker}GGA,{stamp},0100.0000,N,00200.0000,W,{quality},35,0.6,10.0,M,0.0,M,{age},0000"
    )


def run_of(*sentences: str, **options) -> check.Run:
    run = check.Run(**options)
    for sentence in sentences:
        run.feed(sentence)
    return run


# ---- the rule on sentences ----------------------------------------------------------------


def test_consecutive_fixed_epochs_with_a_fresh_age_make_a_run():
    run = run_of(*(gga(s) for s in range(30)))
    assert (run.epochs, run.streak, run.longest) == (30, 30, 30)


@pytest.mark.parametrize("quality", [0, 1, 2, 5])
def test_a_solution_other_than_rtk_fixed_breaks_the_run(quality):
    run = run_of(*(gga(s) for s in range(10)), gga(10, quality=quality), gga(11), gga(12))
    assert (run.streak, run.longest) == (2, 10)


@pytest.mark.parametrize("age", ["", "5.0", "5.1", "30.0", "x"])
def test_a_correction_age_that_is_missing_or_five_seconds_or_more_breaks_the_run(age):
    """R12: an unknown correction age is not a fresh one."""
    run = run_of(gga(0), gga(1), gga(2, age=age), gga(3))
    assert (run.streak, run.longest) == (1, 2)


def test_an_age_just_under_the_limit_counts():
    assert run_of(gga(0, age="4.9")).streak == 1


def test_the_same_epoch_from_two_talkers_counts_once():
    run = run_of(gga(0, talker="GN"), gga(0, talker="GP"), gga(1, talker="GP"), gga(1, talker="GN"))
    assert (run.epochs, run.streak) == (2, 2)


def test_a_silence_longer_than_two_and_a_half_seconds_breaks_the_run():
    run = run_of(*(gga(s) for s in range(5)), gga(9), gga(10))
    assert (run.streak, run.longest) == (2, 5), "the epoch after the gap starts a new run"
    assert run_of(gga(0), gga(2), gga(4)).streak == 3, "a missed epoch or two is not a stall"


def test_the_run_goes_on_across_midnight():
    late = nmea("GNGGA,235959.00,0100.0000,N,00200.0000,W,4,35,0.6,10.0,M,0.0,M,1.0,0000")
    early = nmea("GNGGA,000000.00,0100.0000,N,00200.0000,W,4,35,0.6,10.0,M,0.0,M,1.0,0000")
    assert run_of(late, early).streak == 2


def test_an_old_sentence_is_not_an_epoch():
    assert run_of(gga(5), gga(6), gga(3)).epochs == 2


def test_a_corrupt_or_unrelated_sentence_changes_nothing():
    good = gga(0)
    corrupt = good[:-2] + ("00" if not good.endswith("00") else "01")
    run = run_of(
        good,
        corrupt,
        "",
        "garbage",
        nmea("GNGSA,A,3,01,02,03,04,05,06,07,08,09,10,11,12,1.0,0.6,0.8"),
        nmea("GNGGA,badtime,0100.0000,N,00200.0000,W,4,35,0.6,10.0,M,0.0,M,1.0,0000"),
        nmea("GNGGA,120001.00,0100.0000,N"),
    )
    assert (run.epochs, run.streak) == (1, 1)


def test_the_required_quality_and_age_limit_are_options():
    float_run = run_of(gga(0, quality=5), gga(1, quality=5), quality=5, max_age_s=2.0)
    assert float_run.streak == 2
    assert run_of(gga(0, age="2.5"), quality=5, max_age_s=2.0).streak == 0


def test_the_summary_says_counts_and_ages_never_a_position():
    summary = run_of(gga(0), gga(1, quality=5, age="")).summary()
    assert summary == "epochs 2, run 0, longest 1, last quality 5 age none"
    assert "0100" not in summary and "0200" not in summary


# ---- the program against a stand-in for the receiver bridge -------------------------------


class Bridge:
    """A TCP server that sends ``payload`` to the first client, then holds the line open."""

    def __init__(self, payload: bytes, hold_s: float = 5.0) -> None:
        self.payload, self.hold_s = payload, hold_s
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self) -> None:
        try:
            client, _ = self.server.accept()
        except OSError:
            return
        with client:
            client.sendall(self.payload)
            self.done.wait(self.hold_s)

    def close(self) -> None:
        self.done.set()
        self.server.close()
        self.thread.join(timeout=5)


@pytest.fixture
def bridge():
    made: list[Bridge] = []

    def make(lines: list[str], **kwargs) -> Bridge:
        made.append(Bridge("".join(f"{line}\r\n" for line in lines).encode(), **kwargs))
        return made[-1]

    yield make
    for item in made:
        item.close()


def run_program(port: int, *options: str) -> int:
    return check.main(["--port", str(port), "--report-s", "999", *options])


def test_the_rule_is_met(bridge, capsys):
    fixed = bridge([gga(s) for s in range(12)])
    assert run_program(fixed.port, "--epochs", "10", "--window-s", "20") == 0
    out = capsys.readouterr().out
    assert out.startswith("PASS: 10 consecutive epochs in ")
    assert "last quality 4 age 1.0 s" in out and "0100" not in out


def test_a_stream_that_never_reaches_the_run_fails_at_the_end_of_the_window(bridge, capsys):
    mixed = bridge([gga(s, quality=5 if s % 4 == 0 else 4) for s in range(30)])
    assert run_program(mixed.port, "--epochs", "10", "--window-s", "1.5") == 1
    out = capsys.readouterr().out
    assert out.startswith(
        "FAIL: 10 consecutive epochs of quality 4 with a correction age under 5 s"
    )
    assert "longest 3" in out


def test_a_silent_bridge_fails_rather_than_waiting_for_ever(bridge):
    assert run_program(bridge([]).port, "--epochs", "10", "--window-s", "1.2") == 1


def test_a_bridge_that_closes_leaves_the_rule_undecided(bridge, capsys):
    gone = bridge([gga(0)], hold_s=0.0)
    assert run_program(gone.port, "--epochs", "10", "--window-s", "20") == 2
    assert "closed by the bridge" in capsys.readouterr().err


def test_no_bridge_at_all_leaves_the_rule_undecided(capsys):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    assert run_program(port, "--window-s", "1") == 2
    assert "cannot read NMEA" in capsys.readouterr().err


def test_progress_is_reported_while_it_waits(bridge, capsys):
    steady = bridge([gga(s) for s in range(3)])
    assert (
        check.main(
            ["--port", str(steady.port), "--epochs", "99", "--window-s", "1.3", "--report-s", "0.5"]
        )
        == 1
    )
    assert "epochs 3, run 3, longest 3" in capsys.readouterr().out.split("FAIL")[0]
