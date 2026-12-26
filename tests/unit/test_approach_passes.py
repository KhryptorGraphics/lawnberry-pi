"""scripts/approach_passes.py on simulated drives: a yard with marked spots, an antenna whose RTK
position is logged once a second and a camera that takes five pictures a second."""

from __future__ import annotations

import json
import math
import signal
import subprocess
import sys
import threading
import time
from collections import Counter

import numpy as np
import pytest
from _yard_rounds import FRONT_M, ORIGIN, SETUP, drive, position, write_recording

from scripts import approach_passes as ap
from scripts import eval_detector

cv2 = pytest.importorskip("cv2")

TIERS = {"person": 1, "child": 1, "pet": 1, "wildlife": 1, "wire": 1, "rock": 2}
GATES = {1: 0.98, 2: 0.85}


def find(folder, legs, **how):
    left_out = Counter()
    root = write_recording(folder, "round", legs, {"A": "person"}, {"A": (0, 20)}, **how)
    passes, _, _ = ap.collect([root], left_out)
    return passes, left_out


def test_the_distance_is_measured_from_the_front_edge_not_from_the_antenna(tmp_path):
    (one,), _ = find(tmp_path, [(0, 0), (0, 17.8)])
    antenna = {f"{n:06d}.jpg": y for n, (_, _, y) in enumerate(drive([(0, 0), (0, 17.8)])[0])}
    ahead = [20 - FRONT_M - antenna[file.name] for file, _ in one.window]
    assert ahead == sorted(ahead, reverse=True)
    assert ahead[0] == pytest.approx(3.0, abs=0.11) and ahead[-1] == pytest.approx(1.0, abs=0.11)
    assert len(one.window) == pytest.approx(20, abs=1)  # 2 m at 0.5 m/s, five pictures a second
    assert one.subject == "person" and one.bearing_deg == pytest.approx(0, abs=1)


@pytest.mark.parametrize(
    ("legs", "how", "passes"),
    [
        ([(0, 0), (0, 15.9)], {}, 0),  # ends more than 2 m in front of the subject
        ([(0, 14), (0, 17.5)], {}, 0),  # starts 4.15 m away: it was never out of reach
        ([(0, 0), (0, 17.5)], {"state": "RTK_FLOAT"}, 0),  # decimetres are not good enough
        ([(0, 0), (0, 17.5)], {"speed": 6.0}, 0),  # too fast to say anything about the detector
        ([(4, 0), (4, 30)], {}, 0),  # drives past 4 m to the side
        ([(0, 0), (0, 17.5), (0, 15), (0, 17.5)], {}, 1),  # backs up 2.5 m and comes again
        ([(0, 0), (0, 17.5), (0, 8), (0, 17.5)], {}, 2),  # leaves 5 m behind: a new approach
        ([(1.5, 0), (1.5, 30)], {}, 1),  # passes 1.5 m to the side
    ],
)
def test_what_is_an_approach(tmp_path, legs, how, passes):
    assert len(find(tmp_path, legs, **how)[0]) == passes


def test_the_direction_comes_from_both_sides_of_the_picture():
    """One centimetre of error in a fix is two degrees over half a metre, one over a whole."""
    fixes = {0.0: (0.0, 0.0), 1.0: (0.01, 0.5), 2.0: (0.0, 1.0), 3.0: (0.0, 1.5)}
    frame = ap.Track(fixes).frame("x.jpg", 1.0, ap.Setup(**SETUP))
    assert frame.aside((0.01, 10)) == pytest.approx(0, abs=0.1)
    # Turning back: the next fix lies where the cart came from, and says nothing about the way.
    fixes = {0.0: (0.0, 0.0), 1.0: (0.0, 0.5), 2.0: (0.02, 0.0)}
    frame = ap.Track(fixes).frame("x.jpg", 1.0, ap.Setup(**SETUP))
    assert frame.way == pytest.approx((0, 1))


def test_what_is_not_counted_is_said(tmp_path):
    assert "ended more than 2 m away" in str(find(tmp_path / "a", [(0, 0), (0, 15.9)])[1])
    assert "RTK fixed" in str(find(tmp_path / "b", [(0, 0), (0, 17)], state="RTK_FLOAT")[1])


def test_a_recording_cut_by_a_power_loss_still_counts_but_a_damaged_one_is_refused(tmp_path):
    root = write_recording(tmp_path, "r", [(0, 0), (0, 17.5)], {"A": "pet"}, {"A": (0, 20)})
    lines = (root / "frames.jsonl").read_text().splitlines()
    (root / "frames.jsonl").write_text("\n".join(lines) + "\n" + lines[-1][:40])
    assert len(ap.collect([root], Counter())[0]) == 1
    (root / "frames.jsonl").write_text("\n".join([lines[0][:40], *lines[1:]]))
    with pytest.raises(ap.InputError, match="damaged"):
        ap.collect([root], Counter())


def some_passes(per_day, missed=0, days=5, spots="ABC", bearings=(0, 180)):
    made = [
        ap.Pass(
            recording="r",
            day=f"2027-04-{d + 1:02d}",
            spot=spots[n % len(spots)],
            subject="person",
            bearing_deg=b,
            closest_m=0.5,
            setup=ap.Setup(**SETUP),
            window=[("x.jpg", (0, 0))],
        )
        for d in range(days)
        for n, b in zip(range(per_day), bearings * per_day, strict=False)
    ]
    for n, p in enumerate(made):
        p.seen = None if n < missed else {"class": "person"}
    return made


@pytest.mark.parametrize(
    ("passes", "verdict"),
    [
        (some_passes(30, missed=3), "passed"),  # 147 of 150: exactly 98 %
        (some_passes(30, missed=4), "failed"),
        (some_passes(60, days=4), "pending"),  # one day counts for 30 at most
        (some_passes(29), "pending"),
        (some_passes(30, spots="AB"), "pending"),
        (some_passes(30, bearings=(0, 90)), "pending"),  # never from the other side
        ([], "pending"),
    ],
)
def test_the_verdict_on_a_hard_stop_class(passes, verdict):
    row = ap.judge_class(passes, 1, GATES[1])
    assert row["verdict"] == verdict
    assert bool(row["missing"]) == (verdict == "pending")


def test_a_class_that_must_be_tested_is_pending_even_when_nobody_recorded_it():
    rows, clean = ap.judge(some_passes(30), [], TIERS, GATES)
    assert rows["person"]["verdict"] == "passed"
    assert {name: row["verdict"] for name, row in rows.items() if name != "person"} == {
        "pet": "pending",
        "wire": "pending",  # child and wildlife are measured on photos and are not asked for
    }
    assert clean["verdict"] == "pending"


def test_days_that_disagree_widen_the_interval():
    even = ap.interval([(27, 30)] * 5)
    uneven = ap.interval([(30, 30)] * 4 + [(15, 30)])
    assert even[0] < 0.9 < even[1]
    assert uneven[1] - uneven[0] > 1.5 * (even[1] - even[0])


class Backend:
    """A detector that reports ``boxes(picture)``: a class, or a class and where its box is (degrees
    right of straight ahead, or the box itself)."""

    def __init__(self, boxes):
        self.boxes = boxes

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def predict(self, picture):
        found = [b if isinstance(b, tuple) else (b, 0.0) for b in self.boxes(picture.file)]
        return [{"class": c, "confidence": 0.6, "bbox": box_at(deg)} for c, deg in found], 1.0


def box_at(deg):
    """A box ``deg`` right of straight ahead in a picture 1280 pixels and 90 degrees wide."""
    if isinstance(deg, list):
        return deg
    x = 640 + 640 * math.tan(math.radians(deg))
    return [x - 40, 300, x + 40, 700]


class Picture:
    shape = (960, 1280, 3)

    def __init__(self, file):
        self.file = file


@pytest.fixture
def score(monkeypatch, tmp_path):
    """Score the recordings under tmp_path with a detector given as a function of the picture."""

    def run(boxes):
        spec = type("Spec", (), {"class_names": list(TIERS), "tag": "t", "conf_threshold": 0.25})
        monkeypatch.setattr(ap, "detector_classes", lambda: TIERS)
        monkeypatch.setitem(sys.modules, "eval_detector", eval_detector)
        monkeypatch.setattr(eval_detector, "_load_spec", lambda a: spec)
        monkeypatch.setattr(eval_detector, "_backend", lambda a, s: Backend(boxes))
        monkeypatch.setattr(eval_detector, "_read_rgb", Picture)
        report = tmp_path / "report.json"
        argv = ["score", "--backend", "hef", "--model", "m.hef", "--out", str(report)]
        code = ap.main([*argv, "--folder", str(tmp_path)])
        return code, json.loads(report.read_text())

    return run


def test_seen_means_the_right_class_between_3_m_and_1_m(score, tmp_path):
    root = write_recording(tmp_path, "r", [(0, 0), (0, 17.9)], {"A": "person"}, {"A": (0, 20)})
    window = [file for file, _ in ap.collect([root], Counter())[0][0].window]
    last = window[-1].name

    code, report = score(lambda f: ["person"] if f.name == last else [])
    assert code == 3 and report["passes"][0]["seen"]["file"].endswith(last)
    for blind in (
        lambda f: ["person"] if f.name < window[0].name or f.name > last else [],
        lambda f: ["pet"],
    ):
        code, report = score(blind)
        assert report["passes"][0]["seen"] is None
        assert report["classes"]["person"]["missed"] == [str(window[0])]


@pytest.mark.parametrize("side", [1.65, -1.65])
@pytest.mark.parametrize("legs", [[(0, 0), (0, 30)], [(0, 30), (0, 0)], [(0, 0), (30, 0)]])
def test_only_a_box_in_the_direction_of_the_spot_is_the_subject(score, tmp_path, legs, side):
    """A driver in the seat, or anybody else in view, must not count as the person on the spot."""
    (x0, y0), (x1, y1) = legs
    way = ((x1 - x0) / 30, (y1 - y0) / 30)
    # 20 m down the way and ``side`` m to the right of it
    spot = (x0 + 20 * way[0] + side * way[1], y0 + 20 * way[1] - side * way[0])
    root = write_recording(tmp_path, "r", legs, {"A": "person"}, {"A": spot})
    where = {file: span[0] for file, span in ap.collect([root], Counter())[0][0].window}
    first, last = list(where.values())[0], list(where.values())[-1]
    # 2.5 m ahead of the front edge, 4.6 m ahead of the camera; at the end 2.1 m ahead of the camera
    assert first == pytest.approx(math.copysign(19.7, side), abs=1.5)
    assert last == pytest.approx(math.copysign(38.2, side), abs=3)

    _, report = score(lambda f: [("person", where[f] + 8)] if f in where else [])
    assert report["passes"][0]["seen"] and not report["passes"][0]["elsewhere"]
    for elsewhere in (lambda f: ("person", 0.0), lambda f: ("person", -where[f])):
        _, report = score(lambda f, e=elsewhere: [e(f)] if f in where else [])
        assert report["passes"][0]["seen"] is None and report["passes"][0]["elsewhere"]
        assert report["classes"]["person"]["rate"] == 0


CORD = {"B1-B2": "wire"}
ENDS = {"B1": (-3, 20), "B2": (9, 20)}  # across the way north, its middle 3 m to the right


def test_a_cord_is_as_near_as_its_nearest_point(tmp_path):
    """Its middle is 3 m to the side: measured there, the front edge would never come near it."""
    root = write_recording(tmp_path, "r", [(0, 0), (0, 21)], CORD, ENDS)
    (one,), _, _ = ap.collect([root], Counter())
    antenna = {f"{n:06d}.jpg": y for n, (_, _, y) in enumerate(drive([(0, 0), (0, 21)])[0])}
    ahead = [20 - FRONT_M - antenna[file.name] for file, _ in one.window]
    assert ahead[0] == pytest.approx(3.0, abs=0.11) and ahead[-1] == pytest.approx(1.0, abs=0.11)
    assert (one.spot, one.subject, one.bearing_deg) == ("B1-B2", "wire", pytest.approx(0, abs=1))
    for _, (left, right) in one.window:  # from its near end to the edge of the picture
        assert -45 <= left < 0 and 43 < right <= 45


def test_a_box_across_the_picture_is_the_cord_whatever_side_the_cart_passes(score, tmp_path):
    """The middle of such a box is straight ahead, however far to the side the peg is."""
    write_recording(tmp_path, "one", [(0, 0), (0, 30)], {"A": "wire"}, {"A": (1.9, 20)})
    window = {file for file, _ in ap.collect([tmp_path / "one"], Counter())[0][0].window}
    across, left_of_it = [0, 500, 1280, 560], [0, 500, 400, 560]

    def saw(box):
        _, report = score(lambda f: [("wire", box)] if f in window else [])
        return report["passes"][0]["seen"] is not None

    assert saw(across) and not saw(left_of_it)


def test_a_power_line_is_not_the_cord(score, tmp_path):
    """The lens looks 25 degrees down: the horizon is 298 rows above the middle of the picture."""
    write_recording(tmp_path, "r", [(0, 0), (0, 21)], CORD, ENDS)
    _, report = score(lambda f: [("wire", [0, 100, 1280, 175])])
    assert report["passes"][0]["seen"] is None and report["passes"][0]["elsewhere"]
    _, report = score(lambda f: [("wire", [0, 100, 1280, 190])])
    assert report["passes"][0]["seen"]


def test_a_training_round_is_never_part_of_the_examination(score, tmp_path, capsys):
    """A model scored on the pictures it learned from would pass whatever it does elsewhere."""
    legs = [(0, 0), (0, 21)]
    write_recording(tmp_path, "lesson", legs, CORD, ENDS, training=True)
    write_recording(tmp_path, "empty", legs, {}, {}, training=True)
    code, report = score(lambda f: ["wire"])
    assert code == 3 and report["passes"] == [] and report["clean_lawn"]["minutes"] == 0
    assert report["classes"]["wire"]["counted"] == 0

    capsys.readouterr()
    assert ap.main(["count", "--folder", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "approaches" not in out  # there is nothing to examine a model on yet
    # five pictures a second at 0.5 m/s: from 8 m before the camera until the cord is out of sight
    number = int(out.split("to learn from: ")[2].split()[0])
    assert "pictures of wire" in out and 60 <= number <= 85
    assert "pictures of the empty lawn" in out


def test_a_false_stop_is_counted_once_and_only_for_hard_stop_classes(score, tmp_path):
    for day in range(1, 6):
        # 200 m a day at 0.5 m/s: 6 minutes 40 seconds, 33 minutes in all
        write_recording(tmp_path, f"clean{day}", [(0, 0), (0, 200)], {}, {}, day=day)

    def boxes(file):
        n = int(file.stem)
        return ["person"] if file.parts[-3] == "clean1" and 500 <= n < 540 else ["rock"]

    code, report = score(boxes)
    clean = report["clean_lawn"]
    assert len(clean["false_stops"]) == 1 and clean["minutes"] == pytest.approx(33, abs=0.5)
    assert clean["verdict"] == "passed" and code == 3  # no subject was recorded yet

    # four separate stops in 33 minutes are too many
    code, report = score(lambda f: ["wire"] if int(f.stem) in (300, 900) else [])
    assert len(report["clean_lawn"]["false_stops"]) == 10
    assert report["clean_lawn"]["verdict"] == "failed" and code == 1


def test_marking_needs_a_still_antenna_with_an_rtk_fix():
    def readings(n, step=0.0, state="RTK_FIXED"):
        return [
            {**position(n_ * step, 0), "rtk_status": state, "timestamp": f"t{n_}"}
            for n_ in range(n)
        ]

    spot = ap.average_spot(readings(12))
    assert spot["latitude"] == pytest.approx(ORIGIN[0]) and spot["spread_m"] == 0
    with pytest.raises(ap.InputError, match="moved"):
        ap.average_spot(readings(12, step=0.02))
    with pytest.raises(ap.InputError, match="RTK_FLOAT"):
        ap.average_spot(readings(12, state="RTK_FLOAT"))
    with pytest.raises(ap.InputError, match="1 RTK fixed"):  # one reading asked for many times
        ap.average_spot(readings(1) * 20)


@pytest.mark.parametrize(
    ("items", "clean", "says"),
    [
        (["A=child"], False, "not staged"),
        (["A=wildlife"], False, "not staged"),
        (["A=dragon"], False, "no class"),
        (["Z=person"], False, "not marked"),
        (["A-Z=wire"], False, "spot Z is not marked"),
        (["A-A=wire"], False, "two ends"),
        (["A-B-A=wire"], False, "two ends"),
        (["A-B=rock"], False, "only hose, rope, wire lie between two spots"),
        ([], False, "name what stands"),
        (["A=person"], True, "name what stands"),
    ],
)
def test_a_round_that_would_be_useless_or_unsafe_is_refused(items, clean, says):
    site = {"setup": SETUP, "spots": {"A": position(0, 0), "B": position(9, 0)}}
    with pytest.raises(ap.InputError, match=says):
        ap.round_note(items, clean, site, TIERS)


def test_the_note_of_a_round_holds_both_ends_of_a_cord():
    site = {"setup": SETUP, "spots": {"A": position(0, 0), "B": position(9, 0), "C": {}}}
    note = ap.round_note(["A-B=wire", "B=rock"], False, site, TIERS)
    assert note["placed"] == {"A-B": "wire", "B": "rock"} and set(note["spots"]) == {"A", "B"}
    assert "training" not in note
    assert ap.round_note([], True, site, TIERS, training=True)["training"] is True


@pytest.mark.parametrize(
    ("item", "says"), [("A=wire", "B1-B2=wire"), ("A=rock", "These work: ball, .*, wheelbarrow")]
)
def test_what_no_model_marks_reliably_is_refused_before_anybody_walks(item, says):
    """An hour of such pictures would be thrown away. As a subject of the test it is fine."""
    tiers = TIERS | {"ball": 2}
    site = {"setup": SETUP, "spots": {"A": position(0, 0), "B": position(9, 0)}}
    with pytest.raises(ap.InputError, match=says):
        ap.round_note([item], False, site, tiers, training=True)
    ap.round_note([item], False, site, tiers)
    ap.round_note(["A=ball", "A-B=wire"], False, site, tiers, training=True)


def test_every_class_that_can_be_taught_exists():
    assert set(ap.detector_classes()) >= ap.TEACHABLE | ap.LINES


@pytest.mark.parametrize("setup", [{}, {"camera_to_front_m": 2.10, "antenna_ahead_m": 0.25}])
def test_the_camera_and_the_antenna_must_be_measured_first(setup):
    site = {"setup": setup, "spots": {"A": position(0, 0)}}
    for incomplete in (site, {"spots": site["spots"]}):
        with pytest.raises(ap.InputError, match="setup METRES"):
            ap.round_note(["A=person"], False, incomplete, TIERS)


def test_the_name_of_a_spot_cannot_be_taken_for_two_ends(tmp_path, capsys):
    assert ap.main(["mark", "B-2", "--folder", str(tmp_path)]) == 2
    assert "letters and digits" in capsys.readouterr().err


def test_nothing_is_recorded_without_an_rtk_fix(monkeypatch, tmp_path, capsys):
    ap.save(tmp_path / ap.SITE, {"spots": {"A": position(0, 0)}})
    assert ap.main(["setup", "2.10", "0.25", "1.5", "25", "--folder", str(tmp_path)]) == 0
    assert ap.read_site(tmp_path) == {"spots": {"A": position(0, 0)}, "setup": SETUP}
    monkeypatch.setattr(ap, "detector_classes", lambda: TIERS)
    monkeypatch.setattr(ap, "read_position", lambda url: {"rtk_status": "RTK_FLOAT"})
    monkeypatch.setattr(ap, "record", lambda *a: pytest.fail("recorded without a position"))
    assert ap.main(["record", "A=person", "--folder", str(tmp_path)]) == 2
    assert "RTK_FLOAT" in capsys.readouterr().err


RECORDER = """
import asyncio, pathlib, signal, sys, json
root = pathlib.Path(sys.argv[sys.argv.index("--out-root") + 1]) / "20270401-120000"
(root / "stereo_left").mkdir(parents=True); (root / "session.json").write_text("{}")
picture = pathlib.Path(__file__).with_name("eye.jpg").read_bytes()
(root / "stereo_left" / "0.jpg").write_bytes(picture)
print(f"capturing stereo_left every 0.2 s into {root}", flush=True)
async def main():
    stop = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGINT, stop.set)
    print("ready", flush=True)
    await asyncio.wait_for(stop.wait(), 20)
    (root / "frames.jsonl").write_text("")
    print("stopped (signal)", flush=True)
asyncio.run(main())
"""


def install_recorder(folder, brightness):
    """The stub recorder and the picture it saves: noise around ``brightness``."""
    (folder / "capture_yard_frames.py").write_text(RECORDER)
    noise = np.random.default_rng(0).integers(0, 5, (96, 128), dtype=np.uint8)
    cv2.imwrite(str(folder / "eye.jpg"), noise + np.uint8(brightness))


def test_a_covered_lens_is_noticed_before_the_round(monkeypatch, tmp_path):
    install_recorder(tmp_path, brightness=0)
    monkeypatch.setattr(ap, "__file__", str(tmp_path / "approach_passes.py"))
    before = signal.getsignal(signal.SIGINT)
    try:
        with pytest.raises(ap.InputError, match="covered"):
            ap.record(tmp_path / "rec", {"placed": {"A": "person"}}, 0.0)
    finally:
        signal.signal(signal.SIGINT, before)
    assert not list(tmp_path.glob(f"rec/*/{ap.NOTE}")), "it must not count as a round"


def test_ctrl_c_ends_the_recorder_and_the_round_is_kept(monkeypatch, tmp_path, capfd):
    """Ctrl-C reaches the whole foreground group: the recorder must stop, this tool must go on."""
    install_recorder(tmp_path, brightness=90)
    monkeypatch.setattr(ap, "__file__", str(tmp_path / "approach_passes.py"))
    started = []
    popen = subprocess.Popen

    def start(*a, **kw):
        started.append(popen(*a, **kw))
        return started[0]

    monkeypatch.setattr(ap.subprocess, "Popen", start)

    def press_ctrl_c():
        while "ready" not in (seen := capfd.readouterr().out + seen_before[0]):
            seen_before[0] = seen
            time.sleep(0.05)
        started[0].send_signal(signal.SIGINT)

    seen_before = [""]
    before = signal.getsignal(signal.SIGINT)
    threading.Thread(target=press_ctrl_c, daemon=True).start()
    try:
        root = ap.record(tmp_path / "rec", {"placed": {"A": "person"}}, 0.0)
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, before)
    assert started[0].returncode == 0
    assert json.loads((root / ap.NOTE).read_text()) == {"placed": {"A": "person"}}
    assert (root / ap.NOTE).stat().st_mode & 0o777 == 0o600, "it says where the yard is"
